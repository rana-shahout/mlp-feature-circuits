"""SD1.4 independent sites and a development-only shortlist."""
import os
import sys
from pathlib import Path

import torch
import yaml

from ..artifacts import digest, read_json, save_json
from . import data, generate

CFG = Path("configs/framework/sd14-layer-width-scoring.yaml")
REPS = ("RAW","MATCHED","RANDOM","TC","JOINT")
LEARNED = ("TC","JOINT")


def expected(cfg, site, lock=None):
    ids = {f"{rep}-mlp-{k}" for rep in REPS for k in cfg["widths"]}
    for rep in ("TC","JOINT","RAW","RANDOM"):
        ids.update(f"{rep}-{kind}" for kind in ("affine","forest","linear"))
        ranks = [lock["ranks"][site][rep]] if lock else cfg["ranks"]
        ids.update(f"{rep}-bilinear-{k}" for k in ranks)
    ids.update(("TC-native","JOINT-native"))
    if site=="13":
        ids.update(("confidence","history-forest","history-mlp-128"))
    return ids


def checked(root,cfg,seed,site,n,lock=None):
    folder = root/"models"/str(seed)/site
    rows = read_json(folder/"base.json")
    ids = expected(cfg,site,lock)
    if len(rows)!=len(ids) or {x["id"] for x in rows}!=ids:
        raise ValueError("Incomplete grid "+str(ids.symmetric_difference(x["id"] for x in rows)))
    for x in rows:
        uid=x["id"]
        if (x["seed"]!=seed or x["site"]!=site or x["n"]!=n or
                read_json(folder/(uid+".json"))!=x or digest(folder/(uid+".npz"))!=x["sha"] or
                (uid!="confidence" and digest(folder/(uid+".joblib"))!=x["diag"]["sha"])):
            raise ValueError("Fit drift "+uid)
    return rows


def metric(row,task):
    val = row["agreement"] if task=="R" else row["50"]["precision"]
    if not 0<=val<=1:
        raise ValueError("Invalid endpoint")
    return val


def select(rows,cfg):
    by={(x["site"],x["id"]):x for x in rows}
    sites=cfg["sites"]
    widths=cfg["widths"]
    ranks={s:{} for s in sites}
    for s in sites:
        for rep in ("RAW","RANDOM","TC","JOINT"):
            def joint(k):
                x=by[s,f"{rep}-bilinear-{k}"]
                return metric(x,"R")+metric(x,"V")
            ranks[s][rep]=max(cfg["ranks"],key=joint)
    keep={"13"}
    finalists={}
    for task in ("R","V"):
        ab,adv=[],[]
        for s in sites:
            for k in widths:
                vals={rep:metric(by[s,f"{rep}-mlp-{k}"],task) for rep in REPS}
                for rep,v in vals.items():
                    uid=f"{rep}-mlp-{k}"
                    ab.append(dict(site=s,uid=uid,value=v))
                    if rep in LEARNED:
                        adv.append(dict(site=s,uid=uid,value=v-max(vals["RAW"],vals["MATCHED"])))
        finalists[task]=dict(absolute=max(ab,key=lambda a:a["value"]),
                             advantage=max(adv,key=lambda a:a["value"]))
        keep.update(a["site"] for a in finalists[task].values())
    selected=[s for s in sites if s in keep]
    contrasts=[]
    def add(left,right,right_site):
        pair=dict(task=task,site=s,left=left,right=right,right_site=right_site)
        if pair not in contrasts:
            contrasts.append(pair)
    for task,pair in finalists.items():
        for s in selected:
            for rep in LEARNED:
                def value(k):
                    return metric(by[s,f"{rep}-mlp-{k}"],task)
                k=next((k for k in widths if value(k)>=cfg["targets"][task]),max(widths,key=value))
                for other in ("RAW","MATCHED","RANDOM"):
                    add(f"{rep}-mlp-{k}",f"{other}-mlp-{k}",s)
                for other in ("native","affine","linear"):
                    add(f"{rep}-mlp-{k}",f"{rep}-{other}",s)
        s=pair["absolute"]["site"]
        uid=pair["absolute"]["uid"]
        if s!="13":
            add(uid,uid,"13")
        s=pair["advantage"]["site"]
        uid=pair["advantage"]["uid"]
        for other in ("RAW","MATCHED"):
            add(uid,other+"-"+uid.split("-",1)[1],s)
    return dict(sites=selected,finalists=finalists,ranks=ranks,contrasts=contrasts)


def development(root,cfg):
    dev=[x for site in cfg["sites"] for x in checked(root,cfg,cfg["dev"],site,100000)]
    state=select(dev,cfg)
    state.update(config=digest(root/"config.yaml"),seeds=cfg["seeds"],
                 hashes={s:digest(root/"models"/str(cfg["dev"])/s/"base.json") for s in cfg["sites"]})
    return dev,state


def locked(root):
    if digest(root/"lock.json")!=(root/"lock.sha256").read_text():
        raise ValueError("Changed decision")
    return read_json(root/"lock.json")


def checkpoint(root,cfg):
    return development(root,cfg)[1]


def records(root,cfg):
    dev,state=development(root,cfg)
    if state!=locked(root):
        raise ValueError("Selection drift")
    full=[x for seed in cfg["seeds"] for s in state["sites"]
          for x in checked(root,cfg,seed,s,500000,state)]
    return dev,full


def main(root,stage,index):
    from .worker import study
    cfg=yaml.safe_load(CFG.read_text())
    reg=read_json(root/"manifest.json")
    if digest(CFG)!=reg["config_sha256"] or digest(root/"config.yaml")!=digest(CFG):
        raise ValueError("Configuration drift")
    if stage=="pilot":
        data.prepare(root)
        for role in data.PILOT:
            data.capture(root,role,True)
        generate.prepare(root,2048,cfg["pilot"],pilot=True)
        study(root,2048,cfg["pilot"],"13",pilot=True)
        rows=checked(root,cfg,cfg["pilot"],"13",2048)
        save_json(root/"pilot.json",dict(rows=len(rows),samples=digest(root/"samples.json")))
    elif digest(root/"samples.json")!=cfg["samples_hash"] or reg["full_gate"]["sha"]!=reg["git_commit"]:
        raise ValueError("Missing gate or changed inputs")
    elif stage in ("capture","heads","lock"):
        if (root/"lock.json").exists() or (root/"capture-VAL.json").exists():
            raise ValueError("Development closed")
        if stage=="capture":
            for role in data.PILOT:
                data.capture(root,role)
            generate.prepare(root,100000,cfg["dev"])
        elif stage=="heads":
            site=cfg["sites"][index]
            study(root,100000,cfg["dev"],site)
            checked(root,cfg,cfg["dev"],site,100000)
        else:
            state=checkpoint(root,cfg)
            save_json(root/"lock.json",state)
            (root/"lock.sha256").write_text(digest(root/"lock.json"))
    elif stage=="validate":
        if locked(root)!=checkpoint(root,cfg):
            raise ValueError("Lock mismatch")
        data.capture(root,"VAL")
    elif stage=="lists":
        locked(root)
        generate.prepare(root,500000,cfg["seeds"][index],final=True)
    elif stage=="train":
        lock=locked(root)
        seed=cfg["seeds"][index%5]
        site=lock["sites"][index//5]
        study(root,500000,seed,site,lock=lock)
        checked(root,cfg,seed,site,500000,lock)
    elif stage=="report":
        from .aggregate import collect
        collect(root,root,Path(reg["bundle"]))
    else:
        raise ValueError(stage)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{index}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
