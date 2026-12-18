"""Paired T2 readouts. Parent export order and labels are independently verified."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np
import torch
import yaml

from ..artifacts import digest, read_json, save_json
from ..budgeted.portable import deploy
from ..budgeted.worker import inputs, READOUT
from ..majority_controls.controls import domain,majority,features
from ..majority_validation.train import TASK,_source
from ..minimal_teachers.data import ROOT,split,require
from . import classical,mlp

PLAN = ROOT/'configs/framework/paired-readouts.yaml'
CFG = yaml.safe_load(PLAN.read_text())
JOB = os.getenv("SLURM_JOB_ID")
PILOT = (("RAW",27,0),("L1",9,0),("TC",23,17),("SAE",512,0))
FIELDS = ("method","width","k","seed","l1","l2","l0","dead","converged","reconstruction_mse",
          "macs","additions","comparisons","eligible","fallback","feature_hashes")


def source():
    root = Path(os.environ["MLP_RUNS"])/"direction1/budgeted-encoders"/CFG["parent"]
    groups = defaultdict(list)
    for name,field in (("exports","exports"),("matched-exports","matched")):
        path = root/(name+".json")
        require(digest(path)==CFG[field],"Parent changed")
        lock = read_json(path)
        if field=="matched":
            require(lock["primary_sha256"]==CFG["exports"],"Primary mismatch")
        else:
            require(lock["source"]["run_id"]==CFG["parent"] and lock["source"]["seeds"]==CFG["seeds"],
                    "Parent identity")
            for role in READOUT:
                require(lock["splits"][role]==_source()["data"]["splits"]["majority"][role],"Split change")
        path = root/lock["records"]
        require(digest(path)==lock["sha256"],"Records drift")
        for r in read_json(path):
            if field=="matched":
                r["method"]="Matched-"+r["matches"]
            groups[(r["method"],r["width"],r["k"])].append(r)
    keys = sorted(groups,key=lambda k:(k[1]!=512,k))
    require(len(keys)==103 and sum(k[1]==512 for k in keys)==19,"Scope")
    for key in keys:
        groups[key].sort(key=lambda r:r["seed"])
        require([r["seed"] for r in groups[key]]==CFG["seeds"],"Replica order")
    return keys,groups


@lru_cache(maxsize=1)
def base():
    return inputs(READOUT)


@lru_cache(maxsize=1)
def final():
    x,y,ids = split(_source(),TASK,"STUDENT_VAL")
    order = np.random.default_rng(863205).choice(2**27,740000,replace=False)
    np.testing.assert_array_equal(order[670000:690000],ids)
    np.testing.assert_array_equal(x.numpy() @ 2**np.arange(27),ids)
    np.testing.assert_array_equal(majority(features(x.numpy(),"l2"))[:,0],y.numpy())
    return x.numpy(),y.numpy()


def materialize(r,assess):
    data = {}
    hashes = {}
    for role,(x,y) in (base() | ({"STUDENT_VAL":final()} if assess else {})).items():
        z = deploy(r,x)
        h = sha256(z.tobytes()).hexdigest()
        if role in READOUT:
            require(h==r["feature_hashes"][role], "Phase 3 drift")
        hashes[role]=h
        data[role]=z,y
    if r["method"] in ("L1","L2"):
        data["domain"]=domain(r["method"].lower())
    return data,hashes


def native(r,z):
    if r["method"] in ("TC","JOINT"):
        state = torch.load(r["encoder"]["checkpoint"],map_location="cpu",weights_only=True)["state"]
        return torch.nn.functional.linear(torch.from_numpy(z),state["native.weight"],state["native.bias"]).numpy()


def selection(screen,key):
    require(len(screen)==2,"Screen pairing")
    widths = set(CFG["common"])
    grid = CFG["grid"]
    for t in (.99,1.):
        for i,w in enumerate(grid):
            if mean(s[str(w)]["screening"] for s in screen)>=t:
                widths.update(range(grid[max(0,i-1)],min(64,w+1)+1))
                break
        else:
            widths.update([63,64])
    if list(key) in CFG["priority"]:
        widths.update(range(1,17))
    return sorted(widths)


def rate(raw):
    scores = read_json(raw/"pilot.json")
    require(len(scores)==len(PILOT)*2,"Pilot scope")
    return min(CFG["rates"],key=lambda lr:(-mean(m["tune"] for a in scores if a["lr"]==lr
                                                for m in a["results"].values()),lr))


def pilot(raw,groups,cpu):
    log = []
    for key in PILOT:
        if cpu and key not in (PILOT[0],PILOT[-1]):
            continue
        r=groups[key][0]
        data,h=materialize(r,False)
        if cpu:
            data["STUDENT_VAL"]=data["WIDTH"]
            start=time.monotonic()
            rows=classical.fit(data,CFG["pilot"],raw/"pilot-trees"/key[0],pilot=True)
            log.append(dict(key=key,results=rows,seconds=time.monotonic()-start,hashes=h))
        else:
            for lr in CFG["rates"]:
                start=time.monotonic()
                results=mlp.fit(data,CFG["grid"],CFG["pilot"],CFG["epochs"],lr)
                log.append(dict(key=key,results=results,seconds=time.monotonic()-start,lr=lr,hashes=h))
        print(key,log[-1]["seconds"],flush=True)
    save_json(raw/("cpu.json" if cpu else "pilot.json"),log)


def study(raw,keys,groups,stage,index):
    gpu = stage=="train"
    if gpu:
        ids = [(i,range(5)) for i in range(index,103,2)]
        lr=rate(raw)
    elif index<95:
        ids=[(index//5,[index%5])]
    else:
        ids=[(index-95+19,range(5))]
    for i,replicas in ids:
        key=keys[i]
        folder=raw/str(i)
        folder.mkdir(exist_ok=True)
        if gpu:
            screens=[]
            for j,seed in enumerate(CFG["dev"]):
                path=folder/f"dev-{j}.json"
                if not path.exists():
                    data,h=materialize(groups[key][j],False)
                    save_json(path,dict(job=JOB,results=mlp.fit(data,CFG["grid"],seed,CFG["epochs"],lr),hashes=h))
                screens.append(read_json(path)["results"])
            selected=selection(screens,key)
            lock=folder/"lock.json"
            if lock.exists():
                require(read_json(lock)==selected,"Lock changed")
            else:
                save_json(lock,selected)
        for j in replicas:
            path=folder/f"{stage}-{j}.json"
            if path.exists():
                require(read_json(path)["key"]==list(key),"Stale shard")
                continue
            start=time.monotonic()
            r=groups[key][j]
            data,h=materialize(r,True)
            seed=CFG["readout"][j]
            if gpu:
                rows=[dict(family="mlp",setting=str(w),**a)
                      for w,a in mlp.fit(data,selected,seed,CFG["epochs"],lr).items()]
            else:
                rows=classical.fit(data,seed,folder/f"trees-{j}",native(r,data["STUDENT_VAL"][0]))
            save_json(path,dict(job=JOB,key=key,encoder_seed=r["seed"],seed=seed,hashes=h,results=rows,
                                gpu=torch.cuda.get_device_name() if gpu else None,seconds=time.monotonic()-start))
            print(i,key,j,round(time.monotonic()-start,2),flush=True)


def check_mlp(r,seed,lr):
    best=min(r["history"],key=lambda a:(-a["accuracy"],a["loss"]))
    require(r["seed"]==seed and r["lr"]==lr and best["epoch"]==r["best_epoch"]
            and best["accuracy"]==r["tune"],"Checkpoint drift")


def collect(raw,dest):
    validate(raw)
    keys,groups=source()
    lr=rate(raw)
    records=[]
    ledger={}
    for i,key in enumerate(keys):
        folder=raw/str(i)
        dev=[]
        for j,seed in enumerate(CFG["dev"]):
            path=folder/f"dev-{j}.json"
            rec=read_json(path)
            ledger[str(path.relative_to(raw))]=[rec["job"],digest(path)]
            require(rec["hashes"]==groups[key][j]["feature_hashes"] and
                    list(map(int,rec["results"]))==CFG["grid"],"Development scope")
            for v in rec["results"].values():
                check_mlp(v,seed,lr)
                require(v["accuracy"] is None,"Screen leakage")
            dev.append(rec["results"])
        widths=selection(dev,key)
        require(read_json(folder/"lock.json")==widths,"Width lock")
        for j,r in enumerate(groups[key]):
            row={k:r[k] for k in FIELDS}
            row.update(index=i,encoder_params=28*r["width"] if r["macs"] else 0,readout_seed=CFG["readout"][j],results=[],encoder=r["encoder"].get("sha256"))
            if row["encoder"]:
                require(digest(r["encoder"]["checkpoint"])==row["encoder"],"Encoder drift")
            for stage in ("train","assess"):
                path=folder/f"{stage}-{j}.json"
                rec=read_json(path)
                ledger[str(path.relative_to(raw))]=[rec["job"],digest(path)]
                require(rec["key"]==list(key) and rec["seed"]==row["readout_seed"]
                        and rec["encoder_seed"]==r["seed"],"Pairing")
                require(all(rec["hashes"][role]==r["feature_hashes"][role] for role in READOUT),"Input drift")
                if stage=="train":
                    row.update(hashes=rec["hashes"],gpu=rec["gpu"])
                    require([v["width"] for v in rec["results"]]==widths,"Width coverage")
                else:
                    require(row["hashes"]==rec["hashes"],"Different readout inputs")
                    require(len(rec["results"])==30+int(key[0] in ("TC","JOINT")),"CART scope")
                for v in rec["results"]:
                    if stage=="train":
                        check_mlp(v,rec["seed"],lr)
                    if v["family"]=="cart":
                        require(digest(v["checkpoint"])==v["sha256"] and
                                v["nodes"]==2*v["leaves"]-1 and v["distinct"]<=v["comparisons"]<=v["depth"],
                                "Tree drift")
                    require(v["exact"]==(v["accuracy"]==1 and v["domain_accuracy"] in (1,None)),"Exact status")
                    row["results"].append({k:x for k,x in v.items() if k not in
                                           ("history","weights","center","scale","normalization")})
            records.append(row)
    save_json(dest/"records.json",records)
    save_json(dest/"ledger.json",dict(files=ledger,rate=lr,keys=keys,splits={
        role:_source()["data"]["splits"]["majority"][role] for role in (*READOUT,"STUDENT_VAL")}))


def validate(raw):
    require(digest(PLAN)==digest(raw/"config.yaml")==read_json(raw/"manifest.json")["config_sha256"],"Plan")


def main(raw,stage,index):
    validate(raw)
    if stage=="report":
        from .report import report
        collect(raw,raw)
        report(raw,Path(read_json(raw/"manifest.json")["bundle"]))
        return
    if stage in ("pilot","train"):
        print(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.__version__)
        require((torch.ones(4,device="cuda") @ torch.ones(4,device="cuda")).item()==4,"GPU smoke")
    keys,groups=source()
    if stage in ("pilot","cpu"):
        pilot(raw,groups,stage=="cpu")
    else:
        study(raw,keys,groups,stage,index)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
