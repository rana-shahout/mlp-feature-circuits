"""Single writer per shard. CPU deployment is canonical for exact replay."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import os
import sys
import time

import numpy as np
import torch
import yaml

from ..artifacts import digest, read_json, save_json
from ..majority_controls.controls import features, majority, PERMS
from ..majority_validation.train import _source, TASK
from ..minimal_teachers.data import ROOT, split, require
from . import train, diagnostics

PLAN = ROOT / "configs/framework/budgeted-encoders.yaml"
CFG = yaml.safe_load(PLAN.read_text())
FIXED = {"RAW":"raw", "L1":"l1", "L2":"l2", **{f"Misaligned{i+1}":f"p{i}" for i in range(5)}}
ROLES = {"TRAIN":(0,500000), "TUNE":(500000,25000), "WIDTH":(525000,25000),
         "FIT":(550000,100000), "SELECT":(650000,20000)}
JOB = os.getenv("SLURM_JOB_ID")
READOUT = ("FIT","TUNE","WIDTH")


def inputs(roles):
    meta = _source()
    ids = np.random.default_rng(863205).choice(2**27, 740000, replace=False)
    out = {}
    for name in roles:
        start,n = ROLES[name]
        x,y,index = split(meta,TASK,name)
        a,b = x.numpy(),y.numpy()
        np.testing.assert_array_equal(index,ids[start:start+n])
        np.testing.assert_array_equal(a @ 2**np.arange(27), index)
        np.testing.assert_array_equal(majority(features(a,"l2"))[:,0], b)
        out[name] = a,b
    return out


def grid():
    for i,seed in enumerate(CFG["seeds"]):
        for j,d in enumerate(CFG["widths"]):
            for g in range(4):
                for m in CFG["methods"]:
                    yield i*5+j, (m,d,(d*g+2)//4,seed)


def key(cell):
    return "-".join(map(str,cell))


def develop():
    for m in CFG["methods"][:3]:
        for lr in CFG["rates"]:
            for s in CFG["dev"]:
                for k in (0,5,7):
                    yield m,9,k,s,lr,CFG["pilot_epochs"]
    yield "JOINT",512,384,CFG["dev"][0],.003,5


def decision(rows):
    rates,chosen = {},[]
    for m in CFG["methods"][:3]:
        def score(lr):
            group = [r for r in rows if r["method"]==m and r["lr"]==lr and r["d"]==9]
            require(len(group)==6, "Incomplete pilot")
            return sum(r["fallback"] for r in group),mean(r["objective"] for r in group),lr
        rates[m] = min(CFG["rates"],key=score)
        chosen.extend(r for r in rows if r["method"]==m and r["d"]==9 and r["lr"]==rates[m])
    stable = mean(int(r["converged"]) for r in chosen)
    return dict(rates=rates,epochs=CFG["epochs"][int(stable<.75)],stable=stable)


def verify(r,cell):
    require(tuple(r[k] for k in ("method","d","k","seed","lr","epochs"))==cell, "Trial mismatch")
    require(digest(r["checkpoint"])==r["sha256"], "Changed weights")
    best = min(r["history"],key=train.rank)
    require(all(r[k]==v for k,v in best.items()) and r["fallback"] != r["eligible"], "Selection")


def fit(raw,trial,data,pilot):
    folder = raw / ("development" if pilot else "encoders")
    path = folder / (key(trial)+".json")
    if not path.exists():
        start = time.monotonic()
        r = train.fit(folder,*trial,data["TRAIN"],data["SELECT"])
        r.update(job=JOB,gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start)
        save_json(path,r)
    r = read_json(path)
    verify(r,trial)
    print(key(trial),round(r["seconds"],2),r["l0"],r["objective"],flush=True)
    return r


def recipe(raw):
    rows = read_json(raw/"development.json")
    for trial,r in zip(develop(),rows,strict=True):
        verify(r,trial)
    cfg = decision(rows)
    require(cfg==read_json(raw/"recipe.json"),"Development selection")
    return cfg


def trial(cell,cfg):
    m = cell[0]
    return (*cell,cfg["rates"].get(m,0.),0 if m=="Random" else cfg["epochs"])


def extract(record,x):
    if record["method"] in FIXED:
        return features(x,FIXED[record["method"]]),None,None
    return train.load(record,x)


def assessment(record,data):
    x,y = zip(*(data[r] for r in READOUT))
    z,h,a = zip(*(extract(record,t) for t in x))
    bits = tuple(np.column_stack((features(t,"l1"),features(t,"l2"))) for t in x)
    scores = diagnostics.evaluate(z,y,bits,h if h[0] is not None else None,
                                  a if a[0] is not None else None,x,record["method"] in FIXED)
    return dict(scores,feature_hashes={role:sha256(t.tobytes()).hexdigest()
                                      for role,t in zip(READOUT,z)},evaluation_job=JOB)


def expected(raw,index,cfg):
    for shard,cell in grid():
        if index!=shard:
            continue
        t = trial(cell,cfg)
        r = read_json(raw/"encoders"/(key(t)+".json"))
        verify(r,t)
        yield cell,r
    if index==0:
        for m,name in FIXED.items():
            d = {"RAW":27,"L2":3}.get(m,9)
            perm = PERMS[name].tolist() if name in PERMS else list(range(27))
            yield (m,d,0,0),dict(method=m,d=d,k=0,seed=0,gate=name,permutation=perm,
                                  eligible=True,fallback=False,converged=None,feature_order=list(range(d)))


def evaluate(raw,index):
    data = inputs(READOUT)
    for cell,r in expected(raw,index,recipe(raw)):
        path = raw/(key(cell)+".json")
        if not path.exists():
            save_json(path,dict(encoder=r,assessment=assessment(r,data)))
        require(read_json(path)["encoder"]==r,"Stale evaluation")
        print(cell, digest(path), flush=True)


def status(group):
    for route in ("native","ridge","logistic"):
        if sum(r[route] is not None and r[route]>=.99 and
               (route!="logistic" or r["logistic_ok"]) for r in group)>=4:
            return "LINEARLY SOLVABLE"
    if not all(r["linear_ok"] for r in group) or sum(r["eligible"] for r in group)<4:
        return "INCONCLUSIVE"
    return "LINEAR CRITERION UNMET"


def collect(raw,dest):
    validate(raw)
    cfg = recipe(raw)
    data = inputs(READOUT)
    groups = defaultdict(list)
    ledger = {}
    for i in range(25):
        for cell,r in expected(raw,i,cfg):
            m,d,k,s = cell
            path = raw/(key(cell)+".json")
            evidence = read_json(path)
            require(evidence["encoder"]==r,"Encoder mismatch")
            ledger[path.name] = digest(path)
            a = evidence["assessment"]
            for role in READOUT:
                z = extract(r,data[role][0])[0]
                require(sha256(z.tobytes()).hexdigest()==a["feature_hashes"][role],"Deployment drift")
            fixed = m in FIXED
            gates = 0 if m=="RAW" else (12 if m=="L2" else 9)
            for seed in CFG["seeds"] if fixed else [s]:
                row = dict(a,encoder=r,method=m,width=d,k=k,seed=seed,eligible=r["eligible"],
                           fallback=r["fallback"],converged=r["converged"],macs=0 if fixed else 27*d,
                           comparisons=gates if fixed else d,additions=2*gates if fixed else d,
                           activity_drift=bool(k and abs(a["l0"]-k)>.1*k))
                groups[m,d,k].append(row)
    records = []
    for (m,d,k),group in groups.items():
        require([r["seed"] for r in group]==CFG["seeds"],"Pairing")
        for j,r in enumerate(group):
            r["linear_status"] = status(group)
            if m not in FIXED:
                r["random_activity_mismatch"] = abs(r["l0"]-groups["Random",d,k][j]["l0"])>.1*d
            records.append(r)
    require(len(records)==440,"Scope")
    save_json(dest/"records.json",records)
    splits = _source()["data"]["splits"]["majority"]
    save_json(dest/"exports.json",dict(schema="budgeted-encoders-v1",source=read_json(raw/"manifest.json"),
              recipe=cfg,splits={k:splits[k] for k in ROLES},files=ledger,
              records="records.json",sha256=digest(dest/"records.json"),
              objectives=dict(SAE="MSE(x)/0.25",TC="CE(y)/ln2",JOINT="equal mean",Random="frozen"),
              optimizer="AdamW wd=0, rate x0.2 after floor(epochs/2)",deployment="float32 CPU affine row order"))


def validate(raw):
    require(digest(PLAN)==digest(raw/"config.yaml")==read_json(raw/"manifest.json")["config_sha256"],"Plan")


def main(raw,stage,index):
    validate(raw)
    if stage=="report":
        from .report import report
        collect(raw,raw)
        report(raw,Path(read_json(raw/"manifest.json")["bundle"]))
    elif stage=="assess":
        evaluate(raw,index)
    else:
        print(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.__version__)
        require((torch.ones(4,device="cuda") @ torch.ones(4,device="cuda")).item()==4,"GPU smoke")
        data = inputs(("TRAIN","SELECT"))
        if stage=="pilot":
            rows = [fit(raw,t,data,True) for t in develop()]
            save_json(raw/"development.json",rows)
            save_json(raw/"recipe.json",decision(rows))
            save_json(raw/"pilot-diagnostics.json",assessment(rows[-1],inputs(READOUT)))
        else:
            require(stage=="train","Unexpected stage")
            cfg = recipe(raw)
            for j,(_,cell) in enumerate(grid()):
                if (j//4+j)%2==index:
                    fit(raw,trial(cell,cfg),data,False)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
