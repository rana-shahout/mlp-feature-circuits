"""Supplemental dense random activity calibration. No gradient updates."""
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from .worker import (CFG, ROOT, JOB, READOUT, assessment, expected, extract, inputs, recipe,
                     require, status, train, validate)

PLAN = ROOT / "configs/framework/budgeted-matched.yaml"
CONFIG = yaml.safe_load(PLAN.read_text())


def bias(scores, count):
    scores = np.asarray(scores).reshape(-1)
    if count==0:
        return -float(scores.max())-1.
    if count==len(scores):
        return -float(scores.min())+1.
    i = len(scores)-count
    ordered = np.partition(scores,[i-1,i])
    return -(float(ordered[i-1])+float(ordered[i]))/2


def match(folder,random,target,x):
    z = train.load(target,x)[0]
    n = int((z>0).sum())
    scores = train.load(random,x)[0]
    obj = torch.load(random["checkpoint"],weights_only=True,map_location="cpu")
    state = obj["state"]
    weight = state["encoder.affine.weight"]
    logits = torch.nn.functional.linear(torch.as_tensor(x)-.5,weight).numpy()
    np.testing.assert_allclose(scores,logits.clip(0),atol=1e-5)
    b = bias(logits,n)
    state["encoder.affine.bias"].fill_(b)
    path = folder / (target["method"]+".pt")
    atomic(path,lambda p:torch.save(obj,p))
    r = {k:random[k] for k in ("method","d","k","seed","lr","epochs","best_epoch","threshold",
                              "gate","feature_order","center")}
    r.update(sha256=digest(path),checkpoint=str(path),job=JOB,bias=b,
             parent=random["sha256"],target=target["sha256"],matches=target["method"],
             calibration_rows=len(x),requested=n/len(x))
    r["achieved"] = float((train.load(r,x)[0]>0).sum()/len(x))
    return r


def run(raw,index):
    validate(raw)
    data = inputs((*READOUT,"TRAIN"))
    x = data["TRAIN"][0][:CONFIG["calibration"]]
    cfg = recipe(raw)
    for j in range(5):
        shard = 5*index+j
        folder = raw/"matched"/str(shard)
        folder.mkdir(parents=True,exist_ok=True)
        enc = {m:r for (m,d,k,s),r in expected(raw,shard,cfg) if not k and s}
        for m in CONFIG["methods"]:
            path = folder/(m+".json")
            if not path.exists():
                r = match(folder,enc["Random"],enc[m],x)
                save_json(path,dict(encoder=r,assessment=assessment(r,data)))
            print(shard,m,digest(path),flush=True)


def collect(raw,dest):
    info = read_json(raw/"matched-plan.json")
    require(info["config"]==digest(PLAN)==digest(raw/"matched-config.yaml"),"Matched plan")
    data = inputs(READOUT)
    rows = []
    cfg = recipe(raw)
    for j,d in enumerate(CFG["widths"]):
        for m in CONFIG["methods"]:
            group = []
            for i,seed in enumerate(CFG["seeds"]):
                shard = i*5+j
                folder = raw/"matched"/str(shard)
                rec = read_json(folder/(m+".json"))
                a,r = rec["assessment"],rec["encoder"]
                require((r["matches"],r["seed"],r["d"],r["k"])==(m,seed,d,0),"Wrong pairing")
                enc = {name:t for (name,_,k,s),t in expected(raw,shard,cfg) if not k and s}
                require((r["parent"],r["target"])==(enc["Random"]["sha256"],enc[m]["sha256"]),"Origin")
                for role in READOUT:
                    from hashlib import sha256
                    require(sha256(extract(r,data[role][0])[0].tobytes()).hexdigest()==a["feature_hashes"][role],
                            "Matched features")
                reference = read_json(raw/f"{m}-{d}-0-{seed}.json")["assessment"]["l0"]
                eligible = abs(r["requested"]-r["achieved"]) <= CONFIG["tolerance_fraction_of_width"]*d
                group.append(dict(a,method="Random",matches=m,width=d,seed=seed,k=0,encoder=r,
                                  target_l0=reference,macs=27*d,comparisons=d,additions=d,
                                  converged=None,eligible=eligible,fallback=not eligible,
                                  activity_drift=abs(a["l0"]-reference)>CONFIG["tolerance_fraction_of_width"]*d))
            rows.extend(dict(r,linear_status=status(group)) for r in group)
    save_json(dest/"matched.json",rows)
    save_json(dest/"matched-exports.json",dict(info,records="matched.json",sha256=digest(dest/"matched.json"),
              primary="exports.json",primary_sha256=digest(dest/"exports.json")))


def finalize(raw,dest,bundle):
    from .matched_report import append
    collect(raw,dest)
    append(dest,bundle)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[3]))
