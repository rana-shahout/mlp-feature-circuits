"""Rebuild SD1 from frozen sparse checkpoints, ranks and document identifiers."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import digest, read_json, save_json
from . import data, neural, trees, worker as w
from .report import render


def require(ok,what):
    if not ok:
        raise ValueError(what)


def bootstrap(docs,deltas,draws):
    """One resample per document, shared across contrasts. Ratio uses sampled token counts."""
    _,indices=np.unique(docs,return_inverse=True)
    counts=np.bincount(indices)
    sums=np.stack([np.bincount(indices,weights=d) for d in deltas],axis=1)
    rng=np.random.default_rng(71339)
    parts=[]
    for i in range(0,draws,100):
        idx=rng.integers(len(counts),size=(min(draws-i,100),len(counts)))
        parts.append(sums[idx].sum(1)/counts[idx].sum(1)[:,None])
    return np.quantile(np.concatenate(parts),[.025,.975],axis=0)


def contrast(rows,lock,score,cfg,correct):
    for a in w.ARMS:
        plan=lock[a]
        sel=[r for r in rows if r["arm"]==a and r["n"]==w.FULL]
        def match(method,role,kind):
            found=sorted((r for r in sel if (r["method"],r["role"],r["kind"])==(method,role,kind)),
                         key=lambda r:r["seed"])
            return found,np.stack([correct[r["id"]] for r in found]).astype(float)
        leaders,x=match(plan["method"],"plain",plan["kind"])
        baselines={"raw":match("RAW","plain",plan["kind"])[1],
                   "pooled":match("RAW","pooled",plan["kind"])[1],
                   "token":match("TOKEN","history",plan["token"])[1]}
        intervals=bootstrap(score["doc"].numpy(),[(x-y).mean(0) for y in baselines.values()],cfg["bootstrap"])
        for j,(k,y) in enumerate(baselines.items()):
            for r,v in zip(leaders,(x-y).mean(1),strict=True):
                r.update({"delta_"+k:float(v),k+"_low":float(intervals[0,j]),k+"_high":float(intervals[1,j])})


def validate_grid(rows,cfg,plan):
    expected=set()
    for a in w.ARMS:
        for n,seed in [(w.DEV,cfg["dev"]),(w.FULL,cfg["seeds"][0])]:
            for l in range(5 if a=="B" else 4):
                expected.add((n,seed,a,"TOKEN",0,f"suffix-{l}",0,0,"history"))
        for m in w.METHODS:
            widths=[0] if m=="RAW" else cfg["widths"]
            for width in widths:
                expected.add((w.DEV,cfg["dev"],a,m,width,"CART",1024,1,"plain"))
            best=min((r for r in rows if r["n"]==w.DEV and r["arm"]==a and r["method"]==m
                      and r["kind"]=="CART" and r["cap"]==1024),key=w.key)
            for q in w.grid(cfg):
                expected.add((w.DEV,cfg["dev"],a,m,best["width"],*q))
            for seed in cfg["seeds"]:
                base=(w.FULL,seed,a,m,plan[a]["widths"][m])
                for q in w.requests(plan,a,m):
                    expected.add((*base,*q))
                heads=["affine","mlp"]
                if m=="RAW":
                    heads+=["pooled-affine","pooled-mlp"]
                if m in ("TC","JOINT"):
                    heads+=["native"]
                for name in heads:
                    expected.add((*base,name,0,0,"head"))
                if a=="B" and m==plan[a]["method"]:
                    for name in ("affine","mlp"):
                        expected.add((*base,name,0,0,"no-b"))
    got={tuple(r[k] for k in ("n","seed","arm","method","width","kind","cap","count","role")) for r in rows}
    require(got==expected and len(got)==len(rows),"SD1 grid coverage")


def worked(root,row,score):
    model=torch.load(root/"models"/(row["id"]+".pt"),map_location="cpu",weights_only=False)
    ex=dict(row["example"])
    i=ex["index"]
    require(i==int((score["history"][:,0]>=0).nonzero()[0,0]),"Example index")
    p=neural.path_for(root,"B",row["method"],row["width"],row["seed"],w.FULL)
    # Use the same CPU matrix dimensions as the frozen prediction.
    X=neural.transform(p,score,data.embedding(root)).numpy()
    require(trees.trace(model,X[i])==ex["path"] and
            int(trees.predict(model,X[i:i+1])[0,0])==ex["proposal"],"Example mismatch")
    tok=data.tokenizer()
    def decode(ids):
        return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    ex.update(prefix=decode(score["history"][i].tolist()),b=decode([int(score["b"][i])]),
              y=decode([int(score["y"][i])]),proposed=decode([ex["proposal"]]),
              width=row["width"],method=row["method"])
    return ex


def collect(root,dest,bundle):
    reg=read_json(root/"manifest.json")
    cfg=yaml.safe_load((root/"config.yaml").read_text())
    require(digest(root/"samples.json")==cfg["samples_hash"],"Window identity")
    require(digest(root/"pilot.json")==reg["full_gate"]["pilot_hash"],"Pilot identity")
    dev=[r for a in w.ARMS for m in w.METHODS for r in read_json(root/f"scale-{a}-{m}.json")]
    lock=w.frozen(root)
    require(w.selection(dev)==lock,"Selection drift")
    rows=dev+[r for s in cfg["seeds"] for name in [f"heads-{s}"]+[f"tree-{s}-{a}" for a in w.ARMS]
              for r in read_json(root/(name+".json"))]
    validate_grid(rows,cfg,lock)
    score={w.DEV:data.load(root,"SCREEN"),w.FULL:data.load(root,"VAL")}
    evidence={}
    for split in data.SIZES:
        meta=read_json(root/f"capture-{split}.json")
        require(meta["samples"]==cfg["samples_hash"] and digest(root/f"capture-{split}.pt")==meta["sha"],"Capture hash")
        evidence[split]=meta
    correct={}
    ledger=[]
    cache={}
    for r in rows:
        base=root/"models"/r["id"]
        require(read_json(base.with_suffix(".json"))==r and digest(base.with_suffix(".npy"))==r["pred_hash"],"Ranks changed")
        ranks=np.load(base.with_suffix(".npy"))
        v=score[r["n"]]
        require(all(r[k]==val for k,val in w.metrics(ranks,v,r["arm"]).items()),"Metric drift")
        if r["n"]==w.FULL:
            correct[r["id"]]=ranks[:,0]==w.target(v,r["arm"])
        if r["count"]:
            require(digest(base.with_suffix(".pt"))==r["model_hash"],"Changed tree")
            model=torch.load(base.with_suffix(".pt"),map_location="cpu",weights_only=False)
            require(len(model["forest"])==r["count"] and model["kind"]==r["kind"] and
                    model["seed"]==r["seed"] and model["leaves"]==r["cap"] and
                    all(r[k]==val for k,val in trees.stats(model).items()),"Tree structure")
            if r["kind"]=="CART":
                mass=np.sort(np.bincount(w.target(v,r["arm"]),minlength=49152))[-r["leaves"]:].sum()/len(ranks)
                require(mass==r["ceiling"] and r["agreement"]<=mass,"Coverage bound")
        if r["method"]!="TOKEN":
            path=neural.path_for(root,r["arm"],r["method"],r["width"],r["seed"],r["n"])
            if path not in cache:
                cache[path]=digest(path)
            require(str(path.relative_to(root))==r["encoder"] and cache[path]==r["encoder_sha"],"Wrong frozen encoder")
        if r["role"] in ("head","no-b"):
            path=neural.path_for(root,r["arm"],r["method"],r["width"],r["seed"],r["n"])
            head=neural._read(path.parent/(("ablated-" if r["role"]=="no-b" else "")+r["kind"]+".pt"))
            require(head["encoder"]==cache[path] and np.array_equal(head["top5"].numpy(),ranks),"Head drift")
            for stage in ("training","fitting"):
                if stage in head:
                    for metric in ("epoch","converged","overfit"):
                        r[stage+"_"+metric]=head[stage][metric]
        ledger.append([r["id"],r["pred_hash"],r.get("model_hash"),r["job"],r["task"]])
    hashes={}
    for path in sorted((root/"neural").glob("*/*.pt")):
        checksum=digest(path)
        require(checksum==path.with_suffix(".sha256").read_text(),"Changed neural fit")
        hashes[str(path.relative_to(root))]=checksum
    contrast(rows,lock,score[w.FULL],cfg,correct)
    example=worked(root,next(r for r in rows if r["n"]==w.FULL and r["arm"]=="B" and
                   r["method"]==lock["B"]["method"] and r["seed"]==cfg["seeds"][0] and
                   r["kind"]=="CART" and r["role"]=="plain"),score[w.FULL])
    save_json(dest/"ledger.json",dict(sha=reg["git_commit"],lock=lock,records=ledger,models=hashes,
                                      captures=evidence,example=example))
    bundle.mkdir(exist_ok=True)
    with (bundle/"metrics.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()})
    render(bundle,rows,lock,example)
