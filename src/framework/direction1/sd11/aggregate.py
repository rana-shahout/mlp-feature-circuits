"""Rebuild SD1.1 from frozen sparse checkpoints, ranks and document identifiers."""
import csv
import json

import numpy as np
import torch
import yaml

from ..artifacts import digest, read_json, save_json
from . import data, neural, trees, worker as w
from . import campaign as c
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




def validate_grid(rows,cfg,plan):
    expected=set()
    winner=plan["primary"]
    length=winner["L"]
    for n,seeds in [(w.DEV,[cfg["dev"]]),(w.FULL,cfg["seeds"])]:
        for seed in seeds:
            def add(arm,L,kind,j=0,m=None):
                expected.add((n,seed,arm,L,m or w.method(arm),kind,j))

            if seed==seeds[0]:
                for k in range(18):
                    add("E",max(0,k-1),f"suffix-{k}")
            for arm in w.ARMS:
                L=1 if arm=="Current" else length
                for kind in ("mlp","affine"):
                    add(arm,L,kind)
                    if arm in ("D","E","F"):
                        add(arm,L,"pooled-"+kind)
                    if arm in ("B","C"):
                        add(arm,L,kind,m="RANDOM")
            add("Current",1,"native")
            recipes=[winner["recipe"]] if n==w.FULL else range(len(plan["options"]))
            for j in recipes:
                for L in (cfg["lengths"] if n==w.DEV and j==0 else [length]):
                    for arm in w.ARMS:
                        if arm in ("B","C") and L==1:
                            continue
                        add(arm,1 if arm=="Current" else L,"tree",j)
                        if arm in ("D","E","F"):
                            add(arm,L,"pooled-tree",j)
                if j in (0,winner["recipe"]):
                    for arm in ("B","C"):
                        add(arm,length,"tree",j,"RANDOM")
            h=plan["history"]
            if h["kind"] in ("tree","pooled-tree"):
                add("E",h["L"],h["kind"],h["recipe"])
    keys=("n","seed")+c.FIELDS
    got={tuple(r[k] for k in keys) for r in rows}
    require(got==expected and len(got)==len(rows),"SD1.1 grid coverage")
    for r in rows:
        require(r["id"]=="-".join(str(r[k]) for k in keys),"Mismatched fit identity")
        if r["kind"].startswith("suffix-"):
            require(r["support"]==plan["supports"][r["kind"]] and r["support"] in cfg["support"],
                    "Suffix drift")
            if r["n"]==w.DEV:
                require(r["support"]==cfg["support"][np.argmax(r["tune"])],"Incorrect suffix selection")


def contrast(rows,lock,score,cfg,correct):
    full=[r for r in rows if r["n"]==w.FULL]
    def paired(spec):
        matches=[r for r in full if c.signature(r)==spec]
        if spec["kind"].startswith("suffix-"):
            matches=matches*5
        return np.stack([correct[r["id"]] for r in sorted(matches,key=lambda r:r["seed"])])

    ref=paired(lock["history"])
    for r in full:
        baseline=ref if r["kind"].startswith("suffix-") else ref[cfg["seeds"].index(r["seed"])]
        hit=correct[r["id"]]
        r.update(corrections=float((hit & ~baseline).mean()),regressions=float((~hit & baseline).mean()))

    win=lock["primary"]
    a,b,d,current=[c.control(win,k) for k in ("A","B","C","Current")]
    comparisons=[("Primary vs "+k,win,lock[k]) for k in ("history","current","raw","pooled")]
    comparisons.extend([
        ("Primary vs matched random",win,dict(win,method="RANDOM")),
        ("Primary vs direct RAW MLP",win,dict(c.control(win,"D"),kind="mlp",recipe=0)),
        ("Primary vs pooled RAW MLP",win,dict(c.control(win,"D"),kind="pooled-mlp",recipe=0)),
        ("A vs B",a,b),("C vs A",d,a),("B vs Current",b,current)])
    deltas=[paired(x).astype(float)-paired(y) for _,x,y in comparisons]
    bounds=bootstrap(score["doc"].numpy(),[v.mean(0) for v in deltas],cfg["bootstrap"])
    out=[]
    for j,((label,x,y),v) in enumerate(zip(comparisons,deltas)):
        out.append(dict(label=label,left=x,right=y,delta=float(v.mean()),low=float(bounds[0,j]),
                        high=float(bounds[1,j]),wins=int((v.sum(1)>0).sum()),paired=v.mean(1).tolist()))
    lock["contrasts"]=out
    passes=[r["wins"]>=4 and r["low"]>0 for r in out]
    decisions={"Temporal evidence":all(passes[:2]),"Dictionary advantage":all(passes[:4]),
               "One percentage point over token history":out[0]["delta"]>=.01}
    lock["decisions"]=[f"- {k} {'met' if v else 'unmet'}." for k,v in decisions.items()]


def worked(root,row,score):
    base=root/"models"/row["id"]
    model=torch.load(base.with_suffix(".pt"),map_location="cpu",weights_only=False)
    enc=neural.path_for(root,"TC",row["seed"],w.FULL)
    bank=neural.transform(enc,score)
    view=w.view(score,row["arm"],row["L"],bank,data.embedding(root),None)
    pred,usage=trees.predict(model,view,True)
    require(np.array_equal(pred,np.load(base.with_suffix(".npy"))) and usage==row["usage"],"Path drift")
    # First example visiting an earlier feature, without conditioning on correctness.
    choices=((i,j,trees.trace(model,view,i,j)) for i in range(view["n"]) for j in range(len(model["forest"])))
    i,j,path=next((item for item in choices if any(p["group"]=="Z" and p["lag"]>0 for p in item[2])),
                  (0,0,trees.trace(model,view,0)))
    single=dict(model,forest=[model["forest"][j]])
    proposed=int(trees.predict(single,view)[i,0])
    tok=data.tokenizer()
    def decode(ids):
        return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    windows,_=data._windows(root,"VAL")
    doc,col=divmod(int(score["index"][i]),32)
    return dict(index=i,component=j,path=path,seed=row["seed"],prefix=decode(windows[doc,:col+1].tolist()),
                b=decode([int(score["b"][i])]),y=decode([int(score["y"][i])]),
                tree_proposal=decode([proposed]),proposed=decode([int(pred[i,0])]))


def collect(root,dest,bundle):
    reg=read_json(root/"manifest.json")
    cfg=yaml.safe_load((root/"config.yaml").read_text())
    require(digest(root/"config.yaml")==reg["config_sha256"] and
            reg["git_commit"]==reg["full_gate"]["sha"],"Frozen code or config drift")
    require(digest(root/"samples.json")==cfg["samples_hash"],"Window identity")
    require(digest(root/"pilot.json")==reg["full_gate"]["pilot_hash"],"Pilot identity")
    lock=c.locked(root)
    require(c.checkpoint(root,cfg)==lock,"Selection drift")
    dev,_=c.development(root,cfg,len(lock["rounds"]))
    rows=dev+read_json(root/"random.json")+[
        r for s in cfg["seeds"] for name in ("train","tree") for r in read_json(root/f"{name}-{s}.json")]
    validate_grid(rows,cfg,lock)
    score={w.DEV:data.load(root,"SCREEN"),w.FULL:data.load(root,"VAL")}
    evidence={}
    for split in data.SIZES:
        meta=read_json(root/f"capture-{split}.json")
        require(meta["samples"]==cfg["samples_hash"] and digest(root/f"capture-{split}.pt")==meta["sha"],"Capture hash")
        evidence[split]=meta
    correct={}
    hashes={}
    for path in sorted((root/"neural").glob("*/*.pt")):
        checksum=digest(path)
        require(checksum==path.with_suffix(".sha256").read_text(),"Changed neural fit")
        hashes[str(path.relative_to(root))]=checksum
    for r in rows:
        base=root/"models"/r["id"]
        require(read_json(base.with_suffix(".json"))==r and digest(base.with_suffix(".npy"))==r["pred_hash"],"Ranks changed")
        ranks=np.load(base.with_suffix(".npy"))
        v=score[r["n"]]
        require(all(r[k]==val for k,val in w.metrics(ranks,v).items()),"Metric drift")
        if r["n"]==w.FULL:
            correct[r["id"]]=ranks[:,0]==v["y"].numpy()
        path=neural.path_for(root,r["method"],r["seed"],r["n"])
        parent=hashes[str(path.relative_to(root))] if r["method"] in ("TC","RANDOM") else None
        if r["kind"] in ("tree","pooled-tree"):
            require(digest(base.with_suffix(".pt"))==r["model_hash"],"Changed tree")
            model=torch.load(base.with_suffix(".pt"),map_location="cpu",weights_only=False)
            opts=lock["options"][r["recipe"]]
            require(r["options"]==opts and len(model["forest"])==opts["count"] and
                    all(model[k]==val for k,val in opts.items() if k!="count") and
                    model["seed"]==r["seed"] and
                    all(r[k]==val for k,val in trees.stats(model).items()),"Tree structure")
        elif not r["kind"].startswith("suffix-"):
            name=path.parent/f'{r["arm"]}-{r["L"]}-{r["kind"]}.pt'
            require(str(name.relative_to(root))==r["head"] and hashes[r["head"]]==r["model_hash"],"Head identity")
            head=neural._read(name)
            require(head["encoder"]==parent and head["split"]==("VAL" if r["n"]==w.FULL else "SCREEN")
                    and np.array_equal(head["top5"].numpy(),ranks),"Head drift")
            for stage in ("training","fitting"):
                if stage in head:
                    for metric in ("epoch","converged","overfit"):
                        r[stage+"_"+metric]=head[stage][metric]
    contrast(rows,lock,score[w.FULL],cfg,correct)
    chosen=c.one([r for r in rows if r["seed"]==cfg["seeds"][0]],lock["primary"])
    example=worked(root,chosen,score[w.FULL])
    save_json(dest/"ledger.json",dict(sha=reg["git_commit"],lock=lock,records=rows,models=hashes,
                                      captures=evidence,example=example))
    bundle.mkdir(exist_ok=True)
    with (bundle/"metrics.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    render(bundle,rows,lock,example)
