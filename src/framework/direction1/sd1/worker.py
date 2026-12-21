"""Single-state SD1 workflow. Model fitting never selects on VAL."""
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from . import data, neural, trees

PLAN = Path("configs/framework/sd1-layer13-token-trees.yaml")
ARMS = ("A","O","B")
METHODS = ("RAW","RANDOM","SAE","TC","JOINT")
PILOT, DEV, FULL = 1024,100000,500000


def key(row):
    return (-row["agreement"],row["cap"],row["count"],row["kind"],row["width"],row["method"])


def target(rows,arm):
    return rows["y" if arm=="B" else "b"].numpy()


def metrics(ids,rows,arm):
    ids=np.asarray(ids)
    y=target(rows,arm)
    obs=rows["following" if arm=="B" else "observed"].numpy()
    mask=obs>=0
    if (ids.shape!=(len(y),5) or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=49152
            or (np.diff(np.sort(ids,axis=1),axis=1)==0).any()):
        raise ValueError("Invalid ranks")
    return dict(agreement=float((ids[:,0]==y).mean()), coverage=float((ids==y[:,None]).any(1).mean()),
                accuracy=float((ids[mask,0]==obs[mask]).mean()) if mask.any() else None,
                observed_n=int(mask.sum()),distinct=len(np.unique(ids[:,0])))


def history(rows,arm):
    x=rows["history"][:,-3:].numpy()
    return np.column_stack((x,rows["b"].numpy())) if arm=="B" else x


def token_predictions(train,score,arm):
    """Longest available exact suffix with count-ranked tokens and zero-mass ties."""
    labels=train[neural.TARGET[arm]].numpy()
    a,b=history(train,arm),history(score,arm)
    for length in range(5 if arm=="B" else 4):
        tab=defaultdict(Counter)
        for k,y in zip(a[:,a.shape[1]-length:].tolist(),labels.tolist()):
            tab[tuple(k)][y]+=1
        ranks={}
        for k,c in tab.items():
            top=sorted(c,key=lambda j:(-c[j],j))[:5]
            ranks[k]=(top+[j for j in range(5) if j not in top])[:5]
        if length==0:
            prev=np.tile(np.asarray(ranks[()],np.int32),(len(b),1))
        else:
            for i,k in enumerate(b[:,-length:].tolist()):
                if tuple(k) in ranks:
                    prev[i]=ranks[tuple(k)]
        yield length,prev.copy()


def subset(rows,n):
    return {k:v[:n] for k,v in rows.items()}


def record(root,ids,score,arm,method,width,kind,seed,n,role,cap=0,count=0,model=None,example=None):
    stem=f"{n}-{seed}-{arm}-{method}-{width}-{kind}-{count}-{cap}-{role}"
    base=root/"models"/stem
    base.parent.mkdir(exist_ok=True)
    pred=base.with_suffix(".npy")
    row=dict(job=os.environ.get("SLURM_ARRAY_JOB_ID",os.environ.get("SLURM_JOB_ID")),task=os.environ.get("SLURM_ARRAY_TASK_ID"),arm=arm,method=method,width=width,kind=kind,seed=seed,n=n,role=role,cap=cap,count=count,
             id=stem,**metrics(ids,score,arm))
    if method!="TOKEN":
        path=neural.path_for(root,arm,method,width,seed,n,n==PILOT)
        row.update(encoder=str(path.relative_to(root)),encoder_sha=digest(path))
    if model is not None:
        path=base.with_suffix(".pt")
        atomic(path,lambda tmp:torch.save(model,tmp))
        row.update(**trees.stats(model),model_hash=digest(path))
        if kind=="CART":
            counts=np.bincount(target(score,arm),minlength=49152)
            row["ceiling"]=float(np.sort(counts)[-row["leaves"]:].sum()/counts.sum())
    if example is not None:
        row["example"]=example
    def write(p):
        with p.open("wb") as f:
            np.save(f,np.asarray(ids,dtype=np.int32))
    atomic(pred,write)
    row["pred_hash"]=digest(pred)
    save_json(base.with_suffix(".json"),row)
    return row


def tree_run(root,arm,method,w,seed,n,requests):
    pilot=n==PILOT
    path=neural.path_for(root,arm,method,w,seed,n,pilot)
    score=data.load(root,"VAL" if n==FULL else "SCREEN",pilot)
    train=subset(data.load(root,"FIT",pilot),n)
    embed=data.embedding(root) if arm=="B" else None
    answer=[]
    for mode in ("plain","pooled","ablated"):
        tasks=[q for q in requests if q[3]==mode]
        if not tasks:
            continue
        def pair(rows):
            return neural.transform(path,rows,embed,mode=="ablated").numpy()
        X=pair(train)
        labels=train[neural.TARGET[arm]].numpy()
        if mode=="pooled":
            extra=subset(data.load(root,"TRAIN",pilot),n)
            X=np.concatenate([pair(extra),X])
            labels=np.concatenate([extra[neural.TARGET[arm]].numpy(),labels])
        Z=pair(score)
        for kind,cap,count,role in tasks:
            cache=root/"models"/f"{n}-{seed}-{arm}-{method}-{w}-{kind}-{count}-{cap}-{role}.json"
            if cache.exists():
                row=read_json(cache)
                if digest(cache.with_suffix(".pt"))!=row["model_hash"] or digest(cache.with_suffix(".npy"))!=row["pred_hash"]:
                    raise ValueError("Tree checkpoint changed")
            else:
                model=trees.fit(X,labels,kind,cap,count,seed)
                ids=trees.predict(model,Z)
                ex=None
                if arm=="B" and kind=="CART" and n==FULL and role=="plain":
                    i=int((score["history"][:,0]>=0).nonzero()[0,0])
                    ex=dict(index=i,path=trees.trace(model,Z[i]),proposal=int(ids[i,0]))
                row=record(root,ids,score,arm,method,w,kind,seed,n,role,cap,count,model,ex)
            answer.append(row)
            print(row["id"],row["agreement"],flush=True)
        del X,Z
    return answer


def grid(cfg):
    return ([("CART",l,1,"plain") for l in cfg["caps"]] +
            [(k,l,c,"plain") for k in ("RF","ET") for l in cfg["budgets"] for c in cfg["counts"]])


def scale(root,arm,method,cfg):
    seed=cfg["dev"]
    first=("CART",1024,1,"plain")
    rows=[]
    for w in ([0] if method=="RAW" else cfg["widths"]):
        rows+=tree_run(root,arm,method,w,seed,DEV,[first])
    w=min(rows,key=key)["width"]
    rows+=tree_run(root,arm,method,w,seed,DEV,[q for q in grid(cfg) if q!=first])
    if method=="RAW":
        rows+=tokens(root,arm,seed,DEV)
    save_json(root/f"scale-{arm}-{method}.json",rows)


def tokens(root,arm,seed,n):
    pilot=n==PILOT
    train=subset(data.load(root,"FIT",pilot),n)
    if n in (FULL,DEV):
        extra=subset(data.load(root,"TRAIN"),n)
        train={k:torch.cat([extra[k],v]) for k,v in train.items() if k!="h"}
    score=data.load(root,"VAL" if n==FULL else "SCREEN",pilot)
    return [record(root,ids,score,arm,"TOKEN",0,f"suffix-{l}",seed,n,"history")
            for l,ids in token_predictions(train,score,arm)]


def selection(rows):
    out={}
    for arm in ARMS:
        sub=[r for r in rows if r["arm"]==arm]
        widths={m:min((r for r in sub if r["method"]==m and r["kind"]=="CART" and r["cap"]==1024),key=key)["width"] for m in METHODS}
        win=min((r for r in sub if r["method"] in METHODS[2:] and r["width"]==widths[r["method"]]),key=key)
        widths["RANDOM"]=win["width"]
        algorithms={}
        for kind in ("CART","RF","ET"):
            best=min((r for r in sub if r["method"]==win["method"] and r["width"]==win["width"] and r["kind"]==kind),key=key)
            algorithms[kind]=[best["cap"],best["count"]]
        token=min((r for r in sub if r["method"]=="TOKEN"),key=key)["kind"]
        out[arm]=dict(widths=widths,algorithms=algorithms,token=token,
                      **{k:win[k] for k in ("method","width","kind","cap","count")})
    return out


def frozen(root):
    cfg=read_json(root/"lock.json")
    if digest(root/"lock.json")!=(root/"lock.sha256").read_text():
        raise ValueError("Selection drift")
    return cfg


def requests(lock,arm,method):
    c=lock[arm]
    tasks=[(c["kind"],c["cap"],c["count"],"plain")]
    if method in ("RAW",c["method"]):
        tasks.extend((k,l,t,"plain") for k,(l,t) in c["algorithms"].items() if k!=c["kind"])
        if method=="RAW" or arm=="B":
            tasks.append((*tasks[0][:3],"pooled" if method=="RAW" else "ablated"))
    return tasks


def fit_heads(root,path,arm,method,w,seed,n,score,ablate=False):
    return [record(root,ids,score,arm,method,w,k,seed,n,"no-b" if ablate else "head")
            for k,ids in neural.heads(root,path,n==PILOT,ablate).items()]


def neural_stage(root,arms,seed,n,cfg):
    pilot=n==PILOT
    output=[]
    lock=frozen(root) if n==FULL else None
    for arm in arms:
        for m in METHODS:
            widths=([lock[arm]["widths"][m]] if lock else [0] if m=="RAW"
                    else [512] if pilot else cfg["widths"])
            for w in widths:
                p=neural.train(root,arm,m,w,seed,n,pilot)
                if n==DEV or (pilot and m not in ("RAW","TC")):
                    continue
                score=data.load(root,"SCREEN" if pilot else "VAL",pilot)
                output.extend(fit_heads(root,p,arm,m,w,seed,n,score))
                if arm=="B" and m==("TC" if pilot else lock[arm]["method"]):
                    output.extend(fit_heads(root,p,arm,m,w,seed,n,score,True))
    if output:
        save_json(root/f"heads-{seed}.json",output)


def execute(root,stage,i,cfg):
    seed=cfg["pilot"]
    if stage=="pilot":
        data.prepare(root)
        for split in data.PILOT:
            data.capture(root,split,True)
        neural_stage(root,ARMS,seed,PILOT,cfg)
    elif stage=="ptree":
        rows=[]
        for arm in ARMS:
            for m in METHODS:
                rows+=tree_run(root,arm,m,0 if m=="RAW" else 512,seed,PILOT,
                               [("CART",64,1,"plain"),("RF",256,8,"plain"),("ET",256,8,"plain")])
            rows+=tokens(root,arm,seed,PILOT)
        save_json(root/"ptree.json",rows)
    elif stage=="peval":
        rows=read_json(root/"ptree.json")+read_json(root/f"heads-{seed}.json")
        for r in rows:
            score=data.load(root,"SCREEN",True)
            path=root/"models"/(r["id"]+".npy")
            if digest(path)!=r["pred_hash"] or metrics(np.load(path),score,r["arm"])["agreement"]!=r["agreement"]:
                raise ValueError("Pilot replay failed")
        save_json(root/"pilot.json",dict(rows=len(rows),samples=digest(root/"samples.json"),
                                          checks=[read_json(root/f"pilot-capture-{s}.json") for s in data.PILOT]))
    elif stage=="capture":
        for split in data.PILOT:
            data.capture(root,split)
    elif stage=="screen":
        neural_stage(root,[ARMS[i]],cfg["dev"],DEV,cfg)
    elif stage=="scale":
        scale(root,ARMS[i//5],METHODS[i%5],cfg)
    elif stage=="lock":
        plan=selection([r for a in ARMS for m in METHODS for r in read_json(root/f"scale-{a}-{m}.json")])
        if (root/"lock.json").exists() and plan!=read_json(root/"lock.json"):
            raise ValueError("Cannot change locked plan")
        save_json(root/"lock.json",plan)
        (root/"lock.sha256").write_text(digest(root/"lock.json"))
    elif stage=="validate":
        frozen(root)
        data.capture(root,"VAL")
    elif stage=="train":
        neural_stage(root,ARMS,cfg["seeds"][i],FULL,cfg)
    elif stage=="tree":
        arm=ARMS[i%3]
        seed=cfg["seeds"][i//3]
        lock=frozen(root)
        rows=tokens(root,arm,seed,FULL) if i<3 else []
        for m in METHODS:
            rows+=tree_run(root,arm,m,lock[arm]["widths"][m],seed,FULL,requests(lock,arm,m))
        save_json(root/f"tree-{seed}-{arm}.json",rows)
    elif stage=="report":
        from .aggregate import collect
        collect(root,root,Path(read_json(root/"manifest.json")["bundle"]))
    else:
        raise ValueError(stage)


def main(root,stage,i):
    start=time.monotonic()
    cfg=yaml.safe_load(PLAN.read_text())
    reg=read_json(root/"manifest.json")
    if not digest(PLAN)==digest(root/"config.yaml")==reg["config_sha256"]:
        raise ValueError("Config drift")
    if stage not in ("pilot","ptree","peval"):
        if digest(root/"samples.json")!=cfg["samples_hash"] or reg["git_commit"]!=reg["full_gate"]["sha"]:
            raise ValueError("Gate or input drift")
    execute(root,stage,i,cfg)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{i}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
