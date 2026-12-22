"""SD1.1 checkpoints. One eligible endpoint population, one greedy target."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from . import data, history, neural, trees

PLAN=Path("configs/framework/sd11-layer13-temporal-history.yaml")
PILOT,DEV,FULL=2048,100000,500000
ARMS=("Current","A","B","C","D","E","F")


def method(arm):
    return "TOKEN" if arm=="E" else "RAW" if arm in ("D","F") else "TC"


def metrics(pred,score):
    a=np.asarray(pred)
    y=score["y"].numpy()
    if a.shape!=(len(y),5) or a.dtype.kind not in "iu" or a.min()<0 or a.max()>=49152 or (np.diff(np.sort(a,axis=1))==0).any():
        raise ValueError("Invalid full vocabulary ranks")
    return dict(agreement=float(np.mean(a[:,0]==y)),coverage=float((a==y[:,None]).any(1).mean()),
                distinct=len(np.unique(a[:,0])))


def view(rows,arm,L,bank,embed,n):
    return trees.design(bank,rows["index"][:n],rows["history"][:n],embed[rows["b"][:n]],arm,L)


def pool(a,b):
    joined={k:torch.cat([a[k],b[k]]) for k in ("history","y","b")}
    joined["index"]=torch.cat([a["index"],b["index"]+len(a["all_h"])])
    return joined


def trim(rows,n):
    end=int(rows["index"][n-1])+1
    return {k:v[:end if k=="all_h" else n] for k,v in rows.items()}


class Session:
    def __init__(self,root,n,seed):
        self.root,self.n,self.seed=root,n,seed
        self.pilot=n==PILOT
        self.score=data.load(root,"VAL" if n==FULL else "SCREEN",self.pilot)
        self.embed=data.embedding(root)
        self.rows=[]
        (root/"models").mkdir(exist_ok=True)

    def load(self,split):
        return trim(data.load(self.root,split,self.pilot),self.n)

    def bank(self,rows,m):
        if m=="TOKEN":
            return None
        if m=="RAW":
            return rows["all_h"]
        return neural.transform(neural.path_for(self.root,m,self.seed,self.n,self.pilot),rows)

    def stem(self,arm,L,m,kind,recipe):
        return self.root/"models"/f"{self.n}-{self.seed}-{arm}-{L}-{m}-{kind}-{recipe}"

    def record(self,arm,L,m,kind,recipe,pred,**more):
        path=self.stem(arm,L,m,kind,recipe)
        def write(tmp):
            with tmp.open("wb") as f:
                np.save(f,np.asarray(pred,dtype=np.int32))
        atomic(path.with_suffix(".npy"),write)
        row=dict(id=path.name,n=self.n,seed=self.seed,arm=arm,L=L,method=m,kind=kind,recipe=recipe,
                 job=os.environ["SLURM_JOB_ID"],pred_hash=digest(path.with_suffix(".npy")),
                 **metrics(pred,self.score),**more)
        save_json(path.with_suffix(".json"),row)
        print("Result",row["id"],row["agreement"],row.get("train_agreement"),row["distinct"],flush=True)
        self.rows.append(row)

    def tree(self,arm,L,m,recipe,options,pooled=False):
        kind="pooled-tree" if pooled else "tree"
        path=self.stem(arm,L,m,kind,recipe)
        if path.with_suffix(".json").exists():
            row=read_json(path.with_suffix(".json"))
            if (row["options"]!=options or digest(path.with_suffix(".pt"))!=row["model_hash"] or
                    digest(path.with_suffix(".npy"))!=row["pred_hash"]):
                raise ValueError("Tree checkpoint drift")
            self.rows.append(row)
            return
        train=self.load("FIT")
        bank=self.bank(train,m)
        if pooled:
            extra=self.load("TRAIN")
            if m!="TOKEN":
                bank=torch.cat([bank,self.bank(extra,m)])
            train=pool(train,extra)
        tr=view(train,arm,L,bank,self.embed,None)
        val=view(self.score,arm,L,self.bank(self.score,m),self.embed,None)
        if L==1 and arm in ("Current","A"):
            alias="B" if arm=="Current" else "C"
            other=view(train,alias,L,bank,self.embed,None)
            if tr["layout"]!=other["layout"] or not all(np.array_equal(x,y) for x,y in zip(tr["arrays"],other["arrays"])):
                raise ValueError("L1 equivalence")
        model=trees.fit(tr,train["y"],seed=self.seed,**options)
        pred,usage=trees.predict(model,val,True)
        subset=view(train,arm,L,bank,self.embed,8192)
        seen=trees.predict(model,subset)
        acc=float(np.mean(seen[:,0]==train["y"][:len(seen)].numpy()))
        atomic(path.with_suffix(".pt"),lambda p:torch.save(model,p))
        info=trees.stats(model)
        self.record(arm,L,m,kind,recipe,pred,options=options,model_hash=digest(path.with_suffix(".pt")),
                    train_agreement=acc,usage=usage,**info)

    def suffix(self,cfg,locked=None):
        for k,s,acc,pred in history.counts(self.load("TRAIN"),self.load("FIT"),
                data.load(self.root,"TUNE",self.pilot),self.score,self.n,cfg["support"],locked=locked):
            self.record("E",max(0,k-1),"TOKEN",f"suffix-{k}",0,pred,support=s,tune=acc)

    def heads(self,arm,L,m):
        for kind,pred in neural.heads(self.root,m,arm,L,self.seed,self.n,self.pilot).items():
            path=neural.path_for(self.root,m,self.seed,self.n,self.pilot).parent/f"{arm}-{L}-{kind}.pt"
            self.record(arm,L,m,kind,0,pred,head=str(path.relative_to(self.root)),model_hash=digest(path))

    def finish(self,name):
        save_json(self.root/(name+".json"),self.rows)


def fit_encoders(root,n,seed):
    for m in ("TC","RANDOM"):
        neural.train(root,m,seed,n,n==PILOT)


def head_grid(s,L):
    for arm in ARMS:
        s.heads(arm,1 if arm=="Current" else L,method(arm))
    for arm in ("B","C"):
        s.heads(arm,L,"RANDOM")


def tree_grid(s,L,recipe,options,include_current=True):
    for arm in ARMS:
        if arm=="Current" and not include_current:
            continue
        if L==1 and arm in ("B","C"):
            continue
        for pooled in ([False,True] if arm in ("D","E","F") else [False]):
            s.tree(arm,1 if arm=="Current" else L,method(arm),recipe,options,pooled)


def pilot_run(root,stage,cfg):
    seed=cfg["pilot"]
    if stage=="pilot":
        data.prepare(root)
        for split in data.PILOT:
            data.capture(root,split,True)
        fit_encoders(root,PILOT,seed)
        s=Session(root,PILOT,seed)
        head_grid(s,3)
        s.finish("pilot-heads")
    elif stage=="ptree":
        s=Session(root,PILOT,seed)
        s.suffix(cfg)
        for L in cfg["lengths"]:
            tree_grid(s,L,0,cfg["base"],L==1)
        for arm in ("B","C"):
            s.tree(arm,3,"RANDOM",0,cfg["base"])
        s.tree("C",3,"TC",1,dict(cfg["base"],membership=True,all_ids=True))
        s.finish("pilot-trees")
    else:
        rows=read_json(root/"pilot-heads.json")+read_json(root/"pilot-trees.json")
        score=data.load(root,"SCREEN",True)
        for r in rows:
            p=root/"models"/(r["id"]+".npy")
            if digest(p)!=r["pred_hash"] or any(r[k]!=v for k,v in metrics(np.load(p),score).items()):
                raise ValueError("Pilot rank drift")
        save_json(root/"pilot.json",dict(rows=len(rows),samples=digest(root/"samples.json"),
                checks=[read_json(root/f"pilot-capture-{s}.json") for s in data.PILOT]))


def main(root,stage,i):
    start=time.monotonic()
    cfg=yaml.safe_load(PLAN.read_text())
    reg=read_json(root/"manifest.json")
    if not digest(PLAN)==digest(root/"config.yaml")==reg["config_sha256"]:
        raise ValueError("Config drift")
    if stage in ("pilot","ptree","peval"):
        pilot_run(root,stage,cfg)
    else:
        if digest(root/"samples.json")!=cfg["samples_hash"] or reg["git_commit"]!=reg["full_gate"]["sha"]:
            raise ValueError("Gate or input drift")
        from .campaign import execute
        execute(root,stage,i,cfg)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{i}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
