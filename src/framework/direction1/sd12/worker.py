"""Layer 13 offline candidate experiments. Each example is a whole prefix."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..sd11 import trees
from . import data, generate, heads, neural

CFG=Path("configs/framework/sd12-layer13-candidate-trees.yaml")
REPS=("history","TC","RAW","RANDOM")


def tie(ids):
    # SplitMix64 on document number and original position, independent of labels.
    a=np.asarray(ids,dtype=np.uint64)+np.uint64(0x9e3779b97f4a7c15)
    a=(a^(a>>30))*np.uint64(0xbf58476d1ce4e5b9)
    a=(a^(a>>27))*np.uint64(0x94d049bb133111eb)
    return a^(a>>31)


def rates(s,y,keys,threshold):
    order=np.lexsort((keys,-s))
    def point(mask):
        a=np.array([(mask&y).mean(),(mask&~y).mean(),(~mask&y).mean(),(~mask&~y).mean()])
        assert np.isclose(a.sum(),1.)
        return dict(rate=float(mask.mean()),precision=float(y[mask].mean()) if mask.any() else None,
                    recall=float(a[0]/y.mean()) if y.any() else None,counts=(100*a).tolist())
    out={str(p):point(np.argsort(order)<len(y)*p//100) for p in (25,50,75,100)}
    assert out["100"]["precision"]==y.mean()
    bins=np.minimum(9,(s*10).astype(int))
    out.update(prevalence=float(y.mean()),threshold=point(s>=threshold),cut=float(threshold),
               brier=float(np.mean((s-y)**2)),ece=float(sum(abs((s-y)[bins==i].sum()) for i in range(10))/len(y)))
    return out


def rank_target(ids,y):
    hit=ids==y[:,None]
    return np.where(hit.any(1),hit.argmax(1),ids.shape[1])


def rerank(ids,y,rank):
    k=ids.shape[1]
    pred=ids[np.arange(len(y)),np.where(rank==k,0,rank)]
    covered=rank_target(ids,y)<k
    good=pred==y
    original=ids[:,0]==y
    conditional=float(good[covered].mean()) if covered.any() else 0.
    assert np.isclose(covered.mean()*conditional,good.mean())
    return pred,dict(coverage=float(covered.mean()),conditional=conditional,agreement=float(good.mean()),
                     corrections=float((good&~original).mean()),regressions=float((original&~good).mean()))


def save_arrays(path,**arrays):
    def write(tmp):
        with tmp.open('wb') as f:
            np.savez(f,**arrays)
    atomic(path,write)
    return digest(path)


def inputs(rows,table,ids,scores,support,bank):
    # Fixed input embeddings only. The first proposal and first two processed IDs are always available.
    x=np.column_stack([rows["history"][:,-2:],rows["b"],ids[:,0]])
    cols=[table[x].reshape(len(x),-1),scores,np.log1p(support)]
    if bank is not None:
        cols.append(bank)
    return np.column_stack(cols).astype(np.float32,copy=False)


def references(root,folder,seed,n,pilot,train,fit,score,tc):
    b=data.embedding(root)
    results={"mlp":neural.direct(root,n,seed,pilot)}
    for m in ("TC","RAW"):
        ds=fit if m=="TC" else {k:torch.cat([fit[k],train[k]]) for k in fit}
        def view(x):
            h=neural.transform(tc,x) if m=="TC" else x["h"]
            return trees.design(h,np.arange(len(h)),x["history"],b[x["b"]],"A",2)
        forest=trees.fit(view(ds),ds["y"],"RF",1024 if pilot else 65536,8,seed,quota=12)
        atomic(folder/(m+".pt"),lambda p:torch.save(forest,p))
        results[m]=trees.predict(forest,view(score))[:,0]
    return results


def study(root,n,seed,cfg,pilot=False,lock=None,variant=None):
    final=lock is not None
    folder=root/"models"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    def load(split):
        return {k:v[:n] for k,v in data.load(root,split,pilot).items()}
    train=load("TRAIN")
    parts=[load(x) for x in ("FIT","TUNE","VAL" if final else "SCREEN")]
    fit,tune,score=parts
    y=score["y"].numpy()
    keys=tie(score["doc"].numpy()*32+score["index"].numpy()%32)
    offsets=np.cumsum([0]+[len(x["b"]) for x in parts])
    query={k:torch.cat([p[k] for p in parts]) for k in ("history","b","doc")}
    cache=folder/"lists.npz"
    if not cache.exists():
        generated=generate.generate(train,query,seed,pilot)
        arrays={m+str(i):a for m,values in generated.items() for i,a in enumerate(values)}
        save_json(folder/"lists.json",dict(sha=save_arrays(cache,**arrays)))
    if read_json(folder/"lists.json")["sha"]!=digest(cache):
        raise ValueError("Changed proposals")
    with np.load(cache) as z:
        lists={m:tuple(z[m+str(i)] for i in range(3)) for m in ("forest","suffix")}
    paths={m:neural.train(root,m,seed,n,pilot) for m in ("TC","RANDOM")}
    banks={"history":[None]*3,"RAW":[p["h"].numpy() for p in parts]}
    for m,path in paths.items():
        banks[m]=[neural.transform(path,p).numpy() for p in parts]
    table=(data.embedding(root)@neural.token_projection()[:,:32]).numpy()
    records=[]
    def emit(name,result,**arrays):
        row=dict(id=name,seed=seed,n=n,sha=save_arrays(folder/(name+".npz"),**arrays),**result)
        records.append(row)
        print(name,row.get("agreement",row.get("50")),flush=True)
    if not variant:
        for name,p in references(root,folder,seed,n,pilot,train,fit,score,paths["TC"]).items():
            emit("direct-"+name,dict(agreement=float((p==y).mean())),pred=p)
    for source,(ids,scores,support) in lists.items():
        if ids.shape!=(offsets[-1],50) or (np.diff(np.sort(ids,axis=1),axis=1)==0).any() or ids.min()<0 or ids.max()>=49152:
            raise ValueError("Invalid nested proposal list")
        i=offsets[2]
        if not variant:
            emit("original-"+source,dict(agreement=float((ids[i:,0]==y).mean())),pred=ids[i:,0])
        tasks=[("R",k) for k in cfg["K"]]+[("V",1)]
        for task,k in tasks:
            if final and (source,k)!=(lock[task]["source"],lock[task]["k"]):
                continue
            if variant and (source,k)!=tuple(variant["targets"][task]):
                continue
            binary=task=="V"
            labels=[]
            for a,b,p in zip(offsets,offsets[1:],parts):
                rank=rank_target(ids[a:b,:k],p["y"].numpy())
                labels.append((rank==0).astype(np.int64) if binary else rank)
            if binary and not variant:
                truth=labels[2].astype(bool)
                for name,s in (("confidence",scores[:,0]),("random",tie(query["doc"].numpy()*32+
                        torch.cat([p["index"] for p in parts]).numpy()%32+321)/2.**64),
                        ("majority",np.full(len(ids),float(labels[0].mean()>=.5)))):
                    cut=float(np.quantile(s[offsets[1]:i],.5))
                    emit("baseline-"+source+"-"+name,rates(s[i:],truth,keys,cut),s=s[i:])
            for rep in REPS:
                xs=[inputs(p,table,ids[a:b,:k],scores[a:b,:k],support[a:b],bank)
                    for p,bank,a,b in zip(parts,banks[rep],offsets,offsets[1:])]
                kinds=[variant["kind"]] if variant else ["rf","affine","mlp"]
                if final:
                    kinds=list(dict.fromkeys(kinds+[lock[task]["kind"]]))
                for kind in kinds:
                    name=f"{task}-{source}-{k}-{rep}-{kind}"
                    ck=folder/(name+".joblib")
                    prob,tprob,diag=heads.fit(ck,xs,labels[:2],seed,2 if binary else k+1,kind,pilot)
                    meta=dict(source=source,k=k,rep=rep,kind=kind,task=task,diag=diag)
                    if binary:
                        cut=float(np.quantile(tprob[:,1],.5))
                        emit(name,dict(meta,**rates(prob[:,1],labels[2].astype(bool),keys,cut)),s=prob[:,1])
                    else:
                        pred,res=rerank(ids[i:,:k],y,prob.argmax(1))
                        emit(name,dict(meta,**res),pred=pred)
                del xs
    save_json(folder/((variant["kind"] if variant else "base")+".json"),records)
    return records


def main(root,stage,index):
    cfg=yaml.safe_load(CFG.read_text())
    reg=read_json(root/"manifest.json")
    if digest(CFG)!=reg["config_sha256"] or digest(root/"config.yaml")!=digest(CFG):
        raise ValueError("Configuration drift")
    if stage=="pilot":
        data.prepare(root)
        for split in data.PILOT:
            data.capture(root,split,True)
        rows=study(root,2048,cfg["pilot"],cfg,True)
        save_json(root/"pilot.json",dict(rows=len(rows),samples=digest(root/"samples.json")))
    else:
        from .campaign import execute
        execute(root,stage,index,cfg)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{index}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
