"""Layer 13 offline candidate experiments. Each example is a whole prefix."""
import os
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..sd12 import heads
from ..sd12.worker import tie, rates, rank_target, rerank, inputs, save_arrays
from . import data, generate, neural, scoring

CFG=Path("configs/framework/sd13-layer13-candidate-scoring.yaml")
REPS=("history","TC","JOINT","RAW","RANDOM")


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
    provenance=dict(n=n,seed=seed,roles={})
    for role,d in zip(("TRAIN","FIT","TUNE","VAL" if final else "SCREEN"),[train]+parts):
        h=hashlib.sha256()
        for field in ("doc","index","history","b")+(("y",) if role=="TRAIN" else ()):
            h.update(d[field].numpy().tobytes())
        provenance["roles"][role]=h.hexdigest()
    if not (folder/"lists.json").exists():
        generated=generate.generate(train,query,seed,pilot)
        arrays={m+str(i):a for m,values in generated.items() for i,a in enumerate(values)}
        save_json(folder/"lists.json",dict(sha=save_arrays(cache,**arrays),provenance=provenance))
    if read_json(folder/"lists.json")!=dict(sha=digest(cache),provenance=provenance):
        raise ValueError("Changed proposals")
    with np.load(cache) as z:
        lists={m:tuple(z[m+str(i)] for i in range(3)) for m in ("forest",)}
    paths={m:neural.train(root,m,seed,n,pilot) for m in ("TC","JOINT","RANDOM")}
    banks={"history":[None]*3,"RAW":[p["h"].numpy() for p in parts]}
    for m,path in paths.items():
        banks[m]=[neural.transform(path,p).numpy() for p in parts]
    table=(data.embedding(root)@neural.token_projection()[:,:32]).numpy()
    records=[]
    def emit(name,result,**arrays):
        row=dict(id=name,seed=seed,n=n,sha=save_arrays(folder/(name+".npz"),**arrays),**result)
        save_json(folder/(name+".json"),row)
        records.append(row)
        print(name,row.get("agreement",row.get("50")),flush=True)
    def restored(name):
        f=folder/(name+".json")
        if not f.exists():
            return False
        row=read_json(f)
        if (row["id"]!=name or row["seed"]!=seed or row["n"]!=n or
            row["sha"]!=digest(folder/(name+".npz")) or
            ("diag" in row and row["diag"]["sha"]!=digest(folder/(name+".joblib")))):
            raise ValueError("Changed fit "+name)
        records.append(row)
        return True
    ids,scores,support=lists["forest"]
    if (ids.shape!=(offsets[-1],10) or (np.diff(np.sort(ids,axis=1),axis=1)==0).any()
        or ids.min()<0 or ids.max()>=49152 or scores.shape!=ids.shape
        or support.shape!=(len(ids),) or not np.isfinite(scores).all() or not np.isfinite(support).all()):
        raise ValueError("Invalid K=10 proposals")
    i=offsets[2]
    truth=ids[i:,0]==y
    tune_slice=slice(offsets[1],i)
    labels=[p["y"].numpy() for p in parts[:2]]
    if variant not in (None,"balanced") or (variant and final):
        raise ValueError("Unexpected development variant")
    kind=lock["kind"] if final else variant or "rf"
    if kind not in ("rf","balanced"):
        raise ValueError("Unexpected forest recipe")

    def verification(s,t):
        return rates(s,truth,keys,float(np.quantile(t,.5)))

    if not variant:
        pred,res=rerank(ids[i:],y,np.zeros(len(y),dtype=int))
        emit("original",res,pred=pred)
        emit("confidence",verification(scores[i:,0],scores[tune_slice,0]),s=scores[i:,0])
        for rep in ("TC","JOINT"):
            for mode,k in (("rank",10),("gate",1)):
                name=mode+"-"+rep
                if restored(name):
                    continue
                # Refit exactly the SD1.2 locked rank RF and dedicated focus gate.
                xs=[inputs(p,table,ids[a:b,:k],scores[a:b,:k],support[a:b],bank)
                    for p,bank,a,b in zip(parts,banks[rep],offsets,offsets[1:])]
                ys=[rank_target(ids[a:b,:k],target) for a,b,target in zip(offsets,offsets[1:],labels)]
                if mode=="gate":
                    xs=[np.column_stack([x,np.tile(x[:,128:130],(1,8))]) for x in xs]
                    ys=[(v==0).astype(np.int64) for v in ys]
                prob,tp,diag=heads.fit(folder/(name+".joblib"),xs,ys,seed,k+1,"rf",pilot)
                del xs
                if mode=="rank":
                    pred,res=rerank(ids[i:],y,prob.argmax(1))
                    emit(name,dict(res,diag=diag),pred=pred)
                else:
                    emit(name,dict(verification(prob[:,1],tp[:,1]),diag=diag),s=prob[:,1])

    for rep in REPS:
        learned=rep in ("TC","JOINT")
        for masked in ([False,True] if learned else [False]):
            kinds=[kind]
            if learned and not variant and not masked:
                kinds.extend(["affine","mlp"])
            views=None
            for route in kinds:
                name=("masked-" if masked else "shared-")+rep+"-"+route
                if restored(name):
                    continue
                if views is None:
                    views=[scoring.inputs({f:p[f] for f in ("history","b")},table,
                                          ids[a:b],scores[a:b],support[a:b],bank,masked=masked)
                           for p,bank,a,b in zip(parts,banks[rep],offsets,offsets[1:])]
                s,t,diag=scoring.fit(folder/(name+".joblib"),views,labels,seed,route,pilot)
                if s.shape!=(len(y),10) or t.shape!=(len(labels[1]),10):
                    raise ValueError("Scorer output dimensions")
                pred,res=rerank(ids[i:],y,s.argmax(1))
                res.update(verification(s[:,0],t[:,0]))
                emit(name,dict(res,diag=diag),s=s,pred=pred)
            del views
    save_json(folder/((variant or "base")+".json"),records)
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
