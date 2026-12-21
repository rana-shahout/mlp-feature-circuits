"""One frozen replacement site. The pilot never captures validation activations."""
import os
from pathlib import Path
import sys
import time

import torch
import yaml

from ..artifacts import digest, read_json, save_json
from ..scaling.worker import verify
from . import data,fit
from .data import require

PLAN=Path("configs/framework/transformer-local-mlp-l13.yaml")


@torch.inference_mode()
def diagnostics(root,role,n,models):
    h=data.load(root,role,n)["h"].cuda()
    features={}
    for method in fit.METHODS[1:]:
        model=models[method+"-affine"]
        z=model.features(h)
        freq=(z>0).float().mean(0)
        rec=None
        if method in ("SAE","JOINT"):
            rec=float((model.reconstruct(h)-h).square().sum()/(h-model.hs[0]).square().sum())
        features[method]=dict(activity=float(freq.sum()),frequency=freq.tolist(),
                              dead=int((freq==0).sum()),reconstruction=rec)
    for name,model in models.items():
        if model.meta["family"]=="tree":
            path=model.paths(h)
            ids=model.tree["feature"][path.clamp_min(0)].masked_fill(path<0,-1).sort(1).values
            new=ids>=0
            new[:,1:] &= ids[:,1:]!=ids[:,:-1]
            model.meta.update(path_length=float((path>=0).sum(1).float().mean()),
                              distinct=float(new.sum(1).float().mean()))
    return features


def assess(root,seed,pilot):
    n,role=(8192,"SCREEN") if pilot else (100000,"VAL")
    models={k:p.to("cuda") for k,p in fit.predictors(root,seed,pilot).items()}
    require(len(models)==68,"Replacement grid")
    features=diagnostics(root,role,n,models)
    rows=data.evaluate(root,role,n,models,train_n=8192 if pilot else 500000)
    for k,v in rows.items():
        v.update(models[k].meta if k in models else dict(method=k,family=k,width=0,converged=True))
    require(rows["replay"]["agreement"]==1 and rows["mean"]["nmse"]==1,"Reference")
    return dict(rows=rows,features=features,seed=seed,role=role,job=os.environ["SLURM_JOB_ID"],
                lock=None if pilot else digest(root/"lock.json"))


def capture(root,pilot):
    for role in ("TRAIN","FIT","SELECT","TUNE","SCREEN"):
        data.capture(root,role,8192 if pilot else data.SIZES[role])


def main(root,stage,index):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    verify()
    cfg=yaml.safe_load(PLAN.read_text())
    require(digest(PLAN)==digest(root/"config.yaml")==read_json(root/"manifest.json")["config_sha256"],
            "Changed configuration")
    seed=cfg["pilot"]
    if stage=="pilot":
        data.prepare(root)
        capture(root,True)
        fit.train(root,seed,True)
    elif stage=="ptree":
        fit.tree(root,seed,True)
    elif stage=="peval":
        save_json(root/"pilot.json",assess(root,seed,True))
    else:
        from .campaign import execute
        execute(root,stage,index,cfg)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{index}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
