"""Freeze all candidate predictors and development-only interpretations before validation."""
import os
from pathlib import Path

from ..artifacts import digest, read_json, save_json
from . import data, fit, interpret, worker
from .data import require


def fixed(root,cfg):
    files = {}
    for role,n in data.SIZES.items():
        if role!="VAL":
            _,meta=data._paths(root,role,n)
            files[str(meta.relative_to(root))]=digest(meta)
    for seed in cfg["seeds"]:
        for name in ("trees","neural"):
            p=fit._file(root,seed,False,name)
            sha=digest(p)
            require(sha==p.with_suffix(".sha256").read_text(),"Changed checkpoint")
            files[str(p.relative_to(root))]=sha
    return dict(files=files,config=digest(root/"config.yaml"),selection=digest(root/"selection.json"),
                samples=cfg["samples_hash"],models=sorted(fit.predictors(root,cfg["seeds"][0])))


def immutable(path,record):
    if path.exists():
        require(read_json(path)==record,"Changed "+str(path))
    else:
        save_json(path,record)


def execute(root,stage,index,cfg):
    require(digest(root/"samples.json")==cfg["samples_hash"],"Changed draw")
    seed=cfg["seeds"][index]
    if stage=="capture":
        worker.capture(root,False)
    elif stage=="train":
        fit.train(root,seed)
    elif stage=="tree":
        fit.tree(root,seed)
    elif stage=="lock":
        immutable(root/"selection.json",interpret.selection(root))
        immutable(root/"lock.json",fixed(root,cfg))
        data.capture(root,"VAL")
    elif stage=="assess":
        require(read_json(root/"lock.json")==fixed(root,cfg),"Changed lock")
        path=root/f"validation-{seed}.json"
        if not path.exists():
            save_json(path,worker.assess(root,seed,False))
        require(read_json(path)["lock"]==digest(root/"lock.json"),"Validation drift")
    elif stage=="report":
        from .aggregate import collect
        immutable(root/"interpretation.json",interpret.analyze(root))
        collect(root,root,Path(read_json(root/"manifest.json")["bundle"]))
    else:
        raise ValueError(stage)
