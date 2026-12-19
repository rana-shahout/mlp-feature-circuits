"""Slurm stages, isolated by layer and paired seed. Resume completed cells only."""
import os
from pathlib import Path
import sys
import time
import torch
import yaml
from ..artifacts import digest, read_json, save_json
from . import data, model, learn
from .data import require

CFG = yaml.safe_load(Path("configs/framework/transformer-mlp-trees-v1.yaml").read_text())
MODEL = Path(os.environ["MLP_MODEL_WEIGHTS"]) / CFG["model"]
CORPUS = Path(os.environ["MLP_DATASETS"]) / CFG["corpus"]
FEATURES = ("SAE","TC","JOINT","RANDOM","DIRECT")


def verify():
    from importlib.metadata import version
    for dep in Path("configs/framework/exit6-requirements.txt").read_text().splitlines():
        name, pinned = dep.split("==")
        require(version(name)==pinned,dep)
    require(digest(CORPUS)==CFG["corpus_sha"],"Wrong corpus")
    for f,h in CFG["assets"].items():
        require(digest(MODEL/f)==h,f)


def cells(cfg):
    yield "RAW",0,0
    yield "COMPUTE",0,0
    for d,k in cfg["budgets"]:
        for method in FEATURES:
            yield method,d,k


def grid(cfg):
    v = cfg["vocab"]
    return sorted({(576*d+w*(d+v))//(576+v) for d in cfg["dims"] for w in cfg["widths"]})


def fit(root,layer,stage,seed,cfg):
    cfg = dict(cfg,compute=grid(cfg))
    samples = data.load(root,layer)
    role = "VAL" if stage=="confirm" else "SCREEN"
    rows = []
    for method,d,k in cells(cfg):
        directory = root/stage/str(layer)/str(seed)/f"{method}-{d}-{k}"
        path = directory/"metrics.json"
        if not path.exists():
            t = time.monotonic()
            result = learn.run(samples,method,d,k,seed,cfg,directory,role)
            save_json(path,[dict(row,layer=layer,role=role) for row in result])
            print(layer,seed,method,d,k,round(time.monotonic()-t,2),flush=True)
        rows.extend(read_json(path))
    return rows


def main(root,stage,index):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    verify()
    for key in ("documents","reference"):
        require(digest(root/(key+".json"))==CFG[key],key)
    if stage=="report":
        from .audit import collect
        return collect(root,root,Path(read_json(root/"manifest.json")["bundle"]))
    if stage=="lock":
        from .audit import execute
        return execute(root,stage,index)
    require(torch.cuda.is_available(),"GPU required")
    record = dict(gpu=torch.cuda.get_device_name(),job=os.environ["SLURM_JOB_ID"])
    start = time.monotonic()
    from .audit import execute
    execute(root,stage,index)
    record.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    save_json(root/f"{stage}-{index}.device.json",record)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
