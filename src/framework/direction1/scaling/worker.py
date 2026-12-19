"""Phase 6.1A. All output belongs to one registered, pinned source archive."""
import os
from pathlib import Path
import sys
import time
import torch
import yaml
from ..artifacts import digest, read_json, save_json
from ..exit6 import model
from . import capture, samples, train
from .samples import require

CFG=yaml.safe_load(Path("configs/framework/transformer-data-scaling.yaml").read_text())
MODEL=Path(os.environ["MLP_MODEL_WEIGHTS"])/CFG["model"]
PRIOR=Path(os.environ["MLP_RUNS"])/"direction1/transformer-mlp-trees-v1"/CFG["prior"]/"documents.json"
CORPUS=Path(os.environ["MLP_DATASETS"])/CFG["corpus"]


def verify():
    from importlib.metadata import version
    for dep in Path("configs/framework/exit6-requirements.txt").read_text().splitlines():
        name,pin=dep.split("==")
        require(version(name)==pin,name)
    for name,h in CFG["assets"].items():
        require(digest(MODEL/name)==h,name)


def pilot(root):
    samples.prepare(root,MODEL,CORPUS,PRIOR)
    net=model.load(MODEL)
    for condition in samples.CONDITIONS:
        for role in ("TRAIN","FIT","SELECT","TUNE","SCREEN") if condition=="random" else ("TRAIN",):
            n=8192 if condition=="random" else 512
            capture.extract(root,MODEL,condition,role,0,n,net=net)
    del net
    rows=[]
    data={s:capture.load(root,"random",s,15,8192) for s in ("TRAIN","FIT","SELECT","TUNE","SCREEN")}
    for fixed in (False,True):
        cfg=dict(lr=.004,epochs=4,extra=True,batch=2048,fixed=fixed,retain=True)
        if fixed:
            cfg.update(methods=["RAW"],steps=12,interval=4)
        result=train.run(data,CFG["pilot"],cfg,root/"pilot"/str(fixed))
        rows.extend(dict(x,fixed=fixed) for x in result)
    save_json(root/"pilot.json",rows)


def main(root,stage,index):
    verify()
    torch.set_num_threads(1)
    start=time.monotonic()
    if stage=="pilot":
        pilot(root)
    else:
        from .campaign import execute
        execute(root,stage,index)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{index}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
