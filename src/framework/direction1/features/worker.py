"""Isolated worker for the Phase 6.1B pilot and frozen all-layer jobs."""
import os
from pathlib import Path
import sys
import time
import torch
import yaml
from ..artifacts import digest, read_json, save_json
from ..scaling.worker import verify
from . import data

PLAN = Path("configs/framework/transformer-feature-scaling.yaml")


def pilot(root, plan):
    from .train import run
    data.prepare(root)
    batch = data.load(root,15,8192,"SCREEN")
    projection = data.projection()
    rows = []
    affine, eight, small, aligned = ("affine",0,False), ("mlp",8,False), ("mlp",32,False), ("mlp",32,True)
    for method,d,sparse,heads in [
        ("RAW",0,False,[affine,("factor",32,False),small,("factor",576,False),aligned]),
        ("JOINT",256,False,[affine,eight,small]),
        ("JNL",256,False,[affine,eight,small]),
        ("SAE",32,False,[small]), ("RANDOM",1024,True,[small]),
        ("TC",1024,True,[affine,small,aligned]),
        ("TWIN",256,True,[small,aligned])]:
        cfg = dict(method=method,d=d,sparse=sparse,heads=heads,lr=plan["rate"],
                   epochs=4,batch=plan["batch"])
        start = time.monotonic()
        result = run(batch,plan["pilot"],cfg,root/"pilot"/method,"SCREEN",projection)
        print(method,len(result),flush=True)
        rows.append(dict(method=method,seconds=time.monotonic()-start,rows=result))
    save_json(root/"pilot.json",rows)


def main(root,stage,index):
    torch.set_num_threads(1)
    verify()
    start = time.monotonic()
    reg = read_json(root/"manifest.json")
    if digest(PLAN) != reg["config_sha256"] or digest(root/"config.yaml") != digest(PLAN):
        raise ValueError("Configuration drift")
    cfg = yaml.safe_load(PLAN.read_text())
    if stage == "pilot":
        pilot(root,cfg)
    else:
        from .campaign import execute
        execute(root,stage,index,cfg)
    if torch.cuda.is_available():
        save_json(root/f"{stage}-{index}.device.json",dict(gpu=torch.cuda.get_device_name(),
                  job=os.environ["SLURM_JOB_ID"],peak=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic()-start))


if __name__ == "__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
