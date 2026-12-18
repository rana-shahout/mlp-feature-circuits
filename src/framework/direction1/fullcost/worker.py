"""Pinned full-cost workers and deterministic replay of measured evidence."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import yaml

from . import train

PLAN = yaml.safe_load(Path("configs/framework/full-cost.yaml").read_text())


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def controls(root):
    rows = []
    for index, seed in enumerate(PLAN["seeds"]):
        batch = read(root / f"train-{index}.json")
        if len(batch) != 5:
            raise ValueError("Missing architecture")
        for arch, r in zip(PLAN["controls"], batch, strict=True):
            if ([r["d"], r["k"], r["width"]] != arch or r["seed"] != seed
                    or r["readout_seed"] != PLAN["readout"][index] or r["pilot"]
                    or r["assessment"] != "STUDENT_VAL" or r["train_epochs"] != 60):
                raise ValueError("Invalid confirmation")
        rows.extend(batch)
    return rows


def collect(root, dest, bundle):
    from . import replay, report
    rows = controls(root)
    models = read(root / "cpu-models.json")
    device = read(root / "gpu-models.json")
    for group in (models, device):
        if len(group) != 65:
            raise ValueError("Incomplete benchmark")
    def identity(group):
        return {(r["model"],r["seed"]):(r["accuracy"],r["macs"],r["params"]) for r in group}
    if identity(models) != identity(device):
        raise ValueError("Backend mismatch")
    import numpy as np
    for label, backend in (("cpu","cpu"),("gpu","cuda")):
        times = read(root / f"{label}-bench.json")
        expected = {(r["model"],r["seed"],b,c) for r in models for b in PLAN["benchmark"]
                    for c in (["full","readout","encoder"] if r["encoder_macs"] else ["full","readout"])}
        if len(times)!=len(expected) or len({t["host"] for t in times})!=1:
            raise ValueError("Incomplete or mixed timing series")
        for t in times:
            expected.remove((t["model"],t["seed"],t["batch"],t["component"]))
            samples = t["samples_ns"]
            if (len(samples)!=100 or min(samples)<=0 or t["device"]!=backend or
                    np.median(samples)/1000 != t["median_us"]):
                raise ValueError("Timing evidence changed")
    names = [f"train-{i}.json" for i in range(5)] + [
        f"{dev}-{part}.json" for dev in ("cpu","gpu") for part in ("models","bench")]
    ledger = dict(files={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names},
                  trials=[[r["model"],r["seed"],r["readout_seed"],r["steps"]] for r in rows])
    save(dest / "ledger.json", ledger)
    save(dest / "supplemental.json", replay.costs())
    report.render(bundle, models, read(root / "cpu-bench.json")+read(root / "gpu-bench.json"), device)


def run(root, stage, i):
    from . import bench
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if stage in ("train","gpu","pilot"):
        if not torch.cuda.is_available():
            raise RuntimeError("GPU required")
        save(root / f"{stage}-{i}.device.json",dict(gpu=torch.cuda.get_device_name(),job=os.environ["SLURM_JOB_ID"]))
    if stage == "pilot":
        pilot = root / "smoke"
        pilot.mkdir(exist_ok=True)
        record = train.fit(train.load_data(True), *PLAN["pilot"], *PLAN["controls"][0], pilot=True)
        bench.run(pilot,"cuda",[],pilot=True)
        save(root/"pilot.json",record)
    elif stage == "train":
        data = train.load_data()
        batch = []
        for j, arch in enumerate(PLAN["controls"]):
            path = root / f"control-{i}-{j}.json"
            if not path.exists():
                save(path, train.fit(data, PLAN["seeds"][i], PLAN["readout"][i], *arch))
            batch.append(read(path))
        save(root / f"train-{i}.json",batch)
    elif stage in ("cpu","gpu"):
        bench.run(root,"cpu" if stage=="cpu" else "cuda",controls(root))
    elif stage == "report":
        collect(root, root, Path(read(root/"manifest.json")["bundle"]))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
