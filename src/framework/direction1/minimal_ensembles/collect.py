"""Provenance checks and deterministic paired collection. Parent stays read-only."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..minimal_cart import worker as cart
from ..minimal_teachers.data import ROOT, require, split

PLAN = ROOT / "configs/framework/minimal-teachers-ensembles-v1.yaml"
CFG = yaml.safe_load(PLAN.read_text())


def parent(raw):
    meta = read_json(raw / "manifest.json")
    path = Path(os.environ["MLP_RUNS"]) / "direction1/minimal-teachers-cart-v1" / CFG["parent"]
    require(Path(meta["parent"]) == path and digest(raw / "config.yaml") == digest(PLAN)
            == meta["config_sha256"], "Plan or source drift")
    require(read_json(path / "manifest.json")["git_commit"] == CFG["parent_sha"], "Parent SHA")
    for name, expected in CFG["hashes"].items():
        require(digest(path / name) == expected, f"Parent drift {name}")
    return path


def verify(raw):
    path = parent(raw)
    meta = cart.manifest(path)
    require(meta["seeds"]["paired"] == CFG["seeds"], "Teacher seeds")
    for key in ("tasks", "dictionary_seeds", "manifest_sha256", "handoff"):
        require(CFG[key] == cart.CFG[key], key)
    for task in CFG["tasks"]:
        for role in ("FIT", "SELECT", "STUDENT_VAL"):
            split(meta, task, role)
    with TemporaryDirectory() as tmp:
        cart.collect(path, Path(tmp))
        for name in ("metrics.csv", "feature_manifest.json", "validation_locks.json"):
            require(digest(Path(tmp) / name) == digest(path / name), name)
    print("Verified Phase 1.5 splits, models, ordered features and reference rows", flush=True)


def collect(raw, dest):
    path = parent(raw)
    meta = cart.manifest(path)
    rows, omitted = [], []
    for i, task in enumerate(CFG["tasks"]):
        outputs = meta["tasks"][task][2]
        for rep, seed in enumerate(CFG["seeds"]):
            index = 5*i + rep
            for method in cart.methods(task):
                folder = path / task / str(rep)
                group = read_json(folder / f"{method}-rows.json")
                refs = [r for r in group if r["route"] in ("ridge", "native") or
                        (r.get("sweep") == "leaves" and r["budget"] in CFG["caps"])]
                require([r["budget"] for r in refs if r["route"] == "cart"] == CFG["caps"], "CART grid")
                rows.extend(r | dict(family=r["route"], cap=r.get("budget")) for r in refs)
                for family in ("rf", "extra", "separate"):
                    count = outputs if family == "separate" else 4
                    for cap in CFG["caps"]:
                        base = raw / str(index) / method / f"{family}-{cap}"
                        r = read_json(base.with_suffix(".json"))
                        keys = dict(task=task, replica=rep, seed=seed, method=method, family=family, cap=cap)
                        require(keys.items() <= r.items(), f"Mispaired {base}")
                        feasible = cap >= 2*count
                        require(r["feasible"] == feasible, f"Feasibility {base}")
                        if not feasible:
                            omitted.append(keys)
                            continue
                        model = base.with_suffix(".pkl")
                        require(digest(model) == r["model_sha256"] and
                                r["tree_bytes"] == model.stat().st_size, f"Model drift {base}")
                        require(r["split"] == "STUDENT_VAL" and
                                r["feature_sha256"] == digest(folder / f"{method}.json") and
                                r["encoder_sha256"] == refs[0]["encoder_sha256"] and
                                r["nodes"] == 2*r["leaves"] - count and r["leaves"] <= cap and
                                0 <= r["distinct"] <= r["decisions"] + 1e-8, f"Invalid {base}")
                        rows.append(r)
    save_json(dest / "infeasible.json", omitted)

    def write(target):
        with target.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)
    atomic(dest / "metrics.csv", write)


def main(raw, stage, index):
    if stage == "verify":
        verify(raw)
        save_json(raw / "verified.json", CFG["hashes"])
        return
    require(read_json(raw / "verified.json") == CFG["hashes"], "Missing verification")
    if stage == "fit":
        from .worker import run
        parent(raw)
        run(raw, index)
    elif stage == "report":
        from .report import report
        verify(raw)
        collect(raw, raw)
        report(raw, Path(read_json(raw / "manifest.json")["bundle"]))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
