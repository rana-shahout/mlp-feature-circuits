"""Phase 2.1. Reuse the Phase 1 optimizer, ranking and checkpoint implementation.

Raw and L1 training share labels [N], input row order and generator seeds. Only
the input width changes from 27 to 9. The evaluator never calls fit on replay.
"""
from functools import lru_cache
import math
import os
from pathlib import Path

import torch
import yaml

from ..artifacts import digest, read_json
from ..majority_controls.controls import domain
from ..minimal_teachers.data import PLAN, require, split
from ..minimal_teachers.learn import Study, evaluate, load_manifest, restore

TASK = "majority-t2"
HANDOFF = "20261216t170630z-f5004e31-db9c-4fc6-a5c5-724236cfcc97"
MANIFEST = "712dd10c1d0509c1e03d4ce70b621c6d0bf280f599f1e51a044f75a48fc8a16a"
PLAN_HASH = "82d9570b5d25b4d03e7767eb8dd70aad3f39ec3fd66e040a42de3b2d511c8988"
SOURCE = "9f6d9d31cc3eb10973f801d825fee4b0cd1d80bd50290dda29cb7d9297028767"


def _source():
    root = Path(os.environ["MLP_RUNS"]) / "direction1/minimal-teachers-v1"
    meta = load_manifest(root / HANDOFF / "teacher_manifest.json", MANIFEST)
    require(digest(PLAN) == PLAN_HASH and digest(root / meta["source_run"] / "data.json") == SOURCE,
            "Phase 1 provenance changed")
    cohort = meta["cohorts"][TASK]
    require(cohort["rate"] == .003 and cohort["scratch_width"] == 50 and
            cohort["selected_width"] == 43, "Phase 1 route changed")
    return meta


def _data(meta, rep, role, device):
    x, y, _ = split(meta, TASK, role, device)
    if rep == "l1":
        x = (x.reshape(-1, 9, 3).sum(-1) >= 2).float()
    return x, y


class Matched(Study):
    """Study.fit unchanged, with a fresh output root and the specified representation."""
    def __init__(self, raw, rep, meta):
        self.cfg = yaml.safe_load(PLAN.read_text())
        self.raw, self.task, self.device = raw, TASK, "cuda"
        self.meta, self.data_hash = meta, SOURCE
        self.reg, self.challenge, self.scale = False, None, 1.
        self.dim, self.outputs, self.depth = (27 if rep == "raw" else 9), 2, 2
        self.rates, self.batch, self.epochs, self.patience, self.decay = self.cfg["training"]["majority"]
        self.train, self.tune, self.width = [
            _data(meta, rep, role, self.device) for role in ("TRAIN", "TUNE", "WIDTH")
        ]


@lru_cache(maxsize=2)
def _validation(rep):
    return _data(_source(), rep, "STUDENT_VAL", "cpu")


def _row(record, rep, start, n, file):
    model = restore(record)
    ident = record["identity"]
    seed, w = ident["seed"], ident["width"]
    scores = record["measurements"]
    val = evaluate(model, _validation(rep), 1.)["score"]
    exact = val == 1
    exhaustive = None
    if rep == "l1":
        x, y = domain(rep)
        exhaustive = evaluate(model, (torch.from_numpy(x), torch.from_numpy(y)), 1.)["score"]
        exact = exact and exhaustive == 1
    history = record["history"]
    require(len(history) == record["epochs"] and record["best_epoch"] ==
            min(history, key=lambda a: (-a["score"], a["loss"]))["epoch"], "Checkpoint selection")
    return dict(rep=rep, seed=seed, width=w, route="pruned" if n else "scratch",
                start_width=start, deletions=n, lr=ident["lr"], epochs=record["epochs"],
                best_epoch=record["best_epoch"], steps=record["epochs"] * math.ceil(500000 / 2048),
                converged=record["converged"], early_stop=record["early_stop"],
                train_accuracy=scores["train"]["score"], tune_accuracy=scores["tune"]["score"],
                width_accuracy=scores["width"]["score"], accuracy=val, domain_accuracy=exhaustive,
                exact=exact, checkpoint=record["path"], sha256=record["sha256"], history=str(file),
                history_sha256=digest(file), job=record["job"], gpu=record["gpu"], seconds=record["seconds"])


def _chain(raw, rep, seed, width, steps, training):
    raw = Path(raw).resolve()
    require(rep in ("raw", "l1") and 0 <= steps < width, "Invalid chain")
    cfg_hash = digest(raw / "config.yaml")
    meta = _source()
    parent, study, rows = None, None, []
    root = raw / "fits" / rep / str(seed)
    for n in range(steps + 1):
        w = width - n
        route = f"delete{n-1}-None" if n else "confirm"
        lr = .00075 if n else .003
        folder = root / (f"from-{width}" if n else "scratch")
        file = folder / f"{route}-{w}-{seed}-{lr}.json"
        if training and not file.is_file():
            if study is None:
                study = Matched(raw, rep, meta)
            folder.mkdir(parents=True, exist_ok=True)
            study.root = folder
            study.fit(w, seed, lr, route, parent)
        record = read_json(file)
        expected = dict(task=TASK, seed=seed, lr=lr, route=route, width=w, source=SOURCE,
                        parent=parent["sha256"] if parent else None, layer=None, config=cfg_hash)
        require(record["identity"] == expected and record["path"] == str(file.with_suffix(".pt"))
                and record["architecture"] == [27 if rep == "raw" else 9, w, 2], "Wrong trial")
        rows.append(_row(record, rep, width, n, file))
        parent = record
    return rows


def run(raw: Path, rep: str, seed: int, width: int, steps: int = 0):
    """Manager must serialize writes to a given (rep, seed, start width)."""
    return _chain(raw, rep, seed, width, steps, True)


def replay(raw: Path, rep: str, seed: int, width: int, steps: int = 0):
    return _chain(raw, rep, seed, width, steps, False)
