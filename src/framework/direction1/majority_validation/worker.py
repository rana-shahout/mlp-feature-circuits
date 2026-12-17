"""Frozen Phase 2.1 stages. Selection reads only development WIDTH and L1 truth table."""
import csv
import os
import sys
from pathlib import Path
from statistics import mean

import torch
import yaml

from ..artifacts import digest, read_json, save_json
from ..minimal_teachers.data import require
from . import controls, train


def screen(cfg, fit):
    answer = {}
    for rep, grid in cfg["grid"].items():
        points = {w: fit(rep, w) for w in grid}
        keep = {43, 50} if rep == "raw" else {4, 5, 6, 13, 16}
        for perfect in (False, True):
            def passes(w):
                pair = points[w]
                if perfect:
                    return all(r["width_accuracy"] == 1 and
                               (rep == "raw" or r["domain_accuracy"] == 1) for r in pair)
                return mean(r["width_accuracy"] for r in pair) >= .99

            while True:
                high = min((w for w in points if passes(w)), default=None)
                if high is None:
                    high = max(grid)
                    break
                low = max((w for w in points if w < high), default=high)
                if high - low <= 1:
                    break
                mid = (low + high) // 2
                points[mid] = fit(rep, mid)
            for w in range(max(min(grid), high-1), min(max(grid), high+1)+1):
                if w not in points:
                    points[w] = fit(rep, w)
                keep.add(w)
        answer[rep] = sorted(keep)
    return answer


def checks(raw, dest):
    controls.verify(raw, dest)
    phase2 = Path(os.environ["MLP_RUNS"]) / "direction1/majority-controls" / controls.PARENT
    require(digest(phase2 / "metrics.csv") ==
            "c3211cfe9db55a99cab9d6c2e1b7e21c5b78214611a8c7df8688df401f0a5bf0", "Phase 2")
    for model in train._source()["cohorts"][train.TASK]["selected"]["models"]:
        path, seed = Path(model["path"]), model["identity"]["seed"]
        parent = None
        for n in range(8):
            name = f"delete{n-1}-None-{50-n}-{seed}-0.00075" if n else f"confirm-50-{seed}-0.003"
            record = read_json(path.parent / (name + ".json"))
            require(record["identity"]["parent"] == parent and
                    digest(record["path"]) == record["sha256"], "Historical chain")
            parent = record["sha256"]
        require(parent == model["sha256"], "Historical endpoint")


def execute(raw, stage, index, dest):
    cfg = yaml.safe_load((raw / "config.yaml").read_text())
    require(digest(raw / "config.yaml") == read_json(raw / "manifest.json")["config_sha256"], "Plan")
    replay = stage == "report"
    rows = []

    def fit(label, rep, seed, w, n=0):
        records = (train.replay if replay else train.run)(raw, rep, seed, w, n)
        rows.extend(dict(stage=label, **r) for r in records)
        print(label, rep, seed, w, records[-1]["accuracy"], flush=True)
        return records[0]

    if replay or stage == "pilot":
        checks(raw, dest)
    if replay or stage == "screen":
        decisions = screen(cfg, lambda rep, w: [fit("dev", rep, s, w) for s in cfg["dev"]])
        if replay:
            require(decisions == read_json(raw / "decisions.json"), "Selection changed")
        save_json(dest / "decisions.json", decisions)
    if stage == "confirm":
        decisions = read_json(raw / "decisions.json")
    if stage in ("pilot", "confirm", "report"):
        for i in range(5) if replay else [index]:
            if replay or stage == "pilot" or i > 0:
                seed = cfg["positive_seeds"][i]
                fit("positive", "raw", seed, 43)
                fit("positive", "raw", seed, 50, 7)
                if i < len(cfg["diagnostic"]):
                    for w in (4, 5, 6):
                        fit("diagnostic", "l1", cfg["diagnostic"][i], w)
            if replay or stage == "confirm":
                for rep, widths in decisions.items():
                    for w in widths:
                        fit("confirm", rep, cfg["seeds"][i], w,
                            7 if w == (50 if rep == "raw" else 13) else 0)
    return rows


def collect(raw, dest):
    rows = execute(raw, "report", 0, dest)
    require(len({r["checkpoint"] for r in rows}) == len(rows), "Duplicate trial")
    with (dest / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raw, stage, index = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    if stage == "report":
        from .report import report
        collect(raw, raw)
        report(raw, Path(read_json(raw / "manifest.json")["bundle"]))
    else:
        print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.__version__)
        require((torch.ones(4, device="cuda") @ torch.ones(4, device="cuda")).item() == 4, "GPU")
        save_json(raw / f"{stage}-{index}.json", execute(raw, stage, index, raw))
