"""Campaign stages, joint validation boundary and verified TEST loader."""

import os
import sys
from pathlib import Path

import torch

from ..artifacts import digest, read_json
from ..recursive_majority import data
from ..training import predictions
from . import batchtopk_sources as src
from . import batchtopk_study as study
from . import core
from . import vector_tree as trees
from .site_sources import freeze, hidden, require
from .vector_sources import (
    AV,
    NAME,
    RM,
    audit,
    cells,
    folder,
    inventory,
    label,
    model_for,
    origin,
    source,
    train,
    write_views,
)


def refinements(raw, plan, entries):
    result = {}
    for d in plan["datasets"]:
        curves = []
        for e in entries:
            if e["dataset"] != d:
                continue
            curve = []
            for point in trees.points(raw, plan, e, "base"):
                if point[0] != "leaf" or point[1] is None:
                    continue
                row = read_json(trees.names(raw, e, point)[1])
                curve.append(row["validation"]["1"] | {"study": "leaf", "budget": point[1]})
            curves.append(curve)
        result[d] = core.refine(curves, plan)
    freeze(raw / "refinement.json", result)


def read_rows(raw, entries, include_test=False):
    for e in entries:
        directory = study.model_location(raw, e)
        records = read_json(directory / "checked.json")
        if include_test:
            test = read_json(directory / "test.json")
            require(test["validation"] == study.identity(records), "Incorrect TEST association")
        for name, checksum in records.items():
            row = read_json(src.verified_file(directory / name, checksum))
            for n, size in row["sizes"].items():
                common = {
                    k: e[k]
                    for k in (
                        "id",
                        "dataset",
                        "site",
                        "objective",
                        "output_type",
                        "teacher_seed",
                        "teacher_sha256",
                        "replication",
                        "tree_seed",
                        "seed",
                        "width",
                        "k",
                    )
                }
                common.update(
                    learner="forest" if row["study"] == "forest" else "cart",
                    trees=int(n),
                    study=row["study"],
                    budget=row["budget"],
                    options=row["options"],
                    model_bytes=size,
                    artifact=row["artifact"],
                    artifact_sha256=row["artifact_sha256"],
                    fit_job=row["job"],
                )
                for role in ("fit", "validation", "test") if include_test else ("validation",):
                    metric = test["scores"][name][n] if role == "test" else row[role][n]
                    yield common | metric | {"split": role}


def receipt(raw):
    return {k: digest(raw / k) for k in ("manifest.json", "config.yaml", "inventory.json", "refinement.json")}


def seal(raw, plan, entries):
    from .vector_report import aggregate, select

    require([e["id"] for e in entries] == [label(plan, c)["id"] for c in cells(plan)], "Incomplete inventory")
    checks = {}
    for e in entries:
        info, ident = source(raw, e)
        require(ident.items() <= e.items(), "Changed source")
        if e["objective"] != "raw":
            src.checked_encoder(e)
            for role in ("fit", "validation"):
                trees.bank(raw, e, role)
        src.verified_file(info["prefix"], info["prefix_sha256"])
        path = study.model_location(raw, e) / "checked.json"
        checks[e["id"]] = digest(path)
    vals = aggregate(list(read_rows(raw, entries)))
    choices = select(plan, vals)
    root = origin(plan, "majority") / "data"
    freeze(
        raw / "validation-lock.json",
        {
            "protocol": NAME,
            "files": receipt(raw),
            "checks": checks,
            "majority_data": str(root),
            "manifest": digest(root / "manifest.json"),
            "selections": choices,
        },
    )
    freeze(raw / "seal.json", {"lock": digest(raw / "validation-lock.json")})


def check_lock(raw, directory=None):
    plan = study.plan_for(raw)
    sealed = read_json(src.verified_file(raw / "validation-lock.json", read_json(raw / "seal.json")["lock"]))
    root = origin(plan, "majority") / "data"
    require(
        sealed["files"] == receipt(raw)
        and sealed["protocol"] == NAME
        and sealed["majority_data"] == str(root)
        and (directory is None or directory.resolve() == root.resolve())
        and digest(root / "manifest.json") == sealed["manifest"]
        and set(sealed["checks"]) == {label(plan, c)["id"] for c in cells(plan)}
        and sealed["selections"],
        "Invalid combined TEST lock",
    )
    return sealed


@torch.no_grad()
def prepare(raw, plan, entries):
    sealed = check_lock(raw)
    for e in entries:
        src.verified_file(study.model_location(raw, e) / "checked.json", sealed["checks"][e["id"]])
    paths = {}
    for e in entries:
        if e["teacher_sha256"] in paths:
            continue
        info, ident = source(raw, e)
        require(ident.items() <= e.items(), "Bank drift")
        net = model_for(info)
        if e["dataset"] == AV:
            _, x, y, t = next(src.teacher_bank(AV, info["teacher"], "test"))
        else:
            _, x, t = data.examples(origin(plan, "majority") / "data", "test", vector_run=raw)
            y = predictions(net, torch.from_numpy(x)).numpy()
        h = hidden(net, torch.from_numpy(x), torch.from_numpy(y)).numpy()
        dest = folder(raw, e)
        freeze(dest / "test.json", write_views(dest, "test", x, h, y, t))
        paths[e["teacher_sha256"]] = digest(dest / "test.json")
    freeze(raw / "test-banks.json", paths)


def forest_jobs(plan, all_cells):
    return [
        (j, cap)
        for cap in reversed(plan["forest"]["max_leaf_nodes"])
        for j, c in enumerate(all_cells)
        if c[0] == AV
    ]


def profiles(plan, all_cells):
    return [
        (j, cap)
        for j, cap in forest_jobs(plan, all_cells)
        if all_cells[j][2] in ("raw", "joint_vector") and all_cells[j][3] == 0 and cap in (16, 256)
    ]


def main(raw, stage, i):
    torch.set_num_threads(1)
    meta = read_json(raw / "manifest.json")
    src.verified_file(raw / "config.yaml", meta["config_sha256"])
    plan = study.plan_for(raw)
    jobs = cells(plan)
    if stage == "audit":
        audit(raw, plan)
    elif stage == "pilot":
        for d, s, f, j in jobs:
            if j == 0 and f != "raw":
                train(raw, plan, (d, s, f, -1 if d == RM else 0), True)
        freeze(
            raw / "pilots.json", {p.parent.name: digest(p) for p in (raw / "pilots").glob("*/metrics.json")}
        )
    elif stage == "train":
        require(len(read_json(raw / "pilots.json")) == 18, "Missing pilots")
        for cell in jobs[i::2]:
            train(raw, plan, cell)
    elif stage == "inventory":
        inventory(raw, plan)
    else:
        entries = read_json(raw / "inventory.json")
        require(len(entries) == len(jobs), "Missing entries")
        if stage == "profile":
            j, k = profiles(plan, jobs)[i]
            trees.profile(raw, plan, entries[j], k)
        elif stage == "forest":
            j, k = forest_jobs(plan, jobs)[i]
            trees.fit(raw, plan, entries[j], stage, k)
        elif stage == "base":
            trees.fit(raw, plan, entries[i], stage)
        elif stage == "refine":
            refinements(raw, plan, entries)
        elif stage == "seal":
            seal(raw, plan, entries)
        elif stage == "prepare":
            prepare(raw, plan, entries)
        elif stage == "report":
            from .vector_report import report

            report(raw, plan, entries, Path(meta["bundle"]))
        elif stage in ("cache", "extra", "verify", "test"):
            sealed = check_lock(raw) if stage == "test" else None
            for e in entries[i :: plan["shards"]]:
                if stage == "cache":
                    for role in ("fit", "validation"):
                        trees.bank(raw, e, role, True)
                elif stage == "extra":
                    trees.fit(raw, plan, e, stage)
                elif stage == "verify":
                    trees.validate(raw, plan, e)
                else:
                    src.verified_file(
                        folder(raw, e) / "test.json", read_json(raw / "test-banks.json")[e["teacher_sha256"]]
                    )
                    checks = read_json(
                        src.verified_file(
                            study.model_location(raw, e) / "checked.json", sealed["checks"][e["id"]]
                        )
                    )
                    trees.test(raw, e, checks)
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    main(Path(sys.argv[2]), sys.argv[1], int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
