"""Fresh final-logit CART grids. Only prepare and later stages may use TEST."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from ..artifacts import digest, read_json, save_json
from . import batchtopk_sources as src
from . import batchtopk_study as study
from .batchtopk_report import validation_choices
from .joint_sources import CONTROLS, FINAL, audit, base, cells, recipe, train
from .site_sources import (
    DATASETS,
    check_cache,
    freeze,
    hidden,
    require,
    verify_export,
    verify_grid,
)


def check_pair(pre, three):
    for name in ("initial_encoder", "development"):
        require(
            pre["checkpoint_provenance"][name] == three["checkpoint_provenance"][name],
            f"Different {name}",
        )
    for role, hashes in pre["checkpoint_provenance"]["targets_by_head"].items():
        require(
            hashes.items() <= three["checkpoint_provenance"]["targets_by_head"][role].items(),
            "Different paired targets",
        )
    require(pre["sampler_sha256"] == three["sampler_sha256"], "Different draws")

    def schedule(row):
        return {k: v for k, v in row["settings"].items() if k not in ("family", "weights")}

    require(schedule(pre) == schedule(three), "Different optimization")


def inventory(raw, plan, d):
    for site in plan["inventory"]:
        root = raw / site
        folder = study.dataset_dir(root, d)
        dev = folder / "development.json"
        info = read_json(dev)
        require(info["config"] == digest(raw / "config.yaml"), "Wrong audit config")
        inputs = study.read_bank(info["banks"]["fit"])[0]
        entries = {}
        for cell in cells(plan):
            dataset, s, f, i = cell
            if (dataset, s) != (d, site):
                continue
            expected = base(plan, *cell)
            if f in CONTROLS:
                (row,) = [e for e in info["controls"] if e["id"] == expected["id"]]
            elif plan["protocol"] == FINAL:
                from .final_joint import entry

                row = entry(raw, info, expected, dev)
            else:
                path = raw / "fits" / d / "evaluation" / expected["id"] / "metrics.json"
                row = read_json(path) | {
                    "metrics_path": str(path),
                    "metrics_sha256": digest(path),
                }
                require(
                    row["settings"] == recipe(info["schedule"], plan, site, f, expected["seed"])
                    and row["checkpoint_provenance"]["development"] == digest(dev)
                    and not row["checkpoint_provenance"]["pilot"],
                    "Wrong JOINT checkpoint",
                )
                if f == "joint_three":
                    check_pair(entries["joint_pre", i], row)
            require(all(row[k] == v for k, v in expected.items()), "Wrong replica")
            if f != "raw":
                verify_export(row, inputs, info["targets"])
            entries[f, i] = row | {
                "development_sha256": digest(dev),
                "protocol": plan["protocol"],
            }
        freeze(
            folder / "source.json",
            info | {"entries": list(entries.values()), "failures": []},
        )


def verify_sweep(root, plan, source, e):
    require(
        e["protocol"] == plan["protocol"] and e["objective"] in plan["inventory"][e["site"]],
        "Unexpected method",
    )
    folder = study.dataset_dir(root, e["dataset"])
    src.verified_file(folder / "development.json", e["development_sha256"])
    caches = {}
    if e["objective"] != "raw":
        encoder = verify_export(e, study.read_bank(source["banks"]["fit"])[0], source["targets"])
        for role in ("fit", "validation"):
            caches[role] = check_cache(root, e, role, source["banks"][role], encoder)
    return {
        "caches": caches,
        "records": verify_grid(root, plan, source, e),
        "entry": study.identity(e),
    }


def run_sweep(raw, plan, cell, stage):
    d, site, _f, i = cell
    root = raw / site
    source = study.source_for(root, d)
    (entry,) = [e for e in source["entries"] if e["id"] == base(plan, *cell)["id"]]
    folder = study.model_location(root, entry)
    if stage == "fit":
        for phase in ("base", "extra"):
            study.fit_stage(root, plan, i, phase, require_finite=True, entry=entry)
        freeze(folder / "verified.json", verify_sweep(root, plan, source, entry))
    else:
        locked(raw, site, d)
        src.verified_file(
            study.dataset_dir(root, d) / "test.json",
            read_json(raw / "test-banks.json")[site][d],
        )
        study.test_stage(root, i, entry=entry)
    print(stage, entry["id"], "complete", flush=True)


def seal(raw, plan):
    combined = {"config": digest(raw / "config.yaml"), "sites": {}}
    for site, families in plan["inventory"].items():
        root = raw / site
        src.verified_file(root / "config.yaml", combined["config"])
        record = {
            "config": combined["config"],
            "manifests": {},
            "refinements": {},
            "validation_records": {},
            "caches": {},
        }
        for d in DATASETS:
            folder = study.dataset_dir(root, d)
            source = study.source_for(root, d)
            for bank in source["banks"].values():
                study.read_bank(bank)
            if plan["protocol"] == FINAL:
                for bank in source["probabilities"].values():
                    src.verified_file(bank["path"], bank["sha256"])
            elif site == "x":
                for bank in source["signed"].values():
                    src.verified_file(bank["path"], bank["sha256"])
            if site == "h1":
                src.verified_file(source["prefix"], source["prefix_sha256"])
            require(
                all(source[k] == v for k, v in read_json(folder / "development.json").items()),
                "Development drift",
            )
            record["manifests"][d] = digest(folder / "source.json")
            record["refinements"][d] = digest(folder / "refinement.json")
            require(
                record["refinements"][d] == digest(study.dataset_dir(raw / "x", d) / "refinement.json"),
                "Unequal grids",
            )
            expected = [base(plan, *c)["id"] for c in cells(plan) if c[:2] == (d, site)]
            require([e["id"] for e in source["entries"]] == expected, "Incomplete inventory")
            for e in source["entries"]:
                verified = verify_sweep(root, plan, source, e)
                require(
                    verified == read_json(study.model_location(root, e) / "verified.json"),
                    "Changed sweep",
                )
                record["validation_records"][e["id"]] = verified["records"]
                record["caches"][e["id"]] = verified["caches"]
        record["selections"] = [
            r | {"site": site} for r in validation_choices(root, plan, datasets=DATASETS, families=families)
        ]
        freeze(root / "test-lock.json", record)
        combined["sites"][site] = digest(root / "test-lock.json")
    freeze(raw / "selection_lock.json", combined)
    freeze(raw / "seal.json", {"sha256": digest(raw / "selection_lock.json")})


def locked(raw, site, d):
    combined = read_json(
        src.verified_file(raw / "selection_lock.json", read_json(raw / "seal.json")["sha256"])
    )
    src.verified_file(raw / "config.yaml", combined["config"])
    for name, checksum in combined["sites"].items():
        src.verified_file(raw / name / "test-lock.json", checksum)
    return study.check_lock(raw / site, d)


def prepare(raw, plan):
    hashes = {site: {} for site in plan["inventory"]}
    for d in DATASETS:
        for site in hashes:
            locked(raw, site, d)
    for d in DATASETS:
        bench = study.source_for(raw / "x", d)["teacher"]
        net = src.frozen_teacher(d, bench)
        for role, x, y, t in src.teacher_bank(d, bench, "test"):
            h = hidden(net, torch.from_numpy(x), torch.from_numpy(y)).numpy()
            for site, u in (("x", x), ("h1", h)):
                folder = study.dataset_dir(raw / site, d)
                freeze(folder / "test.json", study.write_bank(folder, role, u, y, t))
                hashes[site][d] = digest(folder / "test.json")
    freeze(raw / "test-banks.json", hashes)


def main(raw, stage, i):
    torch.set_num_threads(1)
    src.verified_file(raw / "config.yaml", read_json(raw / "manifest.json")["config_sha256"])
    plan = study.plan_for(raw)
    jobs = cells(plan, True)
    if plan["protocol"] == FINAL and stage in ("pilot", "train"):
        from .final_joint import execute

        execute(raw, plan, jobs, stage, i)
    elif stage == "audit":
        for d in DATASETS:
            audit(raw, plan, d)
    elif stage == "pilot":
        for d in DATASETS:
            fitted = {}
            for cell in jobs:
                if cell[0] == d and cell[3] == 0:
                    row = train(raw, plan, cell, True)
                    fitted[cell[1:3]] = row
                    require(row["quality"]["select"]["l0"] > 0, "Collapsed pilot")
            check_pair(fitted["x", "joint_pre"], fitted["x", "joint_three"])
        save_json(
            raw / "pilots.json",
            sorted(str(p) for p in raw.glob("fits/*/pilot/*/metrics.json")),
        )
    elif stage == "train":
        require(len(read_json(raw / "pilots.json")) == 6, "Missing pilot")
        for cell in jobs[i::2]:
            train(raw, plan, cell)
    elif stage == "inventory":
        for d in DATASETS:
            inventory(raw, plan, d)
    elif stage in ("fit", "test"):
        workers = plan["cpu_workers"]
        size = workers * (plan.get("test_batches", 1) if stage == "test" else 1)
        batch = cells(plan)[i * size : (i + 1) * size]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(run_sweep, raw, plan, cell, stage) for cell in batch]
            for task in tasks:
                task.result()
    elif stage == "seal":
        seal(raw, plan)
    elif stage == "prepare":
        prepare(raw, plan)
    elif stage == "report":
        from .joint_report import report

        report(raw, plan)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(Path(sys.argv[2]), sys.argv[1], int(os.getenv("SLURM_ARRAY_TASK_ID", "0")))
