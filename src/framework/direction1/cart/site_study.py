"""Slurm entry point for paired single-site CART. Only prepare opens fresh TEST rows."""

import os
import resource
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from ..artifacts import digest, read_json, save_json
from ..dictionary.checkpoints import load_encoder
from . import batchtopk_sources as sources
from . import batchtopk_study as study
from . import core
from .batchtopk_report import validation_choices
from .site_sources import (
    DATASETS,
    archive,
    audit,
    check_cache,
    freeze,
    hidden,
    inventory,
    require,
    train,
    verify_export,
    verify_grid,
)


def trials(plan):
    return [(d, f, s) for d in plan["datasets"] for f in plan["families"] for s in plan["dictionary_seeds"]]


def profile(raw, dataset, plan):
    directory = study.dataset_dir(raw, dataset)
    record = read_json(directory / "audit.json")
    x, y, _ = study.read_bank(record["banks"]["fit"])
    seed = plan["dictionary_seeds"][0]
    encoder = load_encoder(raw / "fits" / dataset / "smoke" / f"h1-joint-{seed}-1" / "encoder.pt")
    sources.verify_invariance(encoder, x)
    codes = torch.cat([encoder(t) for t in torch.from_numpy(x.copy()).split(2048)]).numpy()
    results = []
    for family, inputs in (("raw", x), ("joint", codes)):
        features = np.asfortranarray(inputs)
        for options in ({"max_depth": 8}, {"max_leaf_nodes": 1024}, {}):
            start = time.monotonic()
            tree = core.fit(features, y, options, plan["cart_seeds"][0], record["scaler"]["teacher"])
            results.append(
                {
                    "dataset": dataset,
                    "site": "h1",
                    "family": family,
                    "options": options,
                    "rows": len(x),
                    "seconds": time.monotonic() - start,
                    "nodes": tree.tree_.node_count,
                    "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            )
    save_json(directory / "pilot.json", results)


def seal(raw, plan):
    old = archive(plan)
    record = {
        "config": digest(raw / "config.yaml"),
        "archive_lock": digest(old / "test-lock.json"),
        "manifests": {},
        "refinements": {},
        "validation_records": {},
        "caches": {},
        "selections": [],
    }
    for d in DATASETS:
        directory = study.dataset_dir(raw, d)
        source = study.source_for(raw, d)
        audited = read_json(directory / "audit.json")
        require(all(source[k] == v for k, v in audited.items()), "Changed audit")
        require(len(source["entries"]) == 25 and not source["failures"], "Incomplete inventory")
        sources.verified_file(directory / "prefix.pt", source["prefix_sha256"])
        for bank in source["banks"].values():
            study.read_bank(bank)
        record["manifests"][d] = digest(directory / "source.json")
        record["refinements"][d] = digest(directory / "refinement.json")
        require(record["refinements"][d] == study.check_lock(old, d)["refinements"][d], "Grid drift")
        record["selections"].extend(s | {"site": "x"} for s in source["x_choices"])
        for e in source["entries"]:
            require(e["audit_sha256"] == digest(directory / "audit.json"), "Wrong development bank")
            if e["objective"] != "raw":
                enc = verify_export(e, study.read_bank(source["banks"]["fit"])[0], source["recipe"]["targets"])
                record["caches"][e["id"]] = {
                    role: check_cache(raw, e, role, source["banks"][role], enc)
                    for role in ("fit", "validation")
                }
            record["validation_records"][e["id"]] = verify_grid(raw, plan, source, e)
    require(len(record["validation_records"]) == 50, "Duplicate sweeps")
    record["selections"].extend(s | {"site": "h1"} for s in validation_choices(raw, plan, datasets=DATASETS))
    freeze(raw / "test-lock.json", record)
    freeze(raw / "selection_lock.json", {"sha256": digest(raw / "test-lock.json")})


def locked(raw, dataset):
    sources.verified_file(raw / "test-lock.json", read_json(raw / "selection_lock.json")["sha256"])
    return study.check_lock(raw, dataset)


def prepare(raw, dataset, plan):
    locked(raw, dataset)
    source = study.source_for(raw, dataset)
    directory = study.dataset_dir(raw, dataset)
    bench = source["teacher"]
    net = sources.frozen_teacher(dataset, bench)
    old = archive(plan)
    for role, x, y, t in sources.teacher_bank(dataset, bench, "test"):
        recorded = study.read_bank(read_json(study.dataset_dir(old, dataset) / "test.json"))
        np.testing.assert_array_equal(x, recorded[0])
        np.testing.assert_array_equal(t, recorded[2])
        np.testing.assert_allclose(y, recorded[1], atol=2e-4, rtol=2e-4)
        h = hidden(net, torch.from_numpy(x), torch.from_numpy(recorded[1].copy()))
        freeze(directory / "test.json", study.write_bank(directory, role, h.numpy(), recorded[1], t))


@torch.inference_mode()
def predict(x, row, mean, prefix=None, encoder=None):
    """Run a trusted tree from preprocessed x without loading W2 or dictionary heads."""
    tree = joblib.load(sources.verified_file(row["artifact"], row["artifact_sha256"]))
    if tree is None:
        return np.broadcast_to(mean, (len(x), len(mean)))
    if tree.get_depth() == 0:
        return np.broadcast_to(tree.tree_.value[0, :, 0], (len(x), len(mean)))
    require((prefix is not None) == (row["site"] == "h1"), "Incorrect prefix")
    require((encoder is None) == (row["objective"] == "raw"), "Incorrect feature extractor")
    u = prefix(x).relu() if prefix is not None else x
    return tree.predict((encoder(u) if encoder is not None else u).numpy())


def main(stage, raw):
    torch.set_num_threads(1)
    meta = read_json(raw / "manifest.json")
    sources.verified_file(raw / "config.yaml", meta["config_sha256"])
    plan = study.plan_for(raw)
    i = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    if stage in ("audit", "pilot", "profile", "inventory", "prepare"):
        d = DATASETS[i]
        if stage == "pilot":
            train(raw, d, "joint", plan["dictionary_seeds"][0], plan, pilot=True)
        else:
            {"audit": audit, "profile": profile, "inventory": inventory, "prepare": prepare}[stage](
                raw, d, plan
            )
    elif stage == "train":
        train(raw, *trials(plan)[i], plan)
    elif stage == "seal":
        seal(raw, plan)
    elif stage in ("fit", "test"):
        entry = [e for d in DATASETS for e in study.source_for(raw, d)["entries"]][i]
        if stage == "fit":
            for phase in ("base", "extra"):
                study.fit_stage(raw, plan, i, phase, require_finite=True, entry=entry)
        else:
            locked(raw, entry["dataset"])
            study.test_stage(raw, i, entry=entry)
    elif stage == "report":
        from .site_report import report

        seal(raw, plan)
        report(raw, plan)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
