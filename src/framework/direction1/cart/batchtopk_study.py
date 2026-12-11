"""Slurm stages for the frozen multi-output BatchTopK CART study."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import joblib
import numpy as np
import yaml

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.run import lock

from . import core
from .batchtopk_sources import (DATASETS, benchmark_identity, checked_encoder, cohort_inventory,
                                completed_source, fingerprint, teacher_bank, verified_file)
from .cache import cached_features


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def positive_variance(y):
    value = float(np.var(y, axis=0, dtype=np.float64).mean())
    if not np.isfinite(value) or value <= 1e-12:
        raise ValueError("Degenerate FIT variance")
    return value


def quality_metrics(prediction, teacher, target, scaler):
    if prediction.shape != teacher.shape or teacher.ndim != 2:
        raise ValueError("Expected the complete teacher output vector")
    residual = prediction.astype(np.float64) - teacher
    mse = float(np.square(residual).mean())
    values = dict(mse=mse, nmse=mse / scaler["teacher"])
    if target.ndim == 2:
        if target.shape != teacher.shape:
            raise ValueError("Expected a vector regression task target")
        loss = float(np.square(prediction.astype(np.float64) - target).mean())
        values.update(function_mse=loss, function_nmse=loss / scaler["task"])
    else:
        predicted = prediction.argmax(1)
        correct = predicted == target
        _, index, counts = np.unique(target, return_inverse=True, return_counts=True)
        values.update(accuracy=float(correct.mean()),
                      balanced_accuracy=float((np.bincount(index, weights=correct) / counts).mean()),
                      agreement=float((predicted == teacher.argmax(1)).mean()))
    return values


def measurements(model, x, y, target, scaler, fit_mean):
    if model is None:
        prediction = np.broadcast_to(fit_mean, y.shape)
        length = unique = np.zeros(len(x))
        structure = dict(nodes=1, internal=0, leaves=1, depth=0, features_referenced=0)
    else:
        leaves = model.apply(x)
        prediction = model.tree_.value[leaves, :, 0]
        depths, features, total = core.leaf_paths(model)
        length, unique = depths[leaves], features[leaves]
        nodes, leaf_count = int(model.tree_.node_count), int(model.get_n_leaves())
        if nodes != 2 * leaf_count - 1:
            raise ValueError("Invalid binary CART structure")
        structure = dict(nodes=nodes, internal=nodes-leaf_count, leaves=leaf_count,
                         depth=int(model.get_depth()), features_referenced=total)
    return structure | quality_metrics(prediction, y, target, scaler) | dict(
        comparisons_mean=float(length.mean()), comparisons_median=float(np.median(length)),
        comparisons_p95=float(np.quantile(length, .95)), distinct_mean=float(unique.mean()),
        distinct_p95=float(np.quantile(unique, .95)),
    )


def plan_for(raw):
    return yaml.safe_load((raw / "config.yaml").read_text())


def dataset_dir(raw, dataset):
    return raw / "banks" / dataset


def write_bank(folder, name, x, y, target):
    folder.mkdir(parents=True, exist_ok=True)
    output = {}
    for kind, array in (("x", x), ("teacher", y), ("task", target)):
        path = folder / f"{name}-{kind}.npy"
        atomic(path, lambda tmp: np.save(tmp.open("wb"), array, allow_pickle=False))
        output[kind] = dict(path=str(path), sha256=digest(path), array_sha256=fingerprint(array))
    return output


def read_bank(records):
    return tuple(np.load(verified_file(records[k]["path"], records[k]["sha256"]), mmap_mode="r", allow_pickle=False)
                 for k in ("x", "teacher", "task"))


def inventory(raw, dataset, config):
    location = dataset_dir(raw, dataset)
    location.mkdir(parents=True, exist_ok=True)
    frozen = location / "source.json"
    if frozen.exists():
        return
    meta = read_json(raw / "run.json")
    spec = config["sources"][dataset]
    bundle = Path(meta["results_root"]) / spec["bundle"]
    source_meta, source = completed_source(bundle)
    bench = benchmark_identity(dataset, source_meta, source)
    banks = {}
    for role, x, y, target in teacher_bank(dataset, bench, "development"):
        banks[role] = write_bank(location, role, x, y, target)
    x, y, task = read_bank(banks["fit"])
    minimum = 50000 if dataset == "mnist" else 100000
    if len(x) != minimum:
        raise ValueError(f"Expected the full {dataset} FIT bank, got {len(x)}")
    scaler = dict(teacher=positive_variance(y))
    if task.ndim == 2:
        scaler["task"] = positive_variance(task)
    seeds = (source_meta["seeds"]["repeated"] if dataset == "absolute-value"
             else plan_for(source)["evaluation_seeds"])
    if len(set(seeds)) != 5:
        raise ValueError("Source evaluation cohort must declare five independent seeds")
    entries, failures = cohort_inventory(dataset, source_meta, source, bench, seeds, spec, x)
    entries.extend(dict(id=f"{dataset}-raw-r{j}", dataset=dataset, objective="raw", replication=j,
                        seed=None, cohort="main", role="baseline", width=None, k=None) for j in range(5))
    for entry in entries:
        entry["tree_seed"] = config["cart_seeds"][entry["replication"]]
    save_json(frozen, dict(dataset=dataset, source_bundle=str(bundle), source_run_id=source_meta["run_id"],
                          source_revision=source_meta["git_commit"], teacher=bench, banks=banks, scaler=scaler,
                          fit_mean=np.mean(y, axis=0, dtype=np.float64).tolist(),
                          test_exposure=spec["test_exposure"], entries=entries, failures=failures))


def source_for(raw, dataset):
    return read_json(dataset_dir(raw, dataset) / "source.json")


def entries_for(raw):
    return [entry for dataset in DATASETS for entry in source_for(raw, dataset)["entries"]]


def feature_bank(raw, source, entry, role):
    records = (read_json(dataset_dir(raw, source["dataset"]) / "test.json")
               if role == "test" else source["banks"][role])
    x, y, target = read_bank(records)
    if entry["objective"] == "raw":
        codes = np.asfortranarray(x)
    else:
        folder = raw / "features" / entry["id"]
        folder.mkdir(parents=True, exist_ok=True)
        with lock(folder / f".{role}.lock"):
            encoder = checked_encoder(entry)
            codes = cached_features(folder / f"{role}.npy", encoder, x, dict(
                encoder_sha256=entry["encoder_sha256"], checkpoint_sha256=entry["checkpoint_sha256"],
                split=role, split_sha256=records["x"]["sha256"], preprocessing=source["teacher"]["preprocessing"],
                **({"site": entry["site"], "entry_sha256": identity(entry)} if "site" in entry else {}),
            ))
    return codes, y, target


def pilot(raw, dataset, config):
    inventory(raw, dataset, config)
    source = source_for(raw, dataset)
    candidates = [next(e for e in source["entries"] if e["objective"] == "raw")]
    learned = [e for e in source["entries"] if e["cohort"] == "main" and e["objective"] != "raw"]
    if learned:
        candidates.append(max(learned, key=lambda e: e["width"]))
    records = []
    for entry in candidates:
        x, y, _ = feature_bank(raw, source, entry, "fit")
        for options in ({"max_depth": 8}, {"max_leaf_nodes": 1024}, {}):
            started = time.monotonic()
            tree = core.fit(x, y, options, entry["tree_seed"], source["scaler"]["teacher"])
            records.append(dict(entry=entry["id"], options=options, rows=len(x), width=x.shape[1],
                                seconds=time.monotonic()-started, nodes=tree.tree_.node_count,
                                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    save_json(dataset_dir(raw, dataset) / "pilot.json", records)


def points(config, rows, extras=None):
    if extras is not None:
        return [("leaf", budget, {"max_leaf_nodes": budget}) for budget in extras]
    return list(core.grids(config, rows))


def fit_key(options, study):
    # Unrestricted depth and leaf endpoints share identical sklearn options.
    return "constant" if study == "constant" else identity(options)[:24]


def model_location(raw, entry):
    return raw / "trees" / entry["id"]


def model_identity(entry, source, options, study):
    return dict(entry_sha256=identity(entry), fit_sha256=identity(source["banks"]["fit"]), options=options,
                seed=entry["tree_seed"], constant=study == "constant")


def cached_fit(folder, entry, source, inputs, targets, study, options):
    key = fit_key(options, study)
    path = folder / f"{key}.joblib"
    expected = model_identity(entry, source, options, study)
    record = folder / f"{key}.model.json"
    if record.exists():
        actual = read_json(record)
        if actual["identity"] != expected or digest(path) != actual["sha256"]:
            raise ValueError("Saved tree no longer matches its locked training identity")
        return joblib.load(path), path, actual["fit_seconds"]
    started = time.monotonic()
    model = None if study == "constant" else core.fit(inputs, targets, options, entry["tree_seed"], source["scaler"]["teacher"])
    elapsed = time.monotonic() - started
    atomic(path, lambda p: joblib.dump(model, p))
    save_json(record, dict(identity=expected, sha256=digest(path), fit_seconds=elapsed))
    return model, path, elapsed


def entry_rows(raw, entry):
    folder = model_location(raw, entry)
    return [read_json(p) for p in sorted(folder.glob("*.fit.json"))]


def fit_stage(raw, config, index, stage, *, require_finite=False, entry=None):
    entry = entry or entries_for(raw)[index]
    source = source_for(raw, entry["dataset"])
    folder = model_location(raw, entry)
    folder.mkdir(parents=True, exist_ok=True)
    extras = None if stage == "base" else read_json(dataset_dir(raw, entry["dataset"]) / "refinement.json")["budgets"]
    with lock(folder / ".fit.lock"):
        fit = feature_bank(raw, source, entry, "fit")
        val = feature_bank(raw, source, entry, "validation")
        if require_finite:
            for codes, teacher, _ in (fit, val):
                for start in range(0, len(codes), 2048):
                    if not np.isfinite(codes[start:start+2048]).all() or not np.isfinite(teacher[start:start+2048]).all():
                        raise ValueError(f"Nonfinite features or teacher targets: {entry['id']}")
        tx, ty, _ = fit
        for study, budget, opts in points(config, len(tx), extras):
            key = identity([study, budget, opts])[:24]
            record = folder / f"{key}.fit.json"
            if record.exists():
                continue
            tree, path, seconds = cached_fit(folder, entry, source, tx, ty, study, opts)
            fields = dict(entry=entry["id"], dataset=entry["dataset"], objective=entry["objective"],
                          cohort=entry["cohort"], width=entry["width"], k=entry["k"], seed=entry["seed"],
                          tree_seed=entry["tree_seed"], replication=entry["replication"], study=study,
                          budget=budget, min_samples_leaf=opts.get("min_samples_leaf", 1), options=opts,
                          artifact=str(path), artifact_sha256=digest(path), model_bytes=path.stat().st_size,
                          fit_seconds=seconds, fit_job=os.environ.get("SLURM_JOB_ID"))
            for split_name, bank in (("fit", fit), ("validation", val)):
                fields[split_name] = measurements(tree, *bank, source["scaler"], source["fit_mean"])
            if "site" in entry:
                fields["site"] = entry["site"]
            save_json(record, fields)


def refinement(raw, config):
    for dataset in DATASETS:
        directory = dataset_dir(raw, dataset)
        curves = [[r["validation"] | {"study": r["study"], "budget": r["budget"]}
                   for r in entry_rows(raw, entry)]
                  for entry in source_for(raw, dataset)["entries"] if entry["cohort"] == "main"]
        # Unlimited fits are not requested numerical budget anchors.
        curves = [[p for p in curve if p["budget"] in config["leaf_budgets"] and p["budget"] is not None] for curve in curves]
        revised = dict(budgets=core.refine(curves, config), split="validation")
        path = directory / "refinement.json"
        if path.exists() and read_json(path) != revised:
            raise ValueError("Refinement differs from its existing lock")
        save_json(path, revised)


def seal(raw, config, *, select=None):
    manifests = {d: digest(dataset_dir(raw, d) / "source.json") for d in DATASETS}
    refinements = {d: digest(dataset_dir(raw, d) / "refinement.json") for d in DATASETS}
    locks = {}
    for entry in entries_for(raw):
        rows = entry_rows(raw, entry)
        source = source_for(raw, entry["dataset"])
        extra = read_json(dataset_dir(raw, entry["dataset"]) / "refinement.json")["budgets"]
        actual = {(r["study"], r["budget"], identity(r["options"])) for r in rows}
        expected = {(s, k, identity(o)) for s, k, o in points(config, len(np.load(
            source["banks"]["fit"]["x"]["path"], mmap_mode="r"))) + points(config, 0, extra)}
        if actual != expected:
            raise ValueError(f"Incomplete validation sweep: {entry['id']} ({len(actual)}/{len(expected)})")
        locks[entry["id"]] = {p.name: digest(p) for p in sorted(model_location(raw, entry).glob("*.fit.json"))}
    from .batchtopk_report import validation_choices
    selections = (select or validation_choices)(raw, config)
    candidate = dict(config=digest(raw / "config.yaml"), manifests=manifests, refinements=refinements,
                     validation_records=locks, selections=selections)
    path = raw / "test-lock.json"
    if path.exists() and read_json(path) != candidate:
        raise ValueError("TEST lock differs from existing experiment")
    save_json(path, candidate)


def check_lock(raw, dataset):
    sealed = read_json(raw / "test-lock.json")
    if (digest(raw / "config.yaml") != sealed["config"]
            or digest(dataset_dir(raw, dataset) / "source.json") != sealed["manifests"][dataset]
            or digest(dataset_dir(raw, dataset) / "refinement.json") != sealed["refinements"][dataset]):
        raise ValueError("Frozen TEST lock identity changed")
    return sealed


def prepare_test(raw, dataset):
    check_lock(raw, dataset)
    directory = dataset_dir(raw, dataset)
    if (directory / "test.json").exists():
        return
    source = source_for(raw, dataset)
    for role, x, y, labels in teacher_bank(dataset, source["teacher"], "test"):
        save_json(directory / "test.json", write_bank(directory, role, x, y, labels))


def test_stage(raw, index, *, entry=None):
    entry = entry or entries_for(raw)[index]
    dataset = entry["dataset"]
    sealed = check_lock(raw, dataset)
    source = source_for(raw, dataset)
    folder = model_location(raw, entry)
    with lock(folder / ".test.lock"):
        test = feature_bank(raw, source, entry, "test")
        for name, checksum in sealed["validation_records"][entry["id"]].items():
            row = read_json(verified_file(folder / name, checksum))
            record = folder / name.replace(".fit.json", ".test.json")
            if record.exists():
                continue
            model = joblib.load(verified_file(row["artifact"], row["artifact_sha256"]))
            values = measurements(model, *test, source["scaler"], source["fit_mean"])
            save_json(record, dict(test=values, test_job=os.environ.get("SLURM_JOB_ID"), fit_record_sha256=checksum))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "base", "refinement", "extra", "seal", "prepare-test", "test", "report"))
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    index = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    raw = args.raw
    config = plan_for(raw)
    if args.stage == "pilot":
        pilot(raw, DATASETS[index], config)
    elif args.stage in ("base", "extra"):
        fit_stage(raw, config, index, args.stage)
    elif args.stage == "refinement":
        refinement(raw, config)
    elif args.stage == "seal":
        seal(raw, config)
    elif args.stage == "prepare-test":
        prepare_test(raw, DATASETS[index])
    elif args.stage == "test":
        test_stage(raw, index)
    else:
        from .batchtopk_report import publish
        publish(raw, config)


if __name__ == "__main__":
    main()
