"""Native vector CART and bounded forest prefixes with one common feature bank."""

import copy
import io
import os
import resource
import time

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from ..artifacts import atomic, digest, read_json, save_json
from ..run import lock
from . import batchtopk_sources as src
from . import batchtopk_study as study
from .site_sources import check_cache, freeze, require
from .vector_sources import AV, folder, source


def bank(raw, e, role, create=False):
    info, ident = source(raw, e)
    require(ident.items() <= e.items(), "Changed dictionary input contract")
    records = (read_json(folder(raw, e) / "test.json") if role == "test" else info["banks"][role])[e["site"]]
    if e["objective"] == "raw":
        x, y, t = study.read_bank(records)
        return np.asfortranarray(x), y, t
    directory = raw / "features" / e["id"]
    if create:
        # Use the existing cache builder without assuming one teacher per dataset.
        descriptor = {
            "dataset": e["dataset"],
            "teacher": {"preprocessing": e["development"]},
            "banks": {role: records},
        }
        if role != "test":
            study.feature_bank(raw, descriptor, e, role)
        else:
            from .cache import cached_features

            x, _, _ = study.read_bank(records)
            cached_features(
                directory / "test.npy",
                src.checked_encoder(e),
                x,
                {
                    "site": e["site"],
                    "entry_sha256": study.identity(e),
                    "split": role,
                    "split_sha256": records["x"]["sha256"],
                    "preprocessing": e["development"],
                    "encoder_sha256": e["encoder_sha256"],
                    "checkpoint_sha256": e["checkpoint_sha256"],
                },
            )
    check_cache(raw, e, role, records, src.checked_encoder(e))
    _, y, t = study.read_bank(records)
    return np.load(directory / f"{role}.npy", mmap_mode="r"), y, t


def scores(pred, y, t, scaler):
    metrics = study.quality_metrics(pred, y, t, scaler)
    if t.ndim == 2:
        active = t != 0
        metrics["active_function_mse"] = (
            float(np.mean((pred[active] - t[active]) ** 2)) if active.any() else None
        )
    return metrics


def prefix_model(model, n):
    require(1 <= n <= len(model.estimators_), "Invalid prefix")
    prefix = copy.copy(model)
    prefix.estimators_ = model.estimators_[:n]
    prefix.n_estimators = n
    return prefix


def measured(model, inputs, info, counts=(1,)):
    x, y, t = inputs
    if model is None:
        pred = np.broadcast_to(info["fit_mean"], y.shape)
        yield (
            1,
            {
                "nodes": 1,
                "leaves": 1,
                "depth": 0,
                "comparisons_mean": 0.0,
                "comparisons_p95": 0.0,
                "leaf_parameters": y.shape[1],
            }
            | scores(pred, y, t, info["scaler"]),
        )
        return
    forest = isinstance(model, RandomForestRegressor)
    trees = model.estimators_ if forest else [model]
    require(counts[-1] == len(trees), "Missing trees")
    total = np.zeros_like(y, dtype=np.float64)
    length = np.zeros(len(y), dtype=np.int32)
    nodes = leaves = 0
    for n, tree in enumerate(trees, 1):
        idx = tree.apply(x)
        total += tree.tree_.value[idx, :, 0]
        length += tree.tree_.compute_node_depths()[idx] - 1
        nodes += int(tree.tree_.node_count)
        leaves += int(tree.get_n_leaves())
        if n in counts:
            require(nodes == 2 * leaves - n, "Nonbinary tree")
            yield (
                n,
                {
                    "nodes": nodes,
                    "leaves": leaves,
                    "leaf_parameters": leaves * y.shape[1],
                    "depth": None if forest else int(tree.get_depth()),
                    "comparisons_mean": float(length.mean()),
                    "comparisons_p95": float(np.quantile(length, 0.95)),
                }
                | scores(total / n, y, t, info["scaler"]),
            )


def forest_options(plan, cap):
    f = plan["forest"]
    return f | {"max_leaf_nodes": cap, "n_estimators": max(f["n_estimators"]), "n_jobs": 1}


def fit_forest(path, options, x, y, seed, binding):
    """Warm-start the same estimator sequence after each durable block."""
    manifest = path.with_suffix(".json")
    if manifest.exists():
        saved = read_json(manifest)
        require(saved["binding"] == binding, "Stale forest")
        model = joblib.load(src.verified_file(path.parent / saved["file"], saved["sha256"]))
    else:
        model = RandomForestRegressor(**options, random_state=seed, warm_start=True)
    size = len(getattr(model, "estimators_", []))
    while size < options["n_estimators"]:
        size = min(size + 8, options["n_estimators"])
        model.set_params(n_estimators=size).fit(x, y)
        target = path if size == options["n_estimators"] else path.with_suffix(f".{size}.part")
        atomic(target, lambda tmp: joblib.dump(model, tmp))
        save_json(manifest, {"binding": binding, "file": target.name, "sha256": digest(target)})
        print(path.name, size, flush=True)
    return model


@torch.no_grad()
def parity(raw, e, info, model, x, role, counts):
    if model is None:
        return
    records = info["banks"][role] if role != "test" else read_json(folder(raw, e) / "test.json")
    original = study.read_bank(records["x"])[0]
    inputs = torch.from_numpy(original[:2048].copy())
    if e["site"] == "h1":
        prefix = torch.load(
            src.verified_file(info["prefix"], info["prefix_sha256"]), map_location="cpu", weights_only=False
        )
        inputs = prefix(inputs).relu()
    if e["objective"] != "raw":
        inputs = src.checked_encoder(e)(inputs)
    np.testing.assert_allclose(inputs.numpy(), x[: len(inputs)], rtol=2e-5, atol=2e-6)
    for n in counts:
        deployed = prefix_model(model, n) if isinstance(model, RandomForestRegressor) else model
        np.testing.assert_allclose(
            deployed.predict(inputs.numpy()), deployed.predict(x[: len(inputs)]), rtol=1e-6, atol=1e-6
        )


def points(raw, plan, e, stage):
    if stage == "forest":
        return [("forest", k, forest_options(plan, k)) for k in plan["forest"]["max_leaf_nodes"]]
    if stage == "extra":
        return study.points(plan, 0, read_json(raw / "refinement.json")[e["dataset"]])
    return study.points(plan, 100000)


def names(raw, e, point):
    sweep, cap, opts = point
    directory = study.model_location(raw, e)
    key = study.identity([sweep, cap, opts])[:24]
    return directory, directory / f"{key}.fit.json"


def fit(raw, plan, e, stage, cap=None):
    info, _ = source(raw, e)
    fit = bank(raw, e, "fit")
    val = bank(raw, e, "validation")
    x, y, _ = fit
    desc = {"banks": {"fit": info["banks"]["fit"][e["site"]]}, "scaler": info["scaler"]}
    forest = stage == "forest"
    for point in points(raw, plan, e, stage):
        sweep, k, opts = point
        if cap is not None and cap != k:
            continue
        directory, record = names(raw, e, point)
        directory.mkdir(parents=True, exist_ok=True)
        binding = study.model_identity(e, desc, opts, sweep)
        with lock(directory / f".{record.stem}.lock"):
            if record.exists():
                old = read_json(record)
                require(old["binding"] == binding, "Invalid resumed fit")
                src.verified_file(old["artifact"], old["artifact_sha256"])
                continue
            counts = plan["forest"]["n_estimators"] if forest else [1]
            if forest:
                path = directory / f"forest-{k}.joblib"
                model = fit_forest(path, opts, x, y, e["tree_seed"], binding)
            else:
                model, path, _ = study.cached_fit(directory, e, desc, x, y, sweep, opts)
            saved = joblib.load(path)
            if model is not None:
                np.testing.assert_array_equal(model.predict(val[0][:32]), saved.predict(val[0][:32]))
            if forest or (sweep == "depth" and k == 8):
                parity(raw, e, info, saved, val[0], "validation", counts)
            rows = {}
            for split, inputs in (("fit", fit), ("validation", val)):
                rows[split] = dict(measured(saved, inputs, info, counts))
            sizes = {}
            for n in counts:
                if forest and n != counts[-1]:
                    stream = io.BytesIO()
                    joblib.dump(prefix_model(saved, n), stream)
                    sizes[n] = stream.tell()
                else:
                    sizes[n] = path.stat().st_size
            save_json(
                record,
                dict(
                    binding=binding,
                    study=sweep,
                    budget=k,
                    options=opts,
                    job=os.environ.get("SLURM_JOB_ID"),
                    artifact=str(path),
                    artifact_sha256=digest(path),
                    sizes=sizes,
                    **rows,
                ),
            )
    print(stage, e["id"], cap, "complete", flush=True)


def profile(raw, plan, e, cap):
    x, y, _ = bank(raw, e, "fit")
    opts = forest_options(plan, cap) | {"n_estimators": 2}
    start = time.monotonic()
    model = RandomForestRegressor(**opts, random_state=e["tree_seed"]).fit(x, y)
    sec = time.monotonic() - start
    out = {
        "entry": e["id"],
        "options": opts,
        "rows": len(x),
        "seconds": sec,
        "estimated_128_seconds": sec * 64,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "job": os.environ["SLURM_JOB_ID"],
    }
    require(model.predict(x[:5]).shape == (5, 64), "Non-vector forest")
    save_json(raw / f"profile-{e['id']}-{cap}.json", out)
    print(out, flush=True)


def validate(raw, plan, e):
    info, _ = source(raw, e)
    desc = {"banks": {"fit": info["banks"]["fit"][e["site"]]}}
    result = {}
    checked = set()
    for stage in ["base", "extra"] + (["forest"] if e["dataset"] == AV else []):
        for point in points(raw, plan, e, stage):
            _, path = names(raw, e, point)
            row = read_json(path)
            sweep, _k, opts = point
            require(
                row["binding"] == study.model_identity(e, desc, opts, sweep)
                and (row["study"], row["budget"], row["options"]) == point,
                "Invalid tree binding",
            )
            counts = plan["forest"]["n_estimators"] if sweep == "forest" else [1]
            require(
                all(sorted(map(int, row[role])) == counts for role in ("fit", "validation", "sizes")),
                "Missing prefix",
            )
            if row["artifact_sha256"] not in checked:
                src.verified_file(row["artifact"], row["artifact_sha256"])
                checked.add(row["artifact_sha256"])
            result[path.name] = digest(path)
    for role in ("fit", "validation"):
        bank(raw, e, role)
    freeze(study.model_location(raw, e) / "checked.json", result)


def test(raw, e, verified):
    info, _ = source(raw, e)
    directory = study.model_location(raw, e)
    inputs = bank(raw, e, "test", True)
    outputs = {}
    for name, checksum in verified.items():
        record = read_json(src.verified_file(directory / name, checksum))
        model = joblib.load(src.verified_file(record["artifact"], record["artifact_sha256"]))
        counts = sorted(map(int, record["sizes"]))
        outputs[name] = dict(measured(model, inputs, info, counts))
    freeze(directory / "test.json", {"validation": study.identity(verified), "scores": outputs})
