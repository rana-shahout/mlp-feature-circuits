"""Single-threaded readouts with explicit shape and aggregation contracts."""

import io
import os
import time
import resource
from statistics import mean

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

from ..artifacts import atomic, digest, read_json, save_json
from ..cart.batchtopk_study import verified_file, quality_metrics
from ..cart.site_sources import require

BAGS = (RandomForestRegressor, ExtraTreesRegressor)
CLASSES = dict(
    ridge=Ridge,
    forest=RandomForestRegressor,
    extra=ExtraTreesRegressor,
    cart=DecisionTreeRegressor,
    centered=DecisionTreeRegressor,
    classifier=DecisionTreeClassifier,
)


def train(family, options, seed, x, y):
    x = np.asfortranarray(x, dtype="f")
    if family == "coordinate":
        opts = options.copy()
        cap, extra = divmod(opts.pop("total_leaves"), y.shape[1])
        require(cap >= 2, "insufficient total leaves")
        return [
            DecisionTreeRegressor(random_state=seed, max_leaf_nodes=cap + int(j < extra), **opts).fit(x, col)
            for j, col in enumerate(y.T)
        ]
    if family == "centered":
        y = y - y.mean(1, keepdims=True)
    if family == "classifier":
        y = y.argmax(1)
    elif family == "ridge":
        x, y = x.astype("d"), y.astype("d")
    elif y.shape[1] == 1:
        y = y.ravel()
    parallel = dict(n_jobs=1) if family in ("forest", "extra") else {}
    return CLASSES[family](**options, random_state=seed, **parallel).fit(x, y)


def checkpoint(path, binding, x, y):
    meta = path.with_suffix(".json")
    if meta.exists():
        record = read_json(meta)
        require(record["binding"] == binding, "stale source or configuration")
        return joblib.load(verified_file(path, record["sha256"])), record
    start = time.monotonic()
    model = train(binding["family"], binding["options"], binding["seed"], x, y)
    elapsed = time.monotonic() - start
    atomic(path, lambda tmp: joblib.dump(model, tmp, compress=0, protocol=5))
    restored = joblib.load(path)
    np.testing.assert_array_equal(predict(model, x[:256]), predict(restored, x[:256]))
    params = (
        [m.get_params(deep=False) for m in model] if isinstance(model, list) else model.get_params(deep=False)
    )
    record = dict(
        binding=binding,
        resolved=params,
        sha256=digest(path),
        path=str(path),
        seconds=elapsed,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        job=os.getenv("SLURM_JOB_ID"),
    )
    save_json(meta, record)
    return restored, record


def predict(model, x):
    if isinstance(model, list):
        return np.column_stack([m.predict(x) for m in model])
    return model.predict(x).reshape(len(x), -1)


def structure(model):
    if isinstance(model, Ridge):
        return []
    if isinstance(model, list):
        return model
    return model.estimators_ if isinstance(model, BAGS) else [model]


def cost(model):
    trees = structure(model)
    nodes = sum(t.tree_.node_count for t in trees)
    leaves = sum(int(t.get_n_leaves()) for t in trees)
    require(nodes == 2 * leaves - len(trees), "nonbinary")
    depths = [int(t.get_depth()) for t in trees]
    stream = io.BytesIO()
    joblib.dump(model, stream, compress=0, protocol=5)
    size = sum(t.tree_.__getstate__()["nodes"].nbytes + t.tree_.value.nbytes for t in trees)
    if isinstance(model, DecisionTreeClassifier):
        size += model.classes_.nbytes
    if not trees:
        size = model.coef_.nbytes + np.asarray(model.intercept_).nbytes
    return dict(
        nodes=nodes,
        leaves=leaves,
        depth=max(depths, default=0),
        depths=depths,
        leaf_parameters=sum(int(t.get_n_leaves()) * int(np.prod(t.tree_.value.shape[1:])) for t in trees),
        array_bytes=size,
        model_bytes=stream.tell(),
        readout_macs=0 if trees else model.coef_.size,
    )


def measure(model, inputs, scale, mode="full"):
    x, y, t = inputs
    p = predict(model, x)
    require(
        p.shape == ((len(y), 1) if mode == "classifier" else y.shape) and np.isfinite(p).all(),
        "prediction shape",
    )
    length = np.zeros(len(x), dtype="i")
    manual = np.zeros_like(p, dtype="d")
    trees = structure(model)
    if not trees:
        manual = x @ model.coef_.reshape(p.shape[1], -1).T + model.intercept_
    for j, tree in enumerate(trees):
        idx = tree.apply(x)
        length += tree.tree_.compute_node_depths()[idx] - 1
        v = tree.tree_.value[idx]
        if mode == "classifier":
            manual[:, 0] = tree.classes_[v[:, 0].argmax(1)]
        elif isinstance(model, list):
            manual[:, j] = v[:, 0, 0]
        else:
            manual += v[:, :, 0]
    if isinstance(model, BAGS):
        manual /= len(trees)
    np.testing.assert_allclose(p, manual, atol=1e-9, rtol=1e-9)
    out = dict(comparisons_mean=float(length.mean()), comparisons_p95=float(np.quantile(length, 0.95)))
    if mode == "classifier":
        return out | dict(
            accuracy=float((p[:, 0] == t).mean()), agreement=float((p[:, 0] == y.argmax(1)).mean())
        )
    if mode == "centered":
        y = y - y.mean(1, keepdims=True)
        metrics = quality_metrics(p, y, t, dict(teacher=scale["centered"]))
        for k in ["mse", "nmse"]:
            metrics["centered_" + k] = metrics.pop(k)
        return out | metrics
    if t.ndim == 2 and np.any(t):
        active = t != 0
        out["active_function_mse"] = float(np.square(p[active] - t[active]).mean())
    return out | quality_metrics(p, y, t, scale)


def choose(rows, n):
    groups = {}
    for row in rows:
        if row["split"] == "validation":
            groups.setdefault(row["config"], []).append(row)
    ranks = {}
    for key, group in groups.items():
        require(sorted(r["replica"] for r in group) == list(range(n)), "incomplete pairing")
        ranks[key] = {
            k: mean(r[k] for r in group)
            for k in ("nmse", "accuracy", "agreement", "array_bytes", "nodes")
            if k in group[0]
        }
    objectives = ["nmse"] + (["accuracy", "agreement"] if "accuracy" in next(iter(ranks.values())) else [])
    return {
        k: min(
            ranks,
            key=lambda c: (
                (1 if k == "nmse" else -1) * ranks[c][k],
                ranks[c]["array_bytes"],
                ranks[c]["nodes"],
                c,
            ),
        )
        for k in objectives
    }


def finalists(rows):
    val = [r for r in rows if r["split"] == "validation"]
    key = lambda r: (r["array_bytes"], r["nodes"], r["config"])
    result = [min(val, key=key)["config"], choose(val, 1)["nmse"]]
    for target in (0.1, 0.01):
        remaining = [r for r in val if r["config"] not in result]
        if remaining:
            result.append(min(remaining, key=lambda r: (abs(r["nmse"] - target), key(r)))["config"])
    return list(dict.fromkeys(result))
