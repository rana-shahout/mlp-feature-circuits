"""Phase 1.6. Read only Phase 1.5 inputs and fit joint or coordinate-wise regressors."""
import os
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from ..artifacts import atomic, digest, read_json, save_json
from ..dictionary.checkpoints import load_encoder
from ..minimal_cart import CFG, encode, metrics
from ..minimal_cart.worker import checked, count, manifest, methods, timed
from ..minimal_teachers.data import bits, require, split
from ..minimal_teachers.learn import restore
from ..training import predictions

ROOT = Path(__file__).resolve().parents[4]
PLAN = ROOT / "configs/framework/minimal-teachers-ensembles-v1.yaml"
CONFIG = yaml.safe_load(PLAN.read_text())
CAPS = tuple(CONFIG["caps"])
FOREST = CONFIG["forest"]
FAMILIES = ("rf", "extra", "separate")


def allocation(family, cap, outputs):
    """Return tree count and equal per-tree leaf limit. Leave any remainder unused."""
    if family not in FAMILIES or outputs < 1 or cap < 1:
        raise ValueError("Invalid family, output dimension or leaf cap")
    n = outputs if family == "separate" else FOREST["n_estimators"]
    return n, cap // n


def fit_model(family, cap, seed, z, y):
    """Fit on [FIT rows, feature width] and [FIT rows, teacher output width]."""
    n, limit = allocation(family, cap, y.shape[1])
    if limit < 2:
        return None
    options = dict(max_leaf_nodes=limit, criterion="squared_error", random_state=seed)
    if family == "separate":
        model = MultiOutputRegressor(DecisionTreeRegressor(
            max_features=CONFIG["separate"]["max_features"], **options), n_jobs=1)
    else:
        cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
        model = cls(n_estimators=n, max_features=FOREST["max_features"],
                    bootstrap=FOREST[f"{family}_bootstrap"],
                    n_jobs=1, **options)
    return model.fit(z, y)


def path_counts(model, z):
    """Count all internal visits and union the (sample, feature) pairs across trees."""
    decisions = np.zeros(len(z), dtype=np.int64)
    distinct = np.zeros_like(decisions)
    for start in range(0, len(z), 2048):
        block = slice(start, start + 2048)
        visits = []
        for estimator in model.estimators_:
            path = estimator.decision_path(z[block]).tocoo()
            features = estimator.tree_.feature[path.col]
            keep = features >= 0
            decisions[block] += np.diff(path.tocsr().indptr) - 1
            visits.append(path.row[keep].astype(np.int64) * z.shape[1] + features[keep])
        pairs = np.unique(np.concatenate(visits))
        distinct[block] = np.bincount(pairs // z.shape[1], minlength=len(z[block]))
    return decisions, distinct


def measure(model, path, features, v, zv, enc_bytes):
    atomic(path, lambda p: p.write_bytes(pickle.dumps(model, protocol=5)))
    size = path.stat().st_size
    trees = model.estimators_
    nodes = sum(int(t.tree_.node_count) for t in trees)
    leaves = sum(int(t.get_n_leaves()) for t in trees)
    decisions, distinct = path_counts(model, zv)
    require(nodes == 2 * leaves - len(trees) and np.all(distinct <= decisions),
            "Invalid forest structure or traversal")
    a = v[:256]
    np.testing.assert_array_equal(model.predict(features(a)), model.predict(zv[:256]))
    return dict(model=str(path), model_sha256=digest(path), tree_bytes=size,
                total_bytes=size + enc_bytes, depth=max(int(t.get_depth()) for t in trees),
                leaves=leaves, nodes=nodes, internal=nodes - leaves,
                decisions=float(decisions.mean()), decisions_p95=float(np.percentile(decisions, 95)),
                distinct=float(distinct.mean()), distinct_p95=float(np.percentile(distinct, 95)),
                cached_us=timed(lambda: model.predict(zv[:256])),
                full_us=timed(lambda: model.predict(features(a))))


def evaluate_method(out, source, method, base, meta, x, fy, v, truth, y, t, ref):
    info_path = source / f"{method}.json"
    info = read_json(info_path)
    task, rep = base["task"], base["replica"]
    require(info["task"] == task and info["replica"] == rep and info["method"] == method
            and info["teacher"] == base["teacher_sha256"] and info["site"] == "x"
            and info["seed"] == CFG["dictionary_seeds"][rep]
            and info["manifest"] == CFG["manifest_sha256"], "Feature pairing changed")
    enc = load_encoder(checked(info["encoder"])) if "encoder" in info else None
    require((enc is None) == (method in ("raw", "oracle")), "Unexpected feature source")
    if method == "oracle":
        clauses = meta["data"]["formulas"][meta["tasks"][task][0]]["clauses"]
        enc_bytes = len(pickle.dumps(clauses, protocol=5))

        def features(a):
            return bits(a.numpy(), clauses).astype("f")
    else:
        enc_bytes = 4 * (count(enc) + x.shape[1] + 1) if enc else 0

        def features(a):
            return encode(a, enc)

    z, zv = features(x), features(v)
    common = base | dict(method=method, feature_sha256=digest(info_path),
                         encoder_sha256=info.get("encoder", {}).get("sha256"),
                         encoder_params=count(enc), encoder_bytes=enc_bytes,
                         encoder_macs=z.shape[1] * x.shape[1] if enc else 0,
                         width=z.shape[1], requested=info.get("requested"),
                         activity=float(np.count_nonzero(zv) / len(v)),
                         dead_fraction=float((~z.any(0)).mean()))
    parent = read_json(source / f"{method}-leaves-16.json")
    require(all(parent[k] == common[k] for k in ("seed", "feature_sha256", "encoder_sha256",
                                                "width", "activity", "dead_fraction")),
            "Phase 1.5 feature drift")
    out.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        for cap in CAPS:
            n, limit = allocation(family, cap, y.shape[1])
            identity = common | dict(route=family, family=family, sweep="leaves", cap=cap,
                                     budget=cap, trees=n, per_tree=limit, feasible=limit >= 2)
            done = out / f"{family}-{cap}.json"
            path = done.with_suffix(".pkl")
            if done.exists():
                prior = read_json(done)
                require(all(prior[k] == val for k, val in identity.items()), "Stale cell")
                if prior["feasible"]:
                    require(prior["model"] == str(path) and digest(path) == prior["model_sha256"],
                            "Changed fitted model")
                continue
            row = identity | dict(host=platform.node(), job=os.getenv("SLURM_JOB_ID"))
            if limit >= 2:
                start = time.perf_counter()
                model = fit_model(family, cap, base["seed"], z, y.numpy())
                row.update(fit_seconds=time.perf_counter() - start, teacher_us=ref)
                row.update(metrics(model.predict(zv), t, truth, y, fy))
                row.update(measure(model, path, features, v, zv, enc_bytes))
                require(len(model.estimators_) == n and row["leaves"] <= cap, "Exceeded cap")
            save_json(done, row)
            print(task, rep, method, family, cap, row.get("fit_seconds", "infeasible"), flush=True)


@torch.no_grad()
def run(raw: Path, index: int):
    """Execute a single paired teacher replica. Caller holds its exclusive writer lock."""
    raw = Path(raw).resolve()
    parent = Path(read_json(raw / "manifest.json")["parent"])
    require(parent.is_absolute() and 0 <= index < 40, "Invalid shard or source")
    require(digest(raw / "config.yaml") == digest(PLAN) and parent.name == CONFIG["parent"],
            "Wrong configuration or parent")
    require(CONFIG["tasks"] == CFG["tasks"] and CONFIG["dictionary_seeds"] == CFG["dictionary_seeds"]
            and CONFIG["manifest_sha256"] == CFG["manifest_sha256"], "Mismatched source")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        meta = manifest(parent)
        i, rep = divmod(index, 5)
        task = CFG["tasks"][i]
        cohort = meta["cohorts"][task]
        rec = cohort["selected"]["models"][rep]
        require(rec["identity"]["seed"] == CONFIG["seeds"][rep], "Seed drift")
        teacher = restore(rec)
        x, fy, _ = split(meta, task, "FIT")
        v, truth, _ = split(meta, task, "STUDENT_VAL")
        y, t = predictions(teacher, x), predictions(teacher, v)
        require(len(v) >= 256 and y.ndim == 2 and t.shape == (len(v), y.shape[1]),
                "Unexpected evaluation shapes")
        base = dict(task=task, replica=rep, qualified=cohort["qualified"], split="STUDENT_VAL",
                    seed=rec["identity"]["seed"], teacher_sha256=rec["sha256"],
                    teacher_params=rec["params"], teacher_bytes=4 * rec["params"],
                    teacher_macs=rec["macs"])
        a = v[:256]
        ref = timed(lambda: teacher(a))
        for method in methods(task):
            evaluate_method(raw / str(index) / method, parent / task / str(rep), method,
                            base, meta, x, fy, v, truth, y, t, ref)
