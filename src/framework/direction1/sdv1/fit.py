"""SDV1 CPU binary verification on eligible transformer proposals.

A checkpoint consumes [candidate encoding, confidence, entropy, margin, step]
and optionally a direct state. The only supervision is the hard greedy match.
The layer screen and all optimization choices use FIT and TUNE exclusively.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
import torch
from torch import nn

DEV = 73100
SEEDS = (73101, 73103, 73109, 73121, 73127)
REPS = ("COMMON", "FINAL", "L13", "BEST", "H", "U")
BASIC = ("ALWAYS", "CONFIDENCE")
FIELDS = ("candidate", "confidence", "entropy", "margin", "step")
VOCAB = 49152
EMBED = 32
COMMON = EMBED + 4
CANDIDATES = np.random.default_rng(DEV).standard_normal((VOCAB, EMBED), dtype=np.float32)
CANDIDATES.setflags(write=False)


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _settings(smoke):
    return dict(smoke=smoke, dev=DEV, seeds=list(SEEDS[:1] if smoke else SEEDS),
                C=[.001] if smoke else [.0001, .001, .01, .1, 1.],
                lrs=[.003] if smoke else [.00075, .003], epochs=2 if smoke else 20,
                cart_leaves=32, min_leaf=8, batch=512, patience=4, decay=.01,
                scale_floor=1.e-5, max_iter=1000, tol=1.e-6, candidate_sha256=_hash(CANDIDATES),
                candidate_dim=EMBED, widths=[16, 64], retention=.95,
                implementation=_digest(Path(__file__)))


def _validate(rows):
    n = len(rows["candidate"])
    ids = rows["candidate"]
    _check(n > 0 and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < VOCAB, "Candidate")
    _check(all(rows[k].shape == (n,) and np.isfinite(rows[k]).all() for k in FIELDS),
           "Invalid proposal fields")
    _check(np.isin(rows["step"], (1, 2, 3, 4)).all(), "Invalid draft step")
    _check(((rows["confidence"] >= 0) & (rows["confidence"] <= 1)).all(), "Confidence")
    _check((rows["entropy"] >= 0).all() and (rows["margin"] >= 0).all() and
           (rows["margin"] <= rows["confidence"]).all(), "Invalid probability summary")
    if "eligible" in rows:
        _check(rows["eligible"].shape == (n,) and (rows["eligible"] == 1).all(), "Masked proposal")
    for k, shape in (("h", (n, 30, 576)), ("u", (n, 30, 576)), ("final", (n, 576))):
        _check(rows[k].shape == shape and np.isfinite(rows[k]).all(), k)
    return n


def _labels(rows):
    n = _validate(rows)
    y = rows["y"]
    _check(y.shape == (n,) and np.isin(y, (0, 1)).all() and 0 < y.sum() < n, "Missing class")
    _check(rows["doc"].shape == rows["round"].shape == (n,), "Missing round identity")
    _check(len(set(zip(rows["doc"], rows["round"], rows["step"]))) == n, "Duplicate proposal")
    return y.astype(bool)


def design(rows, rep, layer=None):
    """Only explicit, pre-verification inputs are accessible to each arm."""
    ids = rows["candidate"]
    common = np.column_stack([CANDIDATES[ids], *(rows[k] for k in FIELDS[1:])]).astype(np.float32)
    if rep == "COMMON":
        return common
    if rep == "FINAL":
        x = rows["final"]
    elif rep in ("L13", "BEST", "SCREEN"):
        index = 13 if rep == "L13" else layer
        _check(index is not None and 0 <= index < 30, "Layer")
        x = rows["h"][:, index]
    elif rep in ("H", "U"):
        x = rows[rep.lower()].reshape(len(ids), 30 * 576)
    else:
        raise ValueError(rep)
    return np.concatenate([common, x], axis=1, dtype=np.float32)


def _standard(x, mean, scale):
    x -= mean
    x /= scale
    _check(np.isfinite(x).all(), "Bad normalization")
    return x


def cutoff(scores, y):
    """Highest feasible cutoff including ties. Drop at most floor(n_pos/20) positives."""
    _check(scores.shape == y.shape and scores.ndim == 1 and np.isfinite(scores).all(),
           "Invalid cutoff data")
    selected = scores[y.astype(bool)]
    _check(len(selected) > 0, "No positives")
    k = len(selected) // 20
    return float(np.partition(selected, k)[k])


def _diagnostics(p, y):
    _check(p.shape == y.shape and np.all((p >= 0) & (p <= 1)), "Probability bounds")
    threshold = cutoff(p, y)
    passed = p >= threshold
    q = np.clip(p.astype(np.float64), 1.e-12, 1 - 1.e-12)
    bins = np.minimum(9, (p * 10).astype(int))
    return dict(threshold=threshold, tune_retention=float(passed[y].mean()),
                tune_filtered=100 * float((~passed & ~y).mean()),
                tune_bce=float(-np.where(y, np.log(q), np.log1p(-q)).mean()),
                tune_brier=float(np.mean((q-y)**2)),
                tune_ece=float(np.abs(np.bincount(bins, weights=q-y)).sum() / len(y)))


def _logistic(x, y, tx, ty, config):
    trials = []
    best = None
    # All candidates share the same double precision design and FIT-only standardization.
    x = np.asarray(x, dtype=np.float64, order="C")
    for c in config["C"]:
        model = LogisticRegression(C=c, solver="lbfgs", fit_intercept=True,
                                   max_iter=config["max_iter"], tol=config["tol"])
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y)
        steps = int(model.n_iter_[0])
        ok = steps < config["max_iter"] and not any(
            issubclass(w.category, ConvergenceWarning) for w in messages)
        train = float(np.logaddexp(0., np.where(y, -1., 1.) * model.decision_function(x)).mean())
        tune = float(np.logaddexp(0., np.where(ty, -1., 1.) * model.decision_function(tx)).mean())
        _check(math.isfinite(train + tune), "Nonfinite logistic loss")
        trial = dict(C=c, train=train, tune=tune, steps=steps, converged=ok)
        trials.append(trial)
        rank = (not ok, tune, c)
        if best is None or rank < best:
            best, chosen, winner = rank, trial, model
    state = dict(weight=winner.coef_[0], bias=winner.intercept_)
    meta = dict(params=x.shape[1] + 1, history=trials, **chosen)
    return meta, state, winner.predict_proba(tx)[:, 1]


def _cart(x, y, tx, config):
    model = DecisionTreeClassifier(criterion="gini", splitter="best", random_state=0,
                                   min_samples_leaf=config["min_leaf"],
                                   max_leaf_nodes=config["cart_leaves"]).fit(x, y)
    tree = model.tree_
    counts = tree.value[:, 0]
    state = dict(feature=tree.feature, threshold=tree.threshold,
                 left=tree.children_left, right=tree.children_right,
                 prob=counts[:, 1] / counts.sum(1))
    # CART stores one numeric threshold per split and one posterior per leaf.
    meta = dict(params=int(tree.node_count), nodes=int(tree.node_count), depth=int(tree.max_depth),
                leaves=int(tree.n_leaves), splits=int(tree.node_count-tree.n_leaves), converged=True)
    return meta, state, model.predict_proba(tx)[:, 1]


def _mlp(x, y, tx, ty, size, seed, config):
    x, tx = torch.from_numpy(x), torch.from_numpy(tx)
    y, ty = torch.from_numpy(y).float(), torch.from_numpy(ty).float()
    d = x.shape[1]
    bce = nn.functional.binary_cross_entropy_with_logits
    trials = []
    best = math.inf
    for base in config["lrs"]:
        lr = base * min(1., math.sqrt(612 / d))
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(d, size), nn.ReLU(), nn.Linear(size, 1))
        rng = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=config["decay"])
        curve = []
        selected = 0
        local = math.inf
        for epoch in range(1, config["epochs"]+1):
            total = 0.
            for idx in torch.randperm(len(y), generator=rng).split(config["batch"]):
                optimizer.zero_grad(set_to_none=True)
                loss = bce(net(x.index_select(0, idx)).flatten(), y[idx])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            with torch.no_grad():
                logits = net(tx).flatten()
                tune = bce(logits, ty).item()
            _check(math.isfinite(total+tune), "Nonfinite MLP loss")
            curve.append(dict(epoch=epoch, train=total/len(y), tune=tune))
            if tune < local:
                selected, local = epoch, tune
            if tune < best:
                best, winner = tune, len(trials)
                state = {k:v.detach().clone().numpy() for k,v in net.state_dict().items()}
                scores = logits.sigmoid().numpy()
            if epoch - selected >= config["patience"]:
                break
        plateau = len(curve) > 4 and curve[-1]["tune"] >= .99 * curve[-5]["tune"]
        chosen = curve[selected-1]
        overfit = any(r["train"] < chosen["train"] and r["tune"] > 1.01 * local
                      for r in curve[selected:])
        trials.append(dict(lr=lr, epoch=selected, tune=local, train=chosen["train"],
                           converged=len(curve)-selected >= config["patience"] or plateau,
                           overfit=overfit, curve=curve))
    with torch.no_grad():
        net.load_state_dict({k:torch.from_numpy(a) for k,a in state.items()})
        active = net[:2](tx)>0
    meta = dict(params=sum(v.size for v in state.values()), history=trials,
                mean_active=float(active.float().sum(1).mean()), dead=int((~active.any(0)).sum()),
                **{k:v for k,v in trials[winner].items() if k != "curve"})
    return meta, state, scores


def _score(state, family, x):
    if family == "logistic":
        return expit(x @ state["weight"] + state["bias"])
    if family == "cart":
        node = np.zeros(len(x), dtype=np.intp)
        for _ in range(len(state["feature"])):
            ix = np.flatnonzero(state["left"][node] >= 0)
            if not len(ix):
                return state["prob"][node]
            current = node[ix]
            left = x[ix, state["feature"][current]] <= state["threshold"][current]
            node[ix] = np.where(left, state["left"][current], state["right"][current])
        raise ValueError("Cyclic tree")
    if family != "mlp":
        raise ValueError(family)
    with torch.no_grad():
        h = torch.from_numpy(x)
        for prefix in ("0", "2"):
            h = nn.functional.linear(h, torch.from_numpy(state[prefix+".weight"]),
                                     torch.from_numpy(state[prefix+".bias"]))
            if prefix == "0":
                h = h.relu()
        return h.flatten().sigmoid().numpy()


def _usage(rep, layer, family, state):
    if family == "cart":
        ix = np.unique(state["feature"][state["feature"] >= 0])
    elif family == "logistic":
        ix = np.flatnonzero(state["weight"])
    else:
        ix = np.flatnonzero((state["0.weight"] != 0).any(0))
    coords = ix[ix >= COMMON] - COMMON
    if rep in ("H", "U"):
        layers = np.unique(coords // 576).tolist()
    elif len(coords) and layer is not None:
        layers = [layer]
    else:
        layers = []
    return dict(coordinates=len(ix), common_coordinates=len(ix)-len(coords),
                state_coordinates=len(coords), layers=len(layers), layer_ids=layers)


def _write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2)+"\n")
    tmp.replace(path)


def _read(raw, row):
    path = raw / row["checkpoint"]
    _check(_digest(path) == row["sha256"], "Checkpoint integrity")
    with np.load(path, allow_pickle=False) as archive:
        params = dict(archive)
    key = json.loads(str(params.pop("metadata")))
    _check(key == {k:v for k,v in row.items() if k != "sha256"}, "Checkpoint metadata")
    return params


def _fit_one(raw, rep, layer, family, size, seed, arrays, key, config):
    x, y, tx, ty, mean, scale = arrays
    name = f"{rep}-{layer}-{family}-{size}-{seed}"
    path = raw / "heads" / (name+".npz")
    stamp = path.with_suffix(".json")
    fields = dict(rep=rep, layer=layer, family=family, size=size, seed=seed,
                  inputs=key, checkpoint=str(path.relative_to(raw)), dim=x.shape[1])
    if stamp.exists():
        row = json.loads(stamp.read_text())
        _check(all(row[k] == v for k,v in fields.items()), "Changed checkpoint settings")
        _read(raw, row)
        return row
    if path.exists():
        raise ValueError(f"Unsealed checkpoint {path}")
    if family == "logistic":
        stats, state, reference = _logistic(x, y, tx, ty, config)
    elif family == "cart":
        stats, state, reference = _cart(x, y, tx, config)
    else:
        stats, state, reference = _mlp(x, y, tx, ty, size, seed, config)
    stats.setdefault("nodes", 0)
    stats.setdefault("depth", 0)
    row = dict(**fields, **stats, **_usage(rep, layer, family, state),
               **_diagnostics(reference, ty))
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **state, mean=mean, scale=scale,
                 metadata=json.dumps(row, allow_nan=False, sort_keys=True))
    row["sha256"] = _digest(tmp)
    tmp.replace(path)
    saved = _read(raw, row)
    np.testing.assert_allclose(_score(saved, family, tx), reference, rtol=1.e-6, atol=1.e-7)
    _write(stamp, row)
    print(name, "tune BCE", row["tune_bce"], "filtered", row["tune_filtered"],
          "converged", row["converged"], flush=True)
    return row


def _grid(config):
    yield "logistic", 0, 0
    yield "cart", 32, 0
    for w in config["widths"]:
        for s in config["seeds"]:
            yield "mlp", w, s


def _group(raw, fit, tune, y, ty, rep, layer, key, config):
    x, tx = design(fit, rep, layer), design(tune, rep, layer)
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(0, dtype=np.float64), config["scale_floor"]).astype(np.float32)
    arrays = (_standard(x, mean, scale), y, _standard(tx, mean, scale), ty, mean, scale)
    jobs = [("mlp", 16, DEV)] if rep == "SCREEN" else _grid(config)
    return [_fit_one(raw, rep, layer, family, w, s, arrays, key, config) for family,w,s in jobs]


def _fixed(rep, rows, y):
    p = np.ones(len(y)) if rep == "ALWAYS" else rows["confidence"]
    used = int(rep == "CONFIDENCE")
    return dict(rep=rep, family="score", size=0, seed=0, layer=None, params=0,
                nodes=0, depth=0, dim=used, coordinates=used, common_coordinates=used,
                state_coordinates=0, layers=0, layer_ids=[], checkpoint=None, sha256=None,
                converged=True, **_diagnostics(p, y))


def _best(screen):
    return min(screen, key=lambda r:(-r["tune_filtered"], r["layer"]))["layer"]


def _verify(raw, lock):
    config = lock["settings"]
    _check(_settings(lock["smoke"]) == config, "Settings changed")
    key = hashlib.sha256(json.dumps([lock["sources"], config], sort_keys=True).encode()).hexdigest()
    _check(key == lock["inputs"], "Changed development identity")
    rows = lock["screen"]
    _check([(r["rep"],r["layer"],r["family"],r["size"],r["seed"]) for r in rows] ==
           [("SCREEN",i,"mlp",16,DEV) for i in range(30)], "Incomplete layer screen")
    best = _best(rows)
    _check(best == lock["best"], "TUNE layer selection")
    expected = [(rep,"score",0,0) for rep in BASIC]
    expected += [(rep,family,w,s) for rep in REPS for family,w,s in _grid(config)]
    _check([(r["rep"],r["family"],r["size"],r["seed"]) for r in lock["models"]] == expected,
           "Unexpected confirmation grid")
    fixed = {r["checkpoint"]:r for r in lock["models"] if r["rep"] == "L13"}
    for row in rows + lock["models"]:
        if row["family"] == "score":
            _check(row["checkpoint"] is None and row["layer"] is None, "Invalid baseline")
            continue
        rep = row["rep"]
        if rep != "SCREEN":
            _check(row["layer"] == {"BEST":best, "L13":13}.get(rep), "Wrong activation site")
        _check(row["inputs"] == lock["inputs"], "Inputs changed")
        if rep == "BEST" and best == 13:
            _check(row == dict(fixed[row["checkpoint"]], rep="BEST", alias="L13"),
                   "Changed duplicate layer")
            continue
        _check("alias" not in row, "Unexpected duplicate layer")
        _read(raw, row)


def run(raw, smoke=False):
    """Fit from two approved development roles. The highest-level lock is written last."""
    from . import data
    raw = Path(raw)
    (raw/"heads").mkdir(exist_ok=True)
    config = _settings(smoke)
    fit, tune = data.load(raw, "FIT"), data.load(raw, "TUNE")
    y, ty = _labels(fit), _labels(tune)
    _check(not np.intersect1d(fit["doc"], tune["doc"]).size, "Document leakage")
    source = {}
    for role, rows in (("FIT",fit),("TUNE",tune)):
        source[role] = {k:_hash(rows[k]) for k in (*FIELDS,"doc","round","y","h","u","final")}
    key = hashlib.sha256(json.dumps([source, config],sort_keys=True).encode()).hexdigest()
    path = raw / "lock.json"
    if path.exists():
        lock = json.loads(path.read_text())
        _check(lock["inputs"] == key, "Stale fitted lock")
        _verify(raw, lock)
        return lock
    cpus = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    torch.set_num_threads(min(8, cpus))
    with threadpool_limits(limits=min(4, cpus), user_api="blas"):
        screen = [_group(raw, fit, tune, y, ty, "SCREEN", i, key, config)[0] for i in range(30)]
        best = _best(screen)
        print("Development winner", best, flush=True)
        models = [_fixed(rep, tune, ty) for rep in BASIC]
        for rep in REPS:
            if rep == "BEST" and best == 13:
                models.extend([dict(r, rep="BEST", alias="L13") for r in models if r["rep"] == "L13"])
            else:
                layer = {"L13":13,"BEST":best}.get(rep)
                models.extend(_group(raw, fit, tune, y, ty, rep, layer, key, config))
    lock = dict(settings=config, inputs=key, sources=source, smoke=smoke, screen=screen,
                best=best, models=models, n_fit=len(y), n_tune=len(ty))
    _verify(raw, lock)
    _write(path, lock)
    return lock


def predict(raw, rows):
    """Replay the locked heads. No target, audit or future fields enter a design."""
    _check("y" not in rows, "Do not expose labels to the predictor")
    n = _validate(rows)
    raw = Path(raw)
    lock = json.loads((raw/"lock.json").read_text())
    _verify(raw, lock)
    previous = None
    aliases = {}
    for row in lock["models"]:
        rep = row["rep"]
        if rep in BASIC:
            p = rows["confidence"].copy() if rep == "CONFIDENCE" else np.ones(n)
        elif row.get("alias"):
            p = aliases[row["checkpoint"]].copy()
        else:
            params = _read(raw, row)
            if rep != previous:
                matrix = design(rows, rep, row["layer"])
                mean, scale = params["mean"], params["scale"]
                _standard(matrix, mean, scale)
                previous = rep
            else:
                _check(np.array_equal(mean,params["mean"]) and np.array_equal(scale,params["scale"]),
                       "Inconsistent FIT moments")
            p = _score(params, row["family"], matrix)
            if rep == "L13" and lock["best"] == 13:
                aliases[row["checkpoint"]] = p.copy()
        _check(p.shape == (n,) and np.all((p >= 0) & (p <= 1)), "Invalid prediction")
        yield row, p
