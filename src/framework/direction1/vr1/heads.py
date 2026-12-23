"""CPU-only VR1 programs. Only matched RAW sees cross-fitted TRAIN rows.

No fit routine takes the evaluation split. Reuse designs contain exactly one
bank matrix. Their supervision and weights depend on one task label at a time.
"""
import hashlib
import json
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import torch
from torch import nn

REPS = ("RAW", "RANDOM", "TC", "JOINT")
CAPS = (8, 32, 128)
VERIFY = (16, 32, 64, 128)
REUSE = (4, 16, 64)
PENALTIES = (.001, .01, .1, 1.)


def oracle_checks():
    """Isolated truth table. The oracle bits never enter a representation fit."""
    bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    xor = np.array([0, 1, 1, 0])
    tree = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0).fit(bits, xor)
    relu = np.maximum(bits @ np.array([[1, -1], [-1, 1]]), 0).sum(1)
    if tree.get_n_leaves() != 4 or not np.array_equal(tree.predict(bits), xor):
        raise AssertionError("XOR tree")
    if not np.array_equal(relu, xor):
        raise AssertionError("XOR two-unit ReLU")
    # Any affine scores satisfy s00+s11=s01+s10, precluding both positives
    # above threshold with both negatives below. OR achieves three of four.
    if np.mean((bits.sum(1) >= 1) == xor) != .75:
        raise AssertionError("XOR affine witness")
    return dict(tree_leaves=4, tree_accuracy=1., relu_accuracy=1., affine_ceiling=.75)


def _binary(split, task):
    y = np.asarray(split[task])
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError(f"Bad labels for {task}")
    return y.astype(np.int64)


def _inputs(split, rep, task):
    if task != "V":
        if rep not in REPS:
            raise ValueError("No shared fields in reuse")
        x = split[rep]
    elif rep == "SHARED":
        x = split["shared"]
    else:
        code = "RAW" if rep == "MATCHED" else rep
        x = np.concatenate((split[code], split["shared"]), axis=1)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError(f"Invalid {rep} design")
    return np.asarray(x, dtype=np.float32)


def _standard(x, mu, sd):
    return (x - mu) / sd


def _loss(y, logits, weights):
    return float(np.mean(weights[y] * (np.logaddexp(0., logits) - y * logits)))


def _logistic(x, y, tx, ty, weights):
    trials = []
    best = math.inf
    for c in PENALTIES:
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, tol=1e-6)
        with warnings.catch_warnings(record=True) as msgs:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y, sample_weight=weights[y])
        train = _loss(y, model.decision_function(x), weights)
        tune = _loss(ty, model.decision_function(tx), weights)
        if not math.isfinite(train + tune):
            raise FloatingPointError("Logistic fit")
        steps = int(model.n_iter_[0])
        ok = steps < model.max_iter and not any(
            issubclass(m.category, ConvergenceWarning) for m in msgs)
        trials.append(dict(C=c, train=train, tune=tune, steps=steps, converged=ok))
        if tune < best:
            best = tune
            chosen = trials[-1]
            state = dict(coef=model.coef_[0], bias=model.intercept_)
            scores = model.predict_proba(tx)[:, 1]
    meta = dict(params=x.shape[1] + 1, history=trials, **chosen)
    return meta, state, scores


def _cart(x, y, tx, weights, cap, seed):
    model = DecisionTreeClassifier(max_leaf_nodes=cap, min_samples_leaf=4,
                                   random_state=seed).fit(x, y, sample_weight=weights[y])
    t = model.tree_
    counts = t.value[:, 0, :]
    state = dict(feature=t.feature, left=t.children_left, right=t.children_right,
                 threshold=t.threshold, prob=counts[:, 1] / counts.sum(1))
    meta = dict(nodes=int(t.node_count), leaves=int(t.n_leaves), depth=int(t.max_depth),
                converged=True)
    return meta, state, model.predict_proba(tx)[:, 1]


def _lookup(fit, y):
    tokens, idx = np.unique(fit["last"], return_inverse=True)
    decisions = 2 * np.bincount(idx, weights=y) > np.bincount(idx)
    return dict(tokens=tokens, decisions=decisions, fallback=np.mean(y) > .5)


def _mlp(x, y, tx, ty, weights, width, seed, smoke, extra, mu, sd):
    """The TRAIN stage uses the source encoder's maximum exposure. Reset AdamW on fit."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, 1))
    weight = torch.tensor(weights, dtype=torch.float32)
    val = torch.from_numpy(tx)
    target = torch.from_numpy(ty)
    bce = nn.functional.binary_cross_entropy_with_logits

    def loss(features, labels):
        return bce(model(features).flatten(), labels.float(), weight=weight[labels])

    def stage(n, batch, epochs, lr, get_batch, select):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        rng = torch.Generator().manual_seed(seed)
        history = []
        best = math.inf
        chosen = 0
        for epoch in range(1, epochs + 1):
            total = 0.
            for idx in torch.randperm(n, generator=rng).split(batch):
                opt.zero_grad(set_to_none=True)
                value = loss(*get_batch(idx))
                value.backward()
                opt.step()
                total += value.item() * len(idx)
            with torch.no_grad():
                tune = loss(val, target).item()
            if not math.isfinite(total + tune):
                raise FloatingPointError("MLP fit")
            history.append(dict(epoch=epoch, train=total / n, tune=tune))
            if not select:
                continue
            if tune < best:
                chosen, best = epoch, tune
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif epoch - chosen >= 3:
                break
        if select:
            model.load_state_dict(state)
        return history, chosen, len(history) * math.ceil(n / batch)

    pre, pre_steps = [], 0
    if extra is not None:
        labels = torch.from_numpy(_binary(extra, "V"))
        if not smoke and len(labels) != 500000:
            raise ValueError("Expected the complete 500k cross-fitted TRAIN cache")

        def get_train(idx):
            # Index only the selected rows, keeping the 500k-row bank immutable.
            ix = idx.numpy()
            raw = np.concatenate((extra["RAW"][ix], extra["shared"][ix]), axis=1)
            return torch.from_numpy(_standard(raw.astype(np.float32, copy=False), mu, sd)), labels[idx]

        pre, _, pre_steps = stage(len(labels), 2048, 2 if smoke else 5, .004,
                                  get_train, False)
    features, labels_fit = torch.from_numpy(x), torch.from_numpy(y)
    history, chosen, steps = stage(len(y), 1024, 2 if smoke else 16, .003,
                                   lambda i: (features[i], labels_fit[i]), True)
    converged = len(history) - chosen >= 3 or (
        len(history) >= 4 and history[-1]["tune"] >= .99 * history[-4]["tune"])
    selected = history[chosen - 1]
    overfit = any(h["train"] < selected["train"] and h["tune"] > 1.01 * selected["tune"]
                  for h in history[chosen:])
    with torch.no_grad():
        activity = model[:2](val) > 0
        scores = model(val).flatten().sigmoid().numpy()
    meta = dict(params=sum(p.numel() for p in model.parameters()), history=history,
                epoch=chosen, steps=steps, pretrain=pre, pretrain_steps=pre_steps,
                converged=converged, overfit=overfit,
                dead=int((~activity.any(0)).sum()), mean_active=float(activity.float().sum(1).mean()))
    return meta, {k: v.numpy() for k, v in model.state_dict().items()}, scores


def _predict(state, family, x):
    if family == "lookup":
        tokens = state["tokens"]
        idx = np.minimum(np.searchsorted(tokens, x), len(tokens) - 1)
        return np.where(tokens[idx] == x, state["decisions"][idx], state["fallback"]).astype(float)
    if family == "cart":
        node = np.zeros(len(x), dtype=np.int64)
        while True:
            rows = np.flatnonzero(state["left"][node] >= 0)
            if not len(rows):
                return state["prob"][node]
            current = node[rows]
            go_left = x[rows, state["feature"][current]] <= state["threshold"][current]
            node[rows] = np.where(go_left, state["left"][current], state["right"][current])
    if family == "logistic":
        return expit(x @ state["coef"] + state["bias"])
    if family != "mlp":
        raise ValueError(f"Unknown head {family}")
    z = torch.from_numpy(x)
    for k in ("0", "2"):
        z = nn.functional.linear(z, torch.from_numpy(state[k + ".weight"]),
                                torch.from_numpy(state[k + ".bias"]))
        if k == "0":
            z = z.relu()
    return z.flatten().sigmoid().numpy()


def replay(path, split):
    """Replay a fresh readout on a bank without looking up any labels."""
    with np.load(path, allow_pickle=False) as saved:
        state = dict(saved)
    meta = json.loads(str(state.pop("metadata")))
    if meta["family"] == "lookup":
        x = split["last"]
    else:
        x = _standard(_inputs(split, meta["rep"], meta["task"]), state["mu"], state["sd"])
    return _predict(state, meta["family"], x)


def _fingerprint(*arrays):
    h = hashlib.sha256(Path(__file__).read_bytes())
    for value in arrays:
        value = np.ascontiguousarray(value)
        h.update(str((value.dtype, value.shape)).encode())
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def _checkpoint(path, key, fit):
    """A lone complete NPZ may survive a preemption preceding the hash rename."""
    stamp = path.with_suffix(".sha256")
    if not stamp.exists():
        if path.exists():
            raise ValueError(f"Unverified partial checkpoint, preserve and inspect {path}")
        meta, state, reference = fit()
        meta.update(key)
        state["metadata"] = json.dumps(meta, allow_nan=False, sort_keys=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, **state)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(path)
        tmp.write_text(digest)
        tmp.replace(stamp)
    else:
        reference = None
    digest = stamp.read_text()
    if digest != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Checkpoint drift {path}")
    with np.load(path, allow_pickle=False) as saved:
        state = dict(saved)
    meta = json.loads(str(state.pop("metadata")))
    if any(meta[k] != v for k, v in key.items()):
        raise ValueError(f"Checkpoint mismatch {path}")
    return dict(meta, sha256=digest), state, reference


def _fit_group(data, seed, task, rep, out, smoke):
    fit, tune = data["fit"], data["tune"]
    y = _binary(fit, task)
    ty = _binary(tune, task)
    counts = np.bincount(y, minlength=2)
    if min(counts) == 0:
        raise ValueError(f"Missing fit class {task}")
    weights = np.ones(2) if task == "V" else len(y) / (2. * counts)
    extra = data["train"] if rep == "MATCHED" else None
    if rep == "LAST":
        x, tx = fit["last"], tune["last"]
        jobs = [("lookup", 0)]
    else:
        x, tx = _inputs(fit, rep, task), _inputs(tune, rep, task)
        mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = np.maximum(x.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32)
        x, tx = _standard(x, mu, sd), _standard(tx, mu, sd)
        jobs = [] if rep == "MATCHED" else [("logistic", 0)] + [("cart", c) for c in CAPS]
        jobs += [("mlp", w) for w in (VERIFY if task == "V" else REUSE)]
    if len(y) != len(x) or len(ty) != len(tx):
        raise ValueError("Unequal feature and label row counts")
    sources = [x, y, tx, ty]
    if rep != "LAST":
        sources.extend((mu, sd))
    if extra is not None:
        sources.extend((extra["RAW"], extra["shared"], extra["V"]))
    inputs = _fingerprint(*sources)
    for family, size in jobs:
        name = f"{task}-{rep}-{family}-{size}"
        rel = f"heads/{seed}-{name}.npz"
        key = dict(seed=int(seed), task=task, rep=rep, family=family, size=size,
                   smoke=smoke, inputs=inputs, checkpoint=rel)

        def train():
            if family == "lookup":
                lookup = _lookup(fit, y)
                return dict(converged=True, entries=len(lookup["tokens"])), lookup, None
            if family == "logistic":
                meta, state, scores = _logistic(x, y, tx, ty, weights)
            elif family == "cart":
                meta, state, scores = _cart(x, y, tx, weights, size, seed)
            else:
                meta, state, scores = _mlp(x, y, tx, ty, weights, size, seed, smoke,
                                           extra, mu, sd)
            meta.update(dim=x.shape[1], class_weights=weights.tolist())
            return meta, dict(state, mu=mu, sd=sd), scores

        meta, state, scores = _checkpoint(out / rel, key, train)
        tune_scores = _predict(state, family, tx)
        if scores is not None:
            np.testing.assert_allclose(tune_scores, scores, atol=1e-6, rtol=1e-6)
        ev = tune if smoke else data["eval"]
        eval_scores = replay(out / rel, ev)
        yield meta, tune_scores, eval_scores


def fit_all(data, seed, out, smoke=False):
    """Yield 134 (metadata, tune scores, evaluation scores) triples per paired seed."""
    oracle_checks()
    out = Path(out)
    (out / "heads").mkdir(exist_ok=True, parents=True)
    for task in "VABX":
        controls = ("SHARED", "MATCHED") if task == "V" else ("LAST",)
        for rep in REPS + controls:
            for meta, tune, ev in _fit_group(data, seed, task, rep, out, smoke):
                for k in ("params", "nodes", "depth"):
                    meta.setdefault(k, 0)
                yield meta, tune, ev
        if task == "V":
            for rep in ("SHARED", "TC", "JOINT"):
                key = "confidence" if rep == "SHARED" else "native_" + rep
                family = "confidence" if rep == "SHARED" else "native"
                params = 0 if rep == "SHARED" else (512 + 576 + 1) * 49152
                meta = dict(seed=int(seed), task=task, rep=rep, family=family, size=0,
                            smoke=smoke, params=params, nodes=0, depth=0, converged=True)
                yield meta, data["tune"][key], data["tune" if smoke else "eval"][key]
