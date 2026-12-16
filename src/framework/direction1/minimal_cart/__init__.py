"""Validation-only paired multi-output CART on the corrected teacher cohort."""
from pathlib import Path

import numpy as np
import yaml
from ..minimal_teachers.data import ROOT, require
from ..cart.core import fit

PLAN = ROOT / "configs/framework/minimal-teachers-cart-v1.yaml"
CFG = yaml.safe_load(PLAN.read_text())


def targets(method, y, reg):
    y = y.detach()
    return y.softmax(1) if method == "joint" and not reg else y


def metrics(pred, teacher, truth, fit_teacher, fit_truth):
    p, t, y, f, fy = [np.asarray(a, dtype=np.float64) for a in
                       (pred, teacher, truth, fit_teacher, fit_truth)]
    require(p.shape == t.shape and p.ndim == 2 and np.isfinite(p).all(), "Invalid outputs")
    mse = ((p - t)**2).mean()
    nmse = float(mse * t.shape[1] / max(f.var(0).sum(), 1e-12))
    d = dict(rmse=float(np.sqrt(mse)), nmse=nmse)
    if y.ndim == 2:
        scale = max(fy.var(0).sum(), 1e-12)
        score = lambda a: float(((a-y)**2).sum(1).mean()/scale)
        gt, ref = score(p), score(t)
        return d | dict(gt_nmse=gt, teacher_score=ref, delta=gt-ref,
                        regression=nmse <= .01 + 1e-14 and gt <= ref+.001 + 1e-14)
    a, b = p.argmax(1), t.argmax(1)
    acc, ref, agree = [float(v.mean()) for v in (a == y, b == y, a == b)]
    ok = ref <= acc + .005 + 1e-14 and agree >= .99
    return d | dict(accuracy=acc, teacher_score=ref, drop=ref-acc, agreement=agree,
                    behavioral=ok, strict=ok and nmse <= .01 + 1e-14)


def budgets():
    for sweep in ("depth", "leaves"):
        for budget in CFG[sweep]:
            yield sweep, budget


def fit_tree(z, y, sweep, budget, seed):
    key = {"depth":"max_depth", "leaves":"max_leaf_nodes"}[sweep]
    return fit(z, y, {key: budget}, seed, None)


def locks(rows):
    grouped = {}
    for row in rows:
        if row["route"] != "cart":
            continue
        key = row["task"], row["method"], row["sweep"]
        group = grouped.setdefault(key, {}).setdefault(row["budget"] or "unrestricted", {})
        require(row["replica"] not in group, "Duplicate replica")
        group[row["replica"]] = row
    result = []
    for (task, method, sweep), groups in grouped.items():
        order = [k or "unrestricted" for k in CFG[sweep]]
        require(set(groups) == set(order) and all(set(g)==set(range(5)) for g in groups.values()),
                "Incomplete paired grid")
        for criterion in (("regression",) if task == "absolute" else ("behavioral","strict")):
            for required in (4,5):
                record = dict(task=task, method=method, sweep=sweep, criterion=criterion,
                              required=required, budget="UNMET", passes=0, models=[])
                for k in order:
                    group = groups[k]
                    count = sum(group[i][criterion] for i in range(5))
                    record["passes"] = max(record["passes"], count)
                    if count >= required:
                        record.update(budget=k, models=[group[i].get("model") for i in range(5)])
                        break
                result.append(record)
    return result


def encode(x, encoder, columns=None):
    """Float64 accumulation in row-selective and dense paths, float32 deployment."""
    if encoder is None:
        return x.numpy() if columns is None else x.numpy()[np.arange(len(x)), columns]
    w = encoder.affine.weight.detach().numpy()
    b = encoder.affine.bias.detach().numpy()
    a = (x - encoder.center.detach()).numpy()
    if columns is None:
        # Float64 GEMM with float32 operands. Verify traversal against row-wise evaluation.
        scores = a.astype(float) @ w.astype(float).T + b
    else:
        scores = np.einsum("ij,ij->i", a, w[columns], dtype=float) + b[columns]
    scores = scores.astype("f")
    return np.where(scores > float(encoder.cutoff), scores, 0)


def lazy(tree, x, encoder):
    """Traverse active examples together. One cached value per (example, queried row)."""
    t = tree.tree_
    ids = np.arange(len(x))
    nodes = np.zeros(len(x), dtype=int)
    depth = nodes.copy()
    distinct = nodes.copy()
    width = x.shape[1] if encoder is None else encoder.affine.out_features
    cache = np.full((len(x), width), np.nan, dtype="f")
    while len(ids):
        ids = ids[t.children_left[nodes[ids]] >= 0]
        if not len(ids):
            break
        n = nodes[ids]
        c = t.feature[n]
        missing = np.isnan(cache[ids,c])
        i, j = ids[missing], c[missing]
        cache[i,j] = encode(x[i], encoder, j)
        distinct[i] += 1
        depth[ids] += 1
        nodes[ids] = np.where(cache[ids,c] <= t.threshold[n], t.children_left[n], t.children_right[n])
    return t.value[nodes,:,0], depth, distinct
