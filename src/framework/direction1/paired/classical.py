"""Ground-truth affine and squared-error CART programs on frozen T2 vectors.

Each split is (float32 [N,d], binary int64 [N]). The optional native head
provides [N,2] class scores on STUDENT_VAL. Only TUNE selects penalties.
"""
from pathlib import Path
from types import SimpleNamespace
import pickle

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor

from ..artifacts import digest, atomic
from ..budgeted.diagnostics import GRID
from ..minimal_ensembles.worker import path_counts

DEPTHS = (*range(1, 13), 16, 20, 24)
LEAVES = tuple(2**i for i in range(1, 13))


def _metrics(data, predict):
    def accuracy(role):
        z, y = data[role]
        labels = predict(z)
        if labels.shape != y.shape:
            raise ValueError("Prediction shape")
        return float(np.mean(labels == y))
    domain = accuracy("domain") if "domain" in data else None
    acc = accuracy("STUDENT_VAL")
    return dict(accuracy=acc, screening=accuracy("WIDTH"), tune=accuracy("TUNE"),
                domain_accuracy=domain, exact=acc == 1 and domain in (None, 1.))


def _linear(data):
    """Phase 3 penalty convention. One affine score, unpenalized intercept."""
    x,y = data["FIT"]
    u,t = data["TUNE"]
    n,d = x.shape
    z = x.astype(np.float64, order="C")
    mu = z.mean(0)
    z -= mu
    scale = np.sqrt(np.einsum("ij,ij->j", z, z)/n)
    scale[scale < 1e-12] = 1.
    z /= scale
    v = (u-mu)/scale
    spectrum, basis = np.linalg.eigh(z.T @ z/n)
    spectrum = np.maximum(spectrum, 0.)
    bias = float(y.mean())
    rhs = basis.T @ (z.T @ (y-bias)/n)
    start = np.zeros(d+1)
    candidates = {"ridge": [], "logistic": []}

    def add(family, alpha, params, ok, iterations, residual):
        s = v @ params[:-1] + params[-1]
        if not np.isfinite(s).all():
            raise FloatingPointError(family)
        ridge = family == "ridge"
        acc = float(np.mean((s > (.5 if ridge else 0.)) == t))
        loss = float(np.mean((s-t)**2 if ridge else np.logaddexp(0.,s)-t*s))
        trace = dict(alpha=alpha, accuracy=acc, loss=loss, converged=ok,
                     iterations=iterations, gradient=residual)
        candidates[family].append(((not ok,-acc,loss),trace,params))

    for alpha in GRID:
        w = basis @ (rhs/(spectrum+alpha))
        add("ridge",alpha,np.r_[w,bias],True,1,None)
        diag = np.sqrt(.25*spectrum+alpha)
        transform = basis/diag

        def objective(theta):
            weights = transform @ theta[:-1]
            scores = z @ weights + theta[-1]
            error = expit(scores)-y
            ce = (np.logaddexp(0.,scores)-y*scores).mean()
            grad = transform.T @ (z.T @ error/n + alpha*weights)
            return ce+.5*alpha*(weights @ weights),np.r_[grad,error.mean()]

        init = np.r_[(basis.T @ start[:-1])*diag,start[-1]]
        res = minimize(objective,init,method="L-BFGS-B",jac=True,
                       options=dict(maxiter=1000,ftol=1e-13,gtol=1e-8))
        start = np.r_[transform @ res.x[:-1],res.x[-1]]
        residual = float(np.abs(res.jac).max())
        add("logistic",alpha,start,bool(res.success and residual <= 1e-5),int(res.nit),residual)
    for family, options in candidates.items():
        _,trace,params = min(options,key=lambda item:item[0])
        threshold = .5 if family=="ridge" else 0.
        def predict(a):
            return ((a-mu)/scale) @ params[:-1] + params[-1] > threshold
        stats = _metrics(data,predict)
        if stats["tune"] != trace["accuracy"]:
            raise ValueError("TUNE replay mismatch")
        yield dict(family=family,setting=family,converged=trace["converged"],**stats,
                   alpha=trace["alpha"],history=[r[1] for r in options],
                   grid_converged=all(r[1]["converged"] for r in options),
                   params=d+1,macs=d,weights=params.tolist(),threshold=threshold,
                   center=mu.tolist(),scale=scale.tolist())


def _prefix(model, cap):
    """Best-first builders append two children per expansion, preserving each
    candidate's pre-split prediction. Restore the prefix at cap leaves.
    """
    tree = model.tree_
    size = min(tree.node_count, 2*cap-1)
    if size == tree.node_count:
        return model
    state = tree.__getstate__()
    nodes = state["nodes"][:size].copy()
    left,right = nodes["left_child"],nodes["right_child"]
    internal = (left >= 0) & (left < size)
    if not np.array_equal(np.sort(left[internal]),np.arange(1,size,2)) or not np.all(
            right[internal] == left[internal]+1):
        raise ValueError("Expected sklearn best-first child order")
    frontier = left >= size
    left[frontier] = right[frontier] = -1
    nodes["feature"][frontier] = nodes["threshold"][frontier] = -2
    depth = np.zeros(size,dtype=int)
    for i in np.flatnonzero(left >= 0):
        depth[left[i]] = depth[right[i]] = depth[i]+1
    state.update(nodes=nodes,node_count=size,values=state["values"][:size].copy(),
                 max_depth=int(depth.max()))
    from copy import copy
    result = copy(model)
    result.tree_ = type(tree)(model.n_features_in_,np.ones(model.n_outputs_,dtype=np.intp),model.n_outputs_)
    result.tree_.__setstate__(state)
    return result


def _trees(data,seed,root,pilot):
    x,y = data["FIT"]
    target = np.eye(2)[y]
    def build(**kwargs):
        return DecisionTreeRegressor(random_state=seed,**kwargs).fit(x,target)
    def record(model,depth_cap=None,leaf_cap=None):
        name = f"depth-{depth_cap}" if depth_cap else (
            f"leaves-{leaf_cap}" if leaf_cap else "unrestricted")
        path = root/(name+".pkl")
        atomic(path,lambda p:p.write_bytes(pickle.dumps(model,protocol=5)))
        stats = _metrics(data,lambda a:model.predict(a).argmax(1))
        visits,unique = path_counts(SimpleNamespace(estimators_=[model]),data["STUDENT_VAL"][0])
        return dict(family="cart",setting=name,depth_cap=depth_cap,leaf_cap=leaf_cap,
                    nodes=int(model.tree_.node_count),leaves=int(model.get_n_leaves()),
                    depth=int(model.get_depth()),comparisons=float(visits.mean()),
                    distinct=float(unique.mean()),checkpoint=str(path.resolve()),sha256=digest(path),
                    converged=True,**stats)
    full = build()
    yield record(full)
    # Independent depth limits can change tie-breaking in the other subtree.
    for cap in ((3,) if pilot else DEPTHS):
        yield record(full if full.get_depth()<=cap else build(max_depth=cap),depth_cap=cap)
    if not pilot:
        best = build(max_leaf_nodes=max(LEAVES))
        for cap in LEAVES:
            yield record(_prefix(best,cap),leaf_cap=cap)


def fit(data,seed,root,native=None,pilot=False):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    d = data["FIT"][0].shape[1]
    for z,y in data.values():
        if z.shape!=(len(y),d) or y.ndim!=1 or not np.isin(y,[0,1]).all() or not np.isfinite(z).all():
            raise ValueError("Expected finite matrix and binary labels")
    rows = list(_linear(data))
    if native is not None:
        truth = data["STUDENT_VAL"][1]
        if native.shape!=(len(truth),2) or not np.isfinite(native).all() or "domain" in data:
            raise ValueError("Native classification scores")
        acc = float(np.mean(native.argmax(1)==truth))
        rows.append(dict(family="native",setting="native",converged=True,accuracy=acc,
                         tune=None,screening=None,domain_accuracy=None,exact=acc==1.,
                         params=2*(d+1),macs=2*d))
    rows.extend(_trees(data,seed,root,pilot))
    return rows
