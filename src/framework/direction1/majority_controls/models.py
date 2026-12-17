"""CPU readouts for Phase 2. FIT and STUDENT_VAL targets are [N,2].

A uses one-hot ground truth, B uses frozen untransformed teacher logits.
Logistic regression is a decision control only, including in experiment B.
"""
from dataclasses import dataclass
import json
from types import SimpleNamespace
import warnings

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from torch import nn

from ..minimal_ensembles.worker import path_counts

REGULARIZATION = (1e-4, 1e-2, 1., 100., 1e4)


def deep_width(d, w):
    """Largest equal pair of positive widths within both shallow caps, else 0."""
    for h in range(w, 0, -1):
        macs = (d + 2 + h) * h
        if macs <= (d + 2)*w and macs + 2*h + 2 <= (d + 3)*w + 2:
            return h
    return 0


@dataclass
class Predictor:
    model: object

    @torch.no_grad()
    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if isinstance(self.model, nn.Module):
            return self.model(torch.from_numpy(x)).numpy()
        if isinstance(self.model, LogisticRegression):
            score = self.model.decision_function(x)
            return np.column_stack((np.zeros_like(score), score))
        return self.model.predict(x)


def _quality(pred, target, objective):
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite validation scores")
    y = target.argmax(1)
    accuracy = float(np.mean(pred.argmax(1) == y))
    p = pred.astype(np.float64)
    if objective == "ce":
        loss = float(np.mean(np.logaddexp(p[:, 0], p[:, 1]) - p[np.arange(len(y)), y]))
    else:
        loss = float(np.mean((p-target)**2))
    return accuracy, loss


def _linear(family, x, y, v, t, experiment):
    logistic = family == "logistic"
    objective = "ce" if logistic else "mse"
    candidates = []
    trace = []
    for strength in REGULARIZATION:
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always", ConvergenceWarning)
            if logistic:
                model = LogisticRegression(C=strength, max_iter=2000, tol=1e-9,
                                           solver="lbfgs").fit(x, y.argmax(1))
            else:
                model = Ridge(alpha=strength, solver="cholesky").fit(x.astype("d"), y.astype("d"))
        ok = not any(issubclass(r.category, ConvergenceWarning) for r in records)
        pred = Predictor(model)
        acc, loss = _quality(pred(v), t, objective)
        trace.append(dict(strength=strength, accuracy=acc, loss=loss, converged=ok))
        rank = (-acc, loss) if logistic or experiment == "A" else (loss,)
        candidates.append((rank, pred, strength))
    _, pred, strength = min(candidates, key=lambda c: c[0])
    outputs = 1 if logistic else 2
    return pred, dict(params=(x.shape[1]+1)*outputs, macs=x.shape[1]*outputs,
                      regularization=strength, objective=objective,
                      converged=all(r["converged"] for r in trace), trace=json.dumps(trace))


def _tree(family, budget, x, y, v, seed):
    if family == "rf":
        if budget < 8:
            raise ValueError("Four trees need at least eight leaves")
        model = RandomForestRegressor(n_estimators=4, max_features="sqrt", bootstrap=True,
                                      max_leaf_nodes=budget//4, n_jobs=1, random_state=seed)
    else:
        option = "max_depth" if family == "depth" else "max_leaf_nodes"
        model = DecisionTreeRegressor(random_state=seed, **{option: budget or None})
    model.fit(x, y)
    trees = model.estimators_ if family == "rf" else [model]
    decisions, distinct = path_counts(SimpleNamespace(estimators_=trees), v)
    return Predictor(model), dict(nodes=sum(int(tree.tree_.node_count) for tree in trees),
                                  depth=max(int(tree.get_depth()) for tree in trees),
                                  leaves=sum(int(tree.get_n_leaves()) for tree in trees),
                                  trees=len(trees), decisions=float(decisions.mean()),
                                  distinct=float(distinct.mean()), objective="mse")


def _mlp(family, budget, x, y, v, t, seed, experiment):
    d = x.shape[1]
    rescue = family == "rescue"
    if rescue and (experiment != "A" or budget != 6 or d != 9):
        raise ValueError("Rescue is a separate width-six Oracle L1 A diagnostic")
    hidden = [budget] if family != "deep" else [deep_width(d, budget)] * 2
    if not all(hidden):
        raise ValueError("Infeasible hidden widths")
    sizes = [d, *hidden, 2]
    macs = sum(a*b for a, b in zip(sizes, sizes[1:]))
    objective = "ce" if experiment == "A" else "mse"
    loss_fn = nn.CrossEntropyLoss() if experiment == "A" else nn.MSELoss()
    inputs = torch.from_numpy(x)
    targets = torch.from_numpy(y.argmax(1) if experiment == "A" else y)
    trace = []
    best = None
    steps = 2400 if rescue else 800
    for restart in range(8 if rescue else 2):
        run_seed = seed + (restart + (2 if rescue else 0)) * 1000003
        batches = torch.Generator().manual_seed(run_seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(run_seed)
            layers = []
            for a, b in zip(sizes, sizes[1:]):
                layers.extend([nn.Linear(a, b), nn.ReLU()])
            model = nn.Sequential(*layers[:-1])
        optimizer = torch.optim.Adam(model.parameters(), lr=.03)
        pred = Predictor(model)
        history = []
        for step in range(1, steps + 1):
            if step == 3 * steps // 4 + 1:
                optimizer.param_groups[0]["lr"] = .003
            idx = torch.randint(len(x), (512,), generator=batches)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs[idx]), targets[idx])
            loss.backward()
            optimizer.step()
            if step % 100:
                continue
            acc, error = _quality(pred(v), t, objective)
            history.append(dict(step=step, accuracy=acc, loss=error))
            rank = (-acc, error) if experiment == "A" else (error,)
            if best is None or rank < best:
                best = rank
                state = {k: p.clone() for k, p in model.state_dict().items()}
                choice = dict(restart=restart, step=step, run_seed=run_seed)
        earlier = min(h["loss"] for h in history[:-3])
        plateau = min(h["loss"] for h in history[-3:]) >= .99 * earlier
        perfect = experiment == "A" and any(h["accuracy"] == 1 for h in history)
        trace.append(dict(seed=run_seed, history=history, plateau=plateau, perfect=perfect))
    model.load_state_dict(state)
    model.eval()
    selected = trace[choice["restart"]]
    with torch.no_grad():
        # Check inactive units on the selected network without keeping hidden banks.
        z = torch.from_numpy(v)
        dead = 0
        for layer in model:
            z = layer(z)
            if isinstance(layer, nn.ReLU):
                dead += int((z.amax(0) == 0).sum())
    return Predictor(model), dict(hidden1=hidden[0], hidden2=hidden[1] if len(hidden)>1 else 0,
                                  macs=macs, params=sum(p.numel() for p in model.parameters()),
                                  relu=sum(hidden), dead=dead, objective=objective,
                                  converged=selected["plateau"] or selected["perfect"],
                                  trace=json.dumps(trace), **choice)


def fit(family, budget, x, y, v, t, seed, experiment=None):
    """Return a callable numpy predictor and flat deployment and selection metadata."""
    x, y, v, t = (np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, v, t))
    if (x.ndim != 2 or v.ndim != 2 or x.shape[1] != v.shape[1]
            or y.shape != (len(x), 2) or t.shape != (len(v), 2)):
        raise ValueError("Expected matching inputs and two-column targets")
    one_hot = all(np.all((a == 0) | (a == 1)) and np.all(a.sum(1) == 1) for a in (y, t))
    if experiment is None:
        experiment = "A" if one_hot else "B"
    if experiment not in ("A", "B") or (experiment == "A" and not one_hot):
        raise ValueError("Invalid objective or targets")
    if family in ("ridge", "logistic"):
        model, info = _linear(family, x, y, v, t, experiment)
    elif family in ("rf", "depth", "leaves"):
        model, info = _tree(family, budget, x, y, v, seed)
    elif family in ("mlp", "deep", "rescue"):
        model, info = _mlp(family, budget, x, y, v, t, seed, experiment)
    else:
        raise ValueError(family)
    base = dict(params=0, macs=0, relu=0, nodes=0, depth=0, decisions=0., distinct=0.,
                hidden1=0, hidden2=0, converged=True)
    return model, base | info
