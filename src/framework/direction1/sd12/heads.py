"""Single-row SD1.2 classifiers. Last R class means absent. V class 1 means correct.

Each matrix has one row per prefix. Only FIT and TUNE labels enter this
module. All predictions include every class even if missing in FIT.
"""
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from torch import nn

from ..artifacts import atomic, digest


def _loss(p, y):
    return float(-np.log(p[np.arange(len(y)), y].clip(1e-12, 1)).mean(dtype=np.float64))


def _trees(xs, ys, seed, classes, kind):
    x, t, score = xs
    y, ty = ys
    cls = ExtraTreesClassifier if kind == "extra" else RandomForestClassifier
    model = cls(n_estimators=8, max_features=min(8, x.shape[1]),
                max_leaf_nodes=8192 if kind == "capacity" else 2048,
                min_samples_leaf=8 if kind == "support" else 1,
                random_state=seed, bootstrap=True,
                n_jobs=min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    model.fit(x, y)
    prior = (np.bincount(y, minlength=classes) / len(y)).astype(np.float32)

    def predict(rows):
        p = np.zeros((len(rows), classes), dtype=np.float32)
        p[:, model.classes_] = model.predict_proba(rows)
        return p

    tune = predict(t)
    trials = [dict(shrink=s, tune=_loss((1-s)*tune+s*prior, ty))
              for s in (0., .01, .05, .1)]
    s = min(trials, key=lambda a: a["tune"])["shrink"]
    trees = [a.tree_ for a in model.estimators_]
    splits = np.concatenate([a.feature[a.feature >= 0] for a in trees])
    train = predict(x[:8192])
    diag = dict(history=trials, shrink=s, train=_loss((1-s)*train+s*prior, y[:8192]),
                depth=[int(a.max_depth) for a in trees],
                leaves=[int(a.n_leaves) for a in trees],
                splits=np.bincount(splits, minlength=x.shape[1]).tolist(),
                importance=model.feature_importances_.tolist())
    state = dict(model=model, shrink=s, prior=prior)
    return (1-s)*predict(score)+s*prior, (1-s)*tune+s*prior, diag, state


def _neural(xs, ys, seed, classes, kind, pilot):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    n, d = xs[0].shape
    x = torch.as_tensor(xs[0], device=device)
    std, mean = torch.std_mean(x, dim=0, unbiased=False)
    std = std.clamp_min(1e-4)
    x = (x-mean)/std
    y = torch.as_tensor(ys[0], dtype=torch.long, device=device)
    net = (nn.Linear(d, classes) if kind == "affine" else
           nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, classes))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    batch = 2048
    rng = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def predict(rows):
        a = torch.as_tensor(rows, device=device)
        return torch.cat([net((v-mean)/std).softmax(1) for v in a.split(batch)]).cpu().numpy()

    history = []
    best = float("inf")
    for epoch in range(1, 3 if pilot else 13):
        total = torch.zeros((), device=device)
        for i in torch.randperm(n, device=device, generator=rng).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(x[i]), y[i])
            loss.backward()
            opt.step()
            total += loss.detach()*len(i)
        val = _loss(predict(xs[1]), ys[1])
        train = float(total/n)
        if not np.isfinite(train+val):
            raise FloatingPointError("Nonfinite SD1.2 head loss")
        history.append(dict(epoch=epoch, train=train, tune=val))
        if val < best:
            best, chosen = val, epoch
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch-chosen >= 3:
            break
    net.load_state_dict(weights)
    state = dict(weights=weights, mean=mean.cpu(), std=std.cpu())
    return predict(xs[2]), predict(xs[1]), dict(history=history, epoch=chosen), state


def fit(path, xs, ys, seed, classes, kind, pilot=False):
    """Write a joblib checkpoint and return (score probabilities, TUNE probabilities, diagnostics)."""
    path = Path(path)
    if len(xs) != 3 or len(ys) != 2 or classes < 2:
        raise ValueError("Expected FIT, TUNE, score and only FIT, TUNE labels")
    if any(x.ndim != 2 or not len(x) or x.shape[1] != xs[0].shape[1] or
           x.dtype != np.float32 for x in xs):
        raise ValueError("Invalid predictors")
    if any(y.shape != (len(x),) or y.dtype.kind not in "iu" or
           y.min() < 0 or y.max() >= classes for x, y in zip(xs, ys)):
        raise ValueError("Invalid targets")
    if kind in ("rf", "extra", "support", "capacity"):
        score, tune, diag, state = _trees(xs, ys, seed, classes, kind)
    elif kind in ("affine", "mlp"):
        score, tune, diag, state = _neural(xs, ys, seed, classes, kind, pilot)
    else:
        raise ValueError(kind)
    for p in (score, tune):
        if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-5):
            raise ValueError("Invalid probabilities")
    diag.update(tune=_loss(tune, ys[1]), distinct=int(np.unique(score.argmax(1)).size))
    path.parent.mkdir(parents=True, exist_ok=True)
    state.update(seed=seed, classes=classes, kind=kind, d=xs[0].shape[1], pilot=pilot)
    atomic(path, lambda tmp: joblib.dump(state, tmp))
    diag["sha"] = digest(path)
    print(path.name, diag["tune"], diag["history"], flush=True)
    return score, tune, diag
