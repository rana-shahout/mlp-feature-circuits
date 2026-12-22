"""SD1.3. A single binary score for every candidate, including uncovered lists."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import joblib
import numpy as np
import torch
from torch import nn

from ..artifacts import atomic, digest


@dataclass
class View:
    context: np.ndarray
    table: np.ndarray
    ids: np.ndarray
    masked: bool

    def args(self):
        n, d = self.context.shape
        return n, d, self.context.ctypes.data, self.table.ctypes.data, self.ids.ctypes.data, int(self.masked)

    def rows(self, idx):
        """Reference expansion of prefix indices, layout identical to Data::get."""
        x = self.context[idx]
        c = self.table[self.ids[idx]]
        if self.masked:
            c[:, 1:] = 0.
        rank = np.broadcast_to(np.arange(10, dtype=np.float32)[None, :, None], (len(x), 10, 1))
        return np.concatenate([np.repeat(x[:, None], 10, axis=1), rank, x[:, 1:11, None], c], axis=2)


def inputs(rows, table, ids, scores, support, bank, masked=False):
    n = len(ids)
    emb = np.ascontiguousarray(table, dtype=np.float32)
    ids = np.asarray(ids)
    history = np.column_stack([np.asarray(rows['history'])[:, -2:], rows['b']])
    support = np.asarray(support).reshape(n, 1)
    if (not n or n > 10**7 or ids.shape != (n, 10) or scores.shape != ids.shape
            or history.shape != (n, 3) or emb.ndim != 2 or emb.shape[1] != 32
            or any(a.dtype.kind not in 'iu' or a.min() < 0 or a.max() >= len(emb)
                   for a in [ids, history]) or np.any(np.diff(np.sort(ids, axis=1)) == 0)
            or np.any(support < 0)):
        raise ValueError('Invalid candidate list or context')
    cols = [np.log1p(support), scores, emb[history].reshape(n, 96)]
    if bank is not None:
        cols.append(bank)
    x = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    if not (np.isfinite(x).all() and np.isfinite(emb).all()):
        raise ValueError('Nonfinite inputs')
    return View(x, emb, np.ascontiguousarray(ids, dtype=np.int32), masked)


def labels(view, y):
    y = np.asarray(y)
    if y.shape != (len(view.ids),) or y.dtype.kind not in 'iu' or y.min() < 0 or y.max() >= len(view.table):
        raise ValueError('Invalid dense target')
    lab = np.ascontiguousarray(view.ids == y[:, None], dtype=np.uint8)
    if np.any(lab.sum(1) > 1):
        raise ValueError('Duplicate positives')
    return lab


@lru_cache(maxsize=1)
def _lib():
    with tempfile.TemporaryDirectory() as tmp:
        so = str(Path(tmp) / 'scoring.so')
        subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC',
                        str(Path(__file__).with_suffix('.cpp')), '-o', so], check=True)
        lib = ct.CDLL(so)
    ptr, num = ct.c_void_p, ct.c_int
    args = [num, num, ptr, ptr, ptr, num]
    lib.build.argtypes = args + [ptr, ct.c_uint, num, num, ptr]
    lib.build.restype = num
    lib.predict.argtypes = args + [ptr, ptr]
    lib.predict.restype = None
    return lib


def loss(p, y):
    return float(-np.log(np.where(y, p, 1-p).clip(1e-12, 1)).mean(dtype=np.float64))


def _forest(xs, ys, seed, balanced):
    lib = _lib()
    x, t, score = xs
    y, ty = ys
    leaves = 2048

    def build(i):
        tree = np.zeros((2*leaves-1, 5), dtype=np.float64)
        tree[:, 0] = -1
        depth = lib.build(*x.args(), y.ctypes.data, seed*8+i, leaves, int(balanced), tree.ctypes.data)
        return tree, depth

    def predict(view, n=None):
        args = view.args()
        n = args[0] if n is None else min(n, args[0])
        out = np.zeros((n, 10), np.float32)
        tmp = np.empty_like(out)
        for tree in trees:
            lib.predict(n, *args[1:], tree.ctypes.data, tmp.ctypes.data)
            out += tmp
        return out / len(trees)

    jobs = min(6, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    with ThreadPoolExecutor(jobs) as pool:
        trees, depths = zip(*pool.map(build, range(8)))
    prior = float(y.mean())
    tune = predict(t)
    trials = [dict(shrink=s, tune=loss((1-s)*tune+s*prior, ty)) for s in (0., .01, .05, .1)]
    s = min(trials, key=lambda a: a['tune'])['shrink']
    nodes = np.concatenate(trees)
    split = nodes[nodes[:, 0] >= 0]
    d = x.context.shape[1]
    f = split[:, 0].astype(int)
    counts = np.bincount(f, minlength=d+34)
    gain = np.bincount(f, weights=split[:, 4], minlength=d+34)
    gain /= max(gain.sum(), 1e-12)
    groups = dict(history=slice(11, 107), bank=slice(107, d), candidate=slice(d+2, None),
                  rank_score=slice(d, d+2), draft=slice(0, 11))
    train = predict(x, 8192)
    diag = dict(history=trials, shrink=s, train=loss((1-s)*train+s*prior, y[:8192]),
                depth=list(depths), leaves=[int((a[:, 0] >= 0).sum()+1) for a in trees],
                splits=counts.tolist(), importance=gain.tolist(),
                group_splits={k: int(counts[v].sum()) for k,v in groups.items()},
                group_gain={k: float(gain[v].sum()) for k,v in groups.items()})
    state = dict(trees=trees, shrink=s, prior=prior)
    return (1-s)*predict(score)+s*prior, (1-s)*tune+s*prior, diag, state


def _neural(xs, ys, seed, kind, pilot):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    n, d = xs[0].context.shape
    batch = 1024
    x, t, score = [(torch.as_tensor(v.context, device=device),
                    torch.as_tensor(v.ids, device=device, dtype=torch.long)) for v in xs]
    table = torch.as_tensor(xs[0].table, device=device)
    y = torch.as_tensor(ys[0], device=device, dtype=torch.float32)
    rank = torch.arange(10, device=device, dtype=torch.float32)[None, :, None]

    def expand(view, idx):
        a, ids = view[0][idx], view[1][idx]
        c = table[ids]
        if xs[0].masked:
            c[:, 1:] = 0.
        return torch.cat([a[:, None].expand(-1, 10, -1), rank.expand(len(a), -1, -1),
                          a[:, 1:11, None], c], dim=2)

    # Pool moments across batches, avoiding persistent expansion of context.
    moments = []
    for idx in torch.arange(n, device=device).split(batch):
        var, avg = torch.var_mean(expand(x, idx), dim=(0,1), unbiased=False)
        moments.append((len(idx)/n, var.double(), avg.double()))
    mean = sum(w*a for w, v, a in moments)
    std = sum(w*(v+(a-mean)**2) for w, v, a in moments).sqrt().float().clamp_min(1.e-4)
    mean = mean.float()
    net = (nn.Linear(d+34, 1) if kind == 'affine' else
           nn.Sequential(nn.Linear(d+34, 128), nn.ReLU(), nn.Linear(128, 1))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    rng = torch.Generator(device=device).manual_seed(seed)

    def logits(view, idx):
        return net((expand(view, idx)-mean)/std).squeeze(-1)

    @torch.no_grad()
    def predict(view):
        return torch.cat([logits(view, idx).sigmoid()
                          for idx in torch.arange(len(view[0]), device=device).split(batch)]).cpu().numpy()

    history = []
    best = float('inf')
    for epoch in range(1, 3 if pilot else 13):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(n, device=device, generator=rng).split(batch):
            opt.zero_grad(set_to_none=True)
            ce = nn.functional.binary_cross_entropy_with_logits(logits(x, idx), y[idx])
            ce.backward()
            opt.step()
            total += ce.detach()*len(idx)
        val = loss(predict(t), ys[1])
        train = float(total/n)
        if not np.isfinite(train+val):
            raise FloatingPointError('Nonfinite candidate loss')
        history.append(dict(epoch=epoch, train=train, tune=val))
        if val < best:
            best, chosen = val, epoch
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch-chosen >= 3:
            break
    net.load_state_dict(weights)
    state = dict(weights=weights, mean=mean.cpu(), std=std.cpu())
    return predict(score), predict(t), dict(history=history, epoch=chosen), state


def fit(path, xs, ys, seed, kind, pilot=False):
    """FIT/TUNE/score views and only FIT/TUNE dense token targets. Returns two N x 10
    arrays of positive-class probabilities (score then TUNE), plus diagnostics."""
    path = Path(path)
    if len(xs) != 3 or len(ys) != 2 or any(
            v.context.shape[1] != xs[0].context.shape[1] or v.masked != xs[0].masked
            or not np.array_equal(v.table, xs[0].table) for v in xs):
        raise ValueError('Inconsistent views')
    targets = [labels(x, y) for x, y in zip(xs, ys)]
    if kind in ('rf', 'balanced'):
        score, tune, diag, state = _forest(xs, targets, seed, kind == 'balanced')
    elif kind in ('affine', 'mlp'):
        score, tune, diag, state = _neural(xs, targets, seed, kind, pilot)
    else:
        raise ValueError(kind)
    for p in (score, tune):
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError('Invalid probabilities')
    diag.update(tune=loss(tune, targets[1]), distinct=int(np.unique(score.argmax(1)).size))
    path.parent.mkdir(parents=True, exist_ok=True)
    state.update(seed=seed, kind=kind, d=xs[0].context.shape[1]+34, pilot=pilot, masked=xs[0].masked)
    atomic(path, lambda tmp: joblib.dump(state, tmp))
    diag['sha'] = digest(path)
    print(path.name, diag['tune'], diag['history'], flush=True)
    return score, tune, diag
