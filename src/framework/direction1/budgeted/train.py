"""Phase 3 affine T2 encoders. Training and SELECT are the only fitting inputs.

x is [N,27] binary float32. y is [N] long ground truth for TC/JOINT only.
The canonical exported representation is the CPU float32 deployment transform
with columns in affine row order. No reconstruction or task head enters it.
"""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import atomic, digest
from ..dictionary.calibration import calibrate_deployment
from ..dictionary.gates import Encoder

BATCH = 2048
CALIBRATION = 8192
TOLERANCE = .10


class Dictionary(nn.Module):
    def __init__(self, method, d, k):
        super().__init__()
        if method not in ("Random", "SAE", "TC", "JOINT") or not 0 <= k <= d:
            raise ValueError("Unsupported encoder")
        self.encoder = Encoder(27, d, "batchtopk" if k else "relu", k, torch.full((27,), .5), .5)
        # Provide positive candidates even at 75% activity. Calibration cannot
        # increase activity above the number of strictly positive scores.
        nn.init.constant_(self.encoder.affine.bias, .5 if k else 0.)
        self.native = nn.Linear(d, 2) if method in ("TC", "JOINT") else None
        self.reconstruct = nn.Linear(d, 27) if method in ("SAE", "JOINT") else None

    def predict(self, x, training=False):
        h = self.encoder.activate(self.encoder.scores(x), train_gate=training)
        logits = self.native(h) if self.native is not None else None
        rec = self.reconstruct(h) if self.reconstruct is not None else None
        return h, logits, rec


def losses(x, y, logits, rec):
    """Normalize by the constant balanced predictors, then weight tasks equally."""
    ce = F.cross_entropy(logits, y) / math.log(2.) if logits is not None else None
    mse = F.mse_loss(rec, x) / .25 if rec is not None else None
    total = (mse + ce) / 2 if mse is not None and ce is not None else (ce if mse is None else mse)
    return total, ce, mse


def _inputs(pair, supervised, device):
    x = torch.as_tensor(pair[0], device=device, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != 27 or not len(x) or not ((x == 0) | (x == 1)).all():
        raise ValueError("Expected binary T2 inputs")
    y = None
    if supervised:
        y = torch.as_tensor(pair[1], device=device)
        if y.dtype != torch.long or y.shape != (len(x),) or not ((y == 0) | (y == 1)).all():
            raise ValueError("Expected binary class indices")
    return x, y


@torch.no_grad()
def _score(net, x, select, epoch):
    enc = net.encoder
    k = enc.k
    cal = calibrate_deployment(enc, x[:CALIBRATION], BATCH, "fit_global_quantile_v1") if k else None
    vx, vy = select
    h, logits, rec = net.predict(vx)
    total, ce, mse = losses(vx, vy, logits, rec)
    if not torch.isfinite(h).all() or (total is not None and not torch.isfinite(total)):
        raise FloatingPointError("Nonfinite encoder")
    freq = (h > 0).sum(0)
    l0 = int(freq.sum()) / len(h)
    positive_fraction = int((enc.scores(vx) > 0).sum()) / h.numel()
    delta = abs(l0 - k) / k if k else 0.
    return dict(epoch=epoch, calibration=cal, threshold=float(enc.cutoff), l0=l0,
                positive_l0=positive_fraction * h.shape[1], positive_fraction=positive_fraction,
                dead_fraction=int((freq == 0).sum()) / len(freq),
                relative_error=delta if k else None, eligible=delta <= TOLERANCE,
                objective=float(total) if total is not None else None,
                classification=float(ce) if ce is not None else None,
                reconstruction=float(mse) if mse is not None else None,
                accuracy=int((logits.argmax(1) == vy).sum()) / len(h) if logits is not None else None)


def rank(row):
    return (not row["eligible"], 0. if row["eligible"] else row["relative_error"],
            row["objective"], row["epoch"])


def _optimize(net, data, val, lr, epochs, seed):
    x, y = data
    gpu = x.is_cuda
    gen = torch.Generator(device=x.device).manual_seed(seed)
    rate = x.new_tensor(lr) if gpu else lr
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0., fused=gpu, capturable=gpu)
    total = x.new_zeros(())

    def update(idx):
        opt.zero_grad(set_to_none=True)
        xb = x[idx]
        _, logits, rec = net.predict(xb, training=True)
        cost, _, _ = losses(xb, y[idx] if y is not None else None, logits, rec)
        cost.backward()
        opt.step()
        total.add_(cost.detach() * len(idx))

    static = torch.empty(BATCH, device=x.device, dtype=torch.long)
    history = []
    best = state = graph = None
    for epoch in range(1, epochs + 1):
        if epoch == epochs // 2 + 1 and epoch > 1:
            if gpu:
                rate.fill_(.2 * lr)
            else:
                opt.param_groups[0]["lr"] = .2 * lr
        total.zero_()
        for idx in torch.randperm(len(x), generator=gen, device=x.device).split(BATCH):
            if not gpu or epoch == 1 or len(idx) < BATCH:
                update(idx)
                continue
            static.copy_(idx)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(static)
            graph.replay()
        if int(next(iter(opt.state.values()))["step"]) != epoch * math.ceil(len(x) / BATCH):
            raise RuntimeError("Optimizer step count changed")
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        if epoch % 5 and epoch != epochs:
            continue
        row = _score(net, x, val, epoch)
        row["train_loss"] = float(total) / len(x)
        history.append(row)
        if best is None or rank(row) < rank(best):
            best = row
            state = {key: t.detach().cpu().clone() for key, t in net.state_dict().items()}
    net.load_state_dict(state)
    return history, best


@torch.no_grad()
def _deploy(net, x):
    return tuple(None if t is None else t.numpy() for t in net.predict(torch.as_tensor(x, dtype=torch.float32)))


def load(record, x):
    path = Path(record["checkpoint"])
    if digest(path) != record["sha256"]:
        raise ValueError("Changed encoder checkpoint")
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if any(record[key] != val for key, val in ckpt["identity"].items()):
        raise ValueError("Encoder identity mismatch")
    with torch.random.fork_rng(devices=[]):
        net = Dictionary(record["method"], record["d"], record["k"])
    net.load_state_dict(ckpt["state"])
    if float(net.encoder.cutoff) != record["threshold"]:
        raise ValueError("Deployment threshold changed")
    return _deploy(net, x)


def fit(root, method, d, k, seed, lr, epochs, train, select):
    """Run a single paired recipe, retaining its best deployable checkpoint."""
    frozen = method == "Random"
    if not frozen and (epochs < 1 or lr <= 0):
        raise ValueError("Invalid recipe")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Dictionary(method, d, k).to(device)
    data = _inputs(train, net.native is not None, device)
    val = _inputs(select, net.native is not None, device)
    if frozen:
        best = _score(net, data[0], val, 0)
        history, converged = [best], None
    else:
        history, best = _optimize(net, data, val, lr, epochs, seed)
        stable = (len(history) >= 3 and
                  abs(history[-1]["objective"] - history[-3]["objective"]) <= .01 * history[-3]["objective"])
        converged = stable or best["epoch"] <= epochs - 10
    path = Path(root).resolve() / f"{method}-{d}-{k}-{seed}-{lr}-{epochs}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    ident = dict(method=method, d=d, k=k, seed=seed, lr=lr, epochs=epochs,
                 best_epoch=best["epoch"], threshold=best["threshold"])
    net.cpu()
    checkpoint = dict(identity=ident, state=net.state_dict())
    atomic(path, lambda p: torch.save(checkpoint, p))
    record = dict(best, **ident, checkpoint=str(path), sha256=digest(path), history=history,
                  converged=converged, fallback=not best["eligible"], batch=BATCH,
                  gate=net.encoder.mechanism, center=.5, feature_order=list(range(d)))
    before = _deploy(net, select[0])
    after = load(record, select[0])
    if any(a is not None and a.tobytes() != b.tobytes() for a, b in zip(before, after)):
        raise ValueError("Deployment replay mismatch")
    return record


def random(root, d, k, seed, train, select):
    return fit(root, "Random", d, k, seed, 0., 0, train, select)
