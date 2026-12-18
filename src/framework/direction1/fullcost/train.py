"""Two consecutive supervised optimization stages on disjoint fitting splits.

Use binary ground truth [N] int64 for both stages. The [N,27] input is always
centered by .5. No historical model parameters or features enter these controls.
"""

import math
import time

import torch
from torch.nn import functional as F

from ..budgeted import train as phase3
from ..budgeted.worker import inputs
from ..paired.worker import final
from .controls import JointControl, load

LR = .006
BATCH = 1024


def load_data(pilot=False):
    data = inputs(["TRAIN", "SELECT", "FIT", "TUNE"] + (["WIDTH"] if pilot else []))
    if not pilot:
        data["STUDENT_VAL"] = final()
    return data


def rank(row):
    return (not row["eligible"], 0 if row["eligible"] else row["relative_error"],
            -row["accuracy"], row["objective"], row["epoch"])


def _refine(net, fit, tune, calibration, epochs, seed):
    x, y = fit
    gpu = x.is_cuda
    generator = torch.Generator(device=x.device).manual_seed(seed)
    rate = x.new_tensor(LR) if gpu else LR
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.,
                            fused=gpu, capturable=gpu)
    total = x.new_zeros(())

    def step(idx):
        opt.zero_grad(set_to_none=True)
        _, logits, _ = net.predict(x[idx], training=True)
        loss = F.cross_entropy(logits, y[idx])
        loss.backward()
        opt.step()
        total.add_(loss.detach() * len(idx))

    static = torch.empty(BATCH, device=x.device, dtype=torch.long)
    history = []
    best = state = graph = None
    for epoch in range(1, epochs + 1):
        if epoch == epochs // 2 + 1:
            if gpu:
                rate.fill_(.2 * LR)
            else:
                opt.param_groups[0]["lr"] = .2 * LR
        total.zero_()
        for idx in torch.randperm(len(x), generator=generator, device=x.device).split(BATCH):
            if not gpu or epoch == 1 or len(idx) < BATCH:
                step(idx)
                continue
            static.copy_(idx)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    step(static)
            graph.replay()
        if int(next(iter(opt.state.values()))["step"]) != epoch * math.ceil(len(x) / BATCH):
            raise RuntimeError("Control step count changed")
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        if epoch % 5 and epoch != epochs:
            continue
        row = phase3._score(net, calibration, tune, epoch)
        row["train_loss"] = float(total) / len(x)
        history.append(row)
        if best is None or rank(row) < rank(best):
            best = row
            state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        elif epoch - best["epoch"] >= 40:
            break
    net.load_state_dict(state)
    return history, best


def fit(data, seed, readout_seed, d, k, width, pilot=False):
    """Train both layers from scratch. Select on SELECT, then TUNE only."""
    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = JointControl(d, k, width, seed, readout_seed).to(device)
    train, select, fitting, tune = (
        phase3._inputs(data[role], True, device) for role in ("TRAIN", "SELECT", "FIT", "TUNE"))
    initial, first = phase3._optimize(net, train, select, LR, 5 if pilot else 60, seed)
    history, best = _refine(net, fitting, tune, train[0], 5 if pilot else 200, readout_seed)
    net.cpu().eval().requires_grad_(False)
    n, m = initial[-1]["epoch"], history[-1]["epoch"]
    record = dict(model=f"e2e-{d}-{k}-{width}", seed=seed, readout_seed=readout_seed,
                  d=d, k=k, width=width, pilot=pilot, threshold=best["threshold"],
                  center=.5, normalization=None, fallback=not best["eligible"],
                  train_history=initial, train_best_epoch=first["epoch"], history=history,
                  best_epoch=best["epoch"], epochs=m, train_epochs=n, lr=LR,
                  steps=n*math.ceil(len(train[0])/phase3.BATCH) + m*math.ceil(len(fitting[0])/BATCH),
                  examples=n*len(train[0]) + m*len(fitting[0]), seconds=time.monotonic()-start,
                  encoder=[p.tolist() for p in net.encoder.affine.parameters()],
                  weights=[p.tolist() for p in net.readout.parameters()])
    encoder, readout = load(record)
    role = "WIDTH" if pilot else "STUDENT_VAL"
    x, y = phase3._inputs(data[role], True, "cpu")
    z = encoder(x)
    logits = readout(z)
    if not torch.equal(z, net.encoder(x)) or not torch.equal(logits, net.readout(z)):
        raise ValueError("Deployment replay failed")
    record.update(assessment=role, accuracy=int((logits.argmax(1) == y).sum()) / len(y),
                  l0=int((z > 0).sum()) / len(y))
    return record
