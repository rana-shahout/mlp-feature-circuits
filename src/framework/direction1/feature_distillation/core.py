"""Student fits on immutable codes. No teacher, feature or class-label updates."""

import math
from statistics import mean
import torch
from torch import nn
from ..training import save_torch, cpu_state
from ..cart.site_sources import require


def layers(net):
    return list(net.layers) if hasattr(net, "layers") else [net.W1, net.W2]


def parts(net, site):
    net.eval().requires_grad_(False)
    seq = []
    for i, l in enumerate(layers(net)):
        if i:
            seq.append(nn.ReLU())
        seq.append(l)
    require(site in ("x", "h1"), "unknown site")
    cut = 2 if site == "h1" else 0
    return nn.Sequential(*seq[:cut]).eval(), nn.Sequential(*seq[cut:]).eval()


def mlp(dim, shape, q):
    seq = []
    for w in shape:
        seq.extend([nn.Linear(dim, w), nn.ReLU()])
        dim = w
    return nn.Sequential(*seq, nn.Linear(dim, q))


def costs(prefix, enc, g):
    out = {}
    for key, m in zip(("prefix", "e", "g"), (prefix, enc, g)):
        aff = [l for l in m.modules() if isinstance(l, nn.Linear)]
        out[key + "_macs"] = sum(l.weight.numel() for l in aff)
        out[key + "_params"] = sum(x.numel() for x in m.parameters())
        out[key + "_buffers"] = sum(x.numel() for x in m.buffers())
        out[key + "_biases"] = sum(l.bias.numel() for l in aff if l.bias is not None)
    for k in ("macs", "params", "buffers", "biases"):
        out["total_" + k] = sum(out[x + "_" + k] for x in ("prefix", "e", "g"))
    out["frozen"] = out["total_params"] - out["g_params"]
    return out


def variance(y):
    return float(y.double().var(0, correction=0).sum().clamp_min(1e-12))


def metrics(pred, y, t, v, prob=False):
    require(pred.shape == y.shape and torch.isfinite(pred).all(), "invalid predictions")
    a = pred.argmax(1)
    teacher = y.argmax(1)
    acc = float((a == t).double().mean())
    ref = float((teacher == t).double().mean())
    result = dict(
        accuracy=acc,
        teacher=ref,
        drop=ref - acc,
        drop_pp=100 * (ref - acc),
        agreement=float((a == teacher).double().mean()),
        rows=len(y),
    )
    if not prob:
        result["nmse"] = float((pred.double() - y).square().sum(1).mean() / v)
    return result


def rms(z):
    # Bound amplification of FIT-rare coordinates using only FIT energy.
    energy = z.square().mean(0)
    floor = energy.mean().sqrt()
    return energy.sqrt().clamp_min(torch.where(floor > 0, floor, 1.0))


def fold(m, scale):
    with torch.no_grad():
        m[0].weight.div_(scale)
    return m.eval()


def affine(z, y, grid):
    # Centered tall-skinny QR followed by SVD of R avoids squaring the condition number.
    x = z.double()
    t = y.double()
    xm, ym = x.mean(0), t.mean(0)
    x -= xm
    mat = torch.cat([x, t - ym], 1)
    r = torch.linalg.qr(mat, mode="r").R
    n = z.shape[1]
    u, s, vh = torch.linalg.svd(r[:, :n], full_matrices=False)
    rhs = u.T @ r[:, n:]
    for lam in grid:
        factor = (
            s / (s.square() + len(x) * lam)
            if lam
            else torch.where(s > s.max() * max(x.shape) * torch.finfo(s.dtype).eps, 1 / s, 0.0)
        )
        w = vh.T @ (factor[:, None] * rhs)
        m = mlp(n, [], y.shape[1])
        with torch.no_grad():
            m[0].weight.copy_(w.T)
            m[0].bias.copy_(ym - xm @ w)
        yield lam, m


def train(path, identity, cfg, z, y, xv, yv, v, stop=None):
    seed = identity["student"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    scale = rms(z)
    x = z / scale
    val = xv / scale
    model = mlp(x.size(1), identity["shape"], y.size(1)).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=identity["lr"], weight_decay=0.0, foreach=True)
    hist = []
    best = None
    stale = epoch = 0
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        require(state["identity"] == identity, "changed student inputs")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.set_state(state["rng"])
        hist, best, stale, epoch = (state[k] for k in ("hist", "best", "stale", "epoch"))
    while epoch < cfg["epochs"] and (epoch < cfg["minimum"] or stale < cfg["patience"]):
        epoch += 1
        total = y.new_zeros(())
        for idx in torch.randperm(len(x), generator=rng).to(x.device).split(cfg["batch"]):
            loss = (model(x.index_select(0, idx)) - y.index_select(0, idx)).square().sum(1).mean() / v
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        if epoch % cfg["interval"] and epoch != cfg["epochs"]:
            continue
        with torch.no_grad():
            value = float((model(val) - yv).square().sum(1).mean() / v)
        require(math.isfinite(value), "nonfinite validation")
        hist.append(
            dict(
                epoch=epoch,
                steps=epoch * math.ceil(len(x) / cfg["batch"]),
                fit_online=float(total / len(x)),
                validation=value,
            )
        )
        if best is None or value < best[0]:
            best = (value, epoch, cpu_state(model))
            stale = 0
        else:
            stale += 1
        if (
            epoch % 10 == 0
            or epoch == stop
            or epoch == cfg["epochs"]
            or (epoch >= cfg["minimum"] and stale >= cfg["patience"])
        ):
            save_torch(
                path,
                dict(
                    identity=identity,
                    epoch=epoch,
                    model=cpu_state(model),
                    opt=opt.state_dict(),
                    rng=rng.get_state(),
                    hist=hist,
                    best=best,
                    stale=stale,
                ),
            )
        if epoch == stop:
            return
    model.load_state_dict(best[2])
    return fold(model.cpu(), scale.cpu()), hist, best[1]


def passes(a, target):
    return (
        a["drop"] <= 0.005 + 1e-12
        and a["agreement"] >= 0.99
        and (target == "behavior" or a["nmse"] <= 0.01)
    )


def rank(a):
    return a["g_params"], a["g_macs"], len(a["shape"]), a["shape"], a["method"]


def shortlist(rows, original):
    require(all(a["split"] == "validation" for a in rows), "validation only")
    ordered = sorted(rows, key=rank)
    keep = []

    def add(a):
        if a not in keep and len(keep) < 6:
            keep.append(a)

    for shape in ([], original):
        add(next(a for a in ordered if a["shape"] == shape))
    best = min(ordered, key=lambda a: (a["nmse"], rank(a)))
    winners = [next((a for a in ordered if passes(a, t)), best) for t in ("behavior", "logit")]
    for a in winners:
        add(a)
    for a in winners:
        cheaper = [b for b in ordered if b["g_params"] < a["g_params"] and b not in keep]
        if cheaper:
            add(cheaper[-1])
    while len(keep) < min(6, len(rows)):
        add(
            max(
                (a for a in ordered if a not in keep),
                key=lambda a: min(abs(math.log(a["g_params"] / b["g_params"])) for b in keep),
            )
        )
    return keep


def select(groups):
    result = {}
    for rows in groups:
        require(
            sorted(a["replica"] for a in rows) == list(range(1, 6))
            and all(a["split"] == "validation" for a in rows),
            "unpaired validation",
        )
        a = rows[0] | {k: mean(b[k] for b in rows) for k in ("nmse", "drop", "agreement", "accuracy")}
        for t in ("behavior", "logit"):
            n = sum(passes(b, t) for b in rows)
            for rule in ("smallest", "robust", "total"):
                if not (n == 5 if rule == "robust" else passes(a, t)):
                    continue
                key = t + "_" + rule
                score = lambda r: ((r["total_macs"],) if rule == "total" else ()) + rank(r)
                if key not in result or score(a) < score(result[key]):
                    result[key] = a | dict(
                        count=n,
                        worst_nmse=max(b["nmse"] for b in rows),
                        worst_drop=max(b["drop"] for b in rows),
                        worst_agreement=min(b["agreement"] for b in rows),
                    )
    return result
