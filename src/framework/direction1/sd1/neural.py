"""SD1. h[N,576] alone enters each dictionary. Only B appends frozen e(b)
to the classifier. Full vocabulary targets A=b, O=observed, B=y. No logits
from the transformer. Confine validation to scoring a finished confirmation fit.
"""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import atomic, digest
from ..scaling.train import ce, fit, norm, standard

V = 49152
TARGET = {"A": "b", "O": "observed", "B": "y"}


class Encoder(nn.Module):
    def __init__(self, method, width, arm):
        super().__init__()
        self.encoder = nn.Linear(576, width)
        nn.init.zeros_(self.encoder.bias)
        self.rec = nn.Linear(width, 576) if method in ("JOINT", "SAE") else None
        d = width + 576 * (arm == "B")
        self.head = nn.Linear(d, V) if method in ("JOINT", "TC") else None

    def loss(self, x, y):
        h = x[:, :576]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda and torch.is_grad_enabled()):
            z = self.encoder(h).relu()
            rec = F.mse_loss(self.rec(z), h) if self.rec else None
            if self.head is None:
                return rec
            logits = self.head(torch.cat((z, x[:, 576:]), 1))
        task = ce(logits, y)
        return task if rec is None else .5 * (task / math.log(V) + rec)


class Probe(nn.Module):
    def __init__(self, d, mlp):
        super().__init__()
        self.hidden = nn.Linear(d, 128) if mlp else None
        self.head = nn.Linear(128 if mlp else d, V)

    def forward(self, x):
        return self.head(self.hidden(x).relu() if self.hidden else x)

    def loss(self, x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda and torch.is_grad_enabled()):
            logits = self(x)
        return ce(logits, y)


def path_for(root, arm, method, width, seed, n, pilot=False):
    prefix = "pilot-" if pilot else ""
    return Path(root)/"neural"/f"{prefix}{arm}-{method}-{width}-{seed}-{n}"/"encoder.pt"


def _save(path, state):
    atomic(path, lambda tmp: torch.save(state, tmp))
    checksum = digest(path)
    atomic(path.with_suffix(".sha256"), lambda tmp: tmp.write_text(checksum))


def _read(path):
    if digest(path) != path.with_suffix(".sha256").read_text():
        raise ValueError(f"Changed neural checkpoint {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _weights(net):
    return {k: w.cpu() for k, w in net.state_dict().items()}


def _cfg(n, pilot):
    return dict(batch=2048, lr=.004, epochs=2 if pilot else (8 if n <= 100000 else 5))


def _raw(rows, embedding, arm, n=None):
    h = rows["h"][:n].float()
    if arm == "B":
        return torch.cat((h, embedding[rows["b"][:n]].float()), 1)
    return h


def _labels(rows, arm, n=None):
    y = rows[TARGET[arm]][:n].long()
    if (n is not None and len(y) != n) or not ((y >= 0) & (y < V)).all():
        raise ValueError("Wrong SD1 sample or target")
    return y


def train(root, arm, method, width, seed, n, pilot=False):
    from . import data
    path = path_for(root, arm, method, width, seed, n, pilot)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.with_suffix(".sha256").exists():
        _read(path)
        return path
    if arm not in TARGET or method not in ("RAW", "RANDOM", "TC", "SAE", "JOINT"):
        raise ValueError("Unknown SD1 condition")
    if (method == "RAW") != (width == 0):
        raise ValueError("Width zero reserved for RAW")
    state = dict(arm=arm, method=method, width=width, seed=seed, n=n, pilot=pilot,
                 cfg=_cfg(n, pilot), weights={})
    if method != "RAW":
        token = method in ("TC", "JOINT")
        embedding = data.embedding(root) if arm == "B" and token else None
        def prep(split, count=None):
            rows = data.load(root, split, pilot)
            x = _raw(rows, embedding, arm if token else "A", count)
            y = _labels(rows, arm, count) if token else torch.zeros(len(x), dtype=torch.long)
            return x.cuda(), y.cuda()
        torch.manual_seed(seed)
        net = Encoder(method, width, arm).cuda()
        x, y = prep("TRAIN", n)
        stats = norm(x)
        state["norm"] = tuple(v.cpu() for v in stats)
        if method != "RANDOM":
            vx, vy = prep("SELECT")
            state["training"] = fit(net, (standard(x, stats), y), (standard(vx, stats), vy),
                                    seed, state["cfg"])
        state["weights"] = _weights(net)
    _save(path, state)
    return path


@torch.no_grad()
def _transform(state, rows, embedding, ablate=False, native=False):
    h = rows["h"].float()
    w = state["weights"]
    if w:
        mu, inv = state["norm"]
        z = F.linear(standard(h, (mu[:576], inv[:576])),
                     w["encoder.weight"], w["encoder.bias"]).relu()
    else:
        z = h
    if state["arm"] == "B":
        e = embedding[rows["b"]].float()
        if native:
            e = standard(e, (mu[576:], inv[576:]))
        if ablate:
            e = torch.zeros_like(e)
        z = torch.cat((z, e), 1)
    return z.contiguous()


def transform(path, split_dict, embedding, ablate=False):
    """Deploy a frozen CPU encoder. Tree inputs retain unscaled embedding coordinates."""
    return _transform(_read(Path(path)), split_dict, embedding, ablate)


@torch.no_grad()
def _rank(fn, x):
    result = []
    for chunk in x.split(1024):
        scores = fn(chunk.cuda()).float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite token scores")
        # argmax returns the first tied ID. Repeat only for the five reported ranks.
        ids = []
        for _ in range(5):
            idx = scores.argmax(1, keepdim=True)
            ids.append(idx)
            scores.scatter_(1, idx, -torch.inf)
        result.append(torch.cat(ids, 1).cpu())
    return torch.cat(result)


def heads(root, path, pilot=False, ablate=False):
    from . import data
    path = Path(path)
    state = _read(path)
    ref = digest(path)
    arm, seed, n = state["arm"], state["seed"], state["n"]
    if state["pilot"] != pilot or (ablate and arm != "B"):
        raise ValueError("Wrong scoring condition")
    embedding = data.embedding(root) if arm == "B" else None
    scoring = "SCREEN" if pilot or n <= 100000 else "VAL"
    names = ["affine", "mlp"]
    if state["method"] == "RAW":
        names.extend(["pooled-affine", "pooled-mlp"])
    if "head.weight" in state["weights"] and not ablate:
        names.append("native")
    def pair(split, count=None):
        rows = data.load(root, split, pilot)
        if count is not None:
            rows = {k: rows[k][:count] for k in ("b", "h", TARGET[arm])}
        return _transform(state, rows, embedding, ablate).cuda(), _labels(rows, arm, count).cuda()
    def train_probe(name, x, y, vx, vy):
        pooled = name.startswith("pooled-")
        torch.manual_seed(seed + 1)
        net = Probe(x.shape[1], name.endswith("mlp")).cuda()
        info = {}
        if pooled:
            a, b = pair("TRAIN", n)
            c, d = pair("SELECT")
            stats = norm(a)
            info["training"] = fit(net, (standard(a, stats), b), (standard(c, stats), d),
                                   seed, state["cfg"])
            del a, b, c, d
        else:
            stats = norm(x)
        info["fitting"] = fit(net, (standard(x, stats), y), (standard(vx, stats), vy),
                              seed + 1, state["cfg"], init=not pooled)
        info.update(norm=tuple(v.cpu() for v in stats), weights=_weights(net))
        return info
    result = {}
    pairs = None
    for name in names:
        out = path.parent / (("ablated-" if ablate else "") + name + ".pt")
        if out.with_suffix(".sha256").exists():
            info = _read(out)
            if info["encoder"] != ref or info["split"] != scoring:
                raise ValueError("Changed SD1 parent checkpoint or scoring split")
            result[name] = info["top5"]
            continue
        native = name == "native"
        if native:
            w = state["weights"]
            weight, bias = w["head.weight"].cuda(), w["head.bias"].cuda()
            def predict(x):
                return F.linear(x, weight, bias)
            info = {}
        else:
            if pairs is None:
                pairs = (*pair("FIT", n), *pair("TUNE"))
            info = train_probe(name, *pairs)
            net = Probe(pairs[0].shape[1], name.endswith("mlp"))
            net.load_state_dict(info["weights"])
            net.cuda().eval()
            stats = tuple(v.cuda() for v in info["norm"])
            def predict(x):
                return net(standard(x, stats))
        ev = _transform(state, data.load(root, scoring, pilot), embedding, ablate, native)
        result[name] = _rank(predict, ev)
        info.update(encoder=ref, split=scoring, top5=result[name])
        _save(out, info)
        if not native:
            del net
    return result
