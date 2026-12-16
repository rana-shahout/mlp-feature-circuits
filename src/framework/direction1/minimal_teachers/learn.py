"""Width search primitives. No evaluation role is accepted from the CLI."""

import math, os, time
from pathlib import Path
import torch
from torch.nn import functional as F
from ..recursive_majority.teacher import Teacher as BaseTeacher
from ..training import cpu_state, save_torch, freeze
from ..artifacts import digest, read_json, save_json
from .data import split, require


class Teacher(BaseTeacher):
    def forward(self, x):
        return self.layers[0](x) if len(self.layers) == 1 else super().forward(x)


def restore(record, device="cpu"):
    require(digest(record["path"]) == record["sha256"], "Changed teacher state")
    state = torch.load(record["path"], weights_only=True, map_location="cpu")
    require(
        state["dimensions"] == record["architecture"] and state["identity"] == record["identity"],
        "Wrong architecture or trial",
    )
    model = Teacher(record["architecture"])
    model.load_state_dict(state["weights"])
    freeze(model)
    torch.testing.assert_close(model(state["probe"]), state["output"], rtol=1e-4, atol=1e-4)
    return model.to(device)


def load_manifest(path, sha256):
    require(digest(path) == sha256, "Manifest changed")
    meta = read_json(path)
    require(
        meta["schema"] == "minimal-teachers-v1.1" and meta["run_id"] == Path(path).parent.name, "Bad manifest"
    )
    return meta


def loss(pred, y):
    return F.cross_entropy(pred, y) if y.ndim == 1 else F.mse_loss(pred, y)


@torch.no_grad()
def evaluate(net, xy, scale):
    x, y = xy
    p = torch.cat([net(z) for z in x.split(8192)])
    l = float(loss(p, y))
    score = l / scale if y.ndim == 2 else float((p.argmax(1) == y).double().mean())
    require(math.isfinite(l) and math.isfinite(score), "nonfinite")
    return dict(loss=l, score=score)


@torch.no_grad()
def remove(net, layer, k):
    ds = net.dimensions.copy()
    ds[layer + 1] -= 1
    # Width zero denotes the separately fitted affine control.
    if not ds[layer + 1]:
        require(len(ds) == 3, "Empty hidden layer")
        out = Teacher([ds[0], ds[-1]]).to(net.layers[0].weight)
        out.layers[0].weight.zero_()
        out.layers[0].bias.copy_(net.layers[-1].bias)
        return out
    out = Teacher(ds).to(net.layers[0].weight)
    keep = [i for i in range(ds[layer + 1] + 1) if i != k]
    for j, (a, b) in enumerate(zip(net.layers, out.layers)):
        b.weight.copy_(a.weight[keep] if j == layer else a.weight[:, keep] if j == layer + 1 else a.weight)
        b.bias.copy_(a.bias[keep] if j == layer else a.bias)
    return out


@torch.no_grad()
def ranked(net, layer, train, tune, cfg):
    x, y = [a[: cfg["rank_rows"]] for a in train]
    h = net.sites(x, layer + 1)[f"h{layer+1}"]
    base = loss(net(x), y)
    deltas = []
    for k in range(h.shape[1]):
        z = h.clone()
        z[:, k] = 0
        for a in net.layers[layer + 1 : -1]:
            z = a(z).relu()
        deltas.append(loss(net.layers[-1](z), y) - base)
    diffs = torch.stack(deltas).tolist()
    ids = sorted(range(len(diffs)), key=lambda k: (diffs[k], k))[: cfg["rank_candidates"]]
    scores = [(evaluate(remove(net, layer, k), tune, 1)["loss"], k) for k in ids]
    return dict(layer=layer, removed=min(scores)[1], train_delta=diffs, tune=scores)


class Study:
    def __init__(self, raw, cfg, task, device="cuda"):
        self.cfg = cfg
        self.raw = raw
        self.task = task
        self.device = device
        self.root = raw / task
        self.root.mkdir(exist_ok=True)
        self.meta = dict(data=read_json(raw / "data.json"), tasks=cfg["tasks"])
        self.data_hash = digest(raw / "data.json")
        group, self.dim, self.outputs, self.depth, self.floor = cfg["tasks"][task]
        self.reg = group == "absolute"
        self.rates, self.batch, self.epochs, self.patience, self.decay = cfg["training"][
            "signed" if group == "overlap" else group
        ]
        self.train, self.tune, self.width = [
            split(self.meta, task, r, device)[:2] for r in ["TRAIN", "TUNE", "WIDTH"]
        ]
        self.challenge = (
            split(self.meta, task, "CHALLENGE_VAL", device)[:2] if group in ("signed", "overlap") else None
        )
        self.scale = (
            float(split(self.meta, task, "FIT")[1].double().var(0, unbiased=False).mean())
            if self.reg
            else 1.0
        )
        y = self.train[1]
        if self.reg:
            self.constant = float(F.mse_loss(y.mean(0).expand_as(y), y)) / self.scale
        else:
            self.constant = float(torch.bincount(y).max()) / len(y)
            require(0.05 < self.constant < 0.95, "degenerate labels")

    def fit(self, w, seed, lr, route="screen", parent=None, layer=None):
        name = f"{route}-{w}-{seed}-{lr}"
        file = self.root / (name + ".json")
        state = self.root / (name + ".pt")
        ident = dict(
            task=self.task,
            seed=seed,
            lr=lr,
            route=route,
            width=w,
            source=self.data_hash,
            parent=parent["sha256"] if parent else None,
            layer=layer,
            config=digest(self.raw / "config.yaml"),
        )
        if file.exists():
            r = read_json(file)
            require(r["identity"] == ident, "Stale trial")
            restore(r)
            return r
        t = time.monotonic()
        torch.manual_seed(seed)
        cuts = []
        if parent:
            net = restore(parent, self.device)
            for j in ([layer] if layer is not None else range(len(net.layers) - 1)):
                cut = ranked(net, j, self.train, self.tune, self.cfg)
                net = remove(net, j, cut["removed"])
                cuts.append(cut)
        else:
            net = Teacher([self.dim] + ([w] * (self.depth - 1) if w else []) + [self.outputs]).to(self.device)
        before = evaluate(net, self.tune, self.scale)
        net.train().requires_grad_(True)
        x, y = self.train
        gen = torch.Generator(device=self.device).manual_seed(seed)
        mult = self.cfg["strong_multiplier"] if route in ("confirm", "development") else 1
        cap = self.epochs * mult
        patience = self.patience * mult
        if parent:
            cap = math.ceil(cap * self.cfg["refit_fraction"])
        gpu = self.device == "cuda"
        rate = x.new_tensor(lr) if gpu else lr
        opt = (torch.optim.Adam if self.reg else torch.optim.AdamW)(
            net.parameters(), lr=rate, weight_decay=self.decay, fused=gpu, capturable=gpu
        )
        total = x.new_zeros(())

        def update(idx):
            opt.zero_grad(set_to_none=True)
            cost = loss(net(x[idx]), y[idx])
            cost.backward()
            opt.step()
            total.add_(cost.detach() * len(idx))

        graph = None
        static = torch.empty(self.batch, dtype=torch.long, device=x.device)
        history = []
        best = None
        for epoch in range(1, cap + 1):
            if epoch == self.epochs + 1:
                if gpu:
                    rate.fill_(lr * 0.2)
                else:
                    opt.param_groups[0]["lr"] = lr * 0.2
            net.train()
            total.zero_()
            for idx in torch.randperm(len(x), device=self.device, generator=gen).split(self.batch):
                if not gpu or epoch == 1 or len(idx) != self.batch:
                    update(idx)
                    continue
                static.copy_(idx)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        update(static)
                graph.replay()
            if gpu:
                # Adam's captured counter advances once per actual minibatch.
                require(
                    int(next(iter(opt.state.values()))["step"]) == epoch * math.ceil(len(x) / self.batch),
                    "Step count",
                )
            net.eval()
            a = evaluate(net, self.tune, self.scale)
            history.append(dict(epoch=epoch, train_loss=float(total) / len(x), **a))
            rank = (a["loss"],) if self.reg else (-a["score"], a["loss"])
            if best is None or rank < best:
                best = rank
                weights = cpu_state(net)
                at = epoch
            if epoch >= self.cfg["minimum_epochs"] and epoch - at >= patience:
                break
        net.load_state_dict(weights)
        measurements = {
            k: evaluate(net, xy, self.scale)
            for k, xy in [
                ("train", self.train),
                ("tune", self.tune),
                ("width", self.width),
                ("challenge", self.challenge),
            ]
            if xy is not None
        }
        probe = self.tune[0][:32].cpu()
        cpu = Teacher(net.dimensions)
        cpu.load_state_dict(weights)
        output = cpu(probe).detach()
        torch.testing.assert_close(
            net(probe.to(self.device)).detach().cpu(), output, atol=0.0005, rtol=0.0002
        )
        save_torch(
            state,
            dict(dimensions=net.dimensions, identity=ident, weights=weights, probe=probe, output=output),
        )
        r = dict(
            identity=ident,
            architecture=net.dimensions,
            neurons=sum(net.dimensions[1:-1]),
            params=sum(p.numel() for p in net.parameters()),
            macs=sum(a.weight.numel() for a in net.layers),
            path=str(state),
            sha256=digest(state),
            best_epoch=at,
            epochs=epoch,
            cap=cap,
            early_stop=epoch < cap,
            converged=epoch - at >= min(5, patience)
            or (not self.reg and measurements["tune"]["score"] == 1)
            or (self.reg and measurements["tune"]["score"] <= self.floor),
            history=history,
            measurements=measurements,
            initial=before,
            cuts=cuts,
            gap=measurements["width"]["loss"] - measurements["train"]["loss"],
            seconds=time.monotonic() - t,
            job=os.getenv("SLURM_JOB_ID"),
            gpu=torch.cuda.get_device_name() if self.device == "cuda" else None,
        )
        restore(r)
        save_json(file, r)
        print(self.task, name, measurements["width"]["score"], round(r["seconds"], 2), flush=True)
        return r
