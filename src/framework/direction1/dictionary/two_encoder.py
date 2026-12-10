"""Two independent layer-input projections with one shared gate and logit head."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..training import cpu_state, save_torch
from .general_training import stability


RECIPE = "two_encoder_output_crosscoder_relu_v1"
MODES = {"input": (True, False), "hidden": (False, True), "mixed": (True, True)}


def statistics(values):
    mean = values.mean(0)
    scale = (values-mean).square().sum(1).mean().sqrt()
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Degenerate FIT normalization")
    return mean, scale


class Encoder(nn.Module):
    def __init__(self, d, m, width, mode):
        super().__init__()
        first, second = MODES[mode]
        self.encoder1 = nn.Linear(d, width, bias=False) if first else None
        self.encoder2 = nn.Linear(m, width, bias=False) if second else None
        self.b_enc = nn.Parameter(torch.zeros(width))
        self.register_buffer("mean1", torch.zeros(d))
        self.register_buffer("mean2", torch.zeros(m))
        self.register_buffer("scale1", torch.ones(()))
        self.register_buffer("scale2", torch.ones(()))

    def normalize_x1(self, x):
        return (x-self.mean1)/self.scale1

    def normalize_x2(self, h):
        return (h-self.mean2)/self.scale2

    def normalized(self, x, h):
        return (self.normalize_x1(x) if self.encoder1 is not None else None,
                self.normalize_x2(h) if self.encoder2 is not None else None)

    def project(self, x, h, indices=None, *, omit=None):
        scores = self.b_enc if indices is None else self.b_enc[indices]
        for name, layer, values in (("input", self.encoder1, x), ("hidden", self.encoder2, h)):
            if layer is not None and name != omit:
                weight = layer.weight if indices is None else layer.weight[indices]
                scores = scores + F.linear(values, weight)
        return scores.relu()

    def forward(self, x, h, indices=None):
        return self.project(*self.normalized(x, h), indices)


class Dictionary(nn.Module):
    def __init__(self, d, m, q, width, mode):
        super().__init__()
        self.encoder = Encoder(d, m, width, mode)
        self.decoder = nn.Linear(width, q)
        self.register_buffer("mean_y", torch.zeros(q))
        self.register_buffer("scale_y", torch.ones(()))

    @torch.no_grad()
    def normalize_fit(self, x, h, y):
        for name, values in (("1", x), ("2", h), ("_y", y)):
            mean, scale = statistics(values)
            owner = self if name == "_y" else self.encoder
            getattr(owner, "mean"+name).copy_(mean)
            getattr(owner, "scale"+name).copy_(scale)

    def encode(self, x, h):
        return self.encoder(x, h)

    def forward(self, x, h):
        z = self.encode(x, h)
        return z, self.decoder(z)

    def penalty(self, z):
        return (z * torch.linalg.vector_norm(self.decoder.weight, dim=0)).sum(1).mean()


def export_encoder(path, model, teacher, contract):
    save_torch(path, dict(recipe=RECIPE, contract=contract, encoder=cpu_state(model.encoder),
                         prefix=cpu_state(teacher.W1) if model.encoder.encoder2 is not None else None))


def load_encoder(path, expected=None):
    data = torch.load(path, weights_only=True, map_location="cpu")
    spec = data["contract"]
    if (data["recipe"] != RECIPE or (expected is not None and spec != expected)
            or spec["sites"] != [k for k, used in zip(("input", "hidden_post_relu"), MODES[spec["mode"]]) if used]):
        raise ValueError("Invalid two-encoder export identity")
    enc = Encoder(spec["d"], spec["m"], spec["width"], spec["mode"])
    enc.load_state_dict(data["encoder"])
    pre = None
    if enc.encoder2 is not None:
        pre = nn.Linear(spec["d"], spec["m"])
        pre.load_state_dict(data["prefix"])
        pre.eval().requires_grad_(False)
    elif data["prefix"] is not None:
        raise ValueError("Unexpected frozen prefix")
    return enc.eval().requires_grad_(False), pre


@torch.no_grad()
def score(model, bank, batch, omit=None, detail=False):
    x, h, y, labels = bank
    norms = torch.linalg.vector_norm(model.decoder.weight, dim=0)
    sums = torch.zeros(5, device=y.device, dtype=torch.float64)
    counts = torch.zeros(len(norms), device=y.device, dtype=torch.long)
    histogram = counts.new_zeros(len(norms)+1)
    changed = torch.zeros(2, device=y.device, dtype=torch.float64)
    classes = y.shape[1]
    hits, amounts = counts.new_zeros(classes), counts.new_zeros(classes)
    for start in range(0, len(y), batch):
        ids = slice(start, start+batch)
        xx, hh = (a[ids] if a is not None else None for a in (x, h))
        z = model.encoder.project(xx, hh, omit=omit)
        if omit:
            full = model.encoder.project(xx, hh)
            changed += torch.stack(((full-z).square().sum(), ((z>0)!=(full>0)).sum())).double()
        pred = model.decoder(z)*model.scale_y+model.mean_y
        p, t = pred.argmax(1), y[ids].argmax(1)
        correct = p == labels[ids]
        active = z > 0
        sums += torch.stack((((pred-y[ids])/model.scale_y).square().sum(), (z*norms).sum(),
                             active.sum(), (p==t).sum(), correct.sum())).double()
        if detail:
            counts += active.sum(0)
            histogram += torch.bincount(active.sum(1), minlength=len(histogram))
            amounts += torch.bincount(labels[ids], minlength=classes)
            hits += torch.bincount(labels[ids][correct], minlength=classes)
    nmse, penalty, l0, agreement, accuracy = (sums/len(y)).tolist()
    out = dict(nmse={"output": nmse}, penalty=penalty, l0=l0, agreement=agreement, accuracy=accuracy)
    if omit:
        out.update(code_mse=float(changed[0]/(len(y)*len(norms))), gate_changes_per_example=float(changed[1]/len(y)))
    if detail:
        out.update(frequency=(counts/len(y)).tolist(), histogram=histogram.tolist(),
                   inactive=float((counts==0).float().mean()),
                   balanced_accuracy=float((hits[amounts>0]/amounts[amounts>0]).mean()))
    return out


def optimize(fit, select, spec, options, path, *, stop=None):
    x, h, y, _ = fit
    torch.manual_seed(spec["seed"])
    model = Dictionary(x.shape[1], h.shape[1], y.shape[1], spec["width"], spec["mode"]).to(x)
    model.normalize_fit(x, h, y)
    def prepare(data):
        x, h, y, labels = data
        return (*model.encoder.normalized(x, h), y, labels)
    a, b = prepare(fit), prepare(select)
    target = (y-model.mean_y)/model.scale_y
    opt = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=0.)
    rng = torch.Generator(device=x.device).manual_seed(spec["seed"])
    age = torch.zeros(spec["width"], dtype=torch.long, device=x.device)
    ever = torch.zeros_like(age, dtype=torch.bool)
    start, history, selected, best = 0, [], None, None
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["identity"] != spec:
            raise ValueError("Incompatible training checkpoint")
        model.load_state_dict(saved["last"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sampler"])
        age.copy_(saved["age"])
        ever.copy_(saved["ever"])
        start, history, selected, best = (saved[k] for k in ("step", "history", "selected", "best"))
    cap, warmup, coefficient = spec["steps"], spec["warmup"], spec["lambda"]
    batch = options["batch"]
    offsets = torch.arange(1, batch+1, device=x.device)[:, None]
    for step in range(start+1, min(stop or cap, cap)+1):
        idx = torch.randint(len(x), (batch,), generator=rng, device=x.device)
        z = model.encoder.project(*(data[idx] if data is not None else None for data in a[:2]))
        strength = coefficient*min(1., step/max(1, warmup))
        loss = (model.decoder(z)-target[idx]).square().sum(1).mean()+strength*model.penalty(z)
        lr = options["lr"]*min(1., step/spec["lr_warmup"])*(.1+.45*(1+math.cos(math.pi*step/cap)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            fired = torch.where(z>0, offsets, 0).amax(0)
            age.copy_(torch.where(fired>0, batch-fired, age+batch))
            ever |= fired>0
        if step % spec["evaluate"] == 0 or step == min(stop or cap, cap):
            fm, sm = (score(model, bank, 2048) for bank in (a,b))
            value, gap = sm["nmse"]["output"], sm["nmse"]["output"]-fm["nmse"]["output"]
            ok = value <= .02 and abs(gap) <= .02
            rank = (not ok, value+coefficient*sm["penalty"])
            history.append(dict(step=step, fit=fm, select=sm, lr=lr, strength=strength))
            weights = cpu_state(model)
            if step >= warmup and (best is None or rank < best):
                best = rank
                selected = dict(step=step, state=weights, ever=ever.cpu().clone(), age=age.cpu().clone(),
                                fidelity=ok)
            saved = dict(identity=spec, last=weights, selected=selected, best=best, step=step,
                         optimizer=opt.state_dict(), sampler=rng.get_state(), age=age.cpu(),
                         ever=ever.cpu(), history=history)
            save_torch(path, saved)
            print(f"step={step} mode={spec['mode']} λ={strength:g} NMSE={value:.5g} L0={sm['l0']:.4g}", flush=True)
    return model, saved, a, b


def diagnose(model, state, fit, select):
    chosen = state["selected"]
    model.load_state_dict(chosen["state"])
    window = len(fit[2])
    result = dict(fit=score(model, fit, 2048, detail=True), select=score(model, select, 2048, detail=True),
                  step=chosen["step"], fidelity=chosen["fidelity"],
                  dead_window=window, training_dead=float((chosen["age"]>=window).float().mean()),
                  never_active=float((~chosen["ever"]).float().mean()))
    result["stability_reasons"] = stability(state["history"], ["output"],
            {"stable_points":4, "relative_change":.05}, state["identity"]["warmup"])
    if state["identity"]["mode"] == "mixed":
        result["ablation"] = {site: score(model, select, 2048, omit=site) for site in ("input","hidden")}
    return result
