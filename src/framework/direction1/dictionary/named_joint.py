"""Single-site shared-code dictionaries with explicit parallel supervision."""

import torch
from torch import nn
from torch.nn import functional as F

from .gates import Encoder, topk
from .objectives import Dictionary

WEIGHTS = {
    "x": {"joint_pre": {"x": 1, "pre": 1}, "joint_three": {"x": 1, "pre": 0.5, "post": 0.5}},
    "h1": {"joint_pre": {"h1": 1, "logits": 1}},
}


@torch.no_grad()
def banks(net, x, y, site, family):
    net.eval().requires_grad_(False)
    a = torch.cat([net.W1(chunk) for chunk in x.split(2048)])
    h = a.relu()
    torch.testing.assert_close(net.W2(h), y, rtol=2e-4, atol=2e-4)
    values = {"x": x.detach(), "pre": a, "post": h, "h1": h, "logits": y.detach()}
    return values[site], {name: values[name] for name in WEIGHTS[site][family]}


class NamedJoint(Dictionary):
    prepost = False

    def __init__(self, u, targets, settings):
        nn.Module.__init__(self)
        self.settings = settings
        site = settings["site"]
        self.weights = WEIGHTS[site][settings["family"]]
        if (
            self.weights != settings["weights"]
            or set(targets) != set(self.weights)
            or settings["normalization"] != "unit"
            or settings["gate"] != "batchtopk"
            or settings.get("alternate_every")
            or settings.get("preactivation_weight")
        ):
            raise ValueError("Incompatible JOINT objective")
        width = settings["width"]
        self.encoder = Encoder(
            u.shape[1], width, "batchtopk", settings["k"], u.mean(0), settings["bandwidth"]
        ).to(u)
        var = torch.stack([targets[k].var(0, unbiased=False).mean() for k in self.weights])
        if not torch.all(torch.isfinite(var) & (var > 1e-12)):
            raise ValueError("Invalid named FIT variance")
        self.register_buffer("variance", var)
        self.register_buffer("age", torch.zeros(width, device=u.device, dtype=torch.long))
        self.decoders = nn.ModuleDict()
        # Finish the reconstruction head and align the encoder before consuming
        # any random numbers for auxiliary heads or normalizing across heads.
        with torch.no_grad():
            for name in self.weights:
                target = targets[name]
                head = nn.Linear(width, target.shape[1]).to(u)
                head.bias.copy_(target.mean(0))
                head.weight.normal_()
                self.decoders[name] = head
                if name == site:
                    layer = self.encoder.affine
                    layer.weight.copy_(F.normalize(head.weight.T, dim=1))
                    layer.bias.zero_()
                    layer.weight.mul_(
                        settings["score_scale"] / self.encoder.scores(u[:4096]).std().clamp_min(1e-6)
                    )
                    layer.bias.fill_(settings["initial_bias"])
            self.normalize()

    def heads(self):
        return [
            (head, (self.variance[i] * head.out_features / self.weights[k]).sqrt())
            for i, (k, head) in enumerate(self.decoders.items())
        ]

    def terms(self, teacher, x, y, z, *, diagnostics=False):
        predictions = {k: head(z) for k, head in self.decoders.items()}
        losses = {
            k: F.mse_loss(predictions[k], y[k].detach()) / self.variance[i] for i, k in enumerate(self.weights)
        }
        losses["main"] = sum(self.weights[k] * losses[k] for k in self.weights)
        return losses, predictions, None

    def residuals(self, targets, predictions):
        return [
            (head, (targets[k] - predictions[k]).detach(), self.variance[i], self.weights[k])
            for i, (k, head) in enumerate(self.decoders.items())
        ]

    def residual_loss(self, x, y, reconstruction, prediction, scores, dead):
        k = min(self.settings["aux_k"], int(dead.sum()))
        if not k:
            return scores.new_zeros(())
        code = topk(scores.masked_fill(~dead, 0), k)
        return sum(
            w * F.mse_loss(F.linear(code, head.weight), residual) / v
            for head, residual, v, w in self.residuals(y, reconstruction)
        )

    @torch.no_grad()
    def evaluate_named(self, x, y, batch, train_gate=False):
        counts = torch.zeros_like(self.age)
        totals = {}
        for start in range(0, len(x), batch):
            rows = slice(start, start + batch)
            u = x[rows]
            code = self.encoder.activate(self.encoder.scores(u), train_gate=train_gate)
            losses, _, _ = self.terms(None, u, {k: t[rows] for k, t in y.items()}, code)
            for key, loss in losses.items():
                totals[key] = totals.get(key, 0.0) + loss.double() * len(u)
            counts += code.ne(0).sum(0)
        return {k: float(v / len(x)) for k, v in totals.items()} | {
            "l0": int(counts.sum()) / len(x),
            "split_inactive": float((counts == 0).float().mean()),
        }
