"""Named local targets with shared BatchTopK and weighted decoder geometry."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...direction1.dictionary.gates import Encoder, topk
from ...direction1.dictionary.objectives import Dictionary


class LocalVariants(Dictionary):
    def __init__(self, x, targets, settings):
        nn.Module.__init__(self)
        self.settings = settings
        self.weights = settings["weights"]
        width = settings["width"]
        self.encoder = Encoder(x.shape[1], width, settings["gate"], settings["k"], x.mean(0),
                               settings["bandwidth"], settings["learned_center"]).to(x)
        # Keep original construction order and RNG consumption for the two-head control.
        names = [name for name in ("x", "pre", "post") if name in self.weights]
        self.decoders = nn.ModuleDict({name: nn.Linear(width, targets[name].shape[1]).to(x)
                                      for name in names})
        values = torch.stack([targets[name].var(0, unbiased=False).mean() for name in names])
        if not all(math.isfinite(float(v)) and v > 1e-12 for v in values):
            raise ValueError("Invalid FIT target variance")
        self.register_buffer("variance", values)
        self.register_buffer("age", torch.zeros(width, device=x.device, dtype=torch.long))
        self.initialize_heads(x, targets)

    @property
    def input_head(self):
        return self.decoders["x"] if "x" in self.decoders else None

    @property
    def output_head(self):
        return self.decoders["post"]

    def heads(self):
        return [(head, (self.variance[i] * head.out_features / self.weights[name]).sqrt())
                for i, (name, head) in enumerate(self.decoders.items())]

    @torch.no_grad()
    def initialize_heads(self, x, targets):
        for name, head in self.decoders.items():
            head.bias.copy_(targets[name].mean(0))
            head.weight.normal_()
        self.normalize()
        affine = self.encoder.affine
        affine.weight.copy_(F.normalize(affine.weight, dim=1))
        affine.bias.zero_()
        scale = self.encoder.scores(x[:4096]).std().clamp_min(1e-6)
        affine.weight.mul_(self.settings["score_scale"] / scale)
        affine.bias.fill_(self.settings.get("initial_bias", 0.))

    def losses(self, targets, z):
        predictions = {name: head(z) for name, head in self.decoders.items()}
        terms = {name: F.mse_loss(predictions[name], targets[name]) / self.variance[i]
                 for i, name in enumerate(self.decoders)}
        return sum(self.weights[name] * loss for name, loss in terms.items()), predictions

    def auxiliary_loss(self, targets, predictions, scores, dead):
        k = min(self.settings["aux_k"], int(dead.sum()))
        if not k:
            return scores.new_zeros(())
        code = topk(scores.masked_fill(~dead, 0), k)
        return sum(self.weights[name] * F.mse_loss(F.linear(code, head.weight),
                                                 (targets[name] - predictions[name]).detach()) / self.variance[i]
                   for i, (name, head) in enumerate(self.decoders.items()))
