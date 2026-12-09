"""Objective heads, constrained decoder geometry, and residual recovery."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gates import Encoder, topk


PREPOST = "prepost_crosscoder_relu_l1norm"


class Dictionary(nn.Module):
    def __init__(self, x, y, settings):
        super().__init__()
        self.settings = settings
        self.prepost = settings.get("objective_variant") == PREPOST
        if self.prepost and (
            (settings["family"], settings["gate"], settings["k"], settings["normalization"],
             settings["alpha"], settings["beta"]) != ("joint", "relu", None, "none", 1., 1.)
            or any(settings.get(key) for key in (
                "legacy", "aux", "recycle_every", "adaptive", "alternate_every", "learned_center",
                "batchtopk_warm_start", "fixed_deployment_tuning", "preactivation_weight"))
        ):
            raise ValueError("Invalid pre/post crosscoder settings")
        vx, vy = x.var(0, unbiased=False).mean(), y.var(0, unbiased=False).mean()
        if not all(math.isfinite(float(v)) and v > 1e-12 for v in (vx, vy)):
            raise ValueError("Invalid FIT target variance")
        self.register_buffer("variance", torch.stack((vx, vy)))
        alpha, beta = settings["alpha"], settings["beta"]
        family, width, k = settings["family"], settings["width"], settings["k"]
        if family in ("joint", "oa") and (min(alpha, beta) < 0 or not (alpha or beta)):
            raise ValueError("Dictionary objective requires a positive active weight")
        rx = family == "sae" or (family == "oa" and (alpha or beta)) or (family == "joint" and alpha)
        ry = family == "tc" or (family == "joint" and beta)
        self.encoder = Encoder(x.shape[1], width, settings["gate"], k, x.mean(0),
                               settings["bandwidth"], settings["learned_center"]).to(x)
        self.encoder.surrogate = settings.get("jump_surrogate", "original")
        self.encoder.anchored_threshold = settings.get("batchtopk_warm_start", False)
        if settings.get("legacy"):
            self.encoder.center.zero_()
        self.input_head = nn.Linear(width, x.shape[1]).to(x) if rx else None
        self.output_head = nn.Linear(width, y.shape[1]).to(x) if ry else None
        self.register_buffer("age", torch.zeros(width, device=x.device, dtype=torch.long))
        self.initialize(x, y)

    def heads(self):
        return [(head, (self.variance[i]*head.out_features).sqrt())
                for i, head in enumerate((self.input_head, self.output_head)) if head is not None]

    @torch.no_grad()
    def initialize(self, x, y):
        if self.settings.get("legacy"):
            self.encoder.center.copy_(x.mean(0))
            return
        for head, center in ((self.input_head, x.mean(0)), (self.output_head, y.mean(0))):
            if head is not None:
                head.bias.copy_(center)
                head.weight.normal_()
                if self.prepost:
                    index = 0 if head is self.input_head else 1
                    head.weight.mul_((self.variance[index] / head.in_features).sqrt())
                elif self.settings.get("scaled_unconstrained_init"):
                    head.weight.mul_((self.variance[0 if head is self.input_head else 1] * head.out_features).sqrt()
                                     / head.weight.norm(dim=0).clamp_min(1e-8))
        self.normalize()
        enc = self.encoder.affine
        if self.input_head is not None and self.settings["initialization"] == "aligned":
            enc.weight.copy_(self.input_head.weight.T)
        enc.weight.copy_(F.normalize(enc.weight, dim=1))
        enc.bias.zero_()
        scores = self.encoder.scores(x[:4096])
        scale = scores.std().clamp_min(1e-6)
        enc.weight.mul_(self.settings["score_scale"] / scale)
        enc.bias.fill_(self.settings.get("initial_bias", 0.))
        if self.encoder.log_threshold is not None:
            scores = self.encoder.scores(x[:4096])
            fraction = self.settings["k"] / self.settings["width"]
            threshold = scores.flatten().quantile(1 - fraction).clamp_min(1e-5)
            self.encoder.log_threshold.fill_(threshold.log())
            self.encoder.bandwidth = float(scores.std().clamp_min(1e-6) * self.settings["bandwidth"])

    @torch.no_grad()
    def initialize_from_batchtopk(self, state, inputs):
        if not self.encoder.anchored_threshold or self.encoder.mechanism != "jump":
            raise ValueError("Expected an anchored JumpReLU destination")
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing != ["encoder.log_threshold"] or unexpected:
            raise ValueError("Incompatible BatchTopK state")
        cutoff = self.encoder.cutoff
        if not torch.isfinite(cutoff) or cutoff < 0:
            raise ValueError("Invalid BatchTopK cutoff")
        self.encoder.log_threshold.zero_()
        sample = inputs[:4096]
        self.encoder.bandwidth = float(
            self.encoder.scores(sample).std().clamp_min(1e-6) * self.settings["bandwidth"]
        )
        for block in inputs.split(self.settings["batch"]):
            scores = self.encoder.scores(block)
            torch.testing.assert_close(self.encoder.activate(scores),
                                       torch.where(scores > cutoff, scores, 0), rtol=0, atol=0)
        self.age.zero_()

    def norm_squared(self):
        return sum((head.weight / scale).square().sum(0) for head, scale in self.heads())

    @torch.no_grad()
    def normalize(self):
        if self.settings["normalization"] != "unit":
            return
        bad = self.norm_squared() < 1e-16
        # Repair only the singular constraint direction, never the encoder.
        for head, scale in self.heads():
            head.weight[:, bad] = 0
        first, scale = self.heads()[0]
        first.weight[0, bad] = scale
        divisor = self.norm_squared().sqrt()
        for head, _ in self.heads():
            head.weight.div_(divisor)

    @torch.no_grad()
    def project(self):
        if self.settings["normalization"] != "unit":
            return
        heads = [(head, scale) for head, scale in self.heads() if head.weight.grad is not None]
        if heads:
            radial = sum((head.weight * head.weight.grad).sum(0) for head, _ in heads)
            for head, scale in heads:
                head.weight.grad.sub_(radial * head.weight / scale.square())

    def terms(self, teacher, x, y, z, *, diagnostics=False):
        reconstruction = self.input_head(z) if self.input_head is not None else None
        prediction = self.output_head(z) if self.output_head is not None else None
        lx = F.mse_loss(reconstruction, x) / self.variance[0] if reconstruction is not None else None
        ly = F.mse_loss(prediction, y.detach()) / self.variance[1] if prediction is not None else None
        oa = None
        if reconstruction is not None and (diagnostics or (self.settings["family"] == "oa" and self.settings["beta"])):
            oa = F.mse_loss(teacher(reconstruction), y.detach()) / self.variance[1]
        weights = {"sae": ((1, lx),), "tc": ((1, ly),),
                   "oa": ((self.settings["alpha"], lx), (self.settings["beta"], oa)),
                   "joint": ((self.settings["alpha"], lx), (self.settings["beta"], ly))}
        main = sum(weight * loss for weight, loss in weights[self.settings["family"]] if weight)
        return {"main": main, "lx": lx, "ly": ly, "oa": oa}, reconstruction, prediction

    def penalty(self, scores, z):
        if self.prepost:
            norms = sum(torch.linalg.vector_norm(head.weight / scale, dim=0)
                        for head, scale in self.heads())
            return (z * norms).sum(1).mean()
        gate = self.encoder.mechanism
        if gate == "jump":
            mode = self.settings.get("jump_penalty", "l0")
            if mode == "tanh":
                # Each head is already expressed in its FIT target norm here.
                magnitude = torch.linalg.vector_norm(
                    torch.cat([head.weight / scale for head, scale in self.heads()]), dim=0
                )
                return (self.settings["tanh_sharpness"] * magnitude * z).tanh().sum(1).mean()
            if mode == "l0":
                return self.encoder.jump(scores, count=True).sum(1).mean()
            raise ValueError(f"Unknown JumpReLU penalty: {mode}")
        if gate == "relu":
            amplitude = z.abs()
            if self.settings["normalization"] == "weighted_l1":
                amplitude = amplitude * self.norm_squared().clamp_min(1e-20).sqrt()
            return amplitude.sum(1).mean()
        return z.new_zeros(())

    def residual_loss(self, x, y, reconstruction, prediction, scores, dead):
        k = min(self.settings["aux_k"], int(dead.sum()))
        if k == 0:
            return scores.new_zeros(())
        code = topk(scores.masked_fill(~dead, 0), k)
        aux = scores.new_zeros(())
        alpha, beta = self.settings["alpha"], self.settings["beta"]
        family = self.settings["family"]
        if self.input_head is not None:
            weight = alpha if family == "joint" else 1.
            if weight:
                aux = aux + weight * F.mse_loss(F.linear(code, self.input_head.weight),
                                                (x-reconstruction).detach()) / self.variance[0]
        if self.output_head is not None:
            weight = beta if family == "joint" else 1.
            aux = aux + weight * F.mse_loss(F.linear(code, self.output_head.weight),
                                            (y-prediction).detach()) / self.variance[1]
        return aux
