"""Sparsity mechanisms and deployment-only encoders."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def topk(scores, k):
    """Keep positives, resolving cutoff ties by ascending feature index."""
    positive = scores.relu()
    if k == 0:
        return positive * 0
    if k == scores.shape[-1]:
        return positive
    cutoff = positive.topk(k, sorted=False).values.amin(-1, keepdim=True)
    above = positive > cutoff
    ties = (positive == cutoff) & (positive > 0)
    keep = above | (ties & (ties.cumsum(-1) <= k - above.sum(-1, keepdim=True)))
    return torch.where(keep, positive, 0)


def batch_topk(scores, k):
    return topk(scores.reshape(1, -1), scores.shape[0] * k).reshape_as(scores)


class Jump(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, threshold, bandwidth, count):
        ctx.save_for_backward(scores, threshold)
        ctx.bandwidth, ctx.count = bandwidth, count
        active = scores > threshold
        return active.to(scores.dtype) if count else torch.where(active, scores, 0)

    @staticmethod
    def backward(ctx, grad):
        scores, threshold = ctx.saved_tensors
        kernel = ((scores - threshold).abs() < ctx.bandwidth / 2).to(scores.dtype)
        scale = 1 if ctx.count else threshold
        threshold_grad = (-grad * scale * kernel / ctx.bandwidth).sum_to_size(threshold.shape)
        score_grad = torch.zeros_like(scores) if ctx.count else grad * (scores > threshold)
        return score_grad, threshold_grad, None, None


class RecoveryJump(Jump):
    """Include the local derivative of the jump in the score gradient."""

    @staticmethod
    def backward(ctx, grad):
        scores, threshold = ctx.saved_tensors
        kernel = (scores - threshold).abs() < ctx.bandwidth / 2
        boundary = (1 if ctx.count else threshold) * kernel / ctx.bandwidth
        score_grad = grad * boundary
        if not ctx.count:
            score_grad = score_grad + grad * (scores > threshold)
        return score_grad, (-grad * boundary).sum_to_size(threshold.shape), None, None


class Encoder(nn.Module):
    def __init__(self, dim, width, mechanism, k, center, bandwidth, learned_center=False):
        super().__init__()
        self.affine = nn.Linear(dim, width)
        if learned_center:
            self.center = nn.Parameter(center.clone())
        else:
            self.register_buffer("center", center.clone())
        self.mechanism, self.k, self.bandwidth = mechanism, k, bandwidth
        self.register_buffer("cutoff", center.new_tensor(0.))
        self.log_threshold = nn.Parameter(center.new_zeros(width)) if mechanism == "jump" else None

    def scores(self, x):
        return self.affine(x - self.center)

    def thresholds(self, indices=None):
        log_threshold = self.log_threshold if indices is None else self.log_threshold[indices]
        if getattr(self, "anchored_threshold", False):
            # Preserve the saved cutoff exactly at log offset zero, including zero.
            scale = torch.where(self.cutoff > 0, self.cutoff, 1.)
            return (self.cutoff + scale * log_threshold.expm1()).clamp_min(0)
        return log_threshold.exp()

    def jump(self, scores, *, count=False):
        surrogate = getattr(self, "surrogate", "original")
        gate = {"original": Jump, "recovery": RecoveryJump}[surrogate]
        return gate.apply(scores, self.thresholds(), self.bandwidth, count)

    def activate(self, scores, *, train_gate=False):
        if self.mechanism == "relu":
            return scores.relu()
        if self.mechanism == "topk":
            return topk(scores, self.k)
        if self.mechanism == "batchtopk":
            return batch_topk(scores, self.k) if train_gate else torch.where(scores > self.cutoff, scores, 0)
        return self.jump(scores)

    def forward(self, x):
        return self.activate(self.scores(x))

    def features(self, x, indices):
        if self.mechanism == "topk" and self.k != self.affine.out_features:
            raise ValueError("Competitive TopK needs all features")
        scores = F.linear(x-self.center, self.affine.weight[indices], self.affine.bias[indices])
        if self.mechanism == "jump":
            return torch.where(scores > self.thresholds(indices), scores, 0)
        if self.mechanism == "batchtopk":
            return torch.where(scores > self.cutoff, scores, 0)
        return scores.relu()

    @torch.no_grad()
    def calibrate(self, fit, batch):
        if self.mechanism != "batchtopk":
            return None
        minima, empty = [], 0
        for sample in fit.split(batch):
            selected = self.activate(self.scores(sample), train_gate=True)
            positive = selected[selected > 0]
            if positive.numel():
                minima.append(positive.min())
            else:
                empty += 1
        self.cutoff.copy_(torch.stack(minima).mean() if minima else 0.)
        return {"threshold": float(self.cutoff), "nonempty": len(minima), "empty": empty}

    def export(self):
        return deepcopy(self).cpu().eval().requires_grad_(False)
