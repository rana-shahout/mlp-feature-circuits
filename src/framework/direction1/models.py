"""Whole-output teacher and the four input-level feature-learning objectives."""

import torch
from torch import nn
from torch.nn import functional as F

from src.framework.methods import topk
from src.models import OriginalMLP

FAMILIES = ("sae", "tc", "output_aware_sae", "joint")


def make_teacher(dim, hidden, outputs=2):
    return OriginalMLP(dim, hidden, outputs)


class Encoder(nn.Module):
    def __init__(self, dim, width, k, center):
        super().__init__()
        self.affine = nn.Linear(dim, width)
        self.register_buffer("center", center.clone())
        self.k = k

    def forward(self, x):
        values = self.affine(x - self.center)
        return values.relu() if self.k is None else topk(values, self.k)


class FeatureLearner(nn.Module):
    def __init__(self, dim, width, k, center, family, outputs=2):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(f"Invalid feature family {family}")
        self.family = family
        self.encoder = Encoder(dim, width, k, center)
        self.reconstruction = None if family == "tc" else nn.Linear(width, dim)
        self.prediction = nn.Linear(width, outputs) if family in ("tc", "joint") else None

    def losses(self, teacher, x, y, xvar, yvar):
        z = self.encoder(x)
        xhat = self.reconstruction(z) if self.reconstruction is not None else None
        reconstruction = F.mse_loss(xhat, x) / xvar if xhat is not None else z.new_zeros(())
        if self.prediction is not None:
            fidelity = F.mse_loss(self.prediction(z), y.detach()) / yvar
        elif self.family == "output_aware_sae":
            fidelity = F.mse_loss(teacher(xhat), y.detach()) / yvar
        else:
            fidelity = z.new_zeros(())
        return reconstruction, fidelity
