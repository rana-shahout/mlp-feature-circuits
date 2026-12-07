"""Deterministic benchmark construction and shared regression interfaces."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from src.framework.benchmarks import affine
from src.framework.methods import NativeBank
from src.models import OriginalMLP


@dataclass(frozen=True)
class Observations:
    x: torch.Tensor
    y: torch.Tensor


@dataclass(frozen=True)
class GroundTruth:
    signed: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor

    @classmethod
    def from_signed(cls, signed):
        return cls(signed, signed.relu(), (-signed).relu())

    def constituents(self):
        return dict(signed=self.signed, positive=self.positive, negative=self.negative,
                    absolute=self.positive + self.negative)


def generate(rows, dimension, sparsity, seed):
    if min(rows, dimension) < 1 or not 0 <= sparsity <= 1:
        raise ValueError("Expected positive shape and sparsity in [0, 1]")
    rng = np.random.default_rng(seed)
    active = rng.random((rows, dimension)) >= sparsity
    values = 2 * rng.random((rows, dimension), dtype=np.float32) - 1
    return GroundTruth.from_signed(torch.from_numpy(np.where(active, values, np.float32(0))))


def orthogonal(dimension, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dimension, dimension)))
    return torch.from_numpy(q * np.sign(np.diag(r))).float()


def observe(truth, q=None):
    signed = truth.signed
    return Observations(signed.clone() if q is None else signed @ q.T, signed.abs())


class Teacher(OriginalMLP):
    def prefix(self, x):
        return x

    def suffix(self, state, output):
        return output

    def operators(self):
        return NativeBank(affine(self.W1), "relu"), affine(self.W2)


def teacher(dimension, width, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Teacher(dimension, width, dimension)


@torch.no_grad()
def exact_teacher(dimension):
    model = teacher(dimension, 2 * dimension, 0)
    identity = torch.eye(dimension)
    model.W1.weight.copy_(torch.cat((identity, -identity)))
    model.W2.weight.copy_(torch.cat((identity, identity), dim=1))
    model.W1.bias.zero_()
    model.W2.bias.zero_()
    return model.eval().requires_grad_(False)


@torch.no_grad()
def rotated_teacher(model, q):
    rotated = deepcopy(model)
    rotated.W1.weight.copy_(model.W1.weight @ q.to(model.W1.weight).T)
    return rotated.eval().requires_grad_(False)


def oracle(x, q=None):
    """Evaluation-only signed and computational codes and exact readouts."""
    signed = x if q is None else x @ q
    positive, negative = signed.relu(), (-signed).relu()
    reconstructed = positive - negative
    return dict(signed=signed, computational=torch.cat((positive, negative), dim=1),
                reconstruction=reconstructed if q is None else reconstructed @ q.T,
                output=positive + negative)
