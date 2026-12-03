"""Standalone replacement operators. Batches use the last axis for features."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


def topk(scores: Tensor, k: int) -> Tensor:
    """Positive activations with stable feature-index tie breaking."""
    if not 0 <= k <= scores.shape[-1]:
        raise ValueError("TopK must be between zero and dictionary width")
    positive = scores.relu()
    indices = positive.argsort(dim=-1, descending=True, stable=True)[..., :k]
    return torch.zeros_like(positive).scatter(-1, indices, positive.gather(-1, indices))


@dataclass(frozen=True)
class Affine:
    weight: Tensor
    bias: Tensor

    def __call__(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)

    def compose(self, inner: "Affine") -> "Affine":
        return Affine(self.weight @ inner.weight, self(inner.bias))


@dataclass(frozen=True)
class Dictionary:
    encoder: Affine
    center: Tensor
    decoder: Affine
    k: int | None
    rectify: bool = True

    def encode(self, x: Tensor) -> Tensor:
        scores = self.encoder(x - self.center)
        if self.k is not None:
            return topk(scores, self.k)
        return scores.relu() if self.rectify else scores

    def reconstruct(self, x: Tensor) -> Tensor:
        return self.decoder(self.encode(x))


@dataclass(frozen=True)
class NativeBank:
    up: Affine
    activation: str
    gate: Affine | None = None

    def __call__(self, x: Tensor) -> Tensor:
        up = self.up(x)
        match self.activation:
            case "relu":
                return up.relu()
            case "gelu":
                return F.gelu(up)
            case "swiglu" if self.gate is not None:
                return F.silu(self.gate(x)) * up
        raise ValueError(f"Invalid native bank: {self.activation}")

    def compose(self, decoder: Affine) -> "NativeBank":
        gate = self.gate.compose(decoder) if self.gate is not None else None
        return NativeBank(self.up.compose(decoder), self.activation, gate)

    def subset(self, indices: list[int]) -> "NativeBank":
        def select(affine: Affine) -> Affine:
            return Affine(affine.weight[indices], affine.bias[indices])

        return NativeBank(select(self.up), self.activation,
                          select(self.gate) if self.gate is not None else None)


@dataclass(frozen=True)
class Tree:
    left: Tensor
    right: Tensor
    feature: Tensor
    threshold: Tensor
    values: Tensor

    @classmethod
    def from_estimator(cls, estimator, device=None) -> "Tree":
        tree = estimator.tree_
        return cls(*(torch.from_numpy(array.copy()).to(device=device) for array in (
            tree.children_left, tree.children_right, tree.feature, tree.threshold,
            tree.value[:, :, 0],
        )))

    def __call__(self, x: Tensor) -> Tensor:
        # sklearn casts feature values to FP32, then compares with FP64 thresholds.
        rows = x.reshape(-1, x.shape[-1]).float()
        node = torch.zeros(len(rows), dtype=torch.long, device=x.device)
        row_ids = torch.arange(len(rows), device=x.device)
        while (active := self.left[node] >= 0).any():
            current = node[active]
            values = rows[row_ids[active], self.feature[current]].double()
            node[active] = torch.where(values <= self.threshold[current],
                                       self.left[current], self.right[current])
        return self.values[node].reshape(*x.shape[:-1], -1).to(x.dtype)


def nullspace(rows: Tensor, rtol: float) -> Tensor:
    """Return orthonormal decoder directions subject to the selected zero rows."""
    _, singular, vh = torch.linalg.svd(rows.double(), full_matrices=True)
    rank = int((singular > singular.max() * rtol).sum()) if singular.numel() else 0
    return vh[rank:].T


def project_atoms(weight: Tensor, decoder: Tensor, zero_mask: Tensor, rtol: float) -> Tensor:
    """Project and normalize atoms, rejecting constraints that remove an atom."""
    atoms = []
    for index, atom in enumerate(decoder.T):
        basis = nullspace(weight[zero_mask[:, index]], rtol)
        projection = basis @ (basis.T @ atom.double())
        norm = projection.norm()
        if norm <= rtol * atom.norm():
            raise ValueError(f"Constraint projection annihilates decoder atom {index}")
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError(f"Invalid decoder atom {index}")
        atoms.append((projection / norm).to(atom))
    return torch.stack(atoms, dim=1)


@dataclass(frozen=True)
class FeatureProgram:
    input_dictionary: Dictionary
    bank: NativeBank | None
    combiner: Affine
    readout: Affine
    target_k: int | None
    rectify: bool

    def scores(self, x: Tensor) -> Tensor:
        code = self.input_dictionary.encode(x)
        values = torch.cat((code, self.bank(code)), dim=-1) if self.bank else code
        return self.combiner(values)

    def codes(self, x: Tensor) -> Tensor:
        scores = self.scores(x)
        if self.target_k is not None:
            return topk(scores, self.target_k)
        return scores.relu() if self.rectify else scores

    def __call__(self, x: Tensor) -> Tensor:
        return self.readout(self.codes(x))


def compile_native(input_dictionary: Dictionary, hidden_dictionary: Dictionary,
                   bank: NativeBank, down: Affine) -> FeatureProgram:
    """Compile the reconstructed-input path using serialized coefficients."""
    encoder = hidden_dictionary.encoder
    width = input_dictionary.decoder.weight.shape[-1]
    zero = encoder.weight.new_zeros((len(encoder.bias), width))
    combiner = Affine(torch.cat((zero, encoder.weight), dim=1),
                      encoder.bias - encoder.weight @ hidden_dictionary.center)
    return FeatureProgram(input_dictionary, bank.compose(input_dictionary.decoder),
                          combiner, down.compose(hidden_dictionary.decoder),
                          hidden_dictionary.k, hidden_dictionary.rectify)
