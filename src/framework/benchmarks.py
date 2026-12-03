"""Dataset splits and the native replacement boundaries."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import Tensor, nn

from src.models import OriginalMLP
from src.framework.methods import Affine, NativeBank

CLAUSES = ((7, 2), (5, 6), (1, 4))
DNF = "dnf8_nir_style_v1"
DIGITS = "digits8x8_mlp_v1"
GELU = "tiny_transformer_lookup_gelu_v1"
SWIGLU = "tiny_transformer_lookup_swiglu_v1"
BENCHMARKS = (DNF, DIGITS, GELU, SWIGLU)


@dataclass(frozen=True)
class Split:
    inputs: Tensor
    labels: Tensor
    ids: tuple[str, ...]
    groups: tuple[str, ...]


@dataclass(frozen=True)
class Dataset:
    fit: Split
    select: Split
    test: Split


def _partition(inputs, labels, groups, seed, fit_size, test_size) -> Dataset:
    keys, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first]
    if np.any(labels != group_labels[inverse]):
        raise ValueError("Duplicate input has inconsistent labels")
    fit, reserved = train_test_split(np.arange(len(keys)), train_size=fit_size,
                                     stratify=group_labels, random_state=seed)
    select, test = train_test_split(reserved, test_size=test_size,
                                        stratify=group_labels[reserved], random_state=seed)

    def split(indices):
        rows = np.flatnonzero(np.isin(inverse, indices))
        return Split(torch.from_numpy(inputs[rows]), torch.from_numpy(labels[rows]),
                     tuple(str(row) for row in rows), tuple(groups[row] for row in rows))

    return Dataset(split(fit), split(select), split(test))


def dnf_inputs() -> tuple[np.ndarray, np.ndarray]:
    bits = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1)
    labels = bits[:, CLAUSES].all(axis=-1).any(axis=-1).astype(np.int64)
    return bits.astype(np.float32) * 1.5, labels


def make_dataset(benchmark: str, split_seed: int, data_seed: int,
                 sequence_sizes=(12000, 2000, 2000)) -> Dataset:
    if benchmark == DNF:
        inputs, labels = dnf_inputs()
        keys = [format(row, "08b") for row in range(256)]
        return _partition(inputs, labels, keys, split_seed, 128, 64)
    if benchmark == DIGITS:
        digits = load_digits()
        keys = [sha256(row.tobytes()).hexdigest() for row in digits.data.astype(np.uint8)]
        return _partition(digits.data.astype(np.float32) / 16, digits.target,
                          keys, split_seed, 0.6, 0.5)
    if benchmark not in (GELU, SWIGLU):
        raise ValueError(f"Unknown benchmark {benchmark}")

    seen = set()
    splits = []
    for size, stream in zip(sequence_sizes, np.random.SeedSequence([data_seed, split_seed]).spawn(3)):
        rng = np.random.default_rng(stream)
        inputs, labels, keys = [], [], []
        while len(inputs) < size:
            values = rng.integers(8, 24, size=8).tolist()
            query = int(rng.integers(0, 8))
            tokens = [24, *values, 25, 26, query]
            key = bytes(tokens).hex()
            if key in seen:
                continue
            seen.add(key)
            inputs.append(tokens)
            labels.append(values[query])
            keys.append(key)
        splits.append(Split(torch.tensor(inputs), torch.tensor(labels), tuple(keys), tuple(keys)))
    return Dataset(*splits)


def affine(layer: nn.Linear) -> Affine:
    weight = layer.weight.detach().clone()
    bias = layer.bias.detach().clone() if layer.bias is not None else weight.new_zeros(len(weight))
    return Affine(weight, bias)


class DenseTeacher(nn.Module):
    def __init__(self, dimensions: tuple[int, int, int, int]):
        super().__init__()
        inputs, hidden, region_outputs, classes = dimensions
        self.region = OriginalMLP(inputs, hidden, region_outputs)
        self.classifier = nn.Linear(region_outputs, classes)

    def prefix(self, x: Tensor) -> Tensor:
        return x

    def suffix(self, state: Tensor, update: Tensor) -> Tensor:
        return self.classifier(update.relu())

    def forward(self, x: Tensor) -> Tensor:
        return self.suffix(x, self.region(x))

    def operators(self) -> tuple[NativeBank, Affine]:
        return NativeBank(affine(self.region.W1), "relu"), affine(self.region.W2)


class TransformerRegion(nn.Module):
    def __init__(self, gated: bool):
        super().__init__()
        self.up = nn.Linear(32, 128)
        self.down = nn.Linear(128, 32)
        self.gate = nn.Linear(32, 128) if gated else None

    def hidden(self, x: Tensor) -> Tensor:
        up = self.up(x)
        return nn.functional.gelu(up) if self.gate is None else nn.functional.silu(self.gate(x)) * up

    def forward(self, x: Tensor) -> Tensor:
        return self.down(self.hidden(x))


class LookupTeacher(nn.Module):
    def __init__(self, gated: bool):
        super().__init__()
        self.token = nn.Embedding(32, 32)
        self.position = nn.Embedding(12, 32)
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm_attention = nn.LayerNorm(32)
        self.norm_region = nn.LayerNorm(32)
        self.norm_final = nn.LayerNorm(32)
        self.region = TransformerRegion(gated)
        self.classifier = nn.Linear(32, 32)

    def prefix(self, tokens: Tensor) -> Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        state = self.token(tokens) + self.position(positions)
        normalized = self.norm_attention(state)
        causal = (positions[None, :] > positions[:, None])
        update, _ = self.attention(normalized, normalized, normalized, attn_mask=causal,
                                   need_weights=False)
        return state + update

    def suffix(self, state: Tensor, update: Tensor) -> Tensor:
        return self.classifier(self.norm_final((state + update)[:, -1]))

    def forward(self, x: Tensor) -> Tensor:
        state = self.prefix(x)
        return self.suffix(state, self.region(self.norm_region(state)))

    def operators(self) -> tuple[NativeBank, Affine]:
        activation = "gelu" if self.region.gate is None else "swiglu"
        gate = None if self.region.gate is None else affine(self.region.gate)
        return NativeBank(affine(self.region.up), activation, gate), affine(self.region.down)


def make_teacher(benchmark: str) -> DenseTeacher | LookupTeacher:
    if benchmark == DNF:
        return DenseTeacher((8, 8, 8, 2))
    if benchmark == DIGITS:
        return DenseTeacher((64, 96, 32, 10))
    if benchmark not in (GELU, SWIGLU):
        raise ValueError(f"Unknown benchmark {benchmark}")
    return LookupTeacher(benchmark == SWIGLU)
