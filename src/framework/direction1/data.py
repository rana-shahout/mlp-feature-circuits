"""Generate a frozen signed DNF and globally unique Boolean splits."""

from itertools import combinations

import numpy as np


def labels(inputs, clauses):
    return np.logical_or.reduce([
        np.logical_and.reduce([inputs[:, index] == value for index, value in clause])
        for clause in clauses
    ]).astype(np.int64)


def generate(settings):
    dim = settings["input_dim"]
    relevant = settings["relevant"]
    count = settings["clauses"]
    low, high = settings["clause_sizes"]
    sizes = settings["sizes"]
    if not 1 <= low <= high <= relevant < dim or count < 2 or count * high < relevant:
        raise ValueError("Incompatible clause dimensions")
    if not 0 <= settings["clause_mixture"] < 1 or not 0 < sum(sizes) <= 2**dim:
        raise ValueError("Invalid sampling settings")
    rng = np.random.default_rng(settings["formula_seed"])
    for _ in range(1000):
        variables = rng.permutation(dim)[:relevant]
        uncovered = list(variables)
        clauses = []
        for _ in range(count):
            length = int(rng.integers(low, high + 1))
            indices = uncovered[:length]
            del uncovered[:length]
            available = np.setdiff1d(variables, indices)
            indices.extend(rng.choice(available, length - len(indices), replace=False))
            signed = tuple(sorted((int(index), int(rng.integers(0, 2))) for index in indices))
            clauses.append(signed)
        terms = [set(clause) for clause in clauses]
        if uncovered or len({value for clause in clauses for _, value in clause}) < 2:
            continue
        if any(a <= b or b <= a for a, b in combinations(terms, 2)):
            continue
        if len({index for clause in clauses for index, _ in clause}) == sum(map(len, clauses)):
            continue
        # Development-only formula acceptance, using a separate seed stream.
        dev = rng.integers(0, 2, size=(4096, dim), dtype=np.uint8)
        if 0.12 <= labels(dev, clauses).mean() <= 0.85:
            break
    else:
        raise ValueError("Could not generate a valid signed DNF in 1000 attempts")

    seen = set()
    splits = {}
    streams = np.random.SeedSequence(settings["data_seed"]).spawn(3)
    for name, target, seed in zip(("fit", "select", "test"), sizes, streams):
        rng = np.random.default_rng(seed)
        batches = []
        accepted = 0
        attempts = 0
        while accepted < target:
            attempts += 1
            if attempts > 1000:
                raise ValueError(f"Unable to sample {target} unique {name} inputs")
            batch = rng.integers(0, 2, size=(max(128, min(target - accepted, 8192)), dim), dtype=np.uint8)
            injection = rng.random(len(batch)) < settings["clause_mixture"]
            assignment = rng.integers(count, size=len(batch))
            for clause_id, clause in enumerate(clauses):
                rows = np.flatnonzero(injection & (assignment == clause_id))
                for index, value in clause:
                    batch[rows, index] = value
            keep = []
            for i, key in enumerate(np.packbits(batch, axis=1)):
                packed = key.tobytes()
                if packed in seen:
                    continue
                seen.add(packed)
                keep.append(i)
                if accepted + len(keep) == target:
                    break
            batches.append(batch[keep])
            accepted += len(keep)
        splits[name] = np.concatenate(batches)
    return clauses, splits



def digits_splits(settings):
    """Stratified, disjoint sklearn digits row partitions with fixed scaling."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    fit_count, select_count, test_count = settings["sizes"]
    if len(digits.data) != fit_count + select_count + test_count or settings["input_dim"] != 64:
        raise ValueError("Digits split sizes must partition all 1,797 images")
    if len(np.unique(digits.data, axis=0)) != len(digits.data):
        raise ValueError("Duplicate digit image would require grouped splitting")
    seed = settings["data_seed"]
    fit, held = train_test_split(np.arange(len(digits.data)), train_size=fit_count,
                                 random_state=seed, stratify=digits.target)
    select, test = train_test_split(held, train_size=select_count, test_size=test_count,
                                    random_state=seed, stratify=digits.target[held])
    return {name: (digits.data[ids].astype(np.float32) / 16, digits.target[ids], ids)
            for name, ids in zip(("fit", "select", "test"), (fit, select, test))}
