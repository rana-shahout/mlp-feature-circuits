"""Signed-clause matching and intervention bank construction."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def clauses(x, formula):
    return np.column_stack([np.logical_and.reduce([x[:, i] == v for i, v in term])
                            for term in formula])


def correlations(z, indicators):
    z = z.astype(np.float64)
    y = indicators.astype(np.float64)
    z -= z.mean(0)
    y -= y.mean(0)
    denom = np.linalg.norm(y, axis=0)[:, None] * np.linalg.norm(z, axis=0)
    return np.divide(y.T @ z, denom, out=np.zeros_like(denom), where=denom > 0)


def match(z, y):
    r = correlations(z, y)
    clause, feature = linear_sum_assignment(-np.abs(r))
    return list(zip(clause.tolist(), feature.tolist(), np.sign(r[clause, feature]).tolist()))


def clause_scores(z, y, matches):
    scores = np.zeros(y.shape[1])
    r = correlations(z, y)
    for clause, feature, sign in matches:
        scores[clause] = sign * r[clause, feature]
    return scores


def packed(x):
    return [row.tobytes() for row in np.packbits(x.astype(np.uint8), axis=1)]


def pairs(x, formula, excluded, seed, limit):
    """Round-robin over clause/gain-loss strata, with unique bases and pairs."""
    rng = np.random.default_rng(seed)
    relevant = sorted({i for term in formula for i, _ in term})
    irrelevant = sorted(set(range(x.shape[1])) - set(relevant))
    before = clauses(x, formula)
    strata = {(c, gain): [] for c in range(len(formula)) for gain in (False, True)}
    base_keys = packed(x)
    for bit in relevant:
        changed = x.copy()
        changed[:, bit] = 1 - changed[:, bit]
        after = clauses(changed, formula)
        diff = before ^ after
        rows = np.flatnonzero((diff.sum(1) == 1) & (before.any(1) != after.any(1)))
        for row, key in zip(rows, packed(changed[rows])):
            if key not in excluded:
                c = int(diff[row].argmax())
                strata[c, bool(after[row, c])].append((int(row), bit, key))
    available = {str(k): len({row for row, _, _ in v}) for k, v in strata.items()}
    for values in strata.values():
        rng.shuffle(values)
    used, used_pairs, bank = set(), set(), []
    keys = list(strata)
    rng.shuffle(keys)
    while len(bank) < limit and any(strata.values()):
        for c, gain in keys:
            values = strata[c, gain]
            while values:
                row, bit, key = values.pop()
                pair = tuple(sorted((base_keys[row], key)))
                if row in used or pair in used_pairs:
                    continue
                for control in rng.permutation(irrelevant):
                    perturbed = x[row:row+1].copy()
                    perturbed[0, control] = 1 - perturbed[0, control]
                    control_key = packed(perturbed)[0]
                    control_pair = tuple(sorted((base_keys[row], control_key)))
                    if control_key not in excluded and control_pair not in used_pairs:
                        used.add(row)
                        used_pairs.update((pair, control_pair))
                        bank.append((row, bit, int(control), c, gain))
                        break
                else:
                    continue
                break
            if len(bank) == limit:
                break
    bank = np.asarray(bank, dtype=np.int64).reshape(-1, 5)
    coverage = {str(k): int(((bank[:, 3] == k[0]) & (bank[:, 4] == k[1])).sum()) for k in keys}
    return bank, dict(available=available, selected=coverage, requested=limit,
                      fallback="Round-robin redistributes slots from exhausted strata.")


def faithfulness(delta, predicted):
    energy = np.square(delta, dtype=np.float64).sum()
    error = np.square(predicted - delta, dtype=np.float64).sum()
    return (float(1 - error / energy) if energy else None), float(energy), float(error)
