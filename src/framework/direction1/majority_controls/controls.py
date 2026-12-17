"""Phase 2 binary controls, analytical certificates and empirical collision bounds."""
import itertools

import numpy as np

from ..minimal_teachers.data import require, split

PERMS = {f"p{i}": np.random.Generator(np.random.PCG64(47001+i)).permutation(27)
         for i in range(5)}


def majority(x):
    a, b, c = x[:, ::3], x[:, 1::3], x[:, 2::3]
    return (a + b + c >= 2).astype(np.float32)


def features(x, rep):
    x = np.asarray(x, dtype=np.float32)
    require(x.ndim == 2 and x.shape[1] == 27, "Expected 27 input bits")
    if rep == "raw":
        return x
    if rep == "l1":
        return majority(x)
    if rep == "l2":
        return majority(majority(x))
    return majority(x[:, PERMS[rep]])


def domain(rep):
    """Canonical reduced domain. Median provides an independent Boolean oracle."""
    if rep not in ("l1", "l2"):
        return None
    width = 9 if rep == "l1" else 3
    x = np.array(list(itertools.product([0, 1], repeat=width)), dtype=np.float32)
    z = x
    while z.shape[1] > 1:
        z = np.median(z.reshape(len(x), -1, 3), axis=2)
    return x, z[:, 0].astype(np.int64)


def _certificate(x, labels):
    """Disjoint +-label diagonals with equal midpoint force one error each."""
    def pairs(c):
        found = {}
        for i, j in itertools.combinations(np.flatnonzero(labels == c).tolist(), 2):
            found.setdefault((x[i]+x[j]).tobytes(), []).append((i, j))
        return found

    pos, neg = pairs(1), pairs(0)
    used, witnesses = set(), []
    for key, positive in pos.items():
        if key not in neg:
            continue
        for a in positive:
            if used.intersection(a):
                continue
            b = next((p for p in neg[key] if not used.intersection(p)), None)
            if b is None:
                break
            used.update(a+b)
            witnesses.append(list(a+b))
    require(len(used) == 4*len(witnesses) and len(witnesses) >= 6, "Insufficient witnesses")
    return witnesses


def proofs():
    x, y = domain("l1")
    z, labels = domain("l2")
    for rep, d, target in (("l1", x, y), ("l2", z, labels)):
        raw = np.repeat(d, 27 // d.shape[1], axis=1)
        np.testing.assert_array_equal(features(raw, rep), d)
        np.testing.assert_array_equal(majority(features(raw, "l2"))[:, 0], target)
    np.testing.assert_array_equal(z.sum(1) > 1.5, labels)
    weights = np.repeat(np.repeat(np.eye(3), 3, axis=0), 2, axis=1)
    bias = np.tile([-1, -2], 3)
    output = np.tile([1, -1], 3)
    score = np.maximum(x @ weights + bias, 0) @ output - 1.5
    np.testing.assert_array_equal(score > 0, y)
    witnesses = _certificate(x, y)
    perms = {}
    for name, perm in PERMS.items():
        require(sorted(perm.tolist()) == list(range(27)), "Invalid grouping")
        triples = perm.reshape(9, 3)
        same = [t.tolist() for t in triples if len(set(t//3)) == 1]
        pairs = sum(i//3 == j//3 for t in triples.tolist() for i,j in itertools.combinations(t, 2))
        perms[name] = dict(seed=47001+int(name[1:]), triples=triples.tolist(),
                           correct_triples=same, aligned_pairs=pairs, pair_fraction=pairs/27)
    return dict(permutations=perms, l1_domain=512, l2_domain=8,
                l1_quartets=witnesses, l1_uniform_affine_upper=1-len(witnesses)/512,
                l2_affine=dict(weights=[1,1,1], intercept=-1.5),
                constructed=dict(weights=weights.tolist(), bias=bias.tolist(),
                                 output=output.tolist(), intercept=-1.5, correct=512))


def collisions(z, labels, teacher_logits, fit_logits):
    """Group exact feature vectors on the evaluated sample only."""
    t = np.asarray(teacher_logits, dtype=np.float64)
    f = np.asarray(fit_logits, dtype=np.float64)
    _, inv, counts = np.unique(np.asarray(z), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    def binary(y):
        ones = np.bincount(inv, weights=y)
        errors = np.minimum(ones, counts-ones)
        return float(1-errors.sum()/len(inv)), int(np.count_nonzero(errors))
    acc, label = binary(np.asarray(labels))
    agree, decision = binary(t.argmax(1))
    sums = np.zeros((len(counts), t.shape[1]))
    np.add.at(sums, inv, t)
    residual = t - (sums/counts[:, None])[inv]
    error = float((residual**2).sum()/len(inv))
    lo = np.full_like(sums, np.inf)
    hi = np.full_like(sums, -np.inf)
    np.minimum.at(lo, inv, t)
    np.maximum.at(hi, inv, t)
    return dict(groups=len(counts), repeated_groups=int((counts > 1).sum()),
                label_conflicts=label, decision_conflicts=decision,
                logit_conflicts=int((hi != lo).any(axis=1).sum()),
                accuracy_ceiling=acc, agreement_ceiling=agree,
                squared_error_floor=error, logits_mse_floor=error/t.shape[1],
                nmse_floor=float(error/max(f.var(0).sum(), 1e-12)))


def verify_inputs(meta):
    """Reconstruct the original sampling order, without loading any held-out rows."""
    data = meta["data"]
    require(data["seed"] == 863201 and data["majority_seed"] == 863205, "Generator drift")
    require(meta["tasks"]["majority-t2"][:4] == ["majority", 27, 2, 2], "Teacher task")
    ids = np.random.Generator(np.random.PCG64(863205)).choice(2**27, 740000, replace=False)
    evidence = {}
    for role, start, size in [("FIT", 550000, 100000), ("STUDENT_VAL", 670000, 20000)]:
        x, y, actual = split(meta, "majority-t2", role)
        np.testing.assert_array_equal(actual, ids[start:start+size])
        np.testing.assert_array_equal(x.numpy() @ 2**np.arange(27), actual)
        require(bool(((x == 0) | (x == 1)).all()), "Nonbinary data")
        np.testing.assert_array_equal(majority(features(x.numpy(), "l2"))[:,0], y.numpy())
        rec = data["splits"]["majority"][role]
        evidence[role] = {k:rec[k] for k in ("rows", "sha256", "id_sha256")}
    return evidence
