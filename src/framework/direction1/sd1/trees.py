"""SD1 hard greedy or observed labels, full vocabulary.

X has rows [h or frozen z] for A and [h or frozen z, known b embedding]
for B. Samples and label choice are owned by the caller. The checkpoint
is a plain dictionary of scalars and lists of NumPy arrays. Each leaf
stores only positive class counts. Ranking sums float64 leaf probabilities
across trees, equivalent to averaging for top-k. Lower IDs break ties,
including zero-probability ties.
"""
import ctypes as C
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(None)
def _lib():
    # Use a private build per process. dlopen keeps the object mapped after unlink.
    with tempfile.TemporaryDirectory() as directory:
        dest = Path(directory) / "trees.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(dest)], check=True)
        lib = C.CDLL(str(dest))
    p, i = C.c_void_p, C.c_int
    lib.grow.argtypes = [p, p, i, i, i, i, C.c_uint, p, p, p]
    lib.rank5.argtypes = [p, i, i, i, p, p, p, p]
    return lib


def _threads(tasks):
    return min(tasks, max(1, int(os.environ.get("SD1_THREADS", "1"))))


def _matrix(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.ndim != 2 or min(X.shape) < 1 or max(X.shape) > 10_000_000:
        raise ValueError("Expected a nonempty SD1 feature matrix")
    for i in range(0, len(X), 4096):
        if not np.isfinite(X[i:i+4096]).all():
            raise ValueError("Nonfinite features")
    return X


def fit(X, y, kind, leaves, count, seed):
    """Total leaf budget across count trees. Split by best-first Gini decrease.

    CART and RF maximize over exact midpoints, ET samples one uniform cut
    per varying coordinate. Consider 16 random columns (CART) or 8 (RF/ET)
    without replacement, continuing until a varying column if needed. Ties
    prefer lower column, then smaller cut, then earlier node for growth.
    RF bootstraps n draws. CART/ET see all n rows.
    """
    X = _matrix(X)
    y = np.asarray(y)
    if (y.shape != (len(X),) or y.dtype.kind not in 'iu'
            or y.min() < 0 or y.max() >= 49152):
        raise ValueError("Expected one hard vocabulary ID per example")
    y = np.ascontiguousarray(y, dtype=np.int32)
    family = ("CART", "RF", "ET").index(kind)
    if (kind == "CART" and count != 1) or not 1 <= count <= leaves <= 16384 or leaves % count:
        raise ValueError("Invalid total leaf budget or tree count")
    cap = leaves // count
    lib = _lib()

    def build(i):
        nodes = np.zeros((2*cap-1, 6), np.int32)
        cuts = np.zeros(len(nodes), np.float64)
        hist = np.empty((len(X), 2), np.int32)
        size = lib.grow(X.ctypes.data, y.ctypes.data, *X.shape, family, cap,
                        int(np.random.SeedSequence([int(seed), i]).generate_state(1)[0]), nodes.ctypes.data, cuts.ctypes.data, hist.ctypes.data)
        if size < 1:
            raise RuntimeError("SD1 tree fit failed")
        return nodes[:size].copy(), cuts[:size].copy(), hist[:nodes[:size, 3].max()].copy()

    with ThreadPoolExecutor(_threads(count)) as pool:
        forest = list(pool.map(build, range(count)))
    return dict(kind=kind, seed=int(seed), leaves=int(leaves), d=X.shape[1], forest=forest)


def predict(model, X):
    """Return [examples,5] int32 token IDs. Load only trusted SD1 checkpoints."""
    X = _matrix(X)
    if X.shape[1] != model["d"]:
        raise ValueError("Tree feature width mismatch")
    lib = _lib()
    forest = model["forest"]
    pointers = [np.array([a.ctypes.data for a in arrays], dtype=np.uintp)
                for arrays in zip(*forest)]
    out = np.empty((len(X), 5), np.int32)

    def chunk(start):
        block = X[start:start+2048]
        if lib.rank5(block.ctypes.data, *block.shape, len(forest),
                     *(p.ctypes.data for p in pointers), out[start:].ctypes.data):
            raise RuntimeError("SD1 tree ranking failed")

    starts = range(0, len(X), 2048)
    with ThreadPoolExecutor(_threads(len(starts))) as pool:
        list(pool.map(chunk, starts))
    return out


def stats(model):
    nodes = [t[0] for t in model["forest"]]
    return dict(nodes=sum(map(len, nodes)), leaves=sum((len(n)+1)//2 for n in nodes),
                depth=max(int(n[:, 4].max()) for n in nodes))


def trace(model, x):
    """First component only. Use a CART example for an entire prediction path."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (model["d"],) or not np.isfinite(x).all():
        raise ValueError("Expected one valid feature row")
    nodes, cuts, _ = model["forest"][0]
    path = []
    node = 0
    while nodes[node, 0] >= 0:
        feature, child = map(int, nodes[node, :2])
        right = bool(x[feature] > cuts[node])
        path.append(dict(node=node, feature=feature, value=float(x[feature]),
                         threshold=float(cuts[node]), branch="right" if right else "left"))
        node = child + right
    return path
