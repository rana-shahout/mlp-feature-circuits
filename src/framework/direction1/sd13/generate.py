"""Unchanged SD1.2 RF inference, keeping only the first ten ordered proposals."""
import numpy as np
from ..sd12.generate import _keys, trees, embedding, forest_scores, V


def generate(train, query, seed, pilot=False):
    if np.intersect1d(train["doc"], query["doc"]).size:
        raise ValueError("Generator document overlap")
    x, q = _keys(train), _keys(query)
    y = np.asarray(train["y"])
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= V:
        raise ValueError("Invalid TRAIN targets")
    y = y.astype(np.int64)
    table = np.asarray(embedding(None), np.float32)

    def view(a):
        return trees.design(None, None, a[:, :-1], table[a[:, -1]], "E", 2)

    model = trees.fit(view(x), y, "RF", 1024 if pilot else 65536, 8, seed, quota=12)
    ids, scores, support = forest_scores(model, view(q), y)
    return {"forest": (ids[:, :10].copy(), scores[:, :10].copy(), support)}
