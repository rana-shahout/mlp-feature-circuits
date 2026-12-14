"""Finite-domain and synthetic controls, independent of benchmark selection."""

import numpy as np
from ..recursive_majority.data import reduce3
from ..cart.site_sources import require
from .models import train, predict, cost


def controls():
    def error(m, x, y):
        return float(np.mean((predict(m, x) - y) ** 2))

    x = np.linspace(-1, 1, 2048, dtype="f")[:, None]
    errors = [
        error(train("cart", dict(max_leaf_nodes=k), 7, x[::2], abs(x[::2])), x[1::2], abs(x[1::2]))
        for k in [4, 16, 64]
    ]
    require(errors[0] > errors[1] > errors[2], "resolution")
    x = np.random.default_rng(37).uniform(-1, 1, (8192, 4)).astype("f")
    y = abs(x)
    vector = {}
    for label, u in [("raw", x), ("oracle", y)]:
        for f, k in [("cart", "max_leaf_nodes"), ("coordinate", "total_leaves")]:
            model = train(f, {k: 128}, 7, u[:4096], y[:4096])
            require(cost(model)["leaves"] == 128, "leaf mismatch")
            vector[label + "_" + f] = error(model, u[4096:], y[4096:])
    vector["oracle_identity"] = error(
        train("ridge", dict(alpha=0.0), 7, y[:4096], y[:4096]), y[4096:], y[4096:]
    )
    require(vector["oracle_identity"] < 1e-24, "oracle")
    bits = (np.arange(512)[:, None] >> np.arange(9)) & 1
    recursive = reduce3(reduce3(bits))
    manual = np.array([sum(sum(row[j : j + 3]) >= 2 for j in (0, 3, 6)) >= 2 for row in bits])
    np.testing.assert_array_equal(recursive[:, 0], manual)
    different = int((manual != (bits.sum(1) >= 5)).sum())
    require(
        different > 0 and error(train("cart", {}, 7, bits, recursive), bits, recursive) == 0,
        "finite enumeration",
    )
    a = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype="f")
    logits = 100 * a[:, 0:1] + a[:, 1:2] * [1, -1]
    agreement = {
        f: float((predict(train(f, dict(max_depth=1), 7, a, logits), a).argmax(1) == logits.argmax(1)).mean())
        for f in ("cart", "centered")
    }
    require(agreement == dict(cart=0.5, centered=1.0), "shift")
    return dict(
        abs_resolution=errors,
        vector=vector,
        exhaustive_512_flat_disagreements=different,
        shift_fixture=agreement,
    )
