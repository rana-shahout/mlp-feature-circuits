"""Controlled multi-output CART and exact structural measurements."""

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def grids(plan, rows, primary=True):
    yield "constant", 1, {}
    for k in plan["leaf_budgets"]:
        if k is None or k < rows:
            yield "leaf", k, {"max_leaf_nodes": k}
    for k in plan["depth_budgets"]:
        yield "depth", k, {"max_depth": k}
    if primary:
        for k in plan["secondary_budgets"]:
            if k < rows:
                for regularization in plan["secondary"]:
                    yield "secondary", k, {"max_leaf_nodes": k, **regularization}
        for depth in plan.get("secondary_depth_budgets", ()):
            for regularization in plan["secondary"]:
                if any(k in regularization for k in ("max_depth","max_leaf_nodes")):
                    raise ValueError("Depth regularization cannot override the depth budget")
                yield "depth_regularized", depth, {"max_depth":depth,**regularization}


def fit(x, y, settings, seed, variance):
    options = dict(criterion="squared_error", splitter="best", max_depth=None,
                   max_leaf_nodes=None, min_samples_split=2, min_samples_leaf=1,
                   max_features=None, ccp_alpha=0., random_state=seed)
    options.update(settings)
    if "pruning_factor" in settings:
        if "ccp_alpha" in settings:
            raise ValueError("Specify ccp_alpha or pruning_factor, not both")
        options["ccp_alpha"] = options.pop("pruning_factor") * variance
    return DecisionTreeRegressor(**options).fit(x, y)


def leaf_paths(estimator):
    tree = estimator.tree_
    depth = np.zeros(tree.node_count, dtype=np.int32)
    distinct = np.zeros_like(depth)
    # Walk iteratively and backtrack one shared feature-count vector.
    counts = np.zeros(estimator.n_features_in_, dtype=np.int32)
    stack = [(0, 0, 0, False)]
    while stack:
        node, length, unique, exit_node = stack.pop()
        feature = tree.feature[node]
        if exit_node:
            counts[feature] -= 1
        elif feature < 0:
            depth[node], distinct[node] = length, unique
        else:
            unique += counts[feature] == 0
            counts[feature] += 1
            stack.extend(((node, length, unique, True),
                          (tree.children_right[node], length + 1, unique, False),
                          (tree.children_left[node], length + 1, unique, False)))
    assert int(depth.max()) == estimator.get_depth()
    return depth, distinct, int(np.unique(tree.feature[tree.feature >= 0]).size)


def fidelity(pred, logits, labels, variance):
    mse = float(np.mean((pred - logits)**2))
    return dict(mse=mse, nmse=mse / variance,
                accuracy=float(np.mean(pred.argmax(1) == labels)),
                agreement=float(np.mean(pred.argmax(1) == logits.argmax(1))))


def measure(model, x, logits, labels, variance, macs, paths):
    if model is None:
        pred = np.broadcast_to(macs["mean"], logits.shape)
        length = unique = np.zeros(len(x))
    else:
        leaves = model.apply(x)
        pred = model.tree_.value[leaves, :, 0]
        length, unique = paths[0][leaves], paths[1][leaves]
    row = fidelity(pred, logits, labels, variance)
    for key, values in (("path", length), ("distinct", unique), ("repeat", length - unique)):
        row.update({f"{key}_{stat}": value for stat, value in (
            ("mean", float(values.mean())), ("median", float(np.median(values))),
            ("p95", float(np.quantile(values, .95))), ("max", int(values.max())))})
    row["dynamic_macs_mean"] = macs["input"] * row["distinct_mean"] if macs["selective"] else None
    row["dynamic_macs_p95"] = macs["input"] * row["distinct_p95"] if macs["selective"] else None
    row["dynamic_macs_max"] = macs["input"] * row["distinct_max"] if macs["selective"] else None
    return row


def refine(curves, options):
    """Fill shared budget gaps only when adjacent realized sizes grow."""
    proposed = {}
    for curve in curves:
        points = sorted((r["budget"] or (r["leaves"] if r["leaves"] > 1 else 1), r["nodes"])
                        for r in curve if r["study"] in ("constant", "leaf"))
        for (a, x), (b, y) in zip(points, points[1:]):
            if a * 2 < b * 2 - 2 and y / x >= options["refinement_ratio"]:
                # Budget midpoint, quantized on a log scale.
                k = int(round((a * b)**.5))
                if a < k < b and k not in options["leaf_budgets"]:
                    proposed[k] = max(proposed.get(k, 0.), y / x)
    return sorted(sorted(proposed, key=lambda k: (-proposed[k], k))[:options["refinement_cap"]])
