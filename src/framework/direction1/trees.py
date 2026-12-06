"""Randomized CART search and CPU-only exported endpoint."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from sklearn.tree import DecisionTreeRegressor

from src.framework.methods import Tree


def feature_settings(options, family):
    rng = np.random.default_rng(options["seed"])
    # Cover every configured width, followed by randomized width/activity pairs.
    widths, fractions = options["widths"], options["topk_fractions"]
    pairs = [(width, fractions[i % len(fractions)]) for i, width in enumerate(widths)]
    remainder = [pair for pair in product(widths, fractions) if pair not in pairs]
    rng.shuffle(remainder)
    pairs.extend(remainder)
    trials = options["feature_trials"]
    if not 0 < trials <= len(pairs):
        raise ValueError("Feature budget exceeds distinct width/activity configurations")
    for width, activity in pairs[:trials]:
        yield {
            "width": width, "k": None if activity is None else max(1, min(width, round(width * activity))),
            "lr": float(rng.choice(options["learning_rates"])),
            "alpha": float(rng.choice(options["joint_input_weights"])) if family == "joint" else 1.0,
            "beta": float(rng.choice(options["output_weights"])) if family in ("joint", "output_aware_sae") else 1.0,
            "seed": options["feature_seeds"][0],
        }


def tree_settings(options, trials):
    rng = np.random.default_rng(options["seed"])
    pool = list(product(options["depths"], options["leaves"], options["min_samples_leaf"],
                        [None, *options["pruning_quantiles"]]))
    if not 0 < trials <= len(pool):
        raise ValueError("Tree budget exceeds distinct configurations")
    rng.shuffle(pool)
    anchor = (None, None, options["min_samples_leaf"][0], None)
    if anchor in pool:
        pool.remove(anchor)
        pool.insert(0, anchor)
    for depth, leaves, minimum, quantile in pool[:trials]:
        yield {"max_depth": depth, "max_leaf_nodes": leaves, "min_samples_leaf": minimum,
               "pruning_quantile": quantile}


def fit_tree(settings, x, y, seed):
    parameters = {key: value for key, value in settings.items() if key != "pruning_quantile"}
    quantile = settings.get("pruning_quantile")
    ccp = parameters.pop("ccp_alpha", None)
    if quantile is not None and ccp is not None:
        raise ValueError("Specify ccp_alpha or pruning_quantile, not both")
    ccp = 0.0 if ccp is None else ccp
    if quantile is not None:
        path = DecisionTreeRegressor(random_state=seed, **parameters).cost_complexity_pruning_path(x, y)
        # Exclude the final root-only breakpoint when the path has alternatives.
        ccp = float(np.quantile(path.ccp_alphas[:-1], quantile)) if len(path.ccp_alphas) > 1 else 0.0
    fitted = DecisionTreeRegressor(random_state=seed, ccp_alpha=ccp, **parameters).fit(x, y)
    interpreter = Tree.from_estimator(fitted)
    sample = np.ascontiguousarray(x[:64])
    np.testing.assert_allclose(interpreter(torch.from_numpy(sample)).numpy(), fitted.predict(sample),
                               rtol=2e-6, atol=2e-6)
    return fitted, ccp


@dataclass
class Replacement:
    """Only the deployed CPU encoder and optimized sklearn tree are stored."""

    encoder: torch.nn.Module | None
    tree: DecisionTreeRegressor

    @torch.inference_mode()
    def encode(self, x):
        return x if self.encoder is None else self.encoder(torch.from_numpy(x)).numpy()

    def predict(self, x):
        return self.tree.predict(self.encode(x))


def costs(teacher, replacement, sample):
    d, hidden = teacher.W1.in_features, teacher.W1.out_features
    if replacement is None:
        return dict(macs=d * hidden + hidden * teacher.W2.out_features, relu=hidden,
                    topk_scores_sorted=0, centering_subtractions=0, avg_comparisons=0.0,
                    worst_comparisons=0, nodes=0, leaves=0, depth=0)
    encoded = replacement.encode(sample)
    path = replacement.tree.decision_path(encoded)
    depth = replacement.tree.get_depth()
    width = replacement.encoder.affine.out_features if replacement.encoder is not None else 0
    return dict(macs=d*width, relu=width, topk_scores_sorted=(
                    width if width and replacement.encoder.k is not None else 0),
                centering_subtractions=d if width else 0,
                avg_comparisons=float(np.diff(path.indptr).mean()-1),
                worst_comparisons=int(depth), nodes=int(replacement.tree.tree_.node_count),
                leaves=int(replacement.tree.get_n_leaves()), depth=int(depth))
