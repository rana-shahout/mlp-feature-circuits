"""Post-training metrics with FIT normalization and held-out matching."""

from collections import Counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def support_keys(signed):
    return [row.tobytes() for row in np.packbits(signed.ne(0).cpu().numpy(), axis=1)]


def support_counts(signed):
    return Counter(support_keys(signed))


def variance(fit_targets):
    return float(fit_targets.double().var(0, unbiased=False).mean())


def regression(prediction, target, fit_variance, signed=None, fit_support=None):
    if prediction.shape != target.shape or target.ndim != 2 or not len(target):
        raise ValueError("Expected nonempty, matching vector regression arrays")
    residual = prediction.double() - target.double()
    squared = residual.square()
    mse = float(squared.mean())
    held_variance = variance(target)
    metrics = dict(mse=mse, nmse=mse / fit_variance if fit_variance > 0 else None,
                   mae=float(residual.abs().mean()),
                   r2=1 - mse / held_variance if held_variance > 0 else None,
                   per_coordinate_mse=squared.mean(0).tolist(),
                   per_coordinate_mae=residual.abs().mean(0).tolist())
    if signed is None:
        return metrics

    def mean(values):
        return float(values.mean()) if values.numel() else None

    active = signed.to(target.device).ne(0)
    counts = active.sum(1)
    metrics.update(active_mse=mean(squared[active]), inactive_mse=mean(squared[~active]),
                   inactive_output_magnitude=mean(prediction[~active].abs()),
                   by_coactivation={int(k): dict(rows=int((counts == k).sum()), mse=mean(squared[counts == k]),
                                                 active_mse=mean(squared[counts == k][active[counts == k]]))
                                    for k in counts.unique()})
    if fit_support is not None:
        rare = torch.tensor([fit_support[key] <= 1 for key in support_keys(signed)], device=target.device)
        metrics.update(rare_support_rows=int(rare.sum()), rare_support_mse=mean(squared[rare]))
    return metrics


def standardized(values):
    centered = values.double() - values.double().mean(0)
    return centered / centered.norm(dim=0).clamp_min(1e-12)


def feature_quality(fit_codes, select_codes, fit_truth, select_truth, thresholds, ridge=1e-4):
    """Use FIT to choose feature indices and signs, permutations, and probe coefficients."""
    fit_z, select_z = standardized(fit_codes), standardized(select_codes)
    redundancy = (select_z.T @ select_z).abs().fill_diagonal_(0).amax(1)
    center = fit_codes.double().mean(0)
    design = fit_codes.double() - center
    gram = design.T @ design / len(design)
    gram.diagonal().add_(ridge)
    result = {}
    fit_targets = fit_truth.constituents()
    select_targets = select_truth.constituents()
    # Match the concatenated positive/negative bank too, so a feature cannot
    # be counted twice in the one-to-one computational recovery statistic.
    for targets in (fit_targets, select_targets):
        targets["computational"] = torch.cat((targets["positive"], targets["negative"]), dim=1)
    for name, fit in fit_targets.items():
        select = select_targets[name]
        fit_corr = fit_z.T @ standardized(fit)
        select_corr = select_z.T @ standardized(select)
        cols = torch.arange(fit.shape[1], device=fit.device)
        best = fit_corr.abs().argmax(0)
        held = fit_corr[best, cols].sign() * select_corr[best, cols]
        rows, matched = linear_sum_assignment(fit_corr.abs().cpu().numpy(), maximize=True)
        one = fit_corr[rows, matched].sign() * select_corr[rows, matched]
        bias = fit.double().mean(0)
        weights = torch.linalg.solve(gram, design.T @ (fit.double() - bias) / len(design))
        predicted = (select_codes.double() - center) @ weights + bias
        result[name] = dict(fit_correlation=fit_corr.tolist(), select_correlation=select_corr.tolist(),
                            best_feature=best.tolist(), best_select_correlation=held.tolist(),
                            one_to_one=list(zip(rows.tolist(), matched.tolist(), one.tolist())),
                            recovered={str(t): float((held >= t).double().mean()) for t in thresholds},
                            one_to_one_recovered={str(t): int((one >= t).sum()) / len(cols) for t in thresholds},
                            probe=regression(predicted, select, variance(fit)))
    # Count distinct coordinates rather than treating both signs of one factor
    # as unrelated concepts.
    computational = torch.tensor(result["computational"]["select_correlation"])
    pos, neg = computational.abs().chunk(2, dim=1)
    result["polysemanticity"] = {
        str(t): ((torch.maximum(pos, neg) >= t).sum(1)).tolist() for t in thresholds
    }
    result["redundancy_max_abs_correlation"] = redundancy.tolist()
    return result


@torch.no_grad()
def interference(model):
    """Pair interaction F(a+b)-F(a)-F(b)+F(0) on all signed unit pairs."""
    weight = model.W1.weight
    d = weight.shape[1]
    unit = torch.eye(d, device=weight.device)
    single = torch.cat((unit, -unit))
    outputs = model(single)
    i, j = torch.triu_indices(2 * d, 2 * d, offset=1, device=weight.device)
    valid = i.remainder(d) != j.remainder(d)
    i, j = i[valid], j[valid]
    delta = model(single[i] + single[j]) - outputs[i] - outputs[j] + model(single[:1] * 0)
    scale = weight.abs().amax(1).clamp_min(1e-12)
    return dict(normalized_W1=(weight / scale[:, None]).tolist(),
                rescaled_W2=(model.W2.weight * scale).tolist(),
                pair_interaction_mse=float(delta.square().mean()),
                pair_interaction_p95=float(delta.square().mean(1).quantile(.95)),
                singleton_mse=float((outputs - single.abs()).square().mean()))
