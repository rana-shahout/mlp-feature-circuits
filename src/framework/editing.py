"""Bounded persistent scalar patches for DNF clause deletion."""

from dataclasses import replace

import torch
from torch.nn.functional import cross_entropy

from src.framework.benchmarks import CLAUSES
from src.framework.fitting import DenseBridge, InducedReplacement, TreeReplacement
from src.framework.methods import Affine, FeatureProgram


def parameter(candidate):
    if isinstance(candidate, TreeReplacement):
        return candidate.tree.values, lambda value: replace(candidate, tree=replace(candidate.tree, values=value))
    if isinstance(candidate, DenseBridge):
        return candidate.output.weight, lambda value: replace(
            candidate, output=Affine(value, candidate.output.bias))
    if isinstance(candidate, FeatureProgram):
        return candidate.combiner.weight, lambda value: replace(
            candidate, combiner=Affine(value, candidate.combiner.bias))
    if isinstance(candidate, InducedReplacement) and candidate.site == "up":
        return candidate.bank.up.weight, lambda value: replace(
            candidate, bank=replace(candidate.bank, up=Affine(value, candidate.bank.up.bias)))
    if isinstance(candidate, InducedReplacement) and candidate.site == "down":
        return candidate.down.weight, lambda value: replace(candidate, down=Affine(value, candidate.down.bias))
    raise TypeError("Unsupported patch family")


def request(inputs, clause):
    satisfied = (inputs[..., CLAUSES] > 0).all(-1)
    retained = satisfied.clone()
    retained[:, clause] = False
    target = satisfied[:, clause] & ~retained.any(1)
    return target, retained.any(1).long()


def fit_edits(model, candidate, fit, select, seed, updates=100):
    original, install = parameter(candidate)
    initial = original.detach().flatten()
    generator = torch.Generator().manual_seed(seed)
    for clause in range(len(CLAUSES)):
        _, fit_labels = request(fit, clause)
        _, select_labels = request(select, clause)
        values = initial.clone().requires_grad_(True)
        logits = model.suffix(fit, install(values.reshape_as(original))(fit))
        gradient = torch.autograd.grad(cross_entropy(logits, fit_labels), values)[0]
        ranked = gradient.abs().argsort(descending=True, stable=True)
        random = torch.randperm(len(initial), generator=generator).to(initial.device)
        for control, ordering in (("gradient", ranked), ("random", random)):
            for budget in (0, 1, 2, 4):
                indices = ordering[:budget]
                delta = torch.zeros_like(initial[indices], requires_grad=True)
                best = delta.detach().clone()
                if budget:
                    optim = torch.optim.Adam([delta], lr=0.05)
                    with torch.no_grad():
                        score = float(cross_entropy(model.suffix(select, candidate(select)), select_labels))
                    for _ in range(updates):
                        optim.zero_grad()
                        edited = install(initial.scatter_add(0, indices, delta).reshape_as(original))
                        cross_entropy(model.suffix(fit, edited(fit)), fit_labels).backward()
                        optim.step()
                        with torch.no_grad():
                            edited = install(initial.scatter_add(0, indices, delta).reshape_as(original))
                            loss = float(cross_entropy(model.suffix(select, edited(select)), select_labels))
                            if loss < score:
                                best, score = delta.detach().clone(), loss
                value = initial.scatter_add(0, indices, best).reshape_as(original)
                yield {"clause": clause, "budget": budget, "control": control,
                       "indices": indices.tolist(), "deltas": best.tolist(),
                       "updates": updates if budget else 0}, install(value)


@torch.no_grad()
def edit_metrics(model, original, edited, inputs, clause):
    target, labels = request(inputs, clause)
    before = model.suffix(inputs, original(inputs)).argmax(-1)
    after = model.suffix(inputs, edited(inputs)).argmax(-1)
    return {
        "target_count": int(target.sum()),
        "target_success": float((after[target] == labels[target]).float().mean()) if target.any() else None,
        "target_baseline": float((before[target] == labels[target]).float().mean()) if target.any() else None,
        "preservation_count": int((~target).sum()),
        "collateral_change": float((after[~target] != before[~target]).float().mean()) if (~target).any() else None,
        "preservation_error": float((after[~target] != labels[~target]).float().mean()) if (~target).any() else None,
    }
