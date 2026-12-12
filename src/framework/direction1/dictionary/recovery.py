"""Residual-based recycling and optimizer-state resets."""

import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def recycle(model, optimizer, teacher, x, y, limit):
    """Assign dead columns to large residuals and reset their Adam moments."""
    dead = (model.age >= model.settings["dead_after"]).nonzero().flatten()[:limit]
    if not dead.numel():
        return 0
    scores = model.encoder.scores(x)
    z = model.encoder.activate(scores, train_gate=True)
    residuals = []
    for head,target,var in ((model.input_head,x,model.variance[0]),(model.output_head,y,model.variance[1])):
        if head is not None:
            residuals.append((head,target-head(z),var))
    energy = sum(r.square().mean(1)/var for _,r,var in residuals)
    if model.settings["family"] == "oa":
        energy += (teacher(model.input_head(z))-y).square().mean(1)/model.variance[1]
    dead = dead[:len(x)]
    hard = energy.topk(len(dead)).indices
    direction = F.normalize(x[hard]-model.encoder.center,dim=1)
    model.encoder.affine.weight[dead] = direction * model.settings["score_scale"]
    model.encoder.affine.bias[dead] = 0
    threshold = model.encoder.log_threshold
    resets = [(model.encoder.affine.weight,0),(model.encoder.affine.bias,0)]
    if threshold is not None:
        threshold[dead] = math.log(model.settings["score_scale"])
        resets.append((threshold,0))
    for head,residual,_ in residuals:
        head.weight[:,dead] = residual[hard].T
        resets.append((head.weight,1))
    for parameter, axis in resets:
        for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
            state = optimizer.state.get(parameter,{}).get(key)
            if state is not None:
                state.index_fill_(axis,dead,0)
    model.age[dead] = 0
    model.normalize()
    return len(dead)


@torch.no_grad()
def recover_starved(model, optimizer, teacher, x, y, limit, *, decoder_update=None,
                    output_aware_energy=None):
    """Re-seed dead rows on hard FIT examples from the active objective."""
    dead = (model.age >= model.settings["dead_after"]).nonzero().flatten()[:min(limit, len(x))]
    if not len(dead):
        return 0
    scores = model.encoder.scores(x)
    code = model.encoder.activate(scores, train_gate=True)
    family = model.settings["family"]
    if model.settings.get("named_joint"):
        predictions = {k: head(code) for k, head in model.decoders.items()}
        residuals = model.residuals(y, predictions)
    else:
        residuals = []
        for head, target, variance, weight in (
            (model.input_head, x, model.variance[0], model.settings["alpha"] if family != "sae" else 1.),
            (model.output_head, y, model.variance[1], model.settings["beta"] if family == "joint" else 1.),
        ):
            if head is not None and weight:
                residuals.append((head, target - head(code), variance, weight))
    energy = sum(weight * residual.square().mean(1) / variance
                 for _, residual, variance, weight in residuals)
    if family == "oa":
        reconstruction = model.input_head(code)
        if output_aware_energy is None:
            energy += model.settings["beta"] * (teacher(reconstruction)-y).square().mean(1) / model.variance[1]
        else:
            energy += output_aware_energy(reconstruction)
    hard = energy.topk(len(dead)).indices
    centered = x - model.encoder.center
    direction = F.normalize(centered[hard], dim=1)
    encoder = model.encoder.affine
    weight = direction * encoder.weight.norm(dim=1).median().clamp_min(.01)
    encoder.weight[dead] = weight
    # Reach the competitive gate at the residual exemplar. A fresh row must
    # subsequently earn activity under the unchanged positive-only gate.
    margin = torch.maximum(code.max(), scores.new_tensor(model.settings["score_scale"]))
    encoder.bias[dead] = 1.05 * margin - (centered[hard] * weight).sum(1)
    resets = [(encoder.weight, 0), (encoder.bias, 0)]
    for head, residual, _, _ in residuals:
        proposed = residual[hard].T / margin
        if decoder_update is None:
            head.weight[:, dead] = proposed
            parameter = head.weight
        else:
            parameter = decoder_update(head, dead, proposed)
        resets.append((parameter, 1))
    for parameter, axis in resets:
        reset_moments(optimizer, parameter, axis, dead)
    # Keep ages until the training gate actually fires.
    model.normalize()
    return len(dead)


def reset_moments(optimizer, parameter, axis=None, indices=None):
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        moment = optimizer.state.get(parameter, {}).get(key)
        if moment is not None:
            if indices is None:
                moment.zero_()
            else:
                moment.index_fill_(axis, indices, 0)
