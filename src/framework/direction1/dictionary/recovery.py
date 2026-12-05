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
