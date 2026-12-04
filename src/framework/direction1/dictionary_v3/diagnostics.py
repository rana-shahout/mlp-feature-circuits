"""Development-only diagnostic utilities for dictionary v3."""

import math

import torch
from torch.nn import functional as F

from src.framework.direction1.dictionary_v2.training import evaluate


@torch.no_grad()
def codes(model, x, batch):
    return torch.cat([model.encoder(chunk) for chunk in x.split(batch)])


@torch.no_grad()
def probe(model, fit_x, fit_y, select_x, select_y, batch, ridge=1e-3):
    """Fixed ridge coefficient; solve in float64 on FIT, then score SELECT."""
    x = codes(model, fit_x, batch).double()
    z = codes(model, select_x, batch).double()
    center = x.mean(0)
    target = fit_y.double()
    bias = target.mean(0)
    x -= center
    gram = x.T @ x / len(x)
    gram.diagonal().add_(ridge)
    w = torch.linalg.solve(gram, x.T @ (target-bias) / len(x))

    def score(a, y):
        pred = a @ w + bias
        return dict(nmse=float((pred-y).square().mean() / model.variance[1]),
                    agreement=float((pred.argmax(1)==y.argmax(1)).float().mean()))

    return dict(fit=score(x,target),select=score(z-center,select_y),ridge=ridge)


@torch.no_grad()
def utilization(model, fit_x, fit_y, select_x, select_y, teacher, batch, ever):
    out = {}
    for name,x,y in (("fit",fit_x,fit_y),("select",select_x,select_y)):
        terms = evaluate(model,teacher,x,y,batch)
        z = codes(model,x,batch)
        estimates = dict()
        if model.input_head is not None:
            estimates["preservation"] = float((torch.cat([teacher(model.input_head(t)) for t in z.split(batch)]).argmax(1)
                                               == y.argmax(1)).float().mean())
        if model.output_head is not None:
            estimates["direct"] = float((model.output_head(z).argmax(1)==y.argmax(1)).float().mean())
        active = z.ne(0).any(0)
        zm = z[:,active]
        normalized = F.normalize(zm - zm.mean(0), dim=0)
        correlations = (normalized.T @ normalized).abs()
        correlations.fill_diagonal_(0)
        terms.update(agreement=estimates, inactive=int((~active).sum()),
                     rare=sum(0 < f < .001 for f in terms["frequency"]),
                     correlated_features=int((correlations > .95).any(0).sum()),
                     correlated_pairs=int((correlations > .95).sum())//2)
        out[name] = terms
    out["training"] = dict(dead=int((model.age >= model.settings["dead_after"]).sum()),
                           never_active=int((~ever).sum()),width=model.settings["width"])
    return out


def relevant(family):
    return {"sae":("lx",),"tc":("ly",),"oa":("lx","oa"),"joint":("lx","ly","oa")}[family]


def stable(history, family, targets):
    if len(history) < 4:
        return False
    window = history[-4:]
    def low_change(key, fraction, floor):
        values = [r["select"][key] for r in window]
        return max(values)-min(values) <= fraction*max(abs(values[0]),floor)
    return (all(low_change(key,targets["relative_fidelity_change"],.01) for key in relevant(family))
            and low_change("l0",targets["relative_activity_change"],1))


def rank(row, k, tolerance):
    distance = abs(row["select"]["l0"]-k) / k
    return (distance > tolerance, distance if distance > tolerance else 0., row["select"]["main"])


def readiness(family, diag, converged, k, targets, dense=False):
    fit, val = diag["fit"], diag["select"]
    output = "oa" if family == "oa" else "ly"
    issues = []
    if not dense and abs(val["l0"]-k) > targets["relative_l0"]*k:
        issues.append("activity_mismatch")
    if family != "tc" and val["lx"] >= targets["input_nmse"]:
        issues.append("input_fidelity")
    if family != "sae" and val[output] >= targets["output_nmse"]:
        issues.append("output_fidelity")
    if diag["training"]["dead"]/diag["training"]["width"] >= targets["dead_fraction"]:
        issues.append("dead_features")
    if not converged:
        issues.append("unconverged")
    if any(val[key]-fit[key]>targets["max_gap"] for key in relevant(family)):
        issues.append("generalization_gap")
    return issues
