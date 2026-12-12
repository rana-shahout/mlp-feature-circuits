"""Development-only diagnostic utilities for dictionary v3."""

import torch
from torch.nn import functional as F

from .evaluation import evaluate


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


def legacy_relevant(family):
    return {"sae":("lx",),"tc":("ly",),"oa":("lx","oa"),"joint":("lx","ly","oa")}[family]


def relevant(settings):
    """Active fidelity targets only, with explicit historical dispatch."""
    if isinstance(settings, str):
        return legacy_relevant(settings)
    if settings.get("named_joint"):
        return tuple(settings["weights"])
    family = settings["family"]
    if settings.get("schema", 3) == 3 and settings["alpha"] and settings["beta"]:
        return legacy_relevant(family)
    if family in ("sae", "tc"):
        return ("lx",) if family == "sae" else ("ly",)
    return tuple(key for weight, key in ((settings["alpha"], "lx"),
                  (settings["beta"], "oa" if family == "oa" else "ly")) if weight)


def fidelity_gaps(settings, diag):
    return {key: diag["select"][key] - diag["fit"][key] for key in relevant(settings)}



def stable(history, family, targets):
    if len(history) < 4:
        return False
    window = history[-4:]
    def low_change(key, fraction, floor):
        values = [r["select"][key] for r in window]
        return max(values)-min(values) <= fraction*max(abs(values[0]),floor)
    return (all(low_change(key,targets["relative_fidelity_change"],.01) for key in relevant(family))
            and low_change("l0",targets["relative_activity_change"],1))


def readiness(family, diag, converged, k, targets, dense=False):
    fit, val = diag["fit"], diag["select"]
    keys = relevant(family)
    issues = []
    if not dense and abs(val["l0"]-k) > targets["relative_l0"]*k:
        issues.append("activity_mismatch")
    if "lx" in keys and val["lx"] >= targets["input_nmse"]:
        issues.append("input_fidelity")
    if any(val[key] >= targets["output_nmse"] for key in keys if key != "lx"):
        issues.append("output_fidelity")
    if diag["training"]["dead"]/diag["training"]["width"] >= targets["dead_fraction"]:
        issues.append("dead_features")
    if not converged:
        issues.append("unconverged")
    gaps = fidelity_gaps(family, diag)
    if isinstance(family, dict) and family.get("schema") == 4:
        issues.extend(f"generalization_gap_{key}" for key, gap in gaps.items() if gap > targets["max_gap"])
    elif any(gap > targets["max_gap"] for gap in gaps.values()):
        issues.append("generalization_gap")
    return issues


@torch.no_grad()
def development_probe(model, fit_x, fit_y, select_x, select_y, batch, strengths):
    """FIT-standardized float64 eigensolve, with SELECT choosing ridge strength."""
    x = codes(model,fit_x,batch).double()
    z = codes(model,select_x,batch).double()
    sig = x.std(0,unbiased=False)
    used = sig > 1e-10
    center = x.mean(0)[used]
    x = (x[:,used]-center)/sig[used]
    z = (z[:,used]-center)/sig[used]
    target = fit_y.double()
    bias = target.mean(0)
    cov = x.T@x/len(x)
    spectrum,vectors = torch.linalg.eigh(cov)
    rhs = vectors.T@(x.T@(target-bias)/len(x))
    cutoff = max(float(spectrum.max())*1e-10,1e-12) if len(spectrum) else 1e-12

    def score(prediction, labels):
        return dict(nmse=float((prediction-labels).square().mean()/model.variance[1]),
                    agreement=float(prediction.argmax(1).eq(labels.argmax(1)).float().mean()))

    trials=[]
    for strength in strengths:
        if strength:
            inverse=(spectrum.clamp_min(0)+strength).reciprocal()
        else:
            inverse=torch.where(spectrum>cutoff,spectrum.reciprocal(),0)
        w=vectors@(rhs*inverse[:,None])
        trials.append(dict(ridge=strength,fit=score(x@w+bias,target),
                           select=score(z@w+bias,select_y.double())))
    return dict(selected=min(trials,key=lambda r:r["select"]["nmse"]),trials=trials,
                live=int(used.sum()),effective_rank=int((spectrum>cutoff).sum()),
                fit_rows=len(x),solver="standardized_float64_truncated_covariance")


@torch.no_grad()
def update_ridge_head(model, optimizer, fit_x, fit_y, batch, strength):
    """Fit a standardized ridge readout on the deployed FIT codes."""
    from .recovery import reset_moments

    if model.settings["normalization"] != "none" or model.output_head is None or strength <= 0:
        raise ValueError("Alternating ridge requires an unconstrained output head and positive ridge")
    x = codes(model, fit_x, batch).double()
    mean = x.mean(0)
    scale = x.std(0, unbiased=False)
    active = scale > 1e-10
    x = (x[:, active] - mean[active]) / scale[active]
    y = fit_y.double()
    bias = y.mean(0)
    gram = x.T @ x / len(x)
    gram.diagonal().add_(strength)
    solution = torch.linalg.solve(gram, x.T @ (y - bias) / len(x))
    head = model.output_head
    weight = torch.zeros_like(head.weight)
    weight[:, active] = (solution.T / scale[active]).to(weight)
    head.weight.copy_(weight)
    head.bias.copy_((bias - weight.double() @ mean).to(head.bias))
    reset_moments(optimizer, head.weight)
    reset_moments(optimizer, head.bias)
