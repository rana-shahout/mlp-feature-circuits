"""Rank deployment activity and refine sparsity coefficients on development data."""

def rank(row, k, tolerance):
    distance = abs(row["select"]["l0"]-k) / k
    return (distance > tolerance, distance if distance > tolerance else 0., row["select"]["main"])


def refine(trials,target):
    """Propose geometric interpolation or one-sided expansion in coefficient space."""
    points=sorted((r["coefficient"],r["l0"]) for r in trials)
    brackets=[(a,b) for a,b in zip(points,points[1:]) if (a[1]-target)*(b[1]-target)<0]
    if brackets:
        a,b=min(brackets,key=lambda ab: abs(ab[0][1]-target)+abs(ab[1][1]-target))
        return (a[0]*b[0])**.5
    best=min(range(len(points)), key=lambda i:abs(points[i][1]-target))
    if best==0 and points[0][1]<target:
        return points[0][0]/5
    if best==len(points)-1 and points[-1][1]>target:
        return points[-1][0]*5
    neighbors=[i for i in (best-1,best+1) if 0<=i<len(points)]
    i=min(neighbors,key=lambda i:abs(points[i][1]-target))
    return (points[i][0]*points[best][0])**.5


def calibrate_deployment(encoder, fit, batch, method):
    """Find the nearest attainable global FIT activity with a strict cutoff."""
    import torch

    if method == "batch_minimum" or encoder.mechanism != "batchtopk":
        return encoder.calibrate(fit, batch)
    if method not in ("fit_global_quantile_v1", "fit_global_margin_v1"):
        raise ValueError(f"Unknown deployment calibration: {method}")
    with torch.no_grad():
        scores = torch.cat([encoder.scores(chunk).flatten() for chunk in fit.split(batch)])
        desired = len(fit) * encoder.k
        positive = scores[scores > 0]
        if method == "fit_global_margin_v1":
            # Repeated inputs can create a large mass exactly at the quantile.
            # Choose an open score gap wider than a float32 rounding guard,
            # minimizing the activity deviation over all such gaps.
            values = positive.sort().values
            peak = scores.abs().max().clamp_min(1.)
            guard = 32 * torch.finfo(scores.dtype).eps * peak
            bounds = torch.cat((scores.new_zeros(1), values, (peak + guard * 4).reshape(1)))
            gaps = bounds[1:] - bounds[:-1]
            valid = torch.where(gaps > guard * 2)[0]
            boundary = valid[(len(values) - valid - desired).abs().argmin()]
            threshold = bounds[boundary] + gaps[boundary] / 2
            achieved = len(values) - int(boundary)
            ties = 0
        elif len(positive) <= desired:
            threshold = scores.new_zeros(())
            achieved = len(positive)
            ties = 0
        else:
            cutoff = positive.kthvalue(len(positive) - desired + 1).values
            above = int((positive > cutoff).sum())
            ties = int((positive == cutoff).sum())
            include = desired - above >= above + ties - desired
            threshold = torch.nextafter(cutoff, cutoff.new_tensor(0.)) if include else cutoff
            achieved = above + (ties if include else 0)
        encoder.cutoff.copy_(threshold)
    return {"method": method, "threshold": float(threshold), "requested_l0": encoder.k,
            "calibration_l0": achieved / len(fit), "rows": len(fit),
            "exact": achieved == desired, "cutoff_ties": ties}
