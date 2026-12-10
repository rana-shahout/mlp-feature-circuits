"""Balanced Gauss–Newton removals, with float64 row-space certification."""

import torch

from ..native_constraints import support_basis


def quadratic(z, w1, w2, gates, rec, pre, out):
    jacobian = (gates[:, None] * w2) @ w1
    outer = torch.einsum("nod,noe->nde", jacobian, jacobian)
    activity = z.square()
    baseline = rec * torch.eye(w1.shape[1], device=w1.device, dtype=w1.dtype) + pre * w1.T @ w1
    return activity.mean(0)[:, None, None] * baseline + out * (
        activity.T @ outer.flatten(1) / len(z)).reshape(-1, *baseline.shape)


@torch.no_grad()
def masks(w, decoder, curvature, percentages, rtol, min_norm):
    """Parallelize the reference's greedy rule across independent atom quotas."""
    width, dim = decoder.T.shape
    rows = len(w)
    projected_rows = w.expand(width, -1, -1).clone()
    columns = decoder.T.clone()
    keep = torch.ones(width, rows, device=w.device, dtype=torch.bool)
    rank = torch.zeros(width, device=w.device, dtype=torch.long)
    counts = rank.clone()
    atom = torch.arange(width, device=w.device)
    w_norm = w.norm(dim=1)
    for percent in percentages:
        target = round(percent * rows * width / 100)
        quota, rem = divmod(target, width)
        per_atom = quota + (atom < rem)
        for _ in range(int((per_atom - counts).max())):
            norm = projected_rows.norm(dim=2)
            independent = norm > rtol * w_norm
            unit = projected_rows / torch.where(independent, norm, 1)[..., None]
            dot = (unit @ columns.unsqueeze(-1)).squeeze(-1).masked_fill(~independent, 0)
            score = ((unit @ curvature) * unit).sum(-1) * dot.square()
            allowed = keep & (counts < per_atom)[:, None]
            allowed &= (~independent | (rank < dim - 1)[:, None])
            allowed &= columns.square().sum(1)[:, None] - dot.square() > min_norm**2
            allowed &= (counts < rows - 1)[:, None]
            selected = score.masked_fill(~allowed, torch.inf).argmin(1)
            valid = allowed[atom, selected]
            direction = unit[atom, selected] * (valid & independent[atom, selected])[:, None]
            columns -= dot[atom, selected, None] * direction
            projected_rows -= (projected_rows @ direction.unsqueeze(-1)) * direction[:, None, :]
            rank += valid & independent[atom, selected]
            counts += valid
            keep[atom[valid], selected[valid]] = False
        support = keep.T.contiguous().clone()
        # Rebuild the accumulated basis with SVD at each saved endpoint.
        basis, checked_rank = support_basis(w, support, rtol)
        nullity = dim - checked_rank
        yield percent, target, support, basis, nullity
