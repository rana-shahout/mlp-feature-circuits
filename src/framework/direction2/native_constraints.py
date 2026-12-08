"""Decoder-induced affine maps and nested, rank-aware support selection."""

from dataclasses import dataclass

import torch


@dataclass
class OutputCoordinates:
    """Identifiable TC coordinates with the effective output Euclidean metric."""

    decoder_basis: torch.Tensor
    image: torch.Tensor
    rank: int
    condition: float

    @classmethod
    def from_weight(cls, weight, rtol):
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
        rank = int((s > s[0] * rtol).sum())
        if not rank:
            raise ValueError("Teacher output matrix has zero numerical rank")
        return cls(vh[:rank].T / s[:rank], u[:, :rank], rank, float(s[0] / s[rank - 1]))

    def convert(self, weight, offset, atol, rtol):
        reduced_weight = self.image.T @ weight.double()
        reduced_offset = self.image.T @ offset.double()
        torch.testing.assert_close(self.image @ reduced_weight, weight.double(), atol=atol, rtol=rtol)
        torch.testing.assert_close(self.image @ reduced_offset, offset.double(), atol=atol, rtol=rtol)
        return reduced_weight, reduced_offset


def damage_exact(delta, activity, w1, w2, gates, rec, pre, output):
    """Quadratic proxy for proposed changes to one atom, using squared FIT activity.

    The three coefficients include the target dimension and population variance.
    The two-layer teacher Jacobian at each reconstructed input is W2 diag(gates) W1.
    """
    pre_change = delta @ w1.T
    score = activity.mean() * (rec * delta.square().sum(-1) + pre * pre_change.square().sum(-1))
    if output:
        dy = (pre_change[:, None, :] * gates[None]) @ w2.T
        score = score + output * (dy.square().sum(-1) * activity).mean(-1)
    return score


def diagonal_curvature(z_squared, w1, w2, gates, rec, pre, output):
    """Drop hidden-unit cross terms and decoder-coordinate cross terms."""
    second_moment = z_squared.mean(0)
    curvature = second_moment[:, None] * (rec + pre * w1.square().sum(0))
    if output:
        hidden = (z_squared.T @ gates.to(z_squared)) / len(gates)
        curvature = curvature + output * ((hidden * w2.square().sum(0)) @ w1.square())
    return curvature


def row_basis(rows, rtol):
    if len(rows) == 0:
        return rows
    _, values, vh = torch.linalg.svd(rows, full_matrices=False)
    return vh[:int((values > values[0] * rtol).sum())]


def retract(column, basis):
    return column - (column @ basis.T) @ basis


def project_decoder(decoder, basis):
    """Use padded orthonormal row bases, with no per-atom ambient projector."""
    columns = decoder.T.unsqueeze(-1)
    return (columns - basis.transpose(1, 2) @ (basis @ columns)).squeeze(-1).T


def support_basis(weight, support, rtol):
    """Return padded forbidden-row bases and per-column feasible dimensions."""
    bases = [row_basis(weight[~keep], rtol) for keep in support.T]
    ranks = [len(basis) for basis in bases]
    padded = weight.new_zeros(len(bases), max(ranks), weight.shape[1])
    for index, basis in enumerate(bases):
        padded[index, :len(basis)] = basis
    return padded, torch.tensor(ranks, device=weight.device)


@torch.no_grad()
def select_support(weight, decoder, support, density, score, *, rank_rtol, min_norm,
                   min_effective_norm=None, incremental=False):
    """Balanced greedy removals with per-atom projection damage.

    The callback receives all candidate decoder deltas for an atom. The quotas
    spread the requested removals across atoms and do not redistribute failures.
    """
    weight, decoder = weight.double(), decoder.double()
    support = support.clone()
    rows, width = support.shape
    total = round((1 - density) * rows * width)
    quota, extra = divmod(total, width)
    columns, bases, blocked = [], [], 0
    remaining = total - int((~support).sum())
    row_norm = weight.norm(dim=1)
    for j in range(width):
        keep = support[:, j]
        basis = row_basis(weight[~keep], rank_rtol)
        if incremental and not keep.any():
            columns.append(torch.zeros_like(decoder[:, j]))
            bases.append(basis)
            continue
        if len(basis) >= weight.shape[1]:
            raise ValueError("Existing support exhausts decoder dimension")
        column = retract(decoder[:, j], basis)
        while int((~keep).sum()) < quota + (j < extra) and (not incremental or remaining > 0):
            q = retract(weight, basis)
            norm = q.norm(dim=1)
            independent = norm > rank_rtol * row_norm
            unit = q / torch.where(independent, norm, 1)[:, None]
            delta = -unit * (unit @ column)[:, None]
            delta[~independent] = 0
            allowed = keep & (~independent | (len(basis) < weight.shape[1] - 1))
            allowed &= (column + delta).norm(dim=1) > min_norm
            if min_effective_norm is not None:
                allowed &= (weight @ column + delta @ weight.T).norm(dim=1) > min_effective_norm
            if not allowed.any():
                blocked += int(keep.sum())
                break
            selected = int(score(j, delta).masked_fill(~allowed, float("inf")).argmin())
            keep[selected] = False
            if incremental:
                new_basis = basis
                if independent[selected]:
                    direction = retract(unit[selected], basis)
                    new_basis = torch.cat((basis, (direction / direction.norm())[None]))
            else:
                new_basis = row_basis(weight[~keep], rank_rtol)
            projected = retract(column, new_basis)
            if len(new_basis) == weight.shape[1] or projected.norm() <= min_norm:
                keep[selected] = True
                blocked += 1
                break
            column, basis = projected, new_basis
            remaining -= 1
        columns.append(column)
        bases.append(basis)
    max_rank = max(map(len, bases))
    padded = weight.new_zeros(width, max_rank, weight.shape[1])
    for j, basis in enumerate(bases):
        padded[j, :len(basis)] = basis
    return support, torch.stack(columns, dim=1), padded, [len(basis) for basis in bases], blocked


@torch.no_grad()
def certify(weight, bias, decoder, decoder_bias, support, codes, *, atol, rtol):
    """Certify scaled forbidden residuals and held-code forward parity before zeroing."""
    weight, bias, decoder, decoder_bias, codes = (
        t.double() for t in (weight, bias, decoder, decoder_bias, codes)
    )
    induced = weight @ decoder
    affine = bias + weight @ decoder_bias
    tolerance = atol + rtol * weight.norm(dim=1)[:, None] * decoder.norm(dim=0)
    forbidden = induced[~support].abs()
    if not bool((forbidden <= tolerance[~support]).all()):
        raise ValueError("Forbidden coefficient exceeds structural tolerance")
    sparse = induced.masked_fill(~support, 0)
    direct = (codes @ decoder.T + decoder_bias) @ weight.T + bias
    torch.testing.assert_close(codes @ induced.T + affine, direct, atol=atol, rtol=rtol)
    torch.testing.assert_close(codes @ sparse.T + affine, direct, atol=atol, rtol=rtol)
    return dict(C=induced, sparse_C=sparse, bias=affine, support=support.clone(),
                max_forbidden=float(forbidden.max()) if forbidden.numel() else 0.,
                max_forward_error=float((codes @ sparse.T + affine - direct).abs().max()))
