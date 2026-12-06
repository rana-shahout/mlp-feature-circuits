"""Local affine dictionaries and certified support operations."""

import torch
from torch import nn
from torch.nn import functional as F

from ..direction1.dictionary.objectives import Dictionary


def interfaces(teacher, x):
    a = teacher.W1(x)
    h = a.relu()
    return ((x, a), (h, teacher.W2(h)))


def suffix(teacher, layer, a):
    return teacher.W2(a.relu()) if layer == 1 else a


def compose(teacher, x, first=None, second=None):
    h = (teacher.W1(x) if first is None else first(x)).relu()
    return teacher.W2(h) if second is None else second(h)


def variance(target):
    scale = target.double().var(0, unbiased=False).mean().to(target)
    if not torch.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Degenerate FIT normalization target")
    return scale


class LocalDictionary(Dictionary):
    def __init__(self, teacher, layer, x, target, logits, family, plan):
        # Use the shared BatchTopK encoder, initialization, AuxK and normalized
        # column geometry. The OA residual arm uses the reconstruction head.
        settings = dict(family=family, gate="batchtopk", width=plan["width"], k=plan["k"],
                        alpha=1., beta=1., learned_center=False, bandwidth=.5,
                        initialization="aligned", score_scale=.15,
                        normalization="unit", aux_k=plan["aux_k"])
        super().__init__(x, target, settings)
        self.layer = layer
        linear = teacher.W1 if layer == 1 else teacher.W2
        self.register_buffer("W", linear.weight.detach().clone())
        self.register_buffer("b", linear.bias.detach().clone())
        self.register_buffer("log_variance", variance(logits))
        self.register_buffer("support", torch.ones(target.shape[1], plan["width"],
                                                   dtype=torch.bool, device=x.device))
        self.projectors = None

    @property
    def native(self):
        return self.output_head is None

    def readout(self):
        if self.native:
            return self.W @ self.input_head.weight, self.b + self.W @ self.input_head.bias
        return self.output_head.weight, self.output_head.bias

    def losses(self, teacher, x, target, logits, z):
        family = self.settings["family"]
        reconstruction = self.input_head(z) if self.input_head is not None else None
        c, bias = self.readout()
        pred = F.linear(z, c, bias)
        rec = None if reconstruction is None else F.mse_loss(reconstruction, x.detach()) / self.variance[0]
        pre = F.mse_loss(pred, target.detach()) / self.variance[1]
        end = pre if self.layer == 2 else F.mse_loss(suffix(teacher, self.layer, pred), logits.detach()) / self.log_variance
        main = {"sae": lambda: rec, "tc": lambda: pre, "joint": lambda: rec + pre,
                "oa": lambda: rec + (1.25 * pre if self.layer == 2 else end + .25 * pre)}[family]()
        return dict(main=main, rec=rec, pre=pre, end=end), reconstruction, pred

    @torch.no_grad()
    def enforce(self, normalize=True):
        if self.native and self.projectors is not None:
            weight = self.input_head.weight
            weight.copy_(torch.einsum("kij,jk->ik", self.projectors, weight.double()))
            if (weight.norm(dim=0) < 1e-8).any():
                raise ValueError("Constrained decoder atom collapsed")
        if not self.native:
            self.output_head.weight.masked_fill_(~self.support, 0)
            # TC can have entirely unused columns. Do not revive them in
            # Dictionary.normalize's near-zero repair path.
            if self.input_head is None and normalize:
                norms = self.norm_squared().sqrt()
                self.output_head.weight.div_(torch.where(norms > 1e-8, norms, 1))
                return
        if normalize:
            self.normalize()
        if not self.native:
            self.output_head.weight.masked_fill_(~self.support, 0)

    @torch.no_grad()
    def projected_gradient(self):
        self.project()
        if self.native and self.projectors is not None:
            grad = self.input_head.weight.grad
            grad.copy_(torch.einsum("kij,jk->ik", self.projectors, grad.double()))
        elif not self.native:
            self.output_head.weight.grad.masked_fill_(~self.support, 0)


def null_projectors(weight, support, rtol):
    """Compute each null projector by SVD, with a recorded relative tolerance."""
    matrix = weight.double()
    forbidden = matrix.unsqueeze(0) * ~support.T.unsqueeze(2)
    d = matrix.shape[1]
    _, sv, vh = torch.linalg.svd(forbidden, full_matrices=False)
    rank = (sv > torch.maximum(sv[:, :1] * rtol, sv.new_tensor(1e-13))).sum(1)
    basis = vh * (torch.arange(vh.shape[1], device=matrix.device)[None, :] < rank[:, None]).unsqueeze(2)
    projectors = torch.eye(d, device=matrix.device, dtype=matrix.dtype) - basis.transpose(1, 2) @ basis
    return projectors, rank


def native_support(model, x, z, teacher, remove, tolerance):
    """Damage-guided, balanced greedy projection from an immutable warm fit.

    Uses a diagonal approximation in layer-1 preactivation coordinates for
    the suffix Gauss–Newton term. Each round tries one edge per atom, then
    the final partial round takes the lowest-damage proposals.
    """
    weight = model.W.double()
    atom = model.input_head.weight.detach().T.double().clone()
    q, d = weight.shape
    width = atom.shape[0]
    projector = torch.eye(d, dtype=weight.dtype, device=weight.device).repeat(width, 1, 1)
    mask = torch.ones(width, q, device=weight.device, dtype=torch.bool)
    zs = z.double().square()
    gram = projector.clone() * (zs.mean(0) / (d * model.variance[0])).view(-1, 1, 1)
    if model.settings["family"] == "oa":
        sensitivity = (.25 * zs.mean(0) / (q * model.variance[1]))[:, None].expand(-1, q).clone()
        if model.layer == 1:
            c, b = model.readout()
            active = F.linear(z, c, b) > 0
            sensitivity += (zs.T @ active.double() / len(z)) * (
                teacher.W2.weight.double().square().mean(0) / model.log_variance)
        else:
            sensitivity += (zs.mean(0) / (q * model.log_variance))[:, None]
        gram += weight.T @ (sensitivity.unsqueeze(2) * weight)
    remaining = remove
    while remaining:
        direction = projector @ weight.T
        norm = direction.square().sum(1)
        valid = norm > (weight.square().sum(1) * tolerance**2).clamp_min(1e-24)
        unit = direction / torch.where(valid, norm.sqrt(), 1).unsqueeze(1)
        delta = unit * (unit.transpose(1, 2) @ atom.unsqueeze(2)).transpose(1, 2)
        damage = (delta * (gram @ delta)).sum(1)
        feasible = (~valid) | ((atom.unsqueeze(2) - delta).norm(dim=1) > 1e-7)
        damage.masked_fill_(~mask | ~feasible, torch.inf)
        value, edge = damage.min(1)
        candidates = torch.argsort(value, stable=True)[:remaining]
        candidates = candidates[torch.isfinite(value[candidates])]
        if not len(candidates):
            break
        chosen = edge[candidates]
        rank_decrease = unit[candidates, :, chosen]
        atom[candidates] -= delta[candidates, :, chosen]
        projector[candidates] -= rank_decrease.unsqueeze(2) @ rank_decrease.unsqueeze(1)
        mask[candidates, chosen] = False
        remaining -= len(candidates)
    support = mask.T.contiguous()
    _, rank = null_projectors(weight, support, tolerance)
    return support, rank, remaining


def activation_support(c, z, retain):
    scores = c.detach().square() * z.var(0, unbiased=False)
    top = scores.flatten().argsort(descending=True, stable=True)[:retain]
    result = torch.zeros_like(scores, dtype=torch.bool)
    result.view(-1)[top] = True
    return result


@torch.no_grad()
def export(model, tolerance, *, posthoc=False, support=None, fit_codes=None):
    if model.native:
        # Certify the exported float32 decoder against frozen W in float64,
        # without letting a float32 reduction determine structural feasibility.
        c = model.W.double() @ model.input_head.weight.double()
        b = (model.b.double() + model.W.double() @ model.input_head.bias.double()).to(model.b)
    else:
        c, b = model.readout()
    support = model.support if support is None else support
    residual = float((c * ~support).abs().max())
    limit = tolerance * max(1., float(c.abs().max()))
    if not posthoc and residual > limit:
        raise ValueError(f"Forbidden coefficient residual {residual} exceeds {limit}")
    executed = c.masked_fill(~support, 0)
    if posthoc:
        b = b + ((c - executed) @ fit_codes.mean(0).to(c)).to(b)
    executed = executed.to(model.W)
    return dict(encoder=model.encoder.export(), C=executed.detach().cpu(), bias=b.detach().cpu(),
                support=support.cpu(), residual=residual, residual_limit=limit,
                decoder=None if model.input_head is None else {
                    k: v.detach().cpu() for k, v in model.input_head.state_dict().items()})


class Deployment:
    """CPU or GPU readout with actual CSR multiplication for masked arms."""
    def __init__(self, payload, *, static=False, sparse=False):
        self.encoder = payload["encoder"]
        c = payload["C"]
        self.columns = torch.where(c.ne(0).any(0))[0] if static else None
        if static:
            c = c[:, self.columns]
        self.c = c.to_sparse_csr() if sparse and c.numel() and c.count_nonzero() < c.numel() else c
        self.bias = payload["bias"]

    def __call__(self, x):
        if self.columns is not None and not len(self.columns):
            return self.bias.expand(len(x), -1)
        z = self.encoder(x) if self.columns is None else self.encoder.features(x, self.columns)
        if self.c.layout == torch.sparse_csr:
            return torch.sparse.mm(self.c, z.T).T + self.bias
        return F.linear(z, self.c, self.bias)
