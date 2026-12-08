"""Matched continuations of corrected full-network BatchTopK dictionaries."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..direction1.dictionary.calibration import calibrate_deployment
from ..direction1.dictionary.evaluation import evaluate
from ..direction1.dictionary.objectives import Dictionary
from ..direction1.dictionary.recovery import recover_starved
from ..direction1.training import cpu_state, save_torch
from .native_constraints import OutputCoordinates, certify, project_decoder, select_support


class FactorizedHead(nn.Module):
    def __init__(self, source, suffix, rank_rtol, atol, *, project_initial=False):
        super().__init__()
        coordinates = OutputCoordinates.from_weight(suffix.weight, rank_rtol)
        offset = source.bias.detach() - suffix.bias
        if project_initial:
            weight = coordinates.image.T @ source.weight.detach().double()
            bias = coordinates.image.T @ offset.double()
        else:
            weight, bias = coordinates.convert(source.weight, offset, atol, atol)
        self.coordinate = nn.Linear(source.in_features, coordinates.rank).to(source.weight)
        self.register_buffer("decoder_basis", coordinates.decoder_basis)
        self.register_buffer("image", (suffix.weight.detach().double() @ coordinates.decoder_basis).to(source.weight))
        self.register_buffer("offset", suffix.bias.detach().clone())
        self.out_features = source.out_features
        self.rank = coordinates.rank
        self.condition = coordinates.condition
        with torch.no_grad():
            self.coordinate.weight.copy_(weight)
            self.coordinate.bias.copy_(bias)
            if not project_initial:
                torch.testing.assert_close(self.weight, source.weight, atol=atol, rtol=atol)
                torch.testing.assert_close(self.bias, source.bias, atol=atol, rtol=atol)

    @property
    def weight(self):
        return self.image @ self.coordinate.weight

    @property
    def bias(self):
        return self.offset + self.image @ self.coordinate.bias

    def forward(self, z):
        return F.linear(z, self.weight, self.bias)


class NativeDictionary(Dictionary):
    def heads(self):
        if isinstance(self.output_head, FactorizedHead):
            return [(self.output_head.coordinate, (self.variance[1] * self.output_head.out_features).sqrt())]
        return super().heads()

    def terms(self, teacher, x, y, z, *, diagnostics=False):
        terms, recon, pred = super().terms(teacher, x, y, z, diagnostics=diagnostics)
        if recon is not None and (diagnostics or self.pre_weight):
            terms["pre"] = F.mse_loss(teacher.W1(recon), teacher.W1(x).detach()) / self.pre_variance
            terms["main"] = terms["main"] + self.pre_weight * terms["pre"]
        return terms, recon, pred

    @torch.no_grad()
    def normalize(self):
        if getattr(self, "constraint_basis", None) is None:
            return super().normalize()
        decoder = self.constrained_head.weight
        if self.constraint_basis.shape[1]:
            decoder.copy_(project_decoder(decoder.double(), self.constraint_basis))
        if (decoder.norm(dim=0) <= self.min_norm).any():
            raise ValueError("Constrained decoder atom collapsed")
        if self.settings["normalization"] == "unit":
            divisor = self.norm_squared().sqrt()
            for head, _ in self.heads():
                head.weight.div_(divisor)

    @torch.no_grad()
    def recovery_update(self, head, indices, proposed):
        if isinstance(head, FactorizedHead):
            proposed = head.image.T @ proposed
            head = head.coordinate
        if head is self.constrained_head:
            feasible = project_decoder(proposed.double(), self.constraint_basis[indices]).to(proposed)
            # Retain the existing feasible atom if the residual has no usable component.
            proposed = torch.where(feasible.norm(dim=0) > self.min_norm, feasible, head.weight[:, indices])
        head.weight[:, indices] = proposed
        return head.weight

    @property
    def constrained_head(self):
        return self.input_head if self.input_head is not None else self.output_head.coordinate


@torch.no_grad()
def configure(model, teacher, x, parent, protocol):
    model.load_state_dict(parent)
    model.pre_weight = protocol["pre_weight"]
    model.min_norm = protocol["min_norm"]
    # Pool FIT population variance over coordinates, with a separate denominator.
    first = torch.cat([teacher.W1(block) for block in x.split(2048)])
    model.register_buffer("pre_variance", first.var(0, unbiased=False).mean())
    if model.input_head is None:
        sample = model.encoder(x[:64])
        expected = model.output_head(sample)
        model.output_head = FactorizedHead(model.output_head, teacher.W2, protocol["rank_rtol"],
                                           protocol["conversion_atol"])
        torch.testing.assert_close(model.output_head(sample), expected,
                                   atol=protocol["conversion_atol"], rtol=protocol["conversion_atol"])


@torch.no_grad()
def stage_support(model, teacher, fit, support, density, protocol):
    weight = (teacher.W1.weight.double() if model.input_head is not None else
              teacher.W2.weight.double() @ model.output_head.decoder_basis)
    decoder = model.constrained_head.weight
    second = torch.zeros(decoder.shape[1], dtype=torch.float64, device=fit.device)
    oa = model.settings["family"] == "oa"
    hidden_moment = weight.new_zeros(len(second), weight.shape[0]) if oa else None
    for x in fit.split(model.settings["batch"]):
        code = model.encoder(x)
        squared = code.double().square()
        second += squared.sum(0)
        if oa:
            gates = teacher.W1(model.input_head(code)) > 0
            hidden_moment += squared.T @ gates.double()
    second /= len(fit)
    if model.input_head is None:
        diagonal = second[:, None] * weight.square().sum(0) / (weight.shape[0] * model.variance[1])
    else:
        alpha = 1. if model.settings["family"] == "sae" else model.settings["alpha"]
        diagonal = second[:, None] * (
            alpha / (decoder.shape[0] * model.variance[0])
            + model.pre_weight * weight.square().sum(0) / (weight.shape[0] * model.pre_variance)
        )
        if oa:
            suffix = teacher.W2.weight.double()
            diagonal += model.settings["beta"] * (
                (hidden_moment / len(fit) * suffix.square().sum(0)) @ weight.square()
            ) / (suffix.shape[0] * model.variance[1])
    return select_support(weight, decoder, support, density,
                          lambda j, delta: delta.square() @ diagonal[j],
                          rank_rtol=protocol["rank_rtol"], min_norm=protocol["min_norm"])


@torch.no_grad()
def certificate(model, teacher, fit, support, protocol):
    head = model.constrained_head
    layer = teacher.W1 if model.input_head is not None else teacher.W2
    decoder, bias = head.weight, head.bias
    if model.input_head is None:
        decoder = model.output_head.decoder_basis @ decoder.double()
        bias = model.output_head.decoder_basis @ bias.double()
    audit = certify(layer.weight, layer.bias, decoder, bias, support,
                    model.encoder(fit[:256]), atol=protocol["structural_atol"],
                    rtol=protocol["structural_rtol"])
    if model.input_head is None:
        torch.testing.assert_close(audit["C"], model.output_head.weight.double(),
                                   atol=protocol["structural_atol"], rtol=protocol["structural_rtol"])
        torch.testing.assert_close(audit["bias"], model.output_head.bias.double(),
                                   atol=protocol["structural_atol"], rtol=protocol["structural_rtol"])
    return audit



@torch.no_grad()
def native_nmse(model, teacher, x, y, audit):
    """Measure the literal-zero affine export on the independent gate."""
    weight = audit["sparse_C"].to(x)
    bias = audit["bias"].to(x)
    squared = x.new_zeros((), dtype=torch.float64)
    for inputs, target in zip(x.split(model.settings["batch"]), y.split(model.settings["batch"])):
        prediction = F.linear(model.encoder(inputs), weight, bias)
        if model.input_head is not None:
            prediction = teacher.W2(prediction.relu())
        squared += (prediction - target).square().sum(dtype=torch.float64)
    return float(squared / (y.numel() * model.variance[1]))

def continuation(teacher, fit, validation, settings, protocol, parent, path, identity, *,
                 density, previous=None, stop=None):
    """Train to a fixed update checkpoint with exact minibatch replay on resume."""
    teacher.eval().requires_grad_(False)
    fx, fy = fit
    model = NativeDictionary(fx, fy, settings)
    configure(model, teacher, fx, parent, protocol)
    stage_identity = dict(parent=identity, settings=settings, protocol=protocol, density=density)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]),
                                  eps=settings["adam_eps"], weight_decay=settings["weight_decay"])
    generator = torch.Generator(device=fx.device).manual_seed(settings["seed"])
    batch, steps = settings["batch"], protocol["steps"]
    begin, history = 0, []
    layer = teacher.W1 if model.input_head is not None else teacher.W2
    support = torch.ones(layer.out_features, settings["width"], dtype=torch.bool, device=fx.device)
    ranks, blocked = [0] * settings["width"], 0
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["identity"] != stage_identity:
            raise ValueError("Native continuation checkpoint identity mismatch")
        model.load_state_dict(saved["last"])
        support = saved["support"].to(fx.device)
        ranks, blocked = saved["ranks"], saved["blocked"]
        model.constraint_basis = saved["basis"].to(fx.device)
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["sampler"])
        begin, history = saved["step"], saved["history"]
    else:
        if previous is not None:
            model.load_state_dict(previous["last"])
            support = previous["support"].to(fx.device)
            generator.set_state(previous["sampler"])
        model.constraint_basis = fx.new_zeros(
            settings["width"], 0, model.constrained_head.out_features, dtype=torch.float64)
        if density < 1:
            support, projected, model.constraint_basis, ranks, blocked = stage_support(
                model, teacher, fx, support, density, protocol)
            with torch.no_grad():
                model.constrained_head.weight.copy_(projected)
                model.normalize()
    last = min(steps, stop) if stop is not None else steps
    for step in range(begin + 1, last + 1):
        ix = torch.randint(len(fx), (batch,), generator=generator, device=fx.device)
        x, y = fx[ix], fy[ix]
        scores = model.encoder.scores(x)
        z = model.encoder.activate(scores, train_gate=True)
        terms, recon, pred = model.terms(teacher, x, y, z)
        with torch.no_grad():
            positions = torch.arange(1, len(x) + 1, device=x.device)[:, None]
            fired = torch.where(z != 0, positions, 0).amax(0)
            model.age.copy_(torch.where(fired > 0, len(x) - fired, model.age + len(x)))
        aux = model.residual_loss(x, y, recon, pred, scores, model.age >= settings["dead_after"])
        optimizer.zero_grad(set_to_none=True)
        (terms["main"] + settings["aux"] * aux).backward()
        model.project()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"], error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = protocol["lr"] * (.15 + .85 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2)
        optimizer.step()
        model.normalize()
        recovery_every = settings.get("recycle_every", 0)
        replacements = 0
        if recovery_every and step % recovery_every == 0:
            replacements = recover_starved(model, optimizer, teacher, x, y, settings["recycle_limit"],
                                           decoder_update=model.recovery_update)
        if step == last or step % protocol["evaluate_every"] == 0:
            calibration = calibrate_deployment(model.encoder, fx[:settings["calibration_rows"]], batch,
                                               "fit_global_margin_v1")
            row = dict(step=step, calibration=calibration, gradient=float(gradient), replacements=replacements,
                       fit=evaluate(model, teacher, *fit, batch),
                       validation=evaluate(model, teacher, *validation, batch))
            history.append(row)
            save_torch(path, dict(identity=stage_identity, last=cpu_state(model), selected=cpu_state(model),
                                  step=step, history=history, optimizer=optimizer.state_dict(),
                                  sampler=generator.get_state(), support=support.cpu(), ranks=ranks,
                                  blocked=blocked, basis=model.constraint_basis.cpu()))
    audit = certificate(model, teacher, fx, support, protocol)
    audit["fit_export_nmse"] = native_nmse(model, teacher, *fit, audit)
    audit["validation_export_nmse"] = native_nmse(model, teacher, *validation, audit)
    return model, audit, history
