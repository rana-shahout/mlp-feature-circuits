"""Fixed-budget dictionary fitting and layer-one-only deployment."""

import math

import torch
from torch.nn import functional as F

from ...direction1.artifacts import atomic
from ...direction1.dictionary.objectives import Dictionary
from ..native_constraints import certify, project_decoder
from .geometry import masks, quadratic
from .objectives import LocalVariants
from .protocol import VARIANTS, target_identity


def save(path, payload):
    atomic(path, lambda temp: torch.save(payload, temp))


def load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def variance(x):
    return x.var(dim=0, unbiased=False).mean().clamp_min(1e-12)


def dictionary(family, seed, plan, fit, target):
    torch.manual_seed(seed)
    settings = plan["dictionary"] | {"family": family} | target_identity(plan, family)
    if plan["protocol"] == VARIANTS:
        return LocalVariants(fit, target, settings)
    return Dictionary(fit, target, settings)


@torch.no_grad()
def retract(model, basis, min_norm, *, gradient=False):
    if basis is None:
        return
    weight = model.input_head.weight
    value = weight.grad if gradient else weight
    value.copy_(project_decoder(value.double(), basis))
    if not gradient and (value.norm(dim=0) <= min_norm).any():
        raise FloatingPointError("Collapsed projected input decoder atom")


def fit_stage(model, fit, target, path, identity, seed, plan, budget, basis=None, stop=None):
    """Resume Adam and the minibatch stream; reset both at each warm-to-refit branch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    stream = torch.Generator().manual_seed(seed)
    start = 0
    if path.exists():
        state = load(path)
        if state["identity"] != identity or state["budget"] != budget:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        stream.set_state(state["stream"])
        start = state["step"]
    elif basis is not None:
        retract(model, basis, plan["min_atom_norm"])
        model.normalize()

    settings = model.settings
    size = plan["batch"]
    positions = torch.arange(1, size + 1, device=fit.device)[:, None]
    last = min(budget, stop) if stop is not None else budget
    named = isinstance(model, LocalVariants)
    for step in range(start + 1, last + 1):
        idx = torch.randint(len(fit), (size,), generator=stream).to(fit.device)
        x = fit[idx]
        y = {name: target[name][idx] for name in model.decoders} if named else target[idx]
        cosine_step = max(0, step - plan["lr_warmup"])
        span = max(1, budget - plan["lr_warmup"])
        cosine = (1 + math.cos(math.pi * cosine_step / span)) / 2
        rate = plan["lr"] * min(1, step / plan["lr_warmup"])
        optimizer.param_groups[0]["lr"] = rate * (plan["lr_floor"] + (1 - plan["lr_floor"]) * cosine)
        optimizer.zero_grad(set_to_none=True)
        scores = model.encoder.scores(x)
        z = model.encoder.activate(scores, train_gate=True)
        if named:
            main, predictions = model.losses(y, z)
        else:
            terms, rec, pred = model.terms(None, x, y, z)
            main = terms["main"]
        with torch.no_grad():
            fired = torch.where(z > 0, positions, 0).amax(0)
            model.age.copy_(torch.where(fired > 0, size - fired, model.age + size))
        dead = model.age >= settings["dead_after"]
        aux = (model.auxiliary_loss(y, predictions, scores, dead) if named
               else model.residual_loss(x, y, rec, pred, scores, dead))
        loss = main + settings["aux"] * aux
        loss.backward()
        model.project()
        retract(model, basis, plan["min_atom_norm"], gradient=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), plan["clip"], error_if_nonfinite=True)
        optimizer.step()
        retract(model, basis, plan["min_atom_norm"])
        model.normalize()
        if step % plan["checkpoint_every"] == 0 or step == last:
            save(path, dict(identity=identity, budget=budget, step=step, model=model.state_dict(),
                            optimizer=optimizer.state_dict(), stream=stream.get_state()))
            print(f"{path.parent.name}/{path.name} step={step}/{budget} loss={float(loss.detach()):.6g}",
                  flush=True)


@torch.no_grad()
def deploy(model, teacher, calibration, support, plan):
    state = {"encoder": model.encoder.state_dict(), "settings": model.settings,
             **target_identity(plan, model.settings["family"])}
    if model.input_head is None:
        state.update(weight=model.output_head.weight, bias=model.output_head.bias, relu=False)
        return state
    head = model.input_head
    if (head.weight.norm(dim=0) <= plan["min_atom_norm"]).any():
        raise FloatingPointError("Collapsed input atom at export")
    certificate = certify(teacher.W1.weight, teacher.W1.bias, head.weight, head.bias, support,
                          model.encoder(calibration), atol=plan["cert_atol"], rtol=plan["cert_rtol"])
    state.update(weight=certificate.pop("sparse_C"), bias=certificate.pop("bias"),
                 relu=True, certificate=certificate, input_weight=head.weight, input_bias=head.bias)
    return state


def affine(state, codes):
    return F.linear(codes.to(state["weight"]), state["weight"], state["bias"])


def hidden(state, codes):
    response = affine(state, codes)
    return response.relu() if state["relu"] else response


def logits(state, teacher, codes):
    return teacher.W2(hidden(state, codes).to(teacher.W2.weight))


@torch.no_grad()
def projected_supports(model, teacher, fit, preactivation, teacher_logits, calibration, plan):
    w1, w2 = teacher.W1.weight.double(), teacher.W2.weight.double()
    z = model.encoder(calibration)
    curvature = quadratic(z.double(), w1, w2, teacher.W1(model.input_head(z)) > 0,
                          1 / (fit.shape[1] * variance(fit).double()),
                          .25 / (len(w1) * variance(preactivation).double()),
                          1 / (len(w2) * variance(teacher_logits).double()))
    return list(masks(w1, model.input_head.weight.double(), curvature, plan["percentages"],
                      plan["rank_rtol"], plan["min_atom_norm"]))
