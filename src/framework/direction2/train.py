"""Matched, resumable warm and sparse-refit optimization."""

import math

import torch
from torch.nn import functional as F

from ..direction1.dictionary.calibration import calibrate_deployment
from ..direction1.dictionary.recovery import recover_starved
from ..direction1.training import save_torch
from .local import LocalDictionary, NativeLocalDictionary, export, null_projectors, suffix
from .native_constraints import diagonal_curvature, select_support, support_basis


@torch.no_grad()
def local_stage_support(model, teacher, inputs, density, plan):
    """Rank candidate removals with a diagonal Gauss–Newton proxy on FIT."""
    codes = torch.cat([model.encoder(x) for x in inputs.split(plan["batch"])]).double()
    family = model.settings["family"]
    weight = model.constraint_weight
    rec = 1 / (inputs.shape[1] * model.variance[0]) if family in ("sae", "oa") else 0.
    pre = {"sae": 0., "tc": 1., "joint": 1., "oa": .25 if model.layer == 1 else 1.25}[family]
    pre = pre / (weight.shape[0] * model.variance[1])
    end = 0.
    gates = None
    if family == "oa" and model.layer == 1:
        c, b = model.readout()
        gates = F.linear(codes, c.double(), b.double()) > 0
        end = 1 / (teacher.W2.out_features * model.log_variance)
    curvature = diagonal_curvature(codes.square(), weight, teacher.W2.weight.double(),
                                   gates, rec, pre, end)
    return select_support(weight, model.constraint_head.weight, model.support, density,
                          lambda j, delta: delta.square() @ curvature[j],
                          rank_rtol=plan["rank_rtol"], min_norm=plan["min_norm"],
                          min_effective_norm=plan["min_norm"], incremental=True)


@torch.no_grad()
def diagnostics(model, teacher, bank, batch, train_gate=False):
    x, a, y = bank
    totals = {}
    counts = torch.zeros_like(model.age)
    for u, t, logits in zip(x.split(batch), a.split(batch), y.split(batch)):
        z = model.encoder.activate(model.encoder.scores(u), train_gate=train_gate)
        values, _, _ = model.losses(teacher, u, t, logits, z)
        active = z.ne(0)
        counts += active.sum(0)
        values["l0"] = active.sum(1).float().mean()
        for k, v in values.items():
            if v is not None:
                totals[k] = totals.get(k, 0.) + float(v) * len(u)
    return {k: v / len(x) for k, v in totals.items()} | dict(split_inactive=int(counts.eq(0).sum()))


def fit(teacher, layer, fit_bank, select_bank, family, plan, seed, path, identity,
        *, base=None, support=None, stop=None, native_local=False, stage=0):
    """Use shared dictionary initialization, AuxK, ages and deployment gate."""
    torch.manual_seed(seed)
    dictionary = NativeLocalDictionary if native_local else LocalDictionary
    model = dictionary(teacher, layer, *fit_bank, family, plan)
    if native_local:
        identity = dict(lineage=identity, stage=stage, plan=plan, seed=seed)
    if base is not None:
        model.load_state_dict(base)
    if support is not None:
        model.support.copy_(support)
    sparse = not bool(model.support.all())
    rank = None
    if native_local and sparse:
        weight = model.constraint_weight
        model.constraint_basis, rank = support_basis(weight, model.support, plan["rank_rtol"])
        image_rank = torch.linalg.matrix_rank(weight, rtol=plan["rank_rtol"])
        if bool((rank.ge(image_rank) & model.support.any(0)).any()):
            raise ValueError("Forbidden rows exhaust the effective computation subspace")
    elif model.native and sparse:
        projection, rank = null_projectors(model.W, model.support, plan["rank_rtol"])
        if (rank >= model.W.shape[1]).any():
            raise ValueError("Forbidden rows leave no decoder direction")
        model.projectors = projection
    model.enforce()
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    generator = torch.Generator(device=fit_bank[0].device).manual_seed(
        seed + (10000 * max(1, stage) if base is not None else 0))
    history, best, best_loss, begin = [], None, math.inf, 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(saved["current"])
        if support is not None and not torch.equal(model.support, support):
            raise ValueError("Checkpoint mask mismatch")
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["sampler"])
        history, best, best_loss, begin = saved["history"], saved["best"], saved["best_loss"], saved["step"]
    steps = plan["refit_steps"] if base is not None else plan["warm_steps"]
    batch = plan["batch"]
    oa_warmup = min(plan.get("oa_warmup", 0), steps - 1)
    last = min(steps, stop) if stop is not None else steps
    for step in range(begin + 1, last + 1):
        ix = torch.randint(len(fit_bank[0]), (batch,), generator=generator, device=fit_bank[0].device)
        u, target, logits = (t[ix] for t in fit_bank)
        scores = model.encoder.scores(u)
        z = model.encoder.activate(scores, train_gate=True)
        losses, recon, prediction = model.losses(teacher, u, target, logits, z)
        with torch.no_grad():
            positions = torch.arange(1, len(z) + 1, device=z.device)[:, None]
            last_seen = torch.where(z.ne(0), positions, 0).amax(0)
            model.age.copy_(torch.where(last_seen > 0, len(z)-last_seen, model.age+len(z)))
        aux = model.residual_loss(u, target, recon, prediction, scores, model.age >= plan["dead_after"])
        optimizer.zero_grad(set_to_none=True)
        objective = losses["main"]
        if native_local and family == "oa" and base is None and step <= oa_warmup:
            objective = losses["rec"]
        (objective + plan["aux"] * aux).backward()
        model.projected_gradient()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        warm = min(1., step / max(1, plan["lr_warmup"]))
        decay = .15 + .85 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2
        optimizer.param_groups[0]["lr"] = plan["lr"] * warm * decay
        optimizer.step()
        model.enforce()
        recovered = 0
        if native_local and step % plan["recovery_every"] == 0:
            def oa_energy(reconstruction):
                local = F.linear(reconstruction, model.W, model.b)
                pre = (local - target).square().mean(1) / model.variance[1]
                if layer == 2:
                    return 1.25 * pre
                end = (suffix(teacher, layer, local) - logits).square().mean(1) / model.log_variance
                return end + .25 * pre

            recovered = recover_starved(model, optimizer, teacher, u, target, plan["recovery_limit"],
                                        decoder_update=model.recovery_update,
                                        output_aware_energy=oa_energy)
        evaluate = step == steps or step % plan["evaluate_every"] == 0
        if evaluate or (step == last and not native_local):
            cap = len(fit_bank[0]) if native_local else plan["calibration_rows"]
            calibration = (calibrate_deployment(model.encoder, fit_bank[0], batch, plan["calibration"])
                           if native_local else model.encoder.calibrate(fit_bank[0][:cap], batch))
            select = diagnostics(model, teacher, select_bank, batch)
            row = dict(step=step, select=select,
                       fit_deploy=diagnostics(model, teacher, tuple(t[:cap] for t in fit_bank), batch),
                       fit_train_gate=diagnostics(model, teacher, tuple(t[:cap] for t in fit_bank), batch, True),
                       aux=float(aux.detach()), calibration=calibration)
            if native_local:
                row["recovered"] = recovered
            history.append(row)
            if (select["main"] < best_loss and
                    (not native_local or family != "oa" or base is not None
                     or step > oa_warmup)):
                best_loss = select["main"]
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if evaluate or step == last or (native_local and step % plan["checkpoint_every"] == 0):
            save_torch(path, dict(identity=identity, current=model.state_dict(), best=best,
                                 optimizer=optimizer.state_dict(), sampler=generator.get_state(),
                                 step=step, history=history, best_loss=best_loss))
    if native_local and last < steps:
        return model, None, history
    model.load_state_dict(best)
    # The saved weights already satisfy the constraint. Avoid a second
    # round of float32 projection during restoration/export.
    payload = (model.certified_export(model.encoder(fit_bank[0][:256]).detach(),
                                      atol=plan["zero_tolerance"], rtol=plan["zero_tolerance"])
               if native_local else export(model, plan["zero_tolerance"]))
    payload["variance"] = [*model.variance.tolist(), float(model.log_variance)]
    payload["rank"] = None if rank is None else rank.cpu()
    payload["training_dead"] = int((model.age >= plan["dead_after"]).sum())
    return model, payload, history
