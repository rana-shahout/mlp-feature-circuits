"""Matched, resumable warm and sparse-refit optimization."""

import math

import torch

from ..direction1.training import save_torch
from .local import LocalDictionary, export, null_projectors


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
        *, base=None, support=None, stop=None):
    """Use shared dictionary initialization, AuxK, ages and deployment gate."""
    torch.manual_seed(seed)
    model = LocalDictionary(teacher, layer, *fit_bank, family, plan)
    if base is not None:
        model.load_state_dict(base)
    if support is not None:
        model.support.copy_(support)
    sparse = not bool(model.support.all())
    rank = None
    if model.native and sparse:
        projection, rank = null_projectors(model.W, model.support, plan["rank_rtol"])
        if (rank >= model.W.shape[1]).any():
            raise ValueError("Forbidden rows leave no decoder direction")
        model.projectors = projection.to(model.W)
    model.enforce()
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["lr"])
    generator = torch.Generator(device=fit_bank[0].device).manual_seed(seed + (10000 if base is not None else 0))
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
        (losses["main"] + plan["aux"] * aux).backward()
        model.projected_gradient()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        warm = min(1., step / max(1, plan["lr_warmup"]))
        decay = .15 + .85 * (1 + math.cos(math.pi * (step - 1) / steps)) / 2
        optimizer.param_groups[0]["lr"] = plan["lr"] * warm * decay
        optimizer.step()
        model.enforce()
        if step == last or step % plan["evaluate_every"] == 0:
            cap = plan["calibration_rows"]
            calibration = model.encoder.calibrate(fit_bank[0][:cap], batch)
            select = diagnostics(model, teacher, select_bank, batch)
            row = dict(step=step, select=select,
                       fit_deploy=diagnostics(model, teacher, tuple(t[:cap] for t in fit_bank), batch),
                       fit_train_gate=diagnostics(model, teacher, tuple(t[:cap] for t in fit_bank), batch, True),
                       aux=float(aux.detach()), calibration=calibration)
            history.append(row)
            if select["main"] < best_loss:
                best_loss = select["main"]
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_torch(path, dict(identity=identity, current=model.state_dict(), best=best,
                                 optimizer=optimizer.state_dict(), sampler=generator.get_state(),
                                 step=step, history=history, best_loss=best_loss))
    model.load_state_dict(best)
    # The saved weights already satisfy the constraint. Avoid a second
    # round of float32 projection during restoration/export.
    payload = export(model, plan["zero_tolerance"])
    payload["variance"] = [*model.variance.tolist(), float(model.log_variance)]
    payload["rank"] = None if rank is None else rank.cpu()
    payload["training_dead"] = int((model.age >= plan["dead_after"]).sum())
    return model, payload, history
