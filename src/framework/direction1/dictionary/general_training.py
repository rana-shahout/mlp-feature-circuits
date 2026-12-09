"""Resumable optimization and deployment-mode quality for the acausal crosscoder."""

import math
import time

import torch

from ..training import save_torch
from .general_crosscoder import GeneralCrosscoder


def fidelity(fit, select, targets):
    return all(select[site] <= targets[site] and abs(select[site]-fit[site]) <= targets["max_gap"]
               for site in select)


def stability(history, sites, targets, onset):
    window = [row for row in history if row["step"] >= onset][-targets["stable_points"]:]
    if len(window) < targets["stable_points"]:
        return ["insufficient full-penalty evaluations"]
    reasons = []
    for site in (*sites, "l0"):
        values = [row["select"]["l0"] if site == "l0" else row["select"]["nmse"][site] for row in window]
        floor = 1. if site == "l0" else .01
        if max(values)-min(values) > targets["relative_change"]*max(floor, values[0]):
            reasons.append(site)
    return reasons


@torch.no_grad()
def evaluate(model, matrix, batch, *, detail=False, labels=None, regression=False):
    n = len(matrix)
    device = matrix.device
    errors = torch.zeros(len(model.sites), device=device, dtype=torch.float64)
    penalty = torch.zeros((), device=device, dtype=torch.float64)
    histogram = torch.zeros(model.width+1, device=device, dtype=torch.long)
    counts = torch.zeros(model.width, device=device, dtype=torch.long)
    norms = model.decoder_norms()
    norm_total = norms.sum(0)
    task = torch.zeros(3, device=device, dtype=torch.float64)
    for start in range(0, n, batch):
        x = matrix[start:start+batch]
        z = model.encoder(x).relu()
        reconstructed = model.decoder(z)
        errors += len(x)*model.losses(reconstructed, x)
        penalty += (z*norm_total).sum()
        active = z > 0
        histogram += torch.bincount(active.sum(1), minlength=model.width+1)
        if detail:
            counts += active.sum(0)
        if labels is not None and "output" in model.sites:
            target = model.unpack(x)["output"]
            pred = model.unpack(reconstructed)["output"]
            labels_block = labels[start:start+batch]
            idx = model.sites.index("output")
            mean = model.unpack(model.mean[None])["output"]
            pred, truth = pred*model.scale[idx]+mean, target*model.scale[idx]+mean
            if regression:
                task += len(x)*torch.stack(((pred-truth).square().mean(), (pred-labels_block).square().mean(),
                                            (truth-labels_block).square().mean())).double()
            else:
                p, t = pred.argmax(1), truth.argmax(1)
                task += torch.stack(((p == t).sum(), (p == labels_block).sum(), (t == labels_block).sum()))
    count_values = torch.arange(len(histogram), device=device, dtype=torch.float64)
    l0 = float((histogram*count_values).sum()/n)
    result = dict(nmse=dict(zip(model.sites, (errors/n).tolist())), rec=float(errors.sum()/n),
                  penalty=float(penalty/n), l0=l0)
    if detail:
        quantiles = torch.tensor([0., .05, .25, .5, .75, .95, 1.], device=device, dtype=torch.float64)
        indices = torch.searchsorted(histogram.cumsum(0), 1+(quantiles*(n-1)).long())
        result.update(l0_sd=float(((count_values-l0).square()*histogram).sum().div(n).sqrt()),
                      l0_quantiles=dict(zip(quantiles.tolist(), indices.tolist())), l0_fraction=l0/model.width,
                      l0_histogram=histogram.tolist(), feature_frequency=(counts/n).tolist(),
                      inactive=int((counts == 0).sum()), decoder_norms=norms.tolist())
    if labels is not None and "output" in model.sites:
        keys = ("reconstruction_mse", "reconstructed_ground_truth_mse", "teacher_ground_truth_mse") if regression else (
            "reconstruction_agreement", "reconstructed_accuracy", "teacher_accuracy")
        result["task"] = dict(zip(keys, (task/n).tolist()))
    return result


def optimize(payloads, identity, plan, path, *, stop=None):
    fx = payloads["fit"]["activations"]
    sx = payloads["select"]["activations"]
    device = next(iter(fx.values())).device
    width, coefficient, seed, cap = (identity[k] for k in ("width", "lambda", "seed", "steps"))
    batch, onset = plan["batch"], identity["warmup"]
    dims = {key: value.shape[1] for key, value in fx.items()}
    torch.manual_seed(seed)
    model = GeneralCrosscoder(dims, width, device=device, dtype=next(iter(fx.values())).dtype)
    model.fit_normalization(fx)
    fit, select = model.normalized(fx), model.normalized(sx)
    with torch.no_grad():
        model.encoder.weight.mul_(3.)
        model.encoder.bias.zero_()
        model.decoder.bias.zero_()
        model.decoder.weight.mul_(.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=0.)
    generator = torch.Generator(device=device).manual_seed(seed)
    age = torch.zeros(width, device=device, dtype=torch.long)
    ever = torch.zeros_like(age, dtype=torch.bool)
    offsets = torch.arange(1, batch+1, device=device)[:, None]
    history, selected, best_key, start = [], None, None, 0
    elapsed = 0.
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Incompatible optimizer, data, site or checkpoint identity")
        model.load_state_dict(saved["final"]["state"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["sampler"])
        age.copy_(saved["final"]["age"])
        ever.copy_(saved["final"]["ever"])
        history, selected, best_key, start = (saved[k] for k in ("history", "selected", "best_key", "step"))
        elapsed = history[-1]["seconds"]
        if start == cap:
            return model, saved, fit, select

    last = min(stop or cap, cap)
    begin = time.monotonic()

    def record(step, lr):
        nonlocal selected, best_key
        fit_metrics = evaluate(model, fit, plan["eval_batch"])
        select_metrics = evaluate(model, select, plan["eval_batch"])
        ok = fidelity(fit_metrics["nmse"], select_metrics["nmse"], plan["targets"])
        key = (not ok, select_metrics["rec"] + coefficient*select_metrics["penalty"])
        row = dict(step=step, lr=lr, coefficient=coefficient*min(1., step/max(1, onset)),
                   fit=fit_metrics, select=select_metrics, seconds=elapsed+time.monotonic()-begin)
        history.append(row)
        final = model.artifact() | dict(step=step, age=age.cpu().clone(), ever=ever.cpu().clone())
        if step >= onset and (best_key is None or key < best_key):
            best_key, selected = key, final
        state = dict(identity=identity, optimizer=optimizer.state_dict(), sampler=generator.get_state(),
                     step=step, history=history, selected=selected, final=final, best_key=best_key)
        save_torch(path, state)
        print(f"step={step} λ={row['coefficient']:g} SELECT={select_metrics['nmse']} L0={select_metrics['l0']:.3g}",
              flush=True)
        return state

    if not history:
        record(0, 0.)
    for step in range(start+1, last+1):
        x = fit[torch.randint(len(fit), (batch,), generator=generator, device=device)]
        lr = plan["lr"]*min(1., step/min(200, cap))*(.1 + .45*(1+math.cos(math.pi*step/cap)))
        optimizer.param_groups[0]["lr"] = lr
        z = model.encoder(x).relu()
        penalty = coefficient*min(1., step/max(1, onset))*model.penalty(z)
        loss = model.losses(model.decoder(z), x).sum() + penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            fired = torch.where(z > 0, offsets, 0).amax(0)
            age.copy_(torch.where(fired > 0, batch-fired, age+batch))
            ever |= fired > 0
        if step == last or step % identity["evaluate"] == 0:
            state = record(step, lr)
    return model, state, fit, select
