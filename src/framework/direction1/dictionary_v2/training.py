"""Resumable v2 optimization, deployment calibration, and diagnostics."""

import math
import time

import torch

from src.framework.direction1.training import cpu_state, save_torch

from .objectives import Dictionary


@torch.no_grad()
def evaluate(model, teacher, x, y, batch, *, train_gate=False):
    totals = {}
    counts = torch.zeros_like(model.age)
    histogram = torch.zeros(len(counts)+1, dtype=torch.long, device=x.device)
    for inputs, outputs in zip(x.split(batch), y.split(batch)):
        scores = model.encoder.scores(inputs)
        z = model.encoder.activate(scores, train_gate=train_gate)
        terms, _, _ = model.terms(teacher, inputs, outputs, z, diagnostics=True)
        terms.update(penalty=model.penalty(scores, z), l1=z.abs().sum(1).mean(),
                     l0=(z != 0).sum(1).float().mean(), score_rms=scores.square().mean(),
                     activation_rms=z.square().mean())
        for key, value in terms.items():
            if value is not None:
                totals[key] = totals.get(key, 0.) + float(value)*len(inputs)
        counts += (z != 0).sum(0)
        histogram += torch.bincount((z != 0).sum(1), minlength=len(histogram))
    output = {key: totals[key]/len(x) if key in totals else None
              for key in (*totals, "lx", "ly", "oa")}
    output.update(frequency=(counts/len(x)).tolist(), histogram=histogram.tolist(),
                  split_inactive=float((counts == 0).float().mean()),
                  decoder_norm=model.norm_squared().sqrt().tolist(),
                  input_norm_contribution=None if model.input_head is None else
                  (model.input_head.weight.square().sum(0)/(model.input_head.out_features*model.variance[0])).tolist(),
                  output_norm_contribution=None if model.output_head is None else
                  (model.output_head.weight.square().sum(0)/(model.output_head.out_features*model.variance[1])).tolist(),
                  thresholds=None if model.encoder.log_threshold is None else model.encoder.log_threshold.exp().tolist())
    return output


def fit(settings, identity, teacher, fit_x, fit_y, select_x, select_y, checkpoint, *, stop=None):
    """Train with replacement sampling, checkpointing the next sampler draw."""
    identity = dict(version=2, configuration=settings, provenance=identity)
    torch.manual_seed(settings["seed"])
    teacher.eval().requires_grad_(False)
    model = Dictionary(fit_x, fit_y, settings)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"],
                                 betas=tuple(settings["betas"]), eps=settings["adam_eps"])
    generator = torch.Generator(device=fit_x.device).manual_seed(settings["seed"])
    start = examples = stale = recovered = transitions = 0
    best = ema = None
    best_value = math.inf
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Incompatible dictionary checkpoint identity")
        model.load_state_dict(state["current"])
        optimizer.load_state_dict(state["optimizer"])
        model.encoder.bandwidth = state["bandwidth"]
        generator.set_state(state["sampler"])
        torch.set_rng_state(state["rng"])
        if fit_x.is_cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], fit_x.device)
        start, examples, stale = state["step"], state["examples"], state["stale"]
        recovered, transitions = state["recovered"], state["transitions"]
        best, best_value, history = state["best"], state["best_value"], state["history"]
        ema = state["ema"]
        if ema is not None:
            ema = {key: value.to(fit_x.device) for key, value in ema.items()}
        if state["finished"]:
            model.load_state_dict(best)
            return model, history
    batch = settings["batch"]
    cap = settings["steps"]
    steps = min(stop, cap) if stop is not None else cap
    started = time.monotonic()
    prior_seconds = history[-1]["seconds"] if history else 0.
    block = None

    def record(step):
        nonlocal best, best_value, stale
        calibration = model.encoder.calibrate(fit_x[:settings["calibration_rows"]], batch)
        val = evaluate(model, teacher, select_x, select_y, batch)
        train = evaluate(model, teacher, fit_x[:settings["diagnostic_rows"]],
                         fit_y[:settings["diagnostic_rows"]], batch, train_gate=True)
        batch_reference = evaluate(model, teacher, select_x, select_y, batch, train_gate=True) if calibration else None
        phase = (step >= max(settings["lr_warmup"], settings["sparsity_warmup"])
                 and step >= settings["min_steps"])
        val_loss = val["main"] + settings["lambda"] * val["penalty"]
        if not math.isfinite(val_loss):
            raise FloatingPointError("Nonfinite deployment evaluation")
        previous = [r for r in history if r["eligible"]]
        meaningful = not previous or val_loss < min(r["objective"] for r in previous) - settings["min_delta"]
        if phase:
            stale = 0 if meaningful else stale+1
        if (phase or not previous) and (best is None or (phase and not previous) or val_loss < best_value):
            best, best_value = cpu_state(model), val_loss
        row = dict(step=step, examples=examples, seconds=prior_seconds+time.monotonic()-started,
                   select=val, fit=train, select_batch_gate=batch_reference,
                   objective=val_loss, calibration=calibration, eligible=phase,
                   train_dead=float((model.age >= settings["dead_after"]).float().mean()),
                   recovered=recovered, dead_transitions=transitions, optimization=block)
        history.append(row)
        print(f"step={step} select={val_loss:.5g} L0={val['l0']:.3g} dead={row['train_dead']:.3g}", flush=True)

    if not history:
        record(0)
    for step in range(start+1, steps+1):
        ids = torch.randint(len(fit_x), (batch,), generator=generator, device=fit_x.device)
        x, y = fit_x[ids], fit_y[ids]
        progress = min(1., step/max(1, settings["lr_warmup"]))
        if settings["schedule"] == "cosine":
            progress *= .1 + .9*(1+math.cos(math.pi*step/cap))/2
        coefficient = settings["lambda"] * min(1., step/max(1, settings["sparsity_warmup"]))
        optimizer.param_groups[0]["lr"] = settings["lr"] * progress
        optimizer.zero_grad(set_to_none=True)
        scores = model.encoder.scores(x)
        code = model.encoder.activate(scores, train_gate=True)
        terms, reconstruction, prediction = model.terms(teacher, x, y, code)
        before = model.age >= settings["dead_after"]
        with torch.no_grad():
            # Last active example within this batch, rather than rounding age to a batch.
            positions = torch.arange(1, len(x)+1, device=x.device)[:, None]
            recent = torch.where(code != 0, positions, 0).amax(0)
            model.age.copy_(torch.where(recent > 0, len(x)-recent, model.age+len(x)))
            dead = model.age >= settings["dead_after"]
            recovered += int((before & ~dead).sum())
            transitions += int((~before & dead).sum())
        auxiliary = model.residual_loss(x, y, reconstruction, prediction, scores, dead) if settings["aux"] else scores.new_zeros(())
        penalty = model.penalty(scores, code)
        loss = terms["main"] + coefficient*penalty + settings["aux"]*auxiliary
        loss.backward()
        model.project()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"], error_if_nonfinite=True)
        threshold = model.encoder.log_threshold
        log_grad = None if threshold is None else float(threshold.grad.norm())
        optimizer.step()
        with torch.no_grad():
            if threshold is not None:
                threshold.clamp_(-16, 8)
            model.normalize()
            if settings["ema"]:
                if ema is None:
                    ema = {key: p.detach().clone() for key, p in model.named_parameters()}
                else:
                    for key, p in model.named_parameters():
                        ema[key].lerp_(p.detach(), 1-settings["ema"])
        examples += len(x)
        if step % settings["eval_every"] == 0 or step == steps:
            block = dict(total=float(loss.detach()), auxiliary=float(auxiliary.detach()),
                         gradient=float(grad), threshold_gradient=log_grad,
                         lr=optimizer.param_groups[0]["lr"], coefficient=coefficient)
            if ema is not None:
                parameters = dict(model.named_parameters())
                original = {key: p.detach().clone() for key, p in parameters.items()}
                with torch.no_grad():
                    for key, p in parameters.items():
                        p.copy_(ema[key])
                    model.normalize()
            record(step)
            if ema is not None:
                with torch.no_grad():
                    for key, p in parameters.items():
                        p.copy_(original[key])
            finished = step == cap or stale >= settings["patience"]
            save_torch(checkpoint, dict(identity=identity, current=cpu_state(model), best=best,
                       optimizer=optimizer.state_dict(), sampler=generator.get_state(), step=step,
                       rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(fit_x.device) if fit_x.is_cuda else None,
                       examples=examples, stale=stale, best_value=best_value, recovered=recovered,
                       transitions=transitions, history=history, ema=ema, bandwidth=model.encoder.bandwidth,
                       finished=finished))
            if finished:
                break
    model.load_state_dict(best)
    return model, history
