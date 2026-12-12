"""Versioned optimization with bounded calibration, controller, and recovery."""

import math
import time

import torch

from src.framework.direction1.training import cpu_state, save_torch

from .calibration import calibrate_deployment, rank
from .diagnostics import probe, stable, update_ridge_head
from .evaluation import evaluate
from .objectives import Dictionary
from .recovery import recover_starved, recycle
from .selection import selection_indices


def sparsity_schedule(settings, step):
    mode = settings.get("sparsity_schedule", "short")
    if mode == "short":
        return min(1., step / max(1, settings["sparsity_warmup"])), "short"
    if mode not in ("linear", "fidelity_first"):
        raise ValueError(f"Unknown sparsity schedule: {mode}")
    start = settings["sparsity_hold"] if mode == "fidelity_first" else 0
    end = settings["steps"] - settings.get("sparsity_adaptation", 0)
    if not 0 <= start < end <= settings["steps"]:
        raise ValueError("Invalid sparsity schedule boundaries")
    if step < start:
        return 0., "fidelity"
    if step >= end:
        return 1., "fixed"
    return (step - start) / (end - start), "ramp"


def _rows(values, index):
    if isinstance(values, dict):
        return {k: v[index] for k, v in values.items()}
    return values[index]


def fit(settings, provenance, targets, teacher, fx, fy, sx, sy, path, *, stop=None, initial=None):
    version = settings.get("schema", 3)
    identity = dict(version=version,settings=settings,provenance=provenance,targets=targets)
    teacher.eval().requires_grad_(False)
    torch.manual_seed(settings["seed"])
    if settings.get("named_joint"):
        from .named_joint import NamedJoint
        model = NamedJoint(fx, fy, settings)
    else:
        model = Dictionary(fx,fy,settings)
    anchored = settings.get("batchtopk_warm_start", False)
    if anchored and not path.exists():
        if initial is None or settings["recycle_every"]:
            raise ValueError("Anchored JumpReLU requires a BatchTopK parent and recycling disabled")
        model.initialize_from_batchtopk(initial, fx)
    elif initial is not None and not anchored:
        model.load_state_dict(initial)
        model.normalize()
    fixed_cutoff = settings.get("fixed_deployment_tuning", False)
    if fixed_cutoff and (initial is None or model.encoder.mechanism != "batchtopk"):
        raise ValueError("Fixed-threshold tuning requires a calibrated BatchTopK parent")
    threshold = model.encoder.log_threshold
    ordinary = [p for p in model.parameters() if p is not threshold]
    groups = [{"params":ordinary,"ratio":1.}]
    if threshold is not None:
        groups.append({"params":[threshold],"ratio":settings["threshold_lr_ratio"],"weight_decay":0.})
    optimizer = torch.optim.AdamW(groups,lr=settings["lr"],betas=tuple(settings["betas"]),
                                  eps=settings["adam_eps"],weight_decay=settings["weight_decay"])
    generator = torch.Generator(device=fx.device).manual_seed(settings["seed"])
    ever = torch.zeros_like(model.age,dtype=torch.bool)
    start, recovery, replacements = 0,0,0
    coefficient = settings["lambda"]
    history = []
    best = None
    best_index = None
    best_ever = ever.clone()
    alternatives = {}
    selection = {}
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Incompatible dictionary checkpoint or optimization identity")
        model.load_state_dict(state["current"])
        model.encoder.bandwidth = state["bandwidth"]
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"])
        ever.copy_(state["ever"])
        start,recovery,replacements = state["step"],state["recovery"],state["replacements"]
        coefficient,history = state["coefficient"],state["history"]
        best,best_index,best_ever = state["best"],state["best_index"],state["best_ever"]
        alternatives,selection = state.get("alternatives",{}),state.get("selection",{})
        if state["finished"]:
            model.load_state_dict(best)
            return model,history,best_index,best_ever.to(fx.device)
    batch, cap = settings["batch"], settings["steps"]
    last = min(stop,cap) if stop is not None else cap
    duration = time.monotonic()
    prior = history[-1]["seconds"] if history else 0.
    dense = settings.get("dense",False)
    span = max(settings["min_steps"], settings["sparsity_warmup"],settings["lr_warmup"])

    detailed = settings.get("jump_diagnostics", False)

    def record_due(step):
        return (step % settings["eval_every"] == 0 or step == last
                or step in settings.get("early_diagnostics", []))

    def ordering(row):
        # Across checkpoints, prefer full stability windows and the requested
        # activity band, then fidelity. Calibration stops can be provisional.
        if model.prepost:
            select, sampled = row["select"], row["fit"]
            feasible = (select["lx"] <= targets["input_nmse"] and select["ly"] <= targets["output_nmse"]
                        and all(abs(select[key] - sampled[key]) <= targets["max_gap"] for key in ("lx", "ly")))
            return not feasible, select["main"] + coefficient * select["penalty"]
        score = (False,0.,row["select"]["main"]) if dense else rank(row,settings["k"],targets["relative_l0"])
        return (*score[:2],not row["stable"],score[2])

    def calibrate():
        if model.prepost:
            return None
        if fixed_cutoff:
            return {"method": "frozen_parent_threshold", "threshold": float(model.encoder.cutoff)}
        return calibrate_deployment(model.encoder, fx[:settings["calibration_rows"]], batch,
                                    settings.get("calibration", "batch_minimum"))

    def record(step, block):
        nonlocal best,best_index,best_ever,coefficient,selection
        calibration = calibrate()
        selected = evaluate(model,teacher,sx,sy,batch)
        sampled = evaluate(model,teacher,fx[:settings["diagnostic_rows"]],_rows(fy, slice(settings["diagnostic_rows"])),batch)
        batch_reference = evaluate(model,teacher,sx,sy,batch,train_gate=True) if calibration else None
        row = dict(step=step,examples=step*batch,seconds=prior+time.monotonic()-duration,select=selected,
                   fit=sampled,select_batch_gate=batch_reference,calibration=calibration,
                   coefficient=coefficient,recovered=recovery,resampled=replacements,
                   dead=int((model.age>=settings["dead_after"]).sum()),optimization=block,stable=False)
        minimum_for_stability = (max(settings["lr_warmup"], settings.get("selection_warmup", settings["sparsity_warmup"]))
                                 if version == 4 else span)
        if detailed:
            fraction, phase = sparsity_schedule(settings, step)
            row.update(lambda_used=coefficient * fraction, phase=phase,
                       encoder_weight_norm=float(model.encoder.affine.weight.detach().norm()),
                       encoder_bias_norm=float(model.encoder.affine.bias.detach().norm()),
                       decoder_head_norms=[float(head.weight.detach().norm()) for head, _ in model.heads()],
                       threshold_bandwidth=model.encoder.bandwidth)
            if step == 0 or step % settings["eval_every"] == 0 or step == last:
                n = settings["diagnostic_rows"]
                row["probe"] = probe(model, fx[:n], fy[:n], sx, sy, batch)
        row["stable"] = step>=minimum_for_stability and stable(history+[row],settings,targets)
        row["passes"] = step*batch/len(fx)
        history.append(row)
        if version == 4:
            selection = selection_indices(history,settings,targets["relative_l0"])
            current = len(history)-1
            for key in ("feasible","unconstrained","fallback"):
                if selection[key] == current:
                    alternatives[key] = (cpu_state(model),ever.cpu().clone())
            key = "feasible" if selection["feasible"] is not None else "fallback"
            if key in alternatives:
                best,best_ever = alternatives[key]
                best_index = selection["selected"]
            elif best is None:
                # A stopped warmup can be resumed, but is explicitly provisional.
                best,best_ever,best_index = cpu_state(model),ever.cpu().clone(),current
            row["selection"] = selection.copy()
        elif (best_index is None or (step>=span and history[best_index]["step"]<span)
                or ((step>=span or history[best_index]["step"]<span)
                    and ordering(row)<ordering(history[best_index]))):
            best,best_index,best_ever=cpu_state(model),len(history)-1,ever.cpu().clone()
        if settings.get("adaptive") and step>=settings["sparsity_warmup"]:
            delta = (selected["l0"]-settings["k"])/settings["k"]
            coefficient = min(1.,max(1e-7,coefficient*math.exp(settings["controller_gain"]*max(-2.,min(2.,delta)))))
        print(f"step={step} main={selected['main']:.6g} L0={selected['l0']:.4g} dead={row['dead']} λ={row['coefficient']:.4g} stable={row['stable']}",flush=True)

    if not history:
        record(0,None)
    for step in range(start+1,last+1):
        idx = torch.randint(len(fx),(batch,),generator=generator,device=fx.device)
        x,y = fx[idx],_rows(fy, idx)
        rate = settings["lr"]*min(1.,step/max(1,settings["lr_warmup"]))
        if settings["schedule"]=="cosine":
            rate *= .1 + .9*(1+math.cos(math.pi*step/cap))/2
        for group in optimizer.param_groups:
            group["lr"]=rate*group["ratio"]
        optimizer.zero_grad(set_to_none=True)
        scores=model.encoder.scores(x)
        z=model.encoder.activate(scores,train_gate=not fixed_cutoff)
        terms,reconstruction,prediction=model.terms(teacher,x,y,z)
        with torch.no_grad():
            was_dead=model.age>=settings["dead_after"]
            positions=torch.arange(1,len(x)+1,device=x.device)[:,None]
            fired=torch.where(z!=0,positions,0).amax(0)
            ever |= fired>0
            model.age.copy_(torch.where(fired>0,len(x)-fired,model.age+len(x)))
            dead=model.age>=settings["dead_after"]
            recovery+=int((was_dead&~dead).sum())
        aux=model.residual_loss(x,y,reconstruction,prediction,scores,dead) if settings["aux"] else scores.new_zeros(())
        penalty=model.penalty(scores,z)
        fraction, _ = sparsity_schedule(settings, step)
        strength = coefficient * fraction
        preactivation_weight = settings.get("preactivation_weight", 0.)
        preactivation = (-scores).relu().sum(1).mean() if preactivation_weight or detailed else scores.new_zeros(())
        loss = terms["main"] + strength * penalty + settings["aux"] * aux + preactivation_weight * preactivation
        gradient_parts = None
        if settings.get("batch_recovery_protocol") and not settings.get("named_joint") and (step % settings["eval_every"] == 0 or step == last):
            probes = {"aux": settings["aux"] * aux}
            probes.update({key: terms[key] * weight for key, weight in
                           (("lx", settings["alpha"]), ("ly", settings["beta"]), ("oa", settings["beta"]))
                           if terms[key] is not None and (key != "lx" or settings["family"] != "tc")})
            gradient_parts = {}
            for key, value in probes.items():
                if value.requires_grad:
                    gradient = torch.autograd.grad(value, model.encoder.affine.weight, retain_graph=True)[0]
                    gradient_parts[key] = float(gradient.norm())
        if detailed and record_due(step):
            gradient_parts = {}
            for key, value in (("fidelity", terms["main"]), ("sparsity", strength * penalty),
                               ("preactivation", preactivation_weight * preactivation)):
                gradients = torch.autograd.grad(
                    value, (model.encoder.affine.weight, model.encoder.affine.bias),
                    retain_graph=True,
                )
                gradient_parts[key] = float(sum(g.square().sum() for g in gradients).sqrt())
        loss.backward()
        model.project()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),settings["clip"],error_if_nonfinite=True)
        threshold_grad=None if threshold is None else float(threshold.grad.norm())
        optimizer.step()
        with torch.no_grad():
            if threshold is not None:
                threshold.clamp_(0 if anchored and model.encoder.cutoff == 0 else -16, 8)
            model.normalize()
        every=settings["recycle_every"]
        if every and step < settings["min_steps"] and step%every==0:
            recover = recover_starved if settings.get("residual_recovery") else recycle
            replacements += recover(model, optimizer, teacher, x, y, settings["recycle_limit"])
        alternate_every = settings.get("alternate_every", 0)
        if alternate_every and step % alternate_every == 0:
            calibrate()
            update_ridge_head(model, optimizer, fx, fy, batch, settings["alternate_ridge"])
        if record_due(step):
            record(step,dict(loss=float(loss.detach()),aux=float(aux.detach()),grad=float(grad),
                             threshold_grad=threshold_grad,lr=rate,lambda_used=strength,
                             preactivation=float(preactivation.detach()),
                             encoder_gradient_parts=gradient_parts))
            finished=step==cap or not model.prepost and history[-1]["stable"] and (dense or
                abs(history[-1]["select"]["l0"]-settings["k"]) <= targets["relative_l0"]*settings["k"])
            reason = "maximum_passes" if step==cap else "stability" if finished else "paused"
            if version == 4 and step < cap:
                selected_step=history[best_index]["step"]
                finished = step>=span and selection["selected"] is not None and step-selected_step>=settings["patience_steps"]
                reason="validation_patience" if finished else "paused"
            if (model.prepost or settings.get("sparsity_schedule", "short") != "short") and step < cap:
                finished, reason = False, "paused"
            history[-1]["stopping_reason"]=reason
            save_torch(path,dict(identity=identity,current=cpu_state(model),best=best,best_index=best_index,
                    best_ever=best_ever,ever=ever.cpu(),optimizer=optimizer.state_dict(),sampler=generator.get_state(),
                    bandwidth=model.encoder.bandwidth,step=step,history=history,coefficient=coefficient,
                    recovery=recovery,replacements=replacements,finished=finished,
                    selection=selection,alternatives=alternatives))
            if finished:
                break
    model.load_state_dict(best)
    return model,history,best_index,best_ever.to(fx.device)
