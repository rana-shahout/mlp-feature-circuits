"""Versioned optimization with bounded calibration, controller, and recovery."""

import math
import time

import torch
from torch.nn import functional as F

from src.framework.direction1.dictionary_v2.objectives import Dictionary
from src.framework.direction1.dictionary_v2.training import evaluate
from src.framework.direction1.training import cpu_state, save_torch

from .diagnostics import rank, stable


@torch.no_grad()
def recycle(model, optimizer, teacher, x, y, limit):
    """Assign dead columns to large residuals and reset their Adam moments."""
    dead = (model.age >= model.settings["dead_after"]).nonzero().flatten()[:limit]
    if not dead.numel():
        return 0
    scores = model.encoder.scores(x)
    z = model.encoder.activate(scores, train_gate=True)
    residuals = []
    for head,target,var in ((model.input_head,x,model.variance[0]),(model.output_head,y,model.variance[1])):
        if head is not None:
            residuals.append((head,target-head(z),var))
    energy = sum(r.square().mean(1)/var for _,r,var in residuals)
    if model.settings["family"] == "oa":
        energy += (teacher(model.input_head(z))-y).square().mean(1)/model.variance[1]
    dead = dead[:len(x)]
    hard = energy.topk(len(dead)).indices
    direction = F.normalize(x[hard]-model.encoder.center,dim=1)
    model.encoder.affine.weight[dead] = direction * model.settings["score_scale"]
    model.encoder.affine.bias[dead] = 0
    threshold = model.encoder.log_threshold
    resets = [(model.encoder.affine.weight,0),(model.encoder.affine.bias,0)]
    if threshold is not None:
        threshold[dead] = math.log(model.settings["score_scale"])
        resets.append((threshold,0))
    for head,residual,_ in residuals:
        head.weight[:,dead] = residual[hard].T
        resets.append((head.weight,1))
    for parameter, axis in resets:
        for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
            state = optimizer.state.get(parameter,{}).get(key)
            if state is not None:
                state.index_fill_(axis,dead,0)
    model.age[dead] = 0
    model.normalize()
    return len(dead)


def fit(settings, provenance, targets, teacher, fx, fy, sx, sy, path, *, stop=None):
    identity = dict(version=3,settings=settings,provenance=provenance,targets=targets)
    teacher.eval().requires_grad_(False)
    torch.manual_seed(settings["seed"])
    model = Dictionary(fx,fy,settings)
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
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Incompatible v3 checkpoint or optimization identity")
        model.load_state_dict(state["current"])
        model.encoder.bandwidth = state["bandwidth"]
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"])
        ever.copy_(state["ever"])
        start,recovery,replacements = state["step"],state["recovery"],state["replacements"]
        coefficient,history = state["coefficient"],state["history"]
        best,best_index,best_ever = state["best"],state["best_index"],state["best_ever"]
        if state["finished"]:
            model.load_state_dict(best)
            return model,history,best_index,best_ever.to(fx.device)
    batch, cap = settings["batch"], settings["steps"]
    last = min(stop,cap) if stop is not None else cap
    duration = time.monotonic()
    prior = history[-1]["seconds"] if history else 0.
    dense = settings.get("dense",False)
    span = max(settings["min_steps"], settings["sparsity_warmup"],settings["lr_warmup"])

    def ordering(row):
        # Across checkpoints, prefer full stability windows and the requested
        # activity band, then fidelity. Calibration stops can be provisional.
        score = (False,0.,row["select"]["main"]) if dense else rank(row,settings["k"],targets["relative_l0"])
        return (*score[:2],not row["stable"],score[2])

    def record(step, block):
        nonlocal best,best_index,best_ever,coefficient
        calibration = model.encoder.calibrate(fx[:settings["calibration_rows"]],batch)
        selected = evaluate(model,teacher,sx,sy,batch)
        sampled = evaluate(model,teacher,fx[:settings["diagnostic_rows"]],fy[:settings["diagnostic_rows"]],batch)
        batch_reference = evaluate(model,teacher,sx,sy,batch,train_gate=True) if calibration else None
        row = dict(step=step,examples=step*batch,seconds=prior+time.monotonic()-duration,select=selected,
                   fit=sampled,select_batch_gate=batch_reference,calibration=calibration,
                   coefficient=coefficient,recovered=recovery,resampled=replacements,
                   dead=int((model.age>=settings["dead_after"]).sum()),optimization=block,stable=False)
        row["stable"] = step>=span and stable(history+[row],settings["family"],targets)
        history.append(row)
        if (best_index is None or (step>=span and history[best_index]["step"]<span)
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
        x,y = fx[idx],fy[idx]
        rate = settings["lr"]*min(1.,step/max(1,settings["lr_warmup"]))
        if settings["schedule"]=="cosine":
            rate *= .1 + .9*(1+math.cos(math.pi*step/cap))/2
        for group in optimizer.param_groups:
            group["lr"]=rate*group["ratio"]
        optimizer.zero_grad(set_to_none=True)
        scores=model.encoder.scores(x)
        z=model.encoder.activate(scores,train_gate=True)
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
        strength=coefficient*min(1.,step/max(1,settings["sparsity_warmup"]))
        loss=terms["main"]+strength*penalty+settings["aux"]*aux
        loss.backward()
        model.project()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),settings["clip"],error_if_nonfinite=True)
        threshold_grad=None if threshold is None else float(threshold.grad.norm())
        optimizer.step()
        with torch.no_grad():
            if threshold is not None:
                threshold.clamp_(-16,8)
            model.normalize()
        every=settings["recycle_every"]
        if every and step < settings["min_steps"] and step%every==0:
            replacements+=recycle(model,optimizer,teacher,x,y,settings["recycle_limit"])
        if step%settings["eval_every"]==0 or step==last:
            record(step,dict(loss=float(loss.detach()),aux=float(aux.detach()),grad=float(grad),
                             threshold_grad=threshold_grad,lr=rate,lambda_used=strength))
            finished=step==cap or history[-1]["stable"] and (dense or
                abs(history[-1]["select"]["l0"]-settings["k"]) <= targets["relative_l0"]*settings["k"])
            save_torch(path,dict(identity=identity,current=cpu_state(model),best=best,best_index=best_index,
                    best_ever=best_ever,ever=ever.cpu(),optimizer=optimizer.state_dict(),sampler=generator.get_state(),
                    bandwidth=model.encoder.bandwidth,step=step,history=history,coefficient=coefficient,
                    recovery=recovery,replacements=replacements,finished=finished))
            if finished:
                break
    model.load_state_dict(best)
    return model,history,best_index,best_ever.to(fx.device)
