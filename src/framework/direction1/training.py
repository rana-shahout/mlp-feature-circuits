"""CUDA training with frozen final-logit targets and resumable epoch checkpoints."""

import time

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.nn import functional as F

from src.framework.direction1.artifacts import atomic
from src.framework.direction1.models import FeatureLearner, make_teacher


def save_torch(path, payload):
    atomic(path, lambda target: torch.save(payload, target))


def freeze(model):
    return model.eval().requires_grad_(False)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def predictions(model, x, batch=2048):
    return torch.cat([model(chunk) for chunk in x.split(batch)])


def fit_epochs(model, optimizer, fit, batch, seed, budget, patience, loss, validation, checkpoint, post_step=None):
    generator = torch.Generator(device=fit.device).manual_seed(seed)
    best, best_score, stale, start = None, -float("inf"), 0, 0
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=fit.device, weights_only=True)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"].cpu())
        start, best_score, stale = state["epoch"], state["best_score"], state["stale"]
        best, history = state["best"], state["history"]
    for epoch in range(start, budget if stale < patience else start):
        started = time.monotonic()
        model.train()
        total = fit.new_zeros(())
        for ids in torch.randperm(len(fit), generator=generator, device=fit.device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            value = loss(ids)
            value.backward()
            optimizer.step()
            if post_step is not None:
                post_step()
            total += value.detach() * len(ids)
        model.eval()
        with torch.no_grad():
            score = float(validation())
        train_loss = float(total / len(fit))
        if not np.isfinite([score, train_loss]).all():
            raise FloatingPointError("Nonfinite training or selection loss")
        if score > best_score:
            best, best_score, stale = cpu_state(model), score, 0
        else:
            stale += 1
        history.append({"epoch": epoch + 1, "fit_loss": train_loss, "select_score": score,
                        "seconds": time.monotonic() - started, "seen_rows": len(fit)})
        save_torch(checkpoint, dict(weights=cpu_state(model), optimizer=optimizer.state_dict(),
                   generator=generator.get_state(), epoch=epoch + 1, best=best,
                   best_score=best_score, stale=stale, history=history))
        if epoch == start or (epoch + 1) % 5 == 0:
            print(f"{checkpoint.stem} epoch={epoch+1} fit={train_loss:.6f} select={score:.6f}", flush=True)
        if stale >= patience:
            break
    if best is None:
        raise ValueError("Missing best checkpoint")
    model.load_state_dict(best)
    return history, best_score


def train_teacher(config, fit, fit_y, select, select_y, work):
    opts = config["teacher"]
    torch.manual_seed(opts["seed"])
    model = make_teacher(fit.shape[1], opts["hidden"],
                         10 if config["data"].get("benchmark") == "digits8x8" else 2).to(fit.device)
    history = []
    best = None
    best_score = -1.0
    for attempt, budget in enumerate(opts["epoch_limits"]):
        optimizer = torch.optim.AdamW(model.parameters(), lr=opts["lr"] / (attempt+1), weight_decay=1e-5)

        def quality():
            return balanced_accuracy_score(select_y.cpu(), predictions(model, select).argmax(-1).cpu())

        records, score = fit_epochs(
            model, optimizer, fit, opts["batch"], opts["seed"] + attempt, budget, opts["patience"],
            lambda ids: F.cross_entropy(model(fit[ids]), fit_y[ids]), quality, work / f"teacher-{attempt}.pt",
        )
        history.extend(row | {"attempt": attempt} for row in records)
        if score > best_score:
            best, best_score = cpu_state(model), score
        if best_score >= opts["readiness"]:
            break
        model.load_state_dict(best)
    model.load_state_dict(best)
    return freeze(model), history, best_score


def train_feature(family, params, settings, teacher, fit, fy, select, sy, center, variance, checkpoint):
    torch.manual_seed(params["seed"])
    model = FeatureLearner(fit.shape[1], params["width"], params["k"], center, family, fy.shape[1]).to(fit.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    xvar, yvar = variance

    def objective(x, y):
        reconstruction, fidelity = model.losses(teacher, x, y, xvar, yvar)
        return params["alpha"] * reconstruction + params["beta"] * fidelity

    def select_score():
        total = 0.0
        for x, y in zip(select.split(2048), sy.split(2048)):
            total += float(objective(x, y)) * len(x)
        return -total / len(select)

    history, _ = fit_epochs(model, optimizer, fit, settings["feature_batch"], params["seed"],
                            settings["feature_epochs"], settings["feature_patience"],
                            lambda ids: objective(fit[ids], fy[ids]), select_score, checkpoint)
    return freeze(model.encoder), history
