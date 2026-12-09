"""General acausal crosscoder controls, development search, and confirmation."""

import argparse
import math
import os
from pathlib import Path

import torch
import yaml

from ..artifacts import digest, read_json, save_json
from ..run import cuda, lock
from ..training import save_torch
from .general_activations import load_banks
from .general_crosscoder import RECIPE, load_crosscoder
from .general_training import evaluate, fidelity, optimize, stability


def trial(raw, dataset, phase, width, coefficient, seed, plan, payloads, provenance, *, staged=False):
    path = raw / dataset / phase / f"w{width}-lambda{coefficient:g}-seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    with lock(path / ".lock"):
        outcome = path / "metrics.json"
        if outcome.exists():
            return read_json(outcome)
        pilot = phase == "pilot"
        cap = plan["pilot_steps"] if pilot else plan["max_steps"]
        warmup = min(cap//2, plan["sparsity_warmup"]) if coefficient else 0
        identity = dict(recipe=RECIPE, provenance=provenance, width=width, seed=seed,
                        steps=cap, warmup=warmup, evaluate=cap//2 if pilot else plan["evaluate_every"],
                        **{"lambda": coefficient})
        checkpoint = path / "state.pt"
        row = dict(dataset=dataset, phase=phase, width=width, coefficient=coefficient, seed=seed)
        if torch.cuda.is_available() and next(iter(payloads["fit"]["activations"].values())).is_cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            if staged and not checkpoint.exists():
                optimize(payloads, identity, plan, checkpoint, stop=plan["initial_steps"])
            model, saved, fit, select = optimize(payloads, identity, plan, checkpoint)
        except RuntimeError as error:
            if "non-finite" not in str(error) and "nonfinite" not in str(error):
                raise
            result = row | {"failure": str(error), "checkpoint": str(checkpoint)}
            save_json(outcome, result)
            return result
        window = len(fit)
        reports = {}
        for name in ("selected", "final"):
            state = saved[name]
            model.load_state_dict(state["state"])
            stats = {
                split: evaluate(model, matrix, plan["eval_batch"], detail=True,
                                labels=payloads[split]["labels"], regression=dataset == "absolute_value")
                for split, matrix in (("fit", fit), ("select", select))
            }
            metrics = dict(step=state["step"], **stats,
                           never_active=int((~state["ever"]).sum()), training_dead=int((state["age"] >= window).sum()),
                           gaps={site: stats["select"]["nmse"][site]-stats["fit"]["nmse"][site] for site in model.sites})
            metrics["fidelity_pass"] = fidelity(stats["fit"]["nmse"], stats["select"]["nmse"], plan["targets"])
            reports[name] = metrics
        reasons = stability(saved["history"], model.sites, plan["targets"], warmup)
        export = path / "selected.pt"
        save_torch(export, {
            key: saved["selected"][key] for key in ("contract", "state")
        })
        if pilot:
            restored = load_crosscoder(export, device=fit.device)
            example = {key: value[:32] for key, value in payloads["select"]["activations"].items()}
            model.load_state_dict(saved["selected"]["state"])
            torch.testing.assert_close(restored(example), model(example))
        result = row | reports | dict(history=saved["history"], checkpoint=str(checkpoint), sha256=digest(checkpoint),
                                       export=str(export), export_sha256=digest(export), contract=model.contract(),
                                       stable=not reasons, stability_reasons=reasons, budget_exhausted=saved["step"] == cap,
                                       dead_window=window, full_lambda_step=warmup,
                                       seconds=saved["history"][-1]["seconds"],
                                       gpu_peak_bytes=torch.cuda.max_memory_allocated() if fit.is_cuda else None,
                                       job_id=os.environ.get("SLURM_JOB_ID"))
        save_json(outcome, result)
        return result


def pick_width(rows, widths):
    def rank(width):
        passes = [r for r in rows if r["width"] == width and r.get("selected", {}).get("fidelity_pass")]
        if not passes:
            return math.inf, math.inf, width
        return (min(r["selected"]["select"]["l0"] for r in passes),
                min(r["selected"]["select"]["rec"] for r in passes), width)
    return min(widths, key=rank)


def lock_points(rows):
    control = next(r for r in rows if r["coefficient"] == 0.)
    positives = sorted((r for r in rows if r["coefficient"] > 0 and "selected" in r),
                       key=lambda r: r["selected"]["select"]["l0"], reverse=True)
    activity = lambda r: r["selected"]["select"]["l0"]
    useful = [r for r in positives if activity(r) <= .92*activity(control)]
    distinct = []
    for row in useful:
        if not distinct or activity(row) <= .92*activity(distinct[-1]):
            distinct.append(row)
    if len(distinct) > 4:
        keep = {0, len(distinct)-1}
        passing = [i for i, row in enumerate(distinct) if row["selected"]["fidelity_pass"]]
        if passing:
            keep.add(passing[-1])
        while len(keep) < 4:
            keep.add(max(set(range(len(distinct)))-keep, key=lambda i: min(
                abs(math.log1p(activity(distinct[i]))-math.log1p(activity(distinct[j]))) for j in keep)))
        distinct = [row for i, row in enumerate(distinct) if i in keep]
    return [0., *sorted(r["coefficient"] for r in distinct)]


def run(raw, dataset, phase):
    manifest = read_json(raw / "manifest.json")
    config = raw / "config.yaml"
    plan = yaml.safe_load(config.read_text())
    if plan["objective_variant"] != RECIPE or digest(config) != manifest["config_sha256"]:
        raise ValueError("Frozen recipe or configuration mismatch")
    device = torch.device("cpu") if phase == "audit" else cuda()
    payloads, identity, verify = load_banks(raw, plan, dataset, device)
    audit = raw / f"{dataset}-identity.json"
    if audit.exists() and read_json(audit) != identity:
        raise ValueError("Registered activation identities changed")
    save_json(audit, identity)
    if phase == "audit":
        verify()
        return
    provenance = dict(git_commit=manifest["git_commit"], config_sha256=manifest["config_sha256"],
                      activations=identity)
    small, large = plan["widths"][dataset]
    seed = plan["development_seed"]

    def train(group, width, coefficient, init=seed, *, staged=False):
        return trial(raw, dataset, group, width, coefficient, init, plan, payloads, provenance, staged=staged)

    if phase == "pilot":
        train("pilot", large, .003)
        verify()
        return
    control = train("control", large, 0., staged=True)
    if not control.get("selected", {}).get("fidelity_pass"):
        save_json(raw / f"{dataset}-blocked.json", dict(reason="Control missed required site tolerances", control=control))
        verify()
        return
    model = load_crosscoder(control["export"], device=device)
    baseline = {}
    for name, payload in payloads.items():
        x = model.normalized(payload["activations"])
        baseline[name] = dict(zip(model.sites, model.losses(torch.zeros_like(x), x).tolist()))
    save_json(raw / f"{dataset}-baseline.json", baseline)
    rows = [control]
    for width in (small, large):
        grid = plan["lambdas"] if width == large else [0., .001, .01, .03, .1]
        rows.extend(train("development", width, value, staged=True) for value in grid if width == small or value)
    primary = pick_width(rows, (small, large))
    primary_rows = [r for r in rows if r["width"] == primary and "selected" in r]
    grid = sorted((r for r in primary_rows if r["coefficient"]), key=lambda r: r["coefficient"])
    intervals = [(a, b) for a, b in zip(grid, grid[1:]) if a["selected"]["fidelity_pass"]
                 and a["selected"]["select"]["l0"] > 1.15*b["selected"]["select"]["l0"]]
    intervals.sort(key=lambda pair: pair[0]["selected"]["select"]["l0"]/max(1., pair[1]["selected"]["select"]["l0"]),
                   reverse=True)
    for left, right in intervals[:plan["refine_midpoints"]]:
        primary_rows.append(train("refinement", primary, math.sqrt(left["coefficient"]*right["coefficient"]), staged=True))
    points = lock_points(primary_rows)
    locked = dict(width=primary, lambdas=points, seeds=plan["confirmation_seeds"])
    lock_path = raw / f"{dataset}-locked.json"
    if lock_path.exists() and read_json(lock_path) != locked:
        raise ValueError("Locked confirmation plan changed")
    save_json(lock_path, locked)
    for value in points:
        for confirmation_seed in locked["seeds"]:
            train("confirmation", primary, value, confirmation_seed)
    verify()
    save_json(raw / f"{dataset}-done.json", dict(teacher_verified=True, required_sites=plan["sites"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("dataset", choices=["dnf", "mnist", "absolute_value"])
    parser.add_argument("phase", choices=["audit", "pilot", "campaign"])
    args = parser.parse_args()
    run(args.raw, args.dataset, args.phase)
