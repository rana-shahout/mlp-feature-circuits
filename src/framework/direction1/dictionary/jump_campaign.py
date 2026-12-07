"""Bounded FIT/SELECT JumpReLU study using the canonical dictionary engine."""

import argparse
import os
from pathlib import Path

import torch

from ..run import cuda
from ..artifacts import digest, read_json, save_json
from .batch_quality import banks, run_fit
from .calibration import rank, refine
from .repair import context
from .selection import schedule_for_rows


def settings(plan, dataset, family, k, rows):
    spec = plan[dataset]
    epochs = spec["epochs"]
    return schedule_for_rows(plan["training"] | dict(
        family=family, gate="jump", width=spec["width"], k=k, batch=spec["batch"],
        seed=plan["development_seed"], aux=0., dense=False, jump_diagnostics=True,
        early_diagnostics=plan["early_diagnostics"], calibration="fit_global_quantile_v1",
    ), epochs, rows)


def gradual(s, plan, mode):
    return s | dict(sparsity_schedule=mode, selection_warmup=s["lr_warmup"],
                    sparsity_hold=round(plan["fidelity_hold_fraction"] * s["steps"]),
                    sparsity_adaptation=(round(plan["adaptation_fraction"] * s["steps"])
                                         if mode == "fidelity_first" else 0))


def compatible_parent(row, base, provenance):
    state = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    parent = state["identity"]
    keys = ("gate", "family", "width", "k", "alpha", "beta", "normalization", "learned_center")
    expected = base | {"gate": "batchtopk"}
    if any(parent["settings"][key] != expected[key] for key in keys):
        raise ValueError("Incompatible BatchTopK settings")
    if any(parent["provenance"][key] != provenance[key] for key in ("teacher", "targets", "splits")):
        raise ValueError("Incompatible BatchTopK FIT/SELECT provenance")
    return {"checkpoint": row["checkpoint"], "sha256": digest(Path(row["checkpoint"]))}


def pick(rows, k, plan):
    def order(row):
        mismatch, gap, fidelity = rank(row, k, plan["targets"]["relative_l0"])
        quality_failures = set(row["flags"]) - {"activity_mismatch", "unconverged"}
        return mismatch, gap, len(quality_failures), fidelity
    return min(rows, key=order)


def tune(run, label, base, grid, k, plan, parent=None):
    trials = [run(f"{label}-{i}", base | {"lambda": value}, parent) for i, value in enumerate(grid)]
    proposal = refine([dict(coefficient=r["settings"]["lambda"], l0=r["select"]["l0"])
                       for r in trials], k)
    if proposal not in grid:
        trials.append(run(f"{label}-refine", base | {"lambda": proposal}, parent))
    return pick(trials, k, plan)


def calibrate(raw, dataset, family, inputs):
    _, bank, provenance, plan = inputs
    choices = {}
    for i, k in enumerate(plan["activity"][dataset]):
        base = settings(plan, dataset, family, k, len(bank[0]))

        def run(label, s, parent=None):
            return run_fit(raw, dataset, "development", f"{family}-{k}-{label}", inputs, s, parent)

        reference = base | dict(gate="batchtopk", aux=plan["training"]["aux"], jump_diagnostics=False)
        ref = run("reference", reference | {"lambda": 0.})
        baseline = tune(run, "a", base, plan["l0_lambda"], k, plan)
        candidates = []
        if i == 0:
            smooth = base | dict(jump_penalty="tanh", tanh_sharpness=5.)
            b = tune(run, "b", smooth, plan["tanh_lambda"], k, plan)
            b = pick([b] + [run(f"b-c{sharpness}", b["settings"] | {"tanh_sharpness": sharpness})
                            for sharpness in plan["sharpness"] if sharpness != 5], k, plan)
            b = tune(run, "b-adjust", b["settings"],
                     [b["settings"]["lambda"] / 3, b["settings"]["lambda"] * 3], k, plan) if (
                         "activity_mismatch" in b["flags"]) else b
            c_base = b["settings"] | {"jump_surrogate": "recovery"}
            center = c_base["lambda"]
            c = tune(run, "c", c_base, [center / 3, center, center * 3], k, plan)
            c = pick([c, run("c-bandwidth", c["settings"] | {"bandwidth": plan["bandwidth"][1]}),
                      run("c-score-scale", c["settings"] | {"score_scale": plan["score_scale"][1]})], k, plan)
            d = pick([run(f"d-{j}", c["settings"] | {"preactivation_weight": gamma})
                      for j, gamma in enumerate(plan["preactivation"])], k, plan)
            parent_settings = pick([c, d], k, plan)["settings"]
            center = parent_settings["lambda"]
            e = [tune(run, f"e-{mode}", gradual(parent_settings, plan, mode),
                      [center / 3, center, center * 3], k, plan) for mode in ("linear", "fidelity_first")]
            candidates = [b, c, d, *e]
            if not set(ref["flags"]) - {"unconverged", "dead_features"}:
                parent = compatible_parent(ref, base, provenance)
                f = tune(run, "f", e[1]["settings"] | {"batchtopk_warm_start": True},
                         [center / 3, center], k, plan, parent)
                candidates.append(f | {"warm_parent": parent})
            procedure = pick(candidates, k, plan)["settings"]
        else:
            variant = base | {key: procedure[key] for key in (
                "jump_penalty", "tanh_sharpness", "jump_surrogate", "preactivation_weight",
                "bandwidth", "score_scale", "sparsity_schedule", "selection_warmup",
                "sparsity_hold", "sparsity_adaptation") if key in procedure}
            center = procedure["lambda"]
            candidates = [tune(run, "transfer", variant, [center / 3, center, center * 3], k, plan)]
        improved = pick(candidates, k, plan)
        choices[str(k)] = dict(original=baseline["settings"], improved=improved["settings"],
                               reference=ref["settings"], development_winner=improved["label"],
                               reduced_activity_skipped=i > 0 and bool(
                                   set(improved["flags"]) & {"activity_mismatch", "dead_features",
                                                             "input_fidelity", "output_fidelity"}),
                               warm_parent=improved.get("warm_parent"))
    destination = raw / "choices"
    destination.mkdir(exist_ok=True)
    save_json(destination / f"{dataset}-{family}.json", choices)


def final(raw, dataset, family, seed, inputs):
    choices = read_json(raw / "choices" / f"{dataset}-{family}.json")
    for k, choice in choices.items():
        if choice["reduced_activity_skipped"]:
            continue
        for arm in ("original", "reference", "improved"):
            s = choice[arm] | {"seed": seed}
            parent = None
            if s.get("batchtopk_warm_start"):
                # Each final seed gets its own parent trained with the same seed.
                row = read_json(raw / "fits" / dataset / "final" /
                                f"{family}-{k}-reference-{seed}" / "metrics.json")
                parent = compatible_parent(row, s, inputs[2])
            run_fit(raw, dataset, "final", f"{family}-{k}-{arm}-{seed}", inputs, s, parent)


def smoke(raw, device):
    _, plan = context(raw)
    torch.manual_seed(17)
    x = torch.randn(160, 8, device=device)
    teacher = torch.nn.Linear(8, 3, device=device).eval().requires_grad_(False)
    y = teacher(x)
    bank = (x[:128], y[:128], x[128:], y[128:])
    for family in plan["families"]:
        s = settings(plan, "mnist", family, 8, len(bank[0])) | dict(
            width=16, batch=16, steps=40, min_steps=35, eval_every=5, lr=.01,
            sparsity_warmup=4, lr_warmup=2, patience_steps=40, dead_after=128,
            jump_penalty="tanh", tanh_sharpness=5., jump_surrogate="recovery",
            preactivation_weight=.000003, dense=True,
        )
        row = run_fit(raw, "fixture", "smoke", family, (teacher, bank, {"fixture": 17}, plan),
                      gradual(s | {"lambda": .0001}, plan, "linear"))
        if row["select"]["main"] >= row["initial"]["select"]["main"]:
            raise RuntimeError(f"CUDA learnability smoke failed for {family}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "diagnose", "mnist-other", "calibrate", "final", "report"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("--dataset", choices=("mnist", "digits8x8", "dnf"))
    args = parser.parse_args()
    raw = args.raw
    if args.stage == "report":
        from .jump_report import report
        report(raw)
        return
    device = cuda()
    if args.stage == "smoke":
        smoke(raw, device)
        return
    dataset = args.dataset
    inputs = banks(raw, dataset, device)
    plan = inputs[-1]
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if args.stage == "final":
        for seed in plan["evaluation_seeds"]:
            final(raw, dataset, plan["families"][task], seed, inputs)
    else:
        families = {"diagnose": ("tc", "joint"), "mnist-other": ("sae", "oa"),
                    "calibrate": plan["families"]}[args.stage]
        calibrate(raw, dataset, families[task], inputs)


if __name__ == "__main__":
    main()
