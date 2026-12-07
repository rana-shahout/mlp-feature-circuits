"""Generate the JumpReLU smooth sparsity research bundle from Slurm artifacts."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import torch

from ..artifacts import read_json, save_json
from ..cart.report import write_csv
from .batch_quality_report import aggregate, show
from .jump_campaign import pick
from .repair import context
from .repair_report import NAMES, index as shared_index


ARMS = {"original": "Original JumpReLU", "improved": "Selected JumpReLU",
        "reference": "Deployed BatchTopK"}
COLORS = dict(original="#a0445c", improved="#247761", reference="#285ca0")


def index(bundle, status):
    shared_index(bundle, status, heading="## JumpReLU — Smooth Sparsity Training")


def figures(bundle, groups, histories, datasets):
    from matplotlib import pyplot as plt

    output = bundle / "figures"
    output.mkdir(exist_ok=True)
    specs = [
        ("input-fidelity", "Input reconstruction NMSE"),
        ("output-fidelity", "Direct / preservation NMSE"),
        ("training-activity", "SELECT mean L0"),
        ("training-dead", "Training-dead features (%)"),
        ("comparison", "Primary SELECT NMSE"),
    ]
    for kind, ylabel in specs:
        fig, axes = plt.subplots(len(datasets), len(NAMES), figsize=(14, 2.8 * len(datasets)),
                                 squeeze=False, layout="constrained")
        for i, dataset in enumerate(datasets):
            for j, family in enumerate(NAMES):
                ax = axes[i, j]
                groups_here = {key[2:]: value for key, value in groups.items()
                               if key[:2] == (dataset, family) and len(value) == 5}
                for n, ((k, arm), rows) in enumerate(sorted(groups_here.items())):
                    color = COLORS[arm]
                    if kind in ("input-fidelity", "output-fidelity", "comparison"):
                        key = {"input-fidelity": "lx", "output-fidelity": "oa" if family in ("sae", "oa")
                               else "ly", "comparison": "main"}[kind]
                        if rows[0]["select"][key] is None:
                            continue
                        y, sy = aggregate([r["select"][key] for r in rows])
                        x, sx = aggregate([r["select"]["l0"] for r in rows])
                        if kind == "comparison":
                            ax.errorbar(n, y, yerr=sy, color=color, fmt="o", capsize=3)
                            ax.set_xticks(range(len(groups_here)),
                                          [str(target) for target, _ in sorted(groups_here)], fontsize=7)
                        else:
                            ax.errorbar(x, y, xerr=sx, yerr=sy, color=color, fmt="o", capsize=3)
                    elif k == max(target for target, _ in groups_here):
                        runs = [{h["passes"]: h["select"]["l0"] if kind == "training-activity"
                                 else 100 * h["dead"] / r["settings"]["width"]
                                 for h in histories[r["checkpoint"]]} for r in rows]
                        steps = sorted(set.intersection(*(set(run) for run in runs)))
                        if steps:
                            means, errors = zip(*(aggregate([run[step] for run in runs]) for step in steps))
                            ax.plot(steps, means, color=color)
                            ax.fill_between(steps, [m - e for m, e in zip(means, errors)],
                                            [m + e for m, e in zip(means, errors)], color=color, alpha=.16)
                ax.set_title(f"{dataset} · {NAMES[family]}", fontsize=10)
                if j == 0:
                    ax.set_ylabel(ylabel)
                ax.set_xlabel("FIT passes" if kind.startswith("training") else
                              "Target L0" if kind == "comparison" else "Actual SELECT L0")
                ax.grid(alpha=.2)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([0], [0], color=COLORS[key], label=label) for key, label in ARMS.items()],
                   loc="outside upper center", ncol=3, frameon=False)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{kind}.{suffix}", dpi=300)
        plt.close(fig)
    return [kind for kind, _ in specs]


def development_table(rows, plan):
    lines = ["## Single-seed ablations",
             "Each row lists the best trial within that development arm by activity feasibility, quality flags and primary NMSE.",
             "| Dataset | Objective | Target L0 | Variant | Actual L0 | Primary NMSE | Dead | Flags |",
             "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |"]
    groups = defaultdict(list)
    for r in rows:
        s = r["settings"]
        if r["group"] == "development":
            variant = r["label"].split("-", 3)[2]
            groups[r["dataset"], s["family"], s["k"], variant].append(r)
    winners = {}
    for (dataset, family, k, variant), candidates in sorted(groups.items()):
        r = pick(candidates, k, plan)
        lines.append(f"| {dataset} | {family} | {k} | {variant} | {r['select']['l0']:.3g} | "
                     f"{r['select']['main']:.4g} | {r['training']['dead']} | {', '.join(r['flags'])} |")
        winners[dataset, family, k, variant] = r
    answers = ["## Matched development comparisons",
               "| Dataset | Objective | Target L0 | Change | Δ primary NMSE | Δ dead features |",
               "| --- | --- | ---: | --- | ---: | ---: |"]
    for (dataset, family, k, variant), r in sorted(winners.items()):
        pairs = {"b": ("a", "Tanh"), "c": ("b", "Recovery surrogate"),
                 "d": ("c", "Negative preactivation"), "e": ("d", "Gradual sparsity")}
        if variant not in pairs:
            continue
        parent, name = pairs[variant]
        p = winners.get((dataset, family, k, parent))
        if p is None or any("activity_mismatch" in q["flags"] for q in (p, r)):
            result = "Unavailable at matched activity | —"
        else:
            result = (f"{r['select']['main'] - p['select']['main']:+.4g} | "
                      f"{r['training']['dead'] - p['training']['dead']:+d}")
        answers.append(f"| {dataset} | {family} | {k} | {name} | {result} |")
    return "\n\n".join([*lines[:2], "\n".join(lines[2:]), answers[0], "\n".join(answers[1:])])


def report(raw):
    manifest, plan = context(raw)
    bundle = Path(manifest["bundle"])
    meta = read_json(bundle / "metadata.json")
    rows = [read_json(path) for path in sorted((raw / "fits").glob("*/*/*/metrics.json"))]
    choices = {path.stem: read_json(path) for path in (raw / "choices").glob("*.json")}
    save_json(bundle / "frozen-final-choices.json", choices)
    groups = defaultdict(list)
    histories = {}
    records = []
    for r in rows:
        s = r["settings"]
        if r["group"] == "final":
            arm = r["label"].split("-")[2]
            groups[r["dataset"], s["family"], s["k"], arm].append(r)
            histories[r["checkpoint"]] = torch.load(r["checkpoint"], map_location="cpu", weights_only=True)["history"]
        records.append(dict(dataset=r["dataset"], stage=r["group"], label=r["label"], family=s["family"],
                            seed=s["seed"], target_l0=s["k"], width=s["width"], dead=r["training"]["dead"],
                            select_inactive=r["select"]["inactive"], gaps=r["gaps"], flags=r["flags"],
                            step=r["selected"]["step"], lambda_used=r["selected"].get("lambda_used"),
                            checkpoint=r["checkpoint"], job=r["job"], gpu=r["gpu"],
                            **{f"{split}_{key}": r[split][key] for split in ("fit", "select")
                               for key in ("l0", "main", "lx", "ly", "oa")},
                            probe_nmse=r["probe"]["selected"]["select"]["nmse"]))
    if records:
        write_csv(bundle / "metrics.csv", records)
    save_json(bundle / "dictionary-details.json", rows)
    datasets = tuple(plan["activity"])
    expected = {(*key.split("-"), int(k), arm)
                for key, choice in choices.items() for k, item in choice.items()
                if not item["reduced_activity_skipped"] for arm in ARMS}
    complete = (len(choices) == len(datasets) * len(NAMES) and expected == set(groups)
                and all({r["settings"]["seed"] for r in g} == set(plan["evaluation_seeds"])
                        for g in groups.values()))
    text = ["# JumpReLU — Smooth Sparsity Training",
            "Can independently gated dictionaries meet fidelity and activity requirements using smooth, "
            "decoder-scaled sparsity? This study uses frozen teachers, FIT training and SELECT checkpoint "
            "selection. The final tables and figures use means and sample SD across five independent seeds.",
            "[Frozen plan](config.yaml) · [Frozen final choices](frozen-final-choices.json) · "
            "[Dictionary diagnostics](dictionary-details.json) · [Slurm execution record](metadata.json)"]
    if records:
        text.append("[Per-run metrics](metrics.csv)")
    if expected - set(groups):
        text.append(f"Missing final groups: {len(expected - set(groups))}.")
    table = ["| Dataset | Objective | Arm | Width | Target L0 | Actual L0 | Dead | Input NMSE | "
             "Direct / preservation NMSE | Generalization gaps | Ready seeds |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |"]
    for (dataset, family, k, arm), g in sorted(groups.items()):
        if len(g) != 5:
            continue
        def metric(key):
            return show([r["select"][key] for r in g])
        gaps = ", ".join(key + " " + show([r["gaps"].get(key) for r in g]) for key in g[0]["gaps"])
        table.append(f"| {dataset} | {NAMES[family]} | {ARMS[arm]} | {g[0]['settings']['width']} | {k} | "
                     f"{metric('l0')} | {show([r['training']['dead'] for r in g])} | "
                     f"{metric('lx')} | {metric('ly')} / {metric('oa')} | {gaps} | "
                     f"{sum(not r['flags'] for r in g)}/5 |")
    text.extend(("## Five-seed validation", "\n".join(table), development_table(rows, plan)))
    for dataset in datasets:
        ready = [NAMES[family] for family in NAMES if any(
            d == dataset and f == family and arm == "improved" and len(g) == 5 and all(not r["flags"] for r in g)
            for (d, f, _, arm), g in groups.items())]
        text.append(f"**{dataset}.** JumpReLU objectives meeting all readiness criteria on all five seeds: "
                    + (", ".join(ready) if ready else "none established") + ".")
    if any(len(g) == 5 for g in groups.values()):
        for kind in figures(bundle, groups, histories, datasets):
            text.append(f"![{kind}](figures/{kind}.png)\n\n[PDF](figures/{kind}.pdf)")
    text.append("The single-seed ablations guide model selection. A lower dead count alone does not establish "
                "that revived features improve fidelity. Activity mismatch prevents a matched comparison. "
                "SELECT was used for checkpoint and development selection, so these estimates do not measure "
                "performance on an untouched evaluation split.")
    (bundle / "SUMMARY.md").write_text("\n\n".join(text) + "\n")
    ids = [str(job["id"]) for job in meta["jobs"] if job["stage"] != "report"]
    accounting = subprocess.check_output(["sacct", "-X", "-Pn", "-j", ",".join(ids),
                                          "-o", "JobID,Partition,State,ExitCode,Elapsed"], text=True).splitlines()
    complete &= bool(accounting) and all(line.split("|")[2:4] == ["COMPLETED", "0:0"] for line in accounting)
    meta.update(status="completed" if complete else "incomplete",
                completed_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint_paths=[r["checkpoint"] for r in rows],
                trials=records, slurm_accounting=accounting)
    save_json(bundle / "metadata.json", meta)
    index(bundle, meta["status"])
