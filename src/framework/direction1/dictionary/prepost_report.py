"""Publish the pre/post crosscoder quality campaign from Slurm artifacts."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import re
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess

import numpy as np
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..cart.report import write_csv
from ..run import lock
from .repair_report import index


HEADING = "## Pre/post MLP crosscoder quality"
HEADS = (("lx", "Input NMSE"), ("ly", "Direct teacher-output NMSE"))


def moments(values):
    values = list(values)
    return mean(values), stdev(values) if len(values) > 1 else None


def shown(mu, sd):
    return "—" if mu is None else f"{mu:.4g}" + (f" ± {sd:.2g}" if sd is not None else "")


def context(plan, identities):
    root = Path(os.environ["MLP_RUNS"])
    prior = root / plan["prior_classification"]
    rows = []
    for dataset in ("dnf", "mnist"):
        if dataset not in identities:
            continue
        identity = identities[dataset]
        for artifact in sorted((prior / "fits" / dataset / "evaluation").glob("joint*/metrics.json")):
            row = read_json(artifact)
            if any(row["provenance"][key] != identity[key] for key in ("teacher", "targets", "splits")):
                continue
            rows.append(dict(dataset=dataset, width=row["settings"]["width"], gate=row["settings"]["gate"],
                             seed=row["settings"]["seed"], l0=row["select"]["l0"], lx=row["select"]["lx"],
                             ly=row["select"]["ly"], source=str(artifact)))
    source = root / plan["sources"]["absolute_value"]
    if "absolute_value" in identities:
        identity = identities["absolute_value"]
        for row in read_json(source / "quality/joint/trials.json"):
            if row["phase"] != "repeated":
                continue
            artifact = Path(row["artifact"])
            provenance = read_json(artifact)["provenance"]
            if (provenance["teacher_sha256"], provenance["dataset_sha256"]) != (identity["teacher"], identity["manifest"]):
                continue
            rows.append(dict(dataset="absolute_value", width=row["width"], gate="batchtopk", seed=row["seed"],
                             l0=row["l0"], lx=row["reconstruction"], ly=row["direct_teacher"], source=str(artifact)))
    return rows


def aggregate(groups, requested, agreement):
    result = []
    for (dataset, width, coefficient), rows in groups.items():
        samples = [row for row in rows if "select" in row]
        row = dict(dataset=dataset, width=width, coefficient=coefficient, completed=len(samples),
                   requested=len(requested), passed=sum(r["passes_fidelity"] for r in samples),
                   stable=sum(r["converged"] for r in samples))
        row["decision"] = (
            "Incomplete cohort" if len(samples) != len(requested)
            else "Fidelity passed" if row["passed"] == len(requested)
            else "Persistent fidelity failure" if row["stable"] == len(requested)
            else "Fidelity failed; training still changing"
        )
        if dataset != "absolute_value":
            row["agreement_passes"] = sum(r["select"]["task"]["agreement"] >= agreement for r in samples)
        if samples:
            metrics = {
                "l0": lambda r: r["select"]["l0"],
                "l0_fraction": lambda r: r["select"]["l0"]/width,
                "lx": lambda r: r["select"]["lx"],
                "ly": lambda r: r["select"]["ly"],
                "gap_x": lambda r: r["gaps"]["lx"],
                "gap_y": lambda r: r["gaps"]["ly"],
                "training_dead_fraction": lambda r: r["training_dead"]/width,
                "teacher_through_x_nmse": lambda r: r["select"]["oa"],
            }
            for key in samples[0]["select"]["task"]:
                values = [r["select"]["task"][key] for r in samples]
                row[key], row[f"{key}_sd"] = moments(values)
            for key, get in metrics.items():
                row[key], row[f"{key}_sd"] = moments(map(get, samples))
        result.append(row)
    return result


def plot(bundle, dataset, rows, groups, prior, targets):
    from matplotlib import pyplot as plt

    paths = []
    colors = plt.get_cmap("tab10")

    def save(fig, kind):
        name = f"{dataset.replace('_', '-')}-{kind}"
        for suffix in ("png", "pdf"):
            fig.savefig(bundle / "figures" / f"{name}.{suffix}", dpi=300)
        plt.close(fig)
        paths.append(name)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    development = [r for r in rows if r["phase"] in ("control", "development")]
    for ax, (key, label), limit in zip(axes, HEADS, (targets["input_nmse"], targets["output_nmse"])):
        if development:
            ax.scatter([r["select"]["l0"] for r in development], [r["select"][key] for r in development],
                       color="0.45", s=18, label="Development")
        if prior:
            ax.scatter([r["l0"] for r in prior], [r[key] for r in prior], marker="x", alpha=.4,
                       label="Historical Joint BatchTopK")
        for i, ((width, strength), samples) in enumerate(groups.items()):
            x, xsd = moments(r["select"]["l0"] for r in samples)
            y, ysd = moments(r["select"][key] for r in samples)
            ax.errorbar(x, y, xerr=xsd, yerr=ysd, fmt="o", capsize=3, color=colors(i),
                        label=f"{width}, λ={strength:g} ({len(samples)})")
        ax.axhline(limit, linestyle=":", color="black", label="Fidelity tolerance")
        ax.set(xlabel="Observed SELECT L0", ylabel=label, yscale="log")
    axes[-1].legend(fontsize=7)
    save(fig, "fidelity")

    if not groups:
        groups = {(r["width"], r["coefficient"]): [r] for r in rows if r["phase"] == "control"}
    if not groups:
        return paths
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for i, ((width, strength), samples) in enumerate(groups.items()):
        for ax, (key, label) in zip(axes, HEADS):
            for j, sample in enumerate(samples):
                history = sample["history"]
                steps = [point["step"] for point in history]
                selected = next(point for point in history if point["step"] == sample["selected_step"])
                for split, style in (("fit", "--"), ("select", "-")):
                    ax.plot(steps, [v[split][key] for v in history], style, alpha=.45, color=colors(i),
                            label=f"{width}, λ={strength:g} {split.upper()}" if j == 0 else None)
                ax.scatter(selected["step"], selected["select"][key], marker="x", color=colors(i), s=14)
                if j == 0 and sample["warmup"]:
                    ax.axvline(sample["warmup"], linestyle=":", color=colors(i), alpha=.4)
            ax.set(xlabel="Optimizer update", ylabel=label, yscale="log")
    axes[-1].legend(fontsize=7)
    save(fig, "learning")

    fig, axes = plt.subplots(len(groups), 2, figsize=(9, 2.65*len(groups)), squeeze=False, layout="constrained")
    for ((width, strength), samples), (freq_ax, alloc_ax) in zip(groups.items(), axes):
        selected = [r["select"] for r in samples]
        f = np.concatenate([r["frequency"] for r in selected])
        x = np.sqrt(np.concatenate([r["input_norm_contribution"] for r in selected]))
        y = np.sqrt(np.concatenate([r["output_norm_contribution"] for r in selected]))
        freq_ax.hist(f, bins=np.linspace(0, 1, 31))
        freq_ax.set(xlabel="SELECT activation frequency", ylabel="Feature count",
                    title=f"Width {width}, λ={strength:g}")
        live = f > 0
        nonzero = x + y > 0
        alloc_ax.scatter(f[live & nonzero], (y[nonzero]/(x+y)[nonzero])[live[nonzero]], s=6, alpha=.35,
                         label="Active")
        inactive = ~live & nonzero
        alloc_ax.scatter(f[inactive], y[inactive]/(x+y)[inactive], marker="x", s=12,
                         label="SELECT-inactive")
        alloc_ax.set(xlabel="SELECT activation frequency", ylabel="Output decoder allocation",
                     title=f"Zero total decoder norm: {(~nonzero).sum()}", ylim=(-.04, 1.04))
        alloc_ax.legend(fontsize=7)
    save(fig, "utilization")
    return paths


def job_accounting(meta):
    fields = "JobIDRaw,Partition,State,ExitCode,Elapsed,AllocTRES,MaxRSS,End"
    ids = ",".join(map(str, meta["slurm_job_ids"]))
    if not ids:
        return []
    output = subprocess.check_output(["sacct", "-nP", "-j", ids, "-o", fields], text=True)
    return [dict(zip(fields.split(","), line.split("|"))) for line in output.splitlines() if line]


def update_latest(bundle, completed_at):
    import fcntl
    import uuid

    root = bundle.parents[2]
    latest = root / "latest"
    with (root / ".index.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if latest.is_symlink():
            if (latest / "metadata.json").is_file():
                prior = read_json(latest / "metadata.json")
                previous = prior.get("completed_at_utc")
                if previous and (datetime.fromisoformat(previous), latest.resolve().name) > (
                        datetime.fromisoformat(completed_at), bundle.name):
                    return
        elif latest.exists():
            raise ValueError("Results latest path is not a symlink")
        temporary = root / f".latest-{uuid.uuid4()}"
        temporary.symlink_to(bundle.relative_to(root))
        temporary.replace(latest)
        if not (latest / "SUMMARY.md").is_file():
            raise ValueError("Updated results latest link does not resolve")


def report(raw):
    manifest = read_json(raw / "manifest.json")
    bundle = Path(manifest["bundle"])
    metadata = bundle / "metadata.json"
    with lock(bundle / ".report.lock"):
        meta = read_json(metadata)
        if meta["status"] == "completed":
            return
        plan = yaml.safe_load((raw / "config.yaml").read_text())
        all_rows = [read_json(path) for path in sorted(raw.glob("*/*/*/metrics.json"))]
        rows = [r for r in all_rows if r["phase"] != "pilot"]
        groups = defaultdict(list)
        successful = [r for r in rows if "select" in r]
        for dataset in plan["sources"]:
            path = raw / f"{dataset}-locked.json"
            for width, strength in read_json(path) if path.exists() else ():
                groups[dataset, width, strength] = [r for r in rows if r["phase"] == "confirmation"
                                                    and (r["dataset"], r["width"], r["coefficient"])
                                                    == (dataset, width, strength)]
        table = aggregate(groups, plan["confirmation_seeds"], plan["targets"]["agreement"])
        identities = {d: read_json(raw / f"{d}-identity.json") for d in plan["sources"]
                      if (raw / f"{d}-identity.json").exists()}
        historical = context(plan, identities) if rows else []
        records = []
        for row in all_rows:
            base = {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
            if "select" in row:
                for split in ("fit", "select"):
                    stats = row[split]
                    score = {k: stats[k] for k in ("lx", "ly", "oa", "l0", "penalty", "main")}
                    score["l0_fraction"] = stats["l0"]/row["width"]
                    records.append(base | score | stats["task"] | dict(split=split, gap_input=row["gaps"]["lx"], gap_output=row["gaps"]["ly"]))
            else:
                records.append(base)
        if records:
            write_csv(bundle / "metrics.csv", records)
            save_json(bundle / "per-seed.json", all_rows)
        if table:
            write_csv(bundle / "quality.csv", table)
        if historical:
            write_csv(bundle / "historical-joint.csv", historical)
        checkpoint_ids = [dict(dataset=r["dataset"], width=r["width"], seed=r["seed"],
                               coefficient=r["coefficient"], phase=r["phase"], selected_state="best",
                               final_state="current", selected_step=r["selected_step"], final_step=r["final_step"],
                               path=r["checkpoint"], sha256=r["sha256"]) for r in successful]
        for row in checkpoint_ids:
            if digest(Path(row["path"])) != row["sha256"]:
                raise ValueError(f"Checkpoint hash changed: {row['path']}")
        save_json(bundle / "checkpoints.json", checkpoint_ids)
        accounting = job_accounting(meta)
        by_id = {r["JobIDRaw"]: r for r in accounting}
        jobs = [j for j in meta["jobs"] if j["phase"] == "campaign"]
        completed = (len(jobs) == len(plan["sources"])
                     and all(by_id.get(str(j["id"]), {}).get("State") == "COMPLETED"
                             and by_id[str(j["id"])]["ExitCode"] == "0:0"
                             and (raw / f"{j['dataset']}-done.json").exists() for j in jobs)
                     and all(r["completed"] == r["requested"] for r in table))
        terminal = {"COMPLETED", "TIMEOUT", "FAILED", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL"}
        waiting = any(by_id.get(str(j["id"]), {}).get("State", "").split(" ")[0] not in terminal
                      for j in meta["jobs"] if j["phase"] in ("pilot", "campaign"))
        status = "completed" if completed else "running" if waiting else "incomplete"

        lines = ["# Pre/post MLP crosscoder dictionary quality", "",
                 f"Campaign status **{status}**. FIT and SELECT use the frozen teacher and recorded splits.",
                 "Fidelity requires SELECT input NMSE ≤ 0.10, direct output NMSE ≤ 0.02, and both absolute",
                 "FIT–SELECT gaps ≤ 0.02 in every confirmation seed. Classification agreement is tracked at 99%.",
                 "Mean ± sample SD is reported for measured seeds.", ""]
        if meta.get("runtime_estimates"):
            lines += ["Pilot timing is recorded by dataset in the metadata. The fit extrapolation includes",
                      "the pilot evaluation cost at its denser checkpoint cadence.", ""]
        if status == "running":
            active = [f"{j['id']} ({j.get('dataset', j['phase'])}, "
                      f"{by_id.get(str(j['id']), {}).get('State', 'awaiting accounting')})"
                      for j in meta["jobs"]]
            lines += ["Slurm jobs " + ", ".join(active) + ".", ""]
        if table:
            lines += ["| Dataset | Width | λ | L0 | Input NMSE | Direct output NMSE | Task | Training dead | Δ input / output | Seeds | Stable | Fidelity |",
                      "|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---|"]
            for row in table:
                def metric(key):
                    return shown(row.get(key), row.get(f"{key}_sd"))

                task = (f"GT MSE {metric('head_mse')} (teacher {metric('teacher_mse')})"
                        if row["dataset"] == "absolute_value" else
                        f"Acc {metric('head_accuracy')} (teacher {metric('teacher_accuracy')}); "
                        f"agree {metric('agreement')} ({row['agreement_passes']}/5 ≥ 99%)")
                lines += [f"| {row['dataset']} | {row['width']} | {row['coefficient']:g} | {metric('l0')} | "
                          f"{metric('lx')} | {metric('ly')} | {task} | {metric('training_dead_fraction')} | "
                          f"{metric('gap_x')} / {metric('gap_y')} | {row['completed']}/{row['requested']} | "
                          f"{row['stable']} | {row['decision']} ({row['passed']}/{row['requested']}) |"]
            lines += ["", "[Aggregated quality CSV](quality.csv)", ""]
        if records:
            lines += ["[Per-seed metrics CSV](metrics.csv) · [Full metrics, training curves, and refits](per-seed.json) · "
                      "[Checkpoint identities](checkpoints.json)", ""]
        lines += ["[Frozen configuration](config.yaml) · [Slurm jobs and provenance](metadata.json)", ""]
        if historical:
            lines += ["Historical Joint context uses deployment BatchTopK and its original training recipe. "
                      "Comparisons depend on width and observed L0 and do not isolate the regularizer. "
                      "[Historical Joint points](historical-joint.csv)", ""]
        figure_dir = bundle / "figures"
        for dataset in plan["sources"]:
            lines += [f"## {dataset.replace('_', ' ').title()}", ""]
            candidates = [r for r in successful if r["dataset"] == dataset]
            if not candidates:
                lines += ["Quality figures are pending completed controls or development fits.", ""]
                continue
            sub = {(w, c): [r for r in samples if "select" in r]
                   for (d, w, c), samples in groups.items() if d == dataset and any("select" in r for r in samples)}
            passing = [r for r in table if r["dataset"] == dataset and r["passed"] == r["requested"]]
            if passing:
                best = min(passing, key=lambda r: r["l0"])
                controls = [r for r in candidates if r["phase"] == "control"]
                reference = controls[0]["select"]["l0"] if controls else None
                relative = f" versus control L0 {reference:.3g}" if reference is not None else ""
                lines += [f"Lowest confirmed passing activity was L0 {best['l0']:.3g}{relative}, "
                          f"at width {best['width']} and λ {best['coefficient']:g}.", ""]
            elif (raw / f"{dataset}-blocked.json").exists():
                lines += ["The optimization control missed its fidelity tolerances. Sparsity search was gated.", ""]
            else:
                lines += ["The available confirmation results have no five-seed fidelity pass.", ""]
            if sub:
                for (w, c), samples in sub.items():
                    train_x = mean(r["select"]["lx"] for r in samples)
                    train_y = mean(r["select"]["ly"] for r in samples)
                    refit_x = mean(r["refit"][0]["input_nmse"] for r in samples)
                    refit_y = mean(r["refit"][0]["output_nmse"] for r in samples)
                    lines += [f"- Width {w}, λ {c:g}. Trained SELECT NMSE {train_x:.4g} / {train_y:.4g}. "
                              f"Frozen-code linear refit {refit_x:.4g} / {refit_y:.4g}."]
                lines += [""]
            figure_dir.mkdir(exist_ok=True)
            comparable = [r for r in historical if r["dataset"] == dataset
                          and r["width"] in {a["width"] for a in candidates}]
            for name in plot(bundle, dataset, candidates, sub, comparable, plan["targets"]):
                lines += [f"![{name.replace('-', ' ')}](figures/{name}.png)",
                          f"[PDF](figures/{name}.pdf)", ""]
        failures = [r for r in rows if "failure" in r]
        if failures:
            lines += ["## Fit failures", ""]
            lines += [f"- {r['dataset']}, {r['phase']}, width {r['width']}, λ {r['coefficient']:g}, "
                      f"seed {r['seed']}. {r['failure']}" for r in failures]
        summary = "\n".join(lines) + "\n"
        atomic(bundle / "SUMMARY.md", lambda path: path.write_text(summary))
        for link in re.findall(r"\]\(([^)]+)\)", summary):
            if not (bundle / link).is_file():
                raise ValueError(f"Missing summary artifact: {link}")
        updated = read_json(metadata) | dict(status=status, dataset_identities=identities, accounting=accounting,
                              checkpoint_paths=[r["path"] for r in checkpoint_ids])
        if completed:
            from PIL import Image

            for required in ("config.yaml", "metrics.csv", "quality.csv", "checkpoints.json"):
                if not (bundle / required).is_file():
                    raise ValueError(f"Missing required campaign artifact: {required}")
            for png in figure_dir.glob("*.png"):
                with Image.open(png) as image:
                    image.verify()
                if (png.with_suffix(".pdf")).read_bytes()[:5] != b"%PDF-":
                    raise ValueError(f"Invalid PDF export for {png.name}")
            validated = datetime.now(timezone.utc).isoformat()
            updated.update(completed_at_utc=validated, summary_validated_at_utc=validated)
        save_json(metadata, updated)
        index(bundle, status, heading=HEADING)
        if completed:
            update_latest(bundle, updated["completed_at_utc"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    report(args.raw)
