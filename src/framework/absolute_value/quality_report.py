"""Publish the Direction 1 regression dictionary quality study."""

import csv
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import re
import subprocess
from uuid import uuid4
from zoneinfo import ZoneInfo
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from src.framework.direction1.artifacts import atomic, read_json, save_json
from src.framework.direction1.dictionary.repair_report import COLORS, NAMES, index

from .report import export


HEADING = "## Direction 1 — Absolute Value — Dictionary Quality"
HISTORICAL = "## Absolute Value — Controlled Continuous Benchmark"
METRICS = ("reconstruction", "direct_teacher", "preserved_teacher", "direct_function", "preserved_function")
LABELS = ("Input reconstruction", "Direct to teacher", "Through teacher", "Direct to |x|", "Through teacher to |x|")


def archive_primary(root):
    """Move only the historical index section, preserving run paths and links."""
    index = root / "INDEX.md"
    archive = root / "HISTORICAL.md"
    with (root / ".index.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        primary = index.read_text()
        if HISTORICAL + "\n" not in primary:
            return
        before, _, remaining = primary.partition(HISTORICAL + "\n")
        section, sep, after = remaining.partition("\n## ")
        archived = archive.read_text()
        if HISTORICAL + "\n" not in archived:
            block = ("\n\n" + HISTORICAL + "\n\nPreviously published absolute-value pilots "
                     "including the mixed control and compressed-teacher follow-on.\n" + section.rstrip() + "\n")
            atomic(archive, lambda p: p.write_text(archived.rstrip() + block))
        atomic(index, lambda p: p.write_text(before + (sep.lstrip("\n") + after if sep else "")))


def trials(raw):
    paths = sorted((raw / "quality").glob("*/trials.json"))
    return [row for path in paths for row in read_json(path)]


def repeated_rows(rows):
    grouped = {}
    for row in rows:
        if row["phase"] == "repeated":
            grouped.setdefault((row["family"], row["k"], row["width"]), []).append(row)
    final = []
    for (family, k, width), group in sorted(grouped.items()):
        if len({r["seed"] for r in group}) != 5 or len(group) != 5:
            continue
        summary = dict(phase="five_seed_summary", family=family, k=k, width=width, seeds=5,
                       stable_count=sum(r["stable"] for r in group))
        for key in ("l0", "dead", "dead_fraction", "training_dead", "never_active", "selected_step", "steps",
                    *METRICS, *(f"gap_{k}" for k in METRICS), "recovered_0.5", "recovered_0.8", "recovered_0.9"):
            values = [r["recovered"][key.removeprefix("recovered_")] if key.startswith("recovered_") else r[key]
                      for r in group]
            summary[key] = None if values[0] is None else mean(values)
            summary[f"{key}_sd"] = None if values[0] is None else stdev(values)
        final.append(summary)
    return final


def plots(folder, rows, final, example_seed):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, key, label in zip(axes.flat, METRICS, LABELS):
        for family, color in COLORS.items():
            dev = [r for r in rows if r["phase"] == "development" and r["family"] == family and r[key] is not None]
            ax.scatter([r["l0"] for r in dev], [r[key] for r in dev], marker="x", color=color, alpha=.5)
            group = [r for r in final if r["family"] == family and r[key] is not None]
            if group:
                ax.errorbar([r["l0"] for r in group], [r[key] for r in group],
                            xerr=[r["l0_sd"] for r in group], yerr=[r[f"{key}_sd"] for r in group],
                            fmt="o-", color=color, capsize=3, markersize=4)
        ax.set(xlabel="SELECT actual L0", ylabel="SELECT NMSE", title=label, yscale="log")
    legend = axes.flat[-1]
    legend.set_axis_off()
    for family, color in COLORS.items():
        legend.plot([], [], "o-", color=color, label=NAMES[family])
    legend.legend(loc="center", title="Crosses show development trials")
    export(fig, folder, "fidelity-vs-l0")

    budgets = sorted({r["k"] for r in final})
    if not budgets:
        return
    fig, axes = plt.subplots(len(budgets), len(NAMES), figsize=(11, 2.8 * len(budgets)),
                             layout="constrained", squeeze=False)
    image = None
    for k, panels in zip(budgets, axes):
        for family, ax in zip(NAMES, panels):
            matching = [r for r in rows if r["phase"] == "repeated" and r["family"] == family
                        and r["k"] == k and r["seed"] == example_seed]
            if matching:
                features = read_json(Path(matching[0]["artifact"]))["metrics"]["features"]["computational"]
                order = np.argsort(np.abs(features["fit_correlation"]).argmax(1), kind="stable")
                image = ax.imshow(np.asarray(features["select_correlation"])[order], vmin=-1, vmax=1,
                                  cmap="RdBu_r", aspect="auto")
            ax.set(title=f"{NAMES[family]} / K={k}", xlabel="Constituent", ylabel="Feature")
    if image is not None:
        fig.colorbar(image, ax=axes, label="SELECT Pearson correlation")
    fig.suptitle(f"Positive then negative constituents, dictionary seed {example_seed}")
    export(fig, folder, "feature-recovery")


def publish(raw, bundle, config):
    learned_teacher = read_json(raw / "teacher-256.json")
    rows = trials(raw)
    final = repeated_rows(rows)
    folder = bundle / "figures"
    folder.mkdir(exist_ok=True)
    if rows:
        plots(folder, rows, final, config["pilot"]["evaluation_seeds"][0])
    teacher = dict(phase="teacher", width=learned_teacher["width"], seed=learned_teacher["provenance"]["initialization_seed"],
                   function_nmse=learned_teacher["nmse"], mse=learned_teacher["mse"], mae=learned_teacher["mae"],
                   r2=learned_teacher["r2"])
    table = [teacher, *[{k: v for k, v in row.items() if k != "recovered"} |
                       {f"recovered_{k}": v for k, v in row["recovered"].items()} for row in rows], *final]
    with (bundle / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(key for row in table for key in row)))
        writer.writeheader()
        writer.writerows(table)

    def show(row, key, spec=".3g", scale=1):
        value = row[key]
        return "—" if value is None else f"{value*scale:{spec}} ± {row[key+'_sd']*scale:{spec}}"

    n_dev = sum(r["phase"] == "development" for r in rows)
    n_final = sum(r["phase"] == "repeated" for r in rows)
    lines = [
        "# Direction 1 — Absolute Value — Dictionary Quality", "",
        f"The independently initialized 64 → 256 → 64 teacher reached SELECT NMSE **{teacher['function_nmse']:.6g}** "
        f"against |x| (MSE {teacher['mse']:.4g}, MAE {teacher['mae']:.4g}, R² {teacher['r2']:.6f}). "
        "FIT updates and SELECT checkpoint choice used vector MSE. The exact constructed teacher was a numerical control.", "",
        f"Runs used the standard signed input at S={config['sparsity']}, 100,000 FIT examples and 20,000 SELECT examples. "
        f"The reserved TEST split was never materialized. There were {n_dev} development trials and {n_final} "
        f"repeated trials, forming {len(final)} complete five-seed groups.", "",
        "Dictionary training uses the canonical Direction 1 objectives with deployed BatchTopK and an independent "
        "FIT-calibrated cutoff. The direct readout predicts the frozen final 64-dimensional teacher output. "
        "For a reconstruction head, the preservation path feeds decoded inputs back through the frozen teacher. "
        "The earlier TC reconstruction number was a FIT-only ridge probe of information in the codes. Ordinary TC "
        "has no reconstruction head, so this report leaves its reconstruction and preservation cells blank.", "",
        "### SELECT fidelity and feature quality", "",
        "| Objective | K | Width | Actual L0 | Dead on SELECT (count / %) | Input NMSE | Direct teacher NMSE | "
        "Preservation NMSE | Constituents recovered (%) | Stable checkpoints |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in final:
        lines.append(f"| {NAMES[row['family']]} | {row['k']} | {row['width']} | {show(row,'l0','.3f')} | "
                     f"{show(row,'dead','.2f')} / {show(row,'dead_fraction','.2f',100)} | "
                     f"{show(row,'reconstruction')} | {show(row,'direct_teacher')} | {show(row,'preserved_teacher')} | "
                     f"{show(row,'recovered_0.8','.2f',100)} | {row['stable_count']}/5 |")
    lines.extend(["", "Numbers are five-seed means ± sample SD. Dead-on-SELECT means no observed activation. "
                  "Training-window dead counts and never-active counts are in the CSV. Recovery uses one-to-one "
                  "FIT matching and held-out correlation ≥ 0.8 after applying the FIT correlation sign. "
                  "Each run checks full-width, selectively extracted, single-row, and reloaded-encoder parity.", "",
                  "### Mathematical fidelity and generalization", "",
                  "| Objective | K | Direct to |x| NMSE | Through teacher to |x| NMSE | "
                  "SELECT − FIT input NMSE | SELECT − FIT direct teacher NMSE | SELECT − FIT preservation NMSE |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    # Escape the mathematical absolute-value bars in the table header.
    lines[-2] = lines[-2].replace("|x|", "\\|x\\|")
    for row in final:
        lines.append(f"| {NAMES[row['family']]} | {row['k']} | {show(row,'direct_function')} | "
                     f"{show(row,'preserved_function')} | {show(row,'gap_reconstruction')} | "
                     f"{show(row,'gap_direct_teacher')} | {show(row,'gap_preserved_teacher')} |")
    lines.extend(["", "The convergence column counts selected checkpoints that satisfy the shared stability window. "
                  "The selected-step means and SD, stopping points and gaps against |x| are in the CSV. "
                  "Raw trial metrics retain checkpoint trajectories, per-coordinate and conditional regression "
                  "metrics, and constituent matching and probes for all seeds.", ""])
    for file, caption in (("fidelity-vs-l0", "Fidelity versus actual activity"),
                          ("feature-recovery", "Learned-feature correlations with computational constituents")):
        if (folder / f"{file}.png").exists():
            lines.extend((f"![{caption}](figures/{file}.png)", "", f"[PDF](figures/{file}.pdf)", ""))
    lines.extend(("[CSV](metrics.csv) · [Frozen configuration](config.yaml) · [Metadata](metadata.json) · [Logs](logs/)", ""))
    atomic(bundle / "SUMMARY.md", lambda p: p.write_text("\n".join(lines)))
    return len(final)


def update_latest(root):
    """Select the newest reviewed completion represented in the primary index."""
    with (root / ".index.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        primary = (root / "INDEX.md").read_text()
        candidates = []
        for relative in set(re.findall(r"\]\(([^)]+/metadata\.json)\)", primary)):
            record = root / relative
            if not record.exists():
                continue
            meta = read_json(record)
            if meta.get("status") != "completed" or not meta.get("summary_validated_at_utc"):
                continue
            summary = record.parent / "SUMMARY.md"
            if summary.exists():
                stamp = meta.get("completed_at_utc") or meta.get("completed_utc") or meta["summary_validated_at_utc"]
                candidates.append((datetime.fromisoformat(stamp), record.parent.name, record.parent.relative_to(root)))
        latest = root / "latest"
        if latest.exists() and not latest.is_symlink():
            raise ValueError("Expected latest to be a symbolic link")
        if not candidates:
            latest.unlink(missing_ok=True)
        else:
            temporary = root / f".latest-{uuid4()}"
            temporary.symlink_to(max(candidates)[2], target_is_directory=True)
            subprocess.run(["mv", "-Tf", str(temporary), str(latest)], check=True)
            assert (latest / "SUMMARY.md").is_file()


def finalize(bundle, slurm_outcome):
    """Record the completion following figure and report review."""
    record = bundle / "metadata.json"
    meta = read_json(record)
    if not meta.get("direction1_quality") or not meta.get("review_pending"):
        raise ValueError("Expected a collected Direction 1 quality run awaiting review")
    summary = (bundle / "SUMMARY.md").read_text()
    for relative in re.findall(r"\]\(([^:)]+)\)", summary):
        if not (bundle / relative).exists():
            raise ValueError(f"Unresolved report link: {relative}")
    ends = []
    for job in meta["jobs"]:
        outcome = slurm_outcome(job["id"])
        if outcome.get("State") != "COMPLETED" or outcome.get("ExitCode") != "0:0":
            raise ValueError(f"Job {job['id']} did not finish successfully")
        job["outcome"] = outcome
        ends.append(datetime.fromisoformat(outcome["End"]).replace(tzinfo=ZoneInfo("America/New_York")))
    meta.update(status="completed", review_pending=False,
                completed_at_utc=max(ends).astimezone(timezone.utc).isoformat(),
                summary_validated_at_utc=datetime.now(timezone.utc).isoformat())
    save_json(record, meta)
    index(bundle, "completed", HEADING)
    update_latest(bundle.parents[2])
