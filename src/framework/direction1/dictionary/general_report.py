"""Publish the general acausal crosscoder campaign and its four figure families."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..cart.report import write_csv
from ..run import lock
from .prepost_report import job_accounting, moments, shown, update_latest
from .repair_report import index


HEADING = "## General acausal crosscoder quality"
LABELS = dict(input="Input", hidden_post_relu="Hidden post-ReLU", output="Output")


def summarize(groups, expected, sites):
    rows = []
    for (dataset, width, coefficient), runs in groups.items():
        samples = [r for r in runs if "selected" in r]
        values = dict(dataset=dataset, sites="+".join(sites), width=width, coefficient=coefficient,
                      seeds=len(samples), expected=len(expected),
                      passing=sum(r["selected"]["fidelity_pass"] for r in samples),
                      stable=sum(r["stable"] for r in samples),
                      budget_exhausted=sum(r["budget_exhausted"] for r in samples))
        if samples:
            columns = {
                "l0": [r["selected"]["select"]["l0"] for r in samples],
                "l0_fraction": [r["selected"]["select"]["l0_fraction"] for r in samples],
                **{key: [r["selected"][key] for r in samples] for key in ("training_dead", "never_active")},
                "select_inactive": [r["selected"]["select"]["inactive"] for r in samples],
            }
            for site in sites:
                columns[site] = [r["selected"]["select"]["nmse"][site] for r in samples]
                columns[f"gap_{site}"] = [r["selected"]["gaps"][site] for r in samples]
            for key, measurements in columns.items():
                values[key], values[f"{key}_sd"] = moments(measurements)
        rows.append(values)
    return rows


def figures(bundle, dataset, rows, groups, cohorts, sites, targets):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    folder = bundle / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    colors = plt.get_cmap("tab10")
    names = []

    def save(fig, suffix):
        name = f"{dataset.replace('_', '-')}-{suffix}"
        for fmt in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{fmt}", dpi=300)
        plt.close(fig)
        names.append(name)

    development = [r for r in rows if r["phase"] != "confirmation"]
    fig, axes = plt.subplots(1, len(sites), figsize=(3.75*len(sites), 3.7), squeeze=False, layout="constrained")
    for ax, site in zip(axes[0], sites):
        for dense, marker in ((False, "."), (True, "x")):
            points = [r for r in development if (r["coefficient"] == 0.) == dense]
            if points:
                ax.scatter([r["selected"]["select"]["l0"] for r in points],
                           [r["selected"]["select"]["nmse"][site] for r in points], c="0.43", marker=marker,
                           label="Development λ=0" if dense else "Development λ>0")
        for i, row in enumerate(cohorts):
            if row["seeds"]:
                ax.errorbar(row["l0"], row[site], xerr=row["l0_sd"], yerr=row[f"{site}_sd"],
                            color=colors(i), fmt="s" if not row["coefficient"] else "o", ms=4, capsize=3,
                            label=f"λ={row['coefficient']:.3g} ({row['seeds']})")
        ax.axhline(targets[site], color="black", linestyle=":", label="Tolerance")
        ax.set(xlabel="Observed mean SELECT L0", ylabel=f"{LABELS.get(site, site)} reconstruction NMSE", yscale="log")
    axes[0][-1].legend(fontsize=7)
    save(fig, "fidelity")
    if not groups:
        groups = {(r["width"], r["coefficient"]): [r] for r in rows if r["phase"] == "control"}
    if not groups:
        return names

    panel_count = len(sites)+1
    fig, axes = plt.subplots((panel_count+1)//2, 2, figsize=(10, 3.5*((panel_count+1)//2)),
                             squeeze=False, layout="constrained")
    for ax in list(axes.flat)[panel_count:]:
        ax.set_visible(False)
    for i, ((width, strength), samples) in enumerate(groups.items()):
        color = colors(i)
        for j, r in enumerate(samples):
            history = r["history"]
            steps = [v["step"] for v in history]
            selected = next(v for v in history if v["step"] == r["selected"]["step"])
            for ax, site in zip(axes.flat, (*sites, "l0")):
                def measure(point, split):
                    return point[split]["l0"] if site == "l0" else point[split]["nmse"][site]

                for split, style in (("fit", "--"), ("select", "-")):
                    label = f"w{width}, λ={strength:.3g}" if j == 0 and split == "select" else None
                    ax.plot(steps, [measure(v, split) for v in history], style, color=color, alpha=.44, label=label)
                ax.scatter(selected["step"], measure(selected, "select"), color=color, marker="x", s=12)
                ax.scatter(steps[-1], measure(history[-1], "select"), edgecolors=color, facecolors="none", s=20)
                if j == 0 and r["full_lambda_step"]:
                    ax.axvline(r["full_lambda_step"], color=color, linestyle=":", alpha=.45)
                ax.set(xlabel="Optimizer update", ylabel="Mean shared L0" if site == "l0"
                       else f"{LABELS.get(site, site)} reconstruction NMSE", yscale="linear" if site == "l0" else "log")
    axes.flat[panel_count-1].legend(fontsize=7)
    fig.legend(handles=[
        Line2D([], [], color="0.3", linestyle="--", label="FIT"),
        Line2D([], [], color="0.3", linestyle="-", label="SELECT"),
        Line2D([], [], color="0.3", linestyle=":", label="Full λ onset"),
        Line2D([], [], color="0.3", marker="x", linestyle="", label="Selected"),
        Line2D([], [], color="0.3", marker="o", fillstyle="none", linestyle="", label="Final"),
    ], loc="outside upper center", ncol=5, frameon=False)
    save(fig, "training")

    fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.8), layout="constrained")
    for i, ((width, strength), samples) in enumerate(groups.items()):
        color = colors(i)
        runs = [r["selected"] for r in samples]
        histogram = np.asarray([r["select"]["l0_histogram"] for r in runs], dtype=float)
        histogram /= histogram.sum(axis=1, keepdims=True)
        profile = histogram.mean(axis=0)
        axes[0].plot(np.arange(len(profile)), profile, label=f"λ={strength:.3g}", color=color)
        frequency = np.concatenate([r["select"]["feature_frequency"] for r in runs])
        frequency_counts, edges = np.histogram(frequency, bins=np.linspace(0, 1, 31))
        axes[1].stairs(frequency_counts/len(frequency), edges, color=color)
        values = np.array([[r["never_active"], r["training_dead"], r["select"]["inactive"]] for r in runs])
        offsets = np.arange(3)+(i-(len(groups)-1)/2)*.14
        axes[2].bar(offsets, values.mean(axis=0), width=.13, color=color)
        for offset, column in zip(offsets, values.T):
            axes[2].scatter([offset]*len(column), column, color="black", s=5, alpha=.5, zorder=3)
    axes[0].set(xlabel="Active features per SELECT example", ylabel="Probability")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Feature activation frequency on SELECT", ylabel="Fraction of features")
    axes[2].set_xticks(np.arange(3), ["Never active", "Training dead", "SELECT inactive"], rotation=15)
    axes[2].set_ylabel("Feature count")
    save(fig, "utilization")

    samples = [r for cohort in groups.values() for r in cohort]
    eligible = [r for r in samples if r["selected"]["fidelity_pass"]] or samples
    setting = min(eligible, key=lambda r: r["selected"]["select"]["l0"])
    matching = groups[setting["width"], setting["coefficient"]]
    chosen = min(matching, key=lambda r: r["seed"])
    selected = chosen["selected"]["select"]
    norms = np.array(selected["decoder_norms"], dtype=float)
    total = norms.sum(axis=0)
    zero = total == 0
    inactive = np.asarray(selected["feature_frequency"]) == 0
    allocation = np.divide(norms, total, out=np.zeros_like(norms), where=~zero)
    ordering = np.lexsort((-allocation.max(axis=0), allocation.argmax(axis=0), zero, inactive))
    heatmap = np.ma.masked_where(np.broadcast_to(zero, allocation.shape), allocation)[:, ordering]
    fig, (ax, flags) = plt.subplots(2, 1, figsize=(9.6, 3), height_ratios=(5, 1), sharex=True, layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#c3c8ce")
    image = ax.imshow(heatmap, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    fig.colorbar(image, ax=ax, label="Fraction of decoder norm")
    ax.set_yticks(np.arange(len(sites)), [LABELS.get(s, s) for s in sites])
    ax.set_title(f"Width {chosen['width']}, λ={chosen['coefficient']:.3g}, seed {chosen['seed']}, selected checkpoint")
    flags.imshow(np.stack((inactive[ordering], zero[ordering])), cmap="Greys", vmin=0, vmax=1,
                 aspect="auto", interpolation="nearest")
    flags.set_yticks([0, 1], ["SELECT inactive", "Zero total norm"])
    flags.set_xlabel("Feature ordered by status, dominant site, and allocation")
    save(fig, "allocation")
    return names


def publish(raw):
    manifest = read_json(raw / "manifest.json")
    bundle = Path(manifest["bundle"])
    metadata = bundle / "metadata.json"
    with lock(bundle / ".report.lock"):
        meta = read_json(metadata)
        if meta["status"] == "completed":
            return
        plan = yaml.safe_load((raw / "config.yaml").read_text())
        if digest(raw / "config.yaml") != manifest["config_sha256"]:
            raise ValueError("Configuration fingerprint changed")
        sites = plan["sites"]
        all_rows = [read_json(path) for path in sorted(raw.glob("*/*/*/metrics.json"))]
        rows = [r for r in all_rows if r["phase"] != "pilot"]
        samples = [r for r in rows if "selected" in r]
        groups = {}
        for dataset in plan["sources"]:
            path = raw / f"{dataset}-locked.json"
            if path.exists():
                locked = read_json(path)
                for coefficient in locked["lambdas"]:
                    key = dataset, locked["width"], coefficient
                    groups[key] = [r for r in rows if r["phase"] == "confirmation"
                                   and (r["dataset"], r["width"], r["coefficient"]) == key]
                    group_seeds = [r["seed"] for r in groups[key]]
                    if len(group_seeds) != len(set(group_seeds)) or set(group_seeds)-set(locked["seeds"]):
                        raise ValueError(f"Invalid confirmation cohort membership: {key}")
        table = summarize(groups, plan["confirmation_seeds"], sites)
        seed_rows = []
        for r in all_rows:
            base = {k:r[k] for k in ("dataset", "phase", "width", "coefficient", "seed")}
            if "failure" in r:
                seed_rows.append(base | {"failure":r["failure"]})
                continue
            for state in ("selected", "final"):
                m = r[state]
                for split in ("fit", "select"):
                    pair = m[split]
                    seed_rows.append(base | dict(state=state, split=split, step=m["step"], **pair["nmse"],
                                                 l0=pair["l0"], l0_sd=pair["l0_sd"], l0_fraction=pair["l0_fraction"],
                                                 aggregate_reconstruction=pair["rec"], penalty=pair["penalty"],
                                                 never_active=m["never_active"], inactive=pair["inactive"],
                                                 training_dead=m["training_dead"], dead_window=r["dead_window"],
                                                 fidelity_pass=m["fidelity_pass"], stable=r["stable"],
                                                 budget_exhausted=r["budget_exhausted"])
                                     | pair.get("task", {}) | {f"gap_{k}": v for k,v in m["gaps"].items()})
        if seed_rows:
            write_csv(bundle / "metrics.csv", seed_rows)
            save_json(bundle / "per-seed.json", all_rows)
        if table:
            write_csv(bundle / "quality.csv", table)
        allocations = []
        for (dataset, width, coefficient), group in groups.items():
            per_seed = []
            for r in group:
                if "selected" not in r:
                    continue
                stats = r["selected"]["select"]
                norms = np.array(stats["decoder_norms"])
                total = norms.sum(axis=0)
                active = (np.asarray(stats["feature_frequency"]) > 0) & (total > 0)
                if active.any():
                    per_seed.append((norms[:, active]/total[active]).mean(axis=1))
            for i, site in enumerate(sites):
                if per_seed:
                    average, sd = moments(float(row[i]) for row in per_seed)
                    allocations.append(dict(dataset=dataset, width=width, coefficient=coefficient, site=site,
                                            seeds=len(per_seed), mean_active_feature_allocation=average, sd=sd))
        if allocations:
            write_csv(bundle / "allocation.csv", allocations)
        checkpoints = [
            dict(dataset=r["dataset"], phase=r["phase"], seed=r["seed"], coefficient=r["coefficient"],
                 selected_step=r["selected"]["step"], final_step=r["final"]["step"], contract=r["contract"],
                 checkpoint=r["checkpoint"], sha256=r["sha256"], export=r["export"], export_sha256=r["export_sha256"])
            for r in all_rows if "selected" in r
        ]
        for r in checkpoints:
            if digest(Path(r["checkpoint"])) != r["sha256"] or digest(Path(r["export"])) != r["export_sha256"]:
                raise ValueError(f"Checkpoint or export hash changed: {r['checkpoint']}")
        save_json(bundle / "checkpoints.json", checkpoints)

        accounting = job_accounting(meta)
        states = {r["JobIDRaw"]: r for r in accounting}
        jobs = [j for j in meta["jobs"] if j["phase"] == "campaign"]
        completed = (len(jobs) == len(plan["sources"])
                     and all(states.get(str(j["id"]), {}).get("State") == "COMPLETED"
                             and states[str(j["id"])]["ExitCode"] == "0:0"
                             and (raw / f"{j['dataset']}-done.json").exists() for j in jobs)
                     and all(len(groups[key]) == len(plan["confirmation_seeds"]) for key in groups))
        terminal = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL"}
        waiting = any(states.get(str(j["id"]), {}).get("State", "").split(" ")[0] not in terminal
                      for j in meta["jobs"] if j["phase"] in ("pilot", "campaign"))
        status = "completed" if completed else "running" if waiting else "incomplete"
        lines = ["# General acausal crosscoder quality", "",
                 f"Campaign status **{status}**. The shared ReLU code consumes "
                 + ", ".join(LABELS.get(s, s) for s in sites) + " and reconstructs each of these sites.",
                 "Output reconstruction uses the observed teacher output as an encoder input.",
                 "All NMSE values use the frozen FIT scale of the corresponding site.", "",
                 "Engineering tolerances are " + ", ".join(f"{LABELS.get(s, s)} ≤ {plan['targets'][s]:g}" for s in sites)
                 + f", with absolute FIT–SELECT gap ≤ {plan['targets']['max_gap']:g} at each site.",
                 "Stability is a separate last-four-evaluation check on all trained site losses and shared L0.",
                 "Every confirmation fit had the same update budget and was assessed at full lambda.", ""]
        if table:
            lines += ["| Dataset | Sites | Width | λ | SELECT L0 | "
                      + " | ".join(LABELS.get(s, s)+" NMSE" for s in sites)
                      + " | Mean gaps in site order | Never / dead / SELECT inactive | Seeds | Fidelity | Stable |",
                      "|"+"---|"*(9+len(sites))]
            for r in table:
                metric = lambda key: shown(r.get(key), r.get(f"{key}_sd"))
                values = [r["dataset"], str(len(sites)), str(r["width"]), f"{r['coefficient']:.4g}", metric("l0"),
                          *(metric(s) for s in sites), " / ".join(f"{r[f'gap_{s}']:.2g}" for s in sites) if r["seeds"] else "—",
                          " / ".join(f"{r[key]:.3g}" for key in ("never_active","training_dead","select_inactive"))
                          if r["seeds"] else "—", f"{r['seeds']}/{r['expected']}", str(r["passing"]), str(r["stable"])]
                lines.append("| " + " | ".join(values) + " |")
            lines += ["", "L0 and NMSE columns are mean ± sample SD. Utilization counts and signed gaps are means.",
                      "[Aggregated quality CSV](quality.csv)", ""]
        lines += ["[Checkpoint manifest](checkpoints.json) · [Frozen plan](config.yaml) · [Slurm records](metadata.json)"]
        if seed_rows:
            lines += ["", "[Per-seed split metrics](metrics.csv) · [Histograms, feature frequencies, histories and diagnostics](per-seed.json)"]
        if allocations:
            lines += ["", "[Allocation summaries across seeds](allocation.csv)"]
        for dataset in plan["sources"]:
            lines += ["", f"## {dataset.replace('_', ' ').title()}", ""]
            baseline = raw / f"{dataset}-baseline.json"
            if baseline.exists():
                values = read_json(baseline)
                lines += ["FIT-mean baseline in site order. FIT " +
                          ", ".join(f"{values['fit'][s]:.4g}" for s in sites) + ". SELECT " +
                          ", ".join(f"{values['select'][s]:.4g}" for s in sites) + ".", ""]
            available = [r for r in samples if r["dataset"] == dataset]
            if not available:
                lines += ["Figures pending completed quality fits."]
                continue
            cohorts = [r for r in table if r["dataset"] == dataset]
            passing = [r for r in cohorts if r["passing"] == r["expected"]]
            if passing:
                best = min(passing, key=lambda r:r["l0"])
                lines += [f"Lowest five-seed passing cohort used width {best['width']} and λ {best['coefficient']:.4g}, "
                          f"with L0 {best['l0']:.4g} and {best['stable']}/{best['seeds']} stable fits.", ""]
            elif (raw / f"{dataset}-blocked.json").exists():
                lines += ["The zero-penalty control missed the engineering targets and gated the search.", ""]
            elif cohorts:
                lines += ["The available confirmation cohorts contain no five-seed reconstruction pass.", ""]
            sub = {(w, c): [r for r in v if "selected" in r] for (d,w,c),v in groups.items()
                   if d == dataset and any("selected" in r for r in v)}
            for fig in figures(bundle, dataset, available, sub, cohorts, sites, plan["targets"]):
                lines += [f"![{fig.replace('-', ' ')}](figures/{fig}.png)", f"[PDF](figures/{fig}.pdf)", ""]
            lines += ["Never-active counts features with no firing during training through the checkpoint.",
                      f"Training-dead uses {available[0]['dead_window']:,} processed examples without a firing.",
                      "SELECT-inactive counts features with zero activations on SELECT. Allocation is in normalized",
                      "decoder units and the heatmap represents individual features from the seed named on the plot."]
        failures = [r for r in rows if "failure" in r]
        if failures:
            lines += ["", "## Fit failures", ""]
            lines.extend(f"- {r['dataset']} width {r['width']}, λ {r['coefficient']:.4g}, seed {r['seed']}. {r['failure']}"
                         for r in failures)
        summary = "\n".join(lines)+"\n"
        atomic(bundle / "SUMMARY.md", lambda path: path.write_text(summary))
        for link in re.findall(r"\]\(([^)]+)\)", summary):
            if not (bundle / link).is_file():
                raise ValueError(f"Missing report artifact: {link}")
        updated = read_json(metadata) | dict(status=status, accounting=accounting,
                                             checkpoint_paths=[r["checkpoint"] for r in checkpoints])
        if completed:
            from PIL import Image

            for png in (bundle / "figures").glob("*.png"):
                with Image.open(png) as rendered:
                    rendered.verify()
                if png.with_suffix(".pdf").read_bytes()[:5] != b"%PDF-":
                    raise ValueError(f"Invalid PDF for {png}")
            timestamp = datetime.now(timezone.utc).isoformat()
            updated.update(completed_at_utc=timestamp, summary_validated_at_utc=timestamp)
        save_json(metadata, updated)
        index(bundle, status, heading=HEADING)
        if completed:
            update_latest(bundle, timestamp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    publish(parser.parse_args().raw)
