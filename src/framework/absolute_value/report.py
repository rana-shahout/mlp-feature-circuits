"""Publish figures and metrics from completed FIT/SELECT artifacts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from src.framework.direction1.artifacts import read_json


FAMILIES = ("sae", "tc", "oa", "joint")
VARIANTS = ("standard", "mixed", "compressed-64", "compressed-32")


def export(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def teacher_plots(groups, folder):
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    for name in ("standard-trained", "mixed-trained", "compressed-64", "compressed-32"):
        rows = [(group["sparsity"], row["nmse"]) for group in groups for row in group["teachers"]
                if row["name"] == name]
        if rows:
            sparsity, nmse = zip(*rows)
            ax.plot(sparsity, nmse, "o-", label=name)
    ax.set(xlabel="Latent zero probability", ylabel="SELECT NMSE", yscale="log")
    ax.legend(fontsize=8)
    export(fig, folder, "teacher-nmse")

    group = min(groups, key=lambda entry: abs(entry["sparsity"] - .9))
    rows = [row for row in group["teachers"] if "exact" not in row["name"]]
    fig, axes = plt.subplots(1, len(rows), figsize=(3 * len(rows), 3), layout="constrained", squeeze=False)
    for ax, row in zip(axes[0], rows):
        target = np.ravel(row["plot_target"])
        pred = np.ravel(row["plot_prediction"])
        ax.hexbin(target, pred, gridsize=45, bins="log", mincnt=1)
        ax.plot([0, 1], [0, 1], "k--", linewidth=.8)
        ax.set(title=row["name"], xlabel="Exact target", ylabel="Teacher prediction")
    fig.suptitle(f"SELECT prediction density at S = {group['sparsity']:g}")
    export(fig, folder, "teacher-predictions")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    colors = plt.get_cmap("tab10")
    for index, (entry, row) in enumerate((entry, row) for entry in groups for row in entry["teachers"]
                                        if row["name"].startswith("compressed")):
        color = colors(index)
        label = f"H={row['width']}, S={entry['sparsity']:g}"
        values = row["by_coactivation"]
        ks = [int(k) for k, metrics in values.items() if metrics["rows"] >= 20 and int(k) > 0]
        ax1.plot(row["per_coordinate_mse"], label=label, color=color, linewidth=1)
        ax2.plot(ks, [values[str(k)]["active_mse"] for k in ks], "o-", color=color, markersize=2)
    ax1.set(xlabel="Output coordinate", ylabel="SELECT MSE")
    ax2.set(xlabel="Simultaneously active factors", ylabel="SELECT active-coordinate MSE")
    ax1.legend(fontsize=7, ncol=2)
    export(fig, folder, "compressed-errors")


def aggregate(trials):
    groups = defaultdict(list)
    for row in trials:
        if row["phase"] == "repeated":
            groups[row["variant"], row["family"], row["width"], row["k"]].append(row)
    rows = []
    for (variant, family, width, k), group in sorted(groups.items()):
        if len(group) != 5 or len({row["seed"] for row in group}) != 5:
            continue
        row = dict(variant=variant, family=family, width=width, k=k, seeds=len(group))
        for key in ("l0", "dead", "select_inactive", "reconstruction_nmse", "teacher_nmse", "function_nmse",
                    "fit_main", "select_main", "recovered_at_0_8"):
            values = [r[key] if key != "recovered_at_0_8" else r["recovered"]["0.8"] for r in group]
            row[key] = mean(values)
            row[f"{key}_sd"] = stdev(values)
        rows.append(row)
    return rows


def dictionary_plots(trials, repeated, folder):
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in trials)]
    n = len(variants)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3*n), layout="constrained", squeeze=False)
    metrics = ("reconstruction_nmse", "teacher_nmse", "function_nmse")
    labels = ("Input reconstruction NMSE", "Frozen teacher output NMSE", "Mathematical target NMSE")
    colors = dict(zip(FAMILIES, plt.get_cmap("tab10").colors))
    for variant, panels in zip(variants, axes):
        for ax, metric, label in zip(panels, metrics, labels):
            for family in FAMILIES:
                dev = [r for r in trials if r["phase"] == "development"
                       and r["variant"] == variant and r["family"] == family]
                ax.scatter([r["l0"] for r in dev], [r[metric] for r in dev], marker="x",
                           alpha=.65, color=colors[family])
                final = [r for r in repeated if r["variant"] == variant and r["family"] == family]
                for i, r in enumerate(final):
                    ax.errorbar(r["l0"], r[metric], xerr=r["l0_sd"], yerr=r[f"{metric}_sd"],
                                fmt="o", markersize=3, color=colors[family], label=family if i == 0 else None)
            ax.set(xlabel="SELECT actual L0", ylabel=label, title=variant)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=4)
    export(fig, folder, "dictionary-fidelity")

    fig, axes = plt.subplots(n, 4, figsize=(11, 3*n), layout="constrained", sharex=True, sharey=True, squeeze=False)
    image = None
    for variant, panels in zip(variants, axes):
        for family, ax in zip(FAMILIES, panels):
            candidates = [r for r in trials if r["phase"] == "repeated"
                          and r["variant"] == variant and r["family"] == family]
            if not candidates:
                candidates = [r for r in trials if r["variant"] == variant and r["family"] == family]
            if candidates:
                sample = min(candidates, key=lambda r: (-r["k"], r["seed"], r["select_main"]))
                quality = read_json(Path(sample["artifact"]))["held_out_features"]["computational"]
                matrix = np.array(quality["select_correlation"])
                order = np.argsort(np.abs(np.array(quality["fit_correlation"])).argmax(1), kind="stable")
                image = ax.imshow(matrix[order], cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set(title=f"{variant} / {family}", xlabel="Constituent", ylabel="Feature")
    fig.suptitle("Positive constituents followed by negative constituents")
    if image is not None:
        fig.colorbar(image, ax=axes, label="SELECT Pearson correlation")
    export(fig, folder, "feature-correlations")

    fig, axes = plt.subplots(1, n, figsize=(4*n, 3.4), sharey=True, layout="constrained", squeeze=False)
    for variant, ax in zip(variants, axes[0]):
        selected = [r for r in repeated if r["variant"] == variant]
        ks = sorted({r["k"] for r in selected})
        for j, k in enumerate(ks):
            rows = [r for r in selected if r["k"] == k]
            ax.errorbar([FAMILIES.index(r["family"]) + .12 * (j - (len(ks)-1)/2) for r in rows],
                        [r["recovered_at_0_8"] for r in rows], yerr=[r["recovered_at_0_8_sd"] for r in rows],
                        fmt="o", capsize=3, label=f"K={k}")
        ax.set(title=variant, ylabel="One-to-one constituents recovered at |r| ≥ 0.8", ylim=(-.05, 1.05),
               xticks=range(len(FAMILIES)), xticklabels=FAMILIES)
        if ks:
            ax.legend()
    export(fig, folder, "feature-recovery")


def publish(raw, bundle):
    groups = read_json(raw / "teachers.json")
    trials = [row for variant in VARIANTS if (path := raw / "dictionary" / variant / "trials.json").exists()
              for row in read_json(path)]
    repeated = aggregate(trials)
    folder = bundle / "figures"
    folder.mkdir(exist_ok=True)
    teacher_plots(groups, folder)
    if trials:
        dictionary_plots(trials, repeated, folder)
    metrics = [dict(phase="teacher", sparsity=g["sparsity"], variant=r["name"], width=r["width"],
                    function_nmse=r["nmse"], mse=r["mse"], mae=r["mae"], active_mse=r["active_mse"],
                    inactive_mse=r["inactive_mse"], r2=r["r2"],
                    pair_interaction_mse=r.get("interference", {}).get("pair_interaction_mse"))
               for g in groups for r in g["teachers"]]
    metrics += [dict(phase="baseline", sparsity=g["sparsity"], variant=name, function_nmse=r["nmse"],
                     mse=r["mse"], mae=r["mae"], active_mse=r["active_mse"], inactive_mse=r["inactive_mse"],
                     r2=r["r2"]) for g in groups for name, r in g["baselines"].items()]
    metrics += [{key: value for key, value in r.items() if key not in ("recovered", "artifact")}
                | {f"recovery_at_{threshold}": value for threshold, value in r["recovered"].items()}
                for r in trials]
    metrics += [dict(phase="five_seed_summary", **r) for r in repeated]
    with (bundle / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(key for row in metrics for key in row)))
        writer.writeheader()
        writer.writerows(metrics)
    lines = ["# Absolute Value — Controlled Continuous Benchmark", "",
             "This benchmark measures vector-valued absolute-value computation and whether sparse dictionaries "
             "recover its signed factors and positive and negative ReLU constituents.", "",
             "Teachers use unweighted MSE, identity output and FIT-only updates. SELECT chooses checkpoints. "
             "TEST remains reserved. Exact standard and inverse-rotation controls verify the mathematical program.",
             "", "## Teacher and baseline fidelity", "",
             "| Latent zero probability | Condition | SELECT NMSE | Active MSE | Inactive MSE | Pair interaction MSE |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['sparsity']:g} | {r['variant']} | {r['function_nmse']:.5g} | {r['active_mse']:.5g} | "
              f"{r['inactive_mse']:.5g} | {r['pair_interaction_mse']:.5g} |"
              if r.get("pair_interaction_mse") is not None else
              f"| {r['sparsity']:g} | {r['variant']} | {r['function_nmse']:.5g} | {r['active_mse']:.5g} | "
              f"{r['inactive_mse']:.5g} | — |" for r in metrics if r["phase"] in ("teacher", "baseline")]
    lines += ["", "Pair interaction measures deviation from additivity for pairs of signed unit inputs in "
              "distinct coordinates. The exact teacher has zero interaction. Width alone cannot establish "
              "whether a compressed teacher learned to share computational features. The raw teacher results "
              "record rescaled input and output weights for inspection.", "",
              "## Dictionary pilot", "",
              f"The pilot recorded {len(trials)} trials and {len(repeated)} complete five-seed groups. "
              "Crosses show development runs. Circles and error bars show five-seed means and sample SD. "
              "SAE and output-aware SAE use the frozen teacher on reconstructed inputs. TC and joint use "
              "the learned output head. TC reconstruction uses a FIT-only input probe. "
              "Feature assignment, correlation signs and linear probes use FIT and are scored on SELECT.",
              ""]
    if repeated:
        lines += ["| Input | Objective | K | Width | Teacher NMSE | Function NMSE | One-to-one recovery at 0.8 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in repeated:
            lines.append(f"| {r['variant']} | {r['family']} | {r['k']} | {r['width']} | "
                         f"{r['teacher_nmse']:.4g} ± {r['teacher_nmse_sd']:.3g} | "
                         f"{r['function_nmse']:.4g} ± {r['function_nmse_sd']:.3g} | "
                         f"{r['recovered_at_0_8']:.3f} ± {r['recovered_at_0_8_sd']:.3f} |")
        lines.append("")
    for title, name in (("Teacher NMSE by sparsity and width", "teacher-nmse"),
                        ("Teacher predictions and exact targets", "teacher-predictions"),
                        ("Compressed teacher conditional errors", "compressed-errors"),
                        ("Dictionary fidelity versus actual activity", "dictionary-fidelity"),
                        ("Held-out feature correlations", "feature-correlations"),
                        ("Computational constituent recovery", "feature-recovery")):
        if (folder / f"{name}.pdf").exists():
            lines += [f"![{title}](figures/{name}.png)", "", f"[PDF](figures/{name}.pdf)", ""]
    lines += ["[Metrics](metrics.csv) · [Frozen configuration](config.yaml) · [Run metadata](metadata.json)", ""]
    (bundle / "SUMMARY.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("bundle", type=Path)
    arguments = parser.parse_args()
    publish(arguments.raw, arguments.bundle)
