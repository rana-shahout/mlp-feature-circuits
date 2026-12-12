"""Publish exactly three held-out figures and paired seed comparisons."""

import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import yaml

from ...direction1.artifacts import atomic, digest, read_json, save_json
from .protocol import VARIANTS, auxiliary_readouts, families, levels, require_identity
from .run import lock_identity, validate_records

METRICS = (
    ("interpretability", "01-interpretability", "Mean held-out clause correlation"),
    ("accuracy", "02-accuracy", "DNF test accuracy (%)"),
    ("faithfulness", "03-faithfulness", "Intervention response score F"),
)
STYLE = {
    "joint": ("#2454a3", "o"), "joint_post": ("#2454a3", "o"),
    "joint_pre": ("#743b88", "^"), "joint_three": ("#087578", "D"),
    "sae": ("#a64216", "s"), "tc": ("#487652", None),
}


def stats(values):
    return np.mean(values), np.std(values, ddof=1) if len(values) > 1 else np.nan


def draw(scores, plan, folder, key, filename, title):
    records = scores["records"]
    fig, ax = plt.subplots(figsize=(7.3, 4.5), layout="constrained")
    for family in families(plan):
        color, marker = STYLE[family]
        label = plan["targets"][family]["label"]
        means, spreads, positions, counts = [], [], [], []
        for percent in levels(plan, family):
            group = [r for r in records if r["family"] == family and r["percent"] == percent
                     and r.get(key) is not None]
            values = [r[key] for r in group]
            avg, sd = stats(values) if values else (np.nan, np.nan)
            counts.append(len(values))
            means.append(avg)
            spreads.append(sd)
            if group and family != "tc":
                x = {100 * r["certified"] / r["total"] for r in group}
                if len(x) != 1:
                    raise ValueError("Unmatched certified sparsity within endpoint")
                positions.append(x.pop())
            else:
                positions.append(percent)
        if family == "tc":
            if counts[0]:
                label = "TC — no C" + (f" (n={counts[0]})" if counts[0] != len(plan["seeds"]) else "")
                ax.axhline(means[0], color=color, linestyle="--", label=label)
                if counts[0] > 1:
                    ax.axhspan(means[0] - spreads[0], means[0] + spreads[0], color=color, alpha=.14)
            else:
                ax.plot([], [], "--", color=color, label="TC — no C (n=0)")
            continue
        ax.plot(positions, means, color=color, marker=marker, label=label)
        visible = np.isfinite(spreads)
        ax.errorbar(np.asarray(positions)[visible], np.asarray(means)[visible],
                    yerr=np.asarray(spreads)[visible], color=color, fmt="none", capsize=3)
        for x, y, n in zip(positions, means, counts):
            if 0 < n < len(plan["seeds"]):
                ax.annotate(f"n={n}", (x, y), xytext=(3, 6), textcoords="offset points", color=color)
        missing = [str(p) for p, n in zip(plan["percentages"], counts) if n == 0]
        if missing:
            ax.plot([], [], " ", label=f"{label} n=0 at {', '.join(missing)}%")
    if key == "accuracy":
        ax.axhline(scores["teacher_accuracy"], color="#222222", lw=.8, label="Frozen teacher")
    matrix = "C_ind" if plan["protocol"] == VARIANTS else "C"
    ax.set(xlabel=f"Certified {matrix} entries constrained to zero (%)", ylabel=title,
           xticks=plan["percentages"])
    ax.margins(x=.05, y=.13)
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), frameon=False, ncols=2)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{filename}.{suffix}", dpi=300)
    plt.close(fig)


def comparison(a, b, metrics=METRICS):
    fields = []
    for metric, _, _ in metrics:
        seeds = a.keys() & b.keys()
        diffs = [a[s][metric] - b[s][metric] for s in sorted(seeds)
                 if a[s].get(metric) is not None and b[s].get(metric) is not None]
        if not diffs:
            fields.append("— (n=0)")
            continue
        mean, sd = stats(diffs)
        spread = f" ± {sd:.4g}" if len(diffs) > 1 else ""
        fields.append(f"{mean:+.4g}{spread} (n={len(diffs)})")
    return " | ".join(fields)


def summary(scores, plan):
    records = scores["records"]
    rows = {}
    for r in records:
        rows.setdefault((r["family"], r["percent"]), {})[r["seed"]] = r
    lines = [
        "# Exact first-layer C zeros in signed-DNF dictionaries",
        "",
        "One frozen 64 → 256 ReLU → 2 teacher supplies all targets and its original output layer scores every replacement.",
        f"Protocol `{plan['protocol']}`.",
        "",
        "JOINT_post fits input reconstruction and a 256-dimensional affine auxiliary head on the teacher's layer-one post-ReLU response. "
        "Its deployed hidden prediction uses only the input decoder composed with the frozen first affine and ReLU. "
        "SAE fits the input alone and deploys the same composition. TC fits the teacher's post-ReLU hidden response directly.",
        "",
        "The FIT-only Gauss–Newton support search uses balanced atom quotas and retains the frozen teacher's two-logit term. "
        "Each continuation starts from its own shared warm parent for that seed and family and resets Adam. "
        "Rank uses float64, with SVD singular values above the leading value × 1e−10. "
        "Training losses and support scores use fixed FIT population variances averaged over target coordinates.",
        "",
        f"The historical corrected DNF TEST split contains {scores['test_rows']:,} examples and was used in prior studies. "
        "All deployment hashes and SELECT feature matches were locked before this campaign opened it.",
        f"Faithfulness pools {scores['pair_count']:,} clause-changing pairs and the same number of irrelevant-bit controls. "
        "Its denominator is total squared teacher post-ReLU response across both groups.",
        "Clause correlation averages over the 12 signed clauses with feature IDs and signs fixed on SELECT. "
        "Features can encode literals, so low clause recovery alone leaves their other roles unresolved. "
        "Accuracy averages over TEST rows. The response score measures agreement under these perturbations on this teacher.",
        "",
        "Figures show mean ± sample SD across dictionary seeds. The TC band is based on one checkpoint per seed.",
        "",
        "| Paired comparison | Clause correlation | Accuracy (pp) | Response score F |",
        "| --- | ---: | ---: | ---: |",
    ]
    variants = plan["protocol"] == VARIANTS
    if variants:
        lines[5] = (
            "JOINT_pre predicts the signed preactivations and JOINT_post predicts the post-ReLU response. "
            "JOINT_three predicts both in parallel, with half weight per prediction loss. "
            "All three also reconstruct the input. The primary JOINT and SAE readout composes the input decoder "
            "with the frozen first affine and ReLU. TC predicts the hidden response directly."
        )
    for family in families(plan):
        if family == "tc":
            continue
        label = plan["targets"][family]["label"]
        for percent in plan["percentages"][1:]:
            lines.append(f"| {label} {percent}% − dense {label} | "
                         f"{comparison(rows[family, percent], rows[family, 0])} |")
    for percent in plan["percentages"]:
        if variants:
            for family in families(plan):
                if family == "joint_post":
                    continue
                p = None if family == "tc" else percent
                label = plan["targets"][family]["label"]
                lines.append(f"| {label} {'' if p is None else f'{p}% '}− JOINT_post {percent}% | "
                             f"{comparison(rows[family, p], rows['joint_post', percent])} |")
        else:
            for family, label, p in (("sae", f"SAE {percent}%", percent), ("tc", "TC", None)):
                lines.append(f"| JOINT_post {percent}% − {label} | "
                             f"{comparison(rows['joint', percent], rows[family, p])} |")
    if variants:
        lines.extend(["", "## Dense readouts on the same features", "",
                      "The independently fitted pre and post decoders use the dense endpoint's frozen encoder. "
                      "Clause recovery is shared by all readouts of that encoder.",
                      "", "| Learned readout minus induced readout | Accuracy (pp) | Response score F |",
                      "| --- | ---: | ---: |"])
        secondary = {}
        for record in scores["secondary"]:
            secondary.setdefault((record["family"], record["readout"]), {})[record["seed"]] = record
        for family in families(plan):
            for name in auxiliary_readouts(plan, family, 0):
                label = plan["targets"][family]["label"]
                lines.append(f"| {label} learned {name} − induced | "
                             f"{comparison(secondary.get((family, f'learned_{name}'), {}), rows[family, 0], METRICS[1:])} |")
    lines.extend(["", "Each table cell gives the mean paired seed difference ± sample SD and the number of usable seed pairs. "
                  "A positive difference favors the first method on that metric. Every predeclared endpoint is reported."])
    for key, filename, title in METRICS:
        lines.extend(["", f"![{title}](figures/{filename}.png)", "", f"[Vector PDF](figures/{filename}.pdf)"])
    return "\n".join(lines) + "\n"


def metric_records(scores, plan):
    records = scores["records"]
    secondary = scores.get("secondary", [])
    expected = {(r["family"], r["seed"], f"learned_{name}") for r in records if r["status"] == "fitted"
                for name in auxiliary_readouts(plan, r["family"], r["percent"])}
    actual = {(r["family"], r["seed"], r["readout"]) for r in secondary if r["percent"] == 0}
    if expected != actual or len(actual) != len(secondary):
        raise ValueError("Unexpected secondary readout inventory")
    return records + secondary


def main():
    raw = Path(sys.argv[1])
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    scores = read_json(raw / "scores.json")
    if scores["lock_sha256"] != digest(raw / "test-lock.json"):
        raise ValueError("Report does not match frozen evaluation")
    records = scores["records"]
    identity = lock_identity(raw, plan)
    require_identity(scores, identity, "Evaluation")
    require_identity(read_json(raw / "test-lock.json"), identity, "TEST lock")
    validate_records(records, plan, identity["config"])
    bundle = Path(read_json(raw / "registration.json")["bundle"])
    figures = bundle / "figures"
    figures.mkdir(exist_ok=True)
    columns = ["family", "label", "prediction_target", "readout", "protocol", "seed", "percent", "status",
               "requested", "achieved", "certified", "total",
               "accidental_literal", "accidental_near", "interpretability", "accuracy", "faithfulness",
               "teacher_agreement", "energy", "error"]
    with (bundle / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metric_records(scores, plan))
        writer.writerow(dict(family="teacher", status="reference", accuracy=scores["teacher_accuracy"]))
    for key, filename, title in METRICS:
        if any(r.get(key) is not None for r in records):
            draw(scores, plan, figures, key, filename, title)
    atomic(bundle / "SUMMARY.md", lambda file: file.write_text(summary(scores, plan)))
    save_json(raw / "report-ready.json", dict(summary=str(bundle / "SUMMARY.md")))


if __name__ == "__main__":
    main()
