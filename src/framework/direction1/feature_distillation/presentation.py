"""Read-only presentation of the completed, locked feature MLP study."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import yaml

STYLE = Path(__file__).resolve().parents[4] / ".agents/skills/research-figures/assets/research.mplstyle"
DATA = {"dnf": "DNF", "mnist": "MNIST", "recursive-majority": "Recursive majority"}
SITES = {"x": "Input x", "h1": "First hidden activation h1"}
METHODS = dict(
    raw="RAW",
    sae="SAE",
    tc="TC",
    joint_probs="JOINT",
    joint_logits="JOINT_logits",
    oa="Output-aware SAE",
    random="Random",
)
COLORS = dict(zip(METHODS, ["#252525", "#1976ba", "#c95a00", "#76349b", "#cb2063", "#168545", "#747b8f"]))
FAMILIES = {
    "one": "1 hidden layer",
    "linear": "Linear readout (no hidden layers)",
    "two": "2 hidden layers",
    "unequal": "2 hidden layers · unequal widths",
    "three": "3 hidden layers",
}
METRICS = {
    "accuracy": "Task accuracy (%) — higher is better",
    "rmse": "Teacher-logit RMSE — lower is better",
}
FILES = [
    "metrics.csv",
    "aggregates.csv",
    "choices.json",
    "seal.json",
    "shortlist.json",
    "source-manifest.json",
    "smallest.csv",
    "latency.csv",
    "config.yaml",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rmse(row, classes):
    if row["space"] == "probabilities":
        if row["route"] != "native" or row["method"] != "joint_probs" or row["nmse"]:
            raise ValueError("unexpected probability metric")
        return None
    v, n = float(row["V"]), float(row["nmse"])
    if row["space"] != "logits" or not (0 < v < math.inf and 0 <= n < math.inf):
        raise ValueError("invalid logit statistics")
    return math.sqrt(n * v / classes)


def family(shape):
    if len(set(shape)) > 1:
        if len(shape) != 2:
            raise ValueError(shape)
        return "unequal"
    return ["linear", "one", "two", "three"][len(shape)]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def derive(source, dest):
    cfg = yaml.safe_load((source / "config.yaml").read_text())
    if sha(source / "choices.json") != json.loads((source / "seal.json").read_text())["choices"]:
        raise ValueError("modified choices")
    groups = defaultdict(list)
    rows = read_csv(source / "metrics.csv")

    def key(r):
        return tuple(r[k] for k in ("dataset", "site", "method", "route", "shape", "split"))

    for r in rows:
        r["classes"] = cfg["shapes"][r["dataset"]][-1]
        r["rmse"] = rmse(r, r["classes"])
        groups[key(r)].append(r)
    ag = read_csv(source / "aggregates.csv")
    for a in ag:
        g = groups.pop(key(a))
        if sorted(int(r["replica"]) for r in g) != [1, 2, 3, 4, 5]:
            raise ValueError("incomplete pairing")
        for k, op in (("accuracy", mean), ("accuracy_sd", stdev)):
            if float(a[k]) != op(float(r["accuracy"]) for r in g):
                raise ValueError("accuracy changed")
        values = [r["rmse"] for r in g]
        a["rmse"], a["rmse_sd"] = (
            (None, None) if all(v is None for v in values) else (mean(values), stdev(values))
        )
    if groups:
        raise ValueError("missing aggregates")
    write(dest / "metrics.csv", rows)
    write(dest / "aggregates.csv", ag)
    return {
        (r["dataset"], r["site"], r["method"], r["route"], tuple(json.loads(r["shape"] or "[]"))): r
        for r in ag
        if r["split"] == "test"
    }


def points(records, dataset, kind, site):
    return {
        (m, w): a
        for (d, s, m, route, w), a in records.items()
        if (d, s, route) == (dataset, site, "student") and family(w) == kind
    }


def draw(records, dataset, kind, metric, path):
    panels = {s: points(records, dataset, kind, s) for s in SITES}
    panels = {s: p for s, p in panels.items() if p}
    methods = [m for m in METHODS if any(k == m for p in panels.values() for k, w in p)]
    fig, axes = plt.subplots(1, len(panels), figsize=(16 if len(panels) == 2 else 10, 7), squeeze=False)
    fig.subplots_adjust(
        left=0.095 if len(panels) == 2 else 0.15, right=0.975, bottom=0.31, top=0.82, wspace=0.19
    )
    fig.suptitle(f"{DATA[dataset]}   /   {FAMILIES[kind]}", fontsize=21, y=0.97, color="#33475b")
    acc = metric == "accuracy"
    factor = 100 if acc else 1
    for ax, (site, p) in zip(axes.flat, panels.items()):
        linear = kind == "linear"
        ticks = list(METHODS) if linear else sorted({w for _, w in p})
        labels = [
            str(i + 1) if linear else str(list(w)) if kind == "unequal" else str(w[0])
            for i, w in enumerate(ticks)
        ]
        ax.set_xticks(range(len(ticks)), labels)
        ax.set_xlim(-0.55, len(ticks) - 0.45)
        ax.set_xlabel(
            (
                "Feature method"
                if linear
                else "Hidden widths of G" if kind == "unequal" else "Hidden width of G"
            ),
            fontsize=22,
            labelpad=5,
        )
        ax.set_title(SITES[site], fontsize=24, pad=11, weight="bold")
        ax.tick_params(labelsize=18, length=0, pad=6)
        ax.grid(axis="y", color="#dfe5eb", lw=1, alpha=.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b0bbc6")
        bounds = []
        for mi, m in enumerate(methods):
            xy = []
            for (method, w), r in sorted(p.items()):
                if m != method:
                    continue
                x = ticks.index(m if linear else w)
                if not linear:
                    x += (mi - (len(methods) - 1) / 2) * min(0.12, 0.72 / len(methods))
                y = factor * float(r[metric])
                sd = factor * float(r[metric + "_sd"])
                bounds.extend([y - sd, y + sd])
                xy.append((x, y, sd))
            if xy:
                x, y, sd = zip(*xy)
                if kind not in ("linear", "unequal"):
                    ax.plot(x, y, lw=2.2, color=COLORS[m], alpha=0.75, zorder=1.6)
                ax.errorbar(
                    x,
                    y,
                    yerr=sd,
                    fmt="o",
                    ls="none",
                    color=COLORS[m],
                    ms=9,
                    mec="white",
                    mew=1,
                    lw=2.2,
                    elinewidth=2,
                    capsize=4,
                )
        lo, hi = min(bounds), max(bounds)
        if acc:
            ref = float(records[dataset, site, "raw", "teacher", ()]["accuracy"]) * 100
            span = max(hi, ref) - min(lo, ref)
            pad = max(0.12, span * 0.1)
            ax.set_ylim(min(lo, ref) - pad, max(hi, ref) + pad * 2.15)
            ax.axhline(ref, ls="--", color="#354150", lw=2, zorder=1)
            ax.annotate(
                f"Teacher {ref:g}%",
                (0.98, max(hi, ref)),
                xycoords=("axes fraction", "data"),
                textcoords="offset points",
                xytext=(0, 7),
                ha="right",
                fontsize=16,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )
        else:
            ax.set_ylim(min(0, lo) - 0.04 * hi, 1.1 * hi if hi else 1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis="y", useOffset=False)
    fig.supylabel(METRICS[metric], fontsize=22, x=0.022 if len(panels) == 1 else 0.012, y=0.51)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=11,
            color=COLORS[m],
            label=(f"{i+1}  " if kind == "linear" else "") + METHODS[m],
        )
        for i, m in enumerate(methods)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4 if len(panels) == 2 else 3,
        fontsize=18,
        frameon=False,
        columnspacing=1.1,
        handlelength=0.9,
        handletextpad=0.35,
    )
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def score(a, metric):
    if not a or a[metric] is None:
        return "N/A"
    scale = 100 if metric == "accuracy" else 1
    fmt = ".3f" if metric == "accuracy" else ".4g"
    return " ± ".join(format(scale * float(a[metric + k]), fmt) for k in ("", "_sd"))


def caption(a):
    return score(a, "accuracy") + " / " + score(a, "rmse") if a else "N/A"


def narrative(records):
    def student(d, s, m, *w):
        return records[d, s, m, "student", w]

    def acc(*args):
        return score(student(*args), "accuracy") + "%"

    d, n, t = DATA
    return f"""## What these plots show

- **Linear readouts.** On DNF input x, JOINT_logits reaches {acc(d,'x','joint_logits')} and RAW reaches {acc(d,'x','raw')}. On MNIST input x, TC reaches {acc(n,'x','tc')} and RAW reaches {acc(n,'x','raw')}.
- **Hidden capacity.** On MNIST input x, RAW with one hidden layer of width 128 reaches {acc(n,'x','raw',128)}. More capacity does not consistently help. At h1, TC goes from {acc(n,'h1','tc')} with a linear readout to {acc(n,'h1','tc',64)} at width 64, with large variation across replicas. These scores alone do not identify the cause.
- **Accuracy and score error.** At recursive majority h1, JOINT and JOINT_logits linear readouts both reach {acc(t,'h1','joint_logits')}. Their RMSEs are {score(student(t,'h1','joint_probs'),'rmse')} and {score(student(t,'h1','joint_logits'),'rmse')}, respectively. Correct classifications can conceal different score errors."""


def tables(records, winners):
    checks, picks, details, costs = [], [], [], []
    for d, dataset in DATA.items():
        for s, site in SITES.items():
            title = f"### {dataset} · {site}"
            checks.extend(
                [
                    "",
                    title,
                    "",
                    "Original teacher remainder · " + caption(records[d, s, "raw", "suffix", ()]),
                    "",
                    "| Feature method | Existing output decoder | Reconstruction + teacher remainder |",
                    "|---|---|---|",
                ]
            )
            header = [
                "",
                title,
                "",
                "| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |",
                "|---|---|---:|---:|---:|",
            ]
            picks.extend(header)
            details.extend(header)
            costs.extend(
                [
                    "",
                    title,
                    "",
                    "| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |",
                    "|---|---|---:|---:|---:|---:|",
                ]
            )
            for m, name in METHODS.items():
                native, recon = [
                    caption(records.get((d, s, m, r, ()))) for r in ("native", "reconstruction")
                ]
                checks.append(f"| {name} | {native} | {recon} |")
                pick = winners[f"{d}-{s}-{m}"].get("behavior_smallest")
                if not pick:
                    picks.append(f"| {name} | Unmet | — | — | — |")
                elif (
                    pick["split"] != "validation"
                    or (d, s, m, "student", tuple(pick["shape"])) not in records
                ):
                    raise ValueError("missing locked student")
                for (ds, st, method, route, w), a in sorted(records.items()):
                    if (ds, st, method, route) != (d, s, m, "student"):
                        continue
                    width = str(list(w)) if w else "Linear readout (no hidden layers)"
                    line = f"| {name} | {width} | {int(a['g_params']):,} | {score(a,'accuracy')} | {score(a,'rmse')} |"
                    details.append(line)
                    if pick and list(w) == pick["shape"]:
                        picks.append(line)
                    costs.append(
                        f"| {name} | {width} | {a['prefix_macs']} | {a['e_macs']} | {a['g_macs']} | {a['total_macs']} |"
                    )
    return checks, picks, details, costs


def report(source, dest):
    records = derive(source, dest)
    winners = json.loads((source / "choices.json").read_text())["winners"]
    checks, picks, details, costs = tables(records, winners)
    figures = dest / "figures"
    figures.mkdir()
    lines = [
        """How much G is needed to predict accurately from each feature set?

Exploratory TEST results on previously assessed examples. Points show mean ± sample SD across five paired replicas. Dictionary and nonlinear student seeds vary across replicas. DNF and MNIST each share one teacher, so repeated deterministic RAW linear fits are dependent. Recursive majority varies the four-layer teacher by replica. Random had a smaller search budget. DNF reused dictionary SELECT for validation.

RAW passes the site directly to G. The sparse autoencoder (SAE) reconstructs the site. Output-aware SAE adds a penalty for output error after reconstruction. The transcoder (TC) predicts final logits. During dictionary training JOINT reconstructs and predicts probabilities, while JOINT_logits reconstructs and predicts logits. All newly fitted students predict the full teacher logits, the scores before softmax.

**Linear readout (no hidden layers)** means G(z) = Az + b fitted for this experiment, independently of the dictionary’s existing decoder. The frozen encoder can still be nonlinear. Input x is the original input and h1 is the first activation after ReLU. Only fitted students appear in the plots. The dashed reference gives teacher task accuracy.

Widths are evenly spaced categories. Points are offset by method for visibility. Lines guide the eye between evaluated widths only. Methods had different development shortlists. Gaps indicate unevaluated settings. Equal widths can have different G parameter counts because the input dimensions differ. Width alone cannot establish efficiency. Error bars retain the full numerical intervals, even where they extend beyond 0–100% or below zero.""",
        "",
    ]
    for metric in METRICS:
        lines += ["## Accuracy" if metric == "accuracy" else "## Teacher-logit RMSE", ""]
        if metric == "rmse":
            lines += [
                "Lower is better. Compare within a dataset and site because teacher scales differ. For each replica we recover raw logit error as √(NMSE × summed FIT logit variance / output dimension), then average the five roots. The original NMSE thresholds remain unchanged.",
                "",
            ]
        for d, dataset in DATA.items():
            links = []
            for kind, label in FAMILIES.items():
                if not any(points(records, d, kind, s) for s in SITES):
                    continue
                stem = f"{d}-{kind}-{metric}"
                with plt.style.context([str(STYLE), {"savefig.bbox": None, "axes.grid": False}]):
                    draw(records, d, kind, metric, figures / stem)
                label += " (Input x only)" if not points(records, d, kind, "h1") else ""
                links.append(f"[{label}]({stem}.png)")
            lines += [
                f"### {dataset}",
                "",
                " · ".join(links[1:]),
                "",
                "!" + links[0],
                "",
                "!" + links[1],
                "",
            ]
        if metric == "accuracy":
            lines.extend([narrative(records), ""])
    lines += [
        "## Dictionary checks",
        "",
        "Each entry shows TEST accuracy (%) / raw logit RMSE. N/A marks an unavailable or incompatible measurement. The existing output decoder reads frozen features directly. JOINT’s probability scores support classification only. The original teacher remainder applies the unchanged suffix to the original activation, including the entire teacher at x. Reconstruction + teacher remainder decodes features back to an activation before applying that suffix.",
        *checks,
        "",
        "## Smallest validation-qualified G",
        "",
        "Across all shortlisted architectures, the smallest G by parameter count with mean validation accuracy at most 0.5 percentage points below teacher accuracy and agreement ≥ 99%. Unmet means no tested model met both criteria. Choices were locked before TEST.",
        *picks,
        "",
        "## Supporting results",
        "",
        "Three hidden layers were evaluated only on recursive majority at Input x. All unequal-width comparisons use the exact ordered pair.",
        "",
    ]
    for d, dataset in DATA.items():
        lines += [
            dataset
            + " · "
            + " · ".join(
                f"[{FAMILIES[k]} {metric}]({d}-{k}-{metric}.png)"
                for k in ("two", "unequal", "three")
                for metric in METRICS
                if (figures / f"{d}-{k}-{metric}.png").exists()
            ),
            "",
        ]
    lines += [
        "<details><summary>Every evaluated student and its G parameter count</summary>",
        *details,
        "",
        "</details>",
        "",
        "<details><summary>Efficiency details</summary>",
        "",
        "Dense multiply-accumulates per example. The h1 prefix retains the first teacher layer. Qualified batch 1 and 256 latency measurements are in the ORCD report.",
        *costs,
        "",
        "</details>",
        "",
    ]
    body = "\n".join(lines)
    (dest / "gallery.md").write_text(body)
    summary = (
        body.replace("](dnf-", "](figures/dnf-")
        .replace("](mnist-", "](figures/mnist-")
        .replace("](recursive-majority-", "](figures/recursive-majority-")
    )
    import shutil

    for name in (
        "latency.csv",
        "smallest.csv",
        "seal.json",
        "choices.json",
        "shortlist.json",
        "source-manifest.json",
    ):
        shutil.copyfile(source / name, dest / name)
    provenance = dict(
        source=source.name,
        training_commit=json.loads((source / "metadata.json").read_text())["git_commit"],
        hashes={f: sha(source / f) for f in FILES},
    )
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2))
    summary += f"\nSource run `{source.name}` · [Provenance](provenance.json) · [Latency](latency.csv) · [All selection rules](smallest.csv) · [Replica metrics](metrics.csv) · [Aggregates](aggregates.csv)\n\n"
    summary += " · ".join(f"[{p.stem} PDF](figures/{p.name})" for p in sorted(figures.glob("*.pdf")))
    (dest / "SUMMARY.md").write_text("# Frozen features and small MLPs\n\n" + summary + "\n")
