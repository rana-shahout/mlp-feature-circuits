"""Read-only presentation of the completed, locked feature MLP study."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import shutil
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


def points(records, dataset, site, ancillary):
    """Only TEST students at this site, retaining sparse coverage."""
    return {
        (m, w): a
        for (d, s, m, route, w), a in records.items()
        if (d, s, route) == (dataset, site, "student") and (d, s, m, w) not in ancillary
    }


def layout(shapes):
    """Give long tuples more label room without encoding numerical distance."""
    positions, groups = {}, {}
    cursor = 0
    for w in sorted(set(shapes), key=lambda w: (len(w), w)):
        depth = len(w)
        width = (1.25, 1, 1.38, 1.6)[depth]
        positions[w] = cursor + width / 2
        groups.setdefault(depth, [cursor, cursor])[1] = cursor + width
        cursor += width
    return positions, groups


def tick(w):
    if not w:
        return "Linear"
    if len(w) == 1:
        return str(w[0])
    if len(w) == 3 or sum(len(str(i)) for i in w) > 5:
        return "[" + ",".join(map(str, w[:-1])) + ",\n" + str(w[-1]) + "]"
    return "[" + ",".join(map(str, w)) + "]"


def overview(panel, dataset, site, teacher):
    pos, groups = layout(w for m, w in panel)
    end = max(b for a, b in groups.values())
    width = max(15.5, end * 1.08 + 1.6)
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(width, 10.6))
    fig.subplots_adjust(left=1.16 / width, right=1 - 0.26 / width, top=0.80, bottom=0.174, hspace=0.19)
    location = "input x" if site == "x" else "first hidden activation h1"
    fig.suptitle(f"{DATA[dataset]} — features from {location}", fontsize=26, weight="bold", y=0.986)
    handles = [
        Line2D([], [], marker="o", ms=11, color=COLORS[m], ls="", label=name)
        for m, name in METHODS.items()
        if any(key == m for key, w in panel)
    ]
    handles.append(Line2D([], [], ls="--", lw=2, color="#233040", label=f"Teacher {teacher:g}%"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.936),
        ncol=len(handles),
        columnspacing=1,
        handlelength=0.8,
        handletextpad=0.35,
        borderaxespad=0,
    )
    bottom.set_xticks(list(pos.values()), [tick(w) for w in pos])
    bottom.set_xlim(0, end)
    bottom.set_xlabel("G architecture (hidden-layer widths)", labelpad=12)
    top.tick_params(axis="x", bottom=False)
    for depth, (left, right) in groups.items():
        top.text(
            (left + right) / 2,
            1.095,
            ["Linear", "1 hidden layer", "2 hidden layers", "3 hidden layers"][depth],
            ha="center",
            va="bottom",
            transform=top.get_xaxis_transform(),
            fontsize=18,
            weight="bold",
            color="#425366",
        )
        for ax in (top, bottom):
            if left:
                ax.axvline(left, color="#b0bbc6", lw=1.2, zorder=0)
            if depth % 2 == 0:
                ax.axvspan(left, right, color="#f3f6fa", zorder=-1)
    top.axhline(teacher, ls="--", lw=2, color="#233040", zorder=1.6)
    for ax, metric, scale in [(top, "accuracy", 100), (bottom, "rmse", 1)]:
        ax.set_ylabel("Task accuracy (%) ↑" if ax is top else "Teacher-logit RMSE ↓")
        ax.tick_params(length=0, pad=7)
        ax.spines[["bottom", "left"]].set_visible(False)
        ax.grid(axis="y", color="#c3ced9", alpha=0.6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        low, high = (teacher, 100) if ax is top else (0, 0)
        for i, m in enumerate(METHODS):
            color = COLORS[m]
            line = []
            for w, x in pos.items():
                r = panel.get((m, w))
                if r is None:
                    continue
                x += (i - 3) * 0.12
                y = scale * float(r[metric])
                sd = scale * float(r[metric + "_sd"])
                lo = max(0, y - sd)
                hi = min(100, y + sd) if ax is top else y + sd
                low, high = min(low, lo), max(high, hi)
                if len(w) == 1:
                    line.append((x, y))
                ax.errorbar(
                    x,
                    y,
                    yerr=[[y - lo], [hi - y]],
                    fmt="o",
                    ms=8.4,
                    mew=0.75,
                    mec="white",
                    color=color,
                    elinewidth=1.35,
                    capsize=2.6,
                    clip_on=False,
                    zorder=3,
                )
                for clipped, limit, offset, marker in [
                    (y + sd > hi, hi, 8, "▲"),
                    (y - sd < lo, lo, -8, "▼"),
                ]:
                    if clipped:
                        ax.annotate(
                            marker,
                            (x, limit),
                            xytext=(0, offset),
                            textcoords="offset points",
                            ha="center",
                            va="center",
                            color=color,
                            fontsize=9,
                            annotation_clip=False,
                        )
            if len(line) > 1:
                ax.plot(*zip(*line), color=color, lw=2, alpha=0.7, zorder=1.7)
        if ax is top:
            floor = max(0, low - max(1, (100 - low) * 0.09))
            step = next(k for k in (1, 2, 5, 10, 20, 25) if (100 - floor) <= 5 * k)
            ax.set_yticks(range(100, int(floor) - 1, -step))
            ax.set_ylim(floor, 100)
        else:
            ax.set_ylim(0, high * 1.06 if high else 1)
    bottom.tick_params(axis="x", pad=17)
    return fig


def score(a, metric):
    if not a or a[metric] is None:
        return "N/A"
    scale = 100 if metric == "accuracy" else 1
    fmt = ".3f" if metric == "accuracy" else ".4g"
    return " ± ".join(format(scale * float(a[metric + k]), fmt) for k in ("", "_sd"))


def caption(a):
    return score(a, "accuracy") + " / " + score(a, "rmse") if a else "N/A"


def observations(records, winners, d):
    """Describe pre-specified contrasts, never rank TEST configurations."""
    first, second = {
        "dnf": ("tc", "joint_logits"),
        "mnist": ("raw", "oa"),
        "recursive-majority": ("tc", "raw"),
    }[d]

    def chosen(m):
        pick = winners[f"{d}-x-{m}"].get("behavior_smallest")
        if not pick:
            return f"{METHODS[m]} unmet", None
        w = tuple(pick["shape"])
        return f"{METHODS[m]} {list(w) if w else 'Linear'}", records[d, "x", m, "student", w]

    a, ra = chosen(first)
    b, rb = chosen(second)
    if not ra or not rb:
        return [
            f"- Locked behavior choices · {a} and {b}.",
            "- See the numerical details for the available accuracy and RMSE measurements.",
        ]

    def pair(r):
        return f"{100*float(r['accuracy']):.3f}% accuracy and {r['rmse']:.3g} RMSE"

    return [
        f"- By G parameter count, **{a}** and **{b}** were the smallest tested students to qualify for their respective methods.",
        f"- {a} reached {pair(ra)}. {b} reached {pair(rb)}. "
        + (
            "Higher accuracy came with higher logit error."
            if (float(ra["accuracy"]) - float(rb["accuracy"])) * (ra["rmse"] - rb["rmse"]) > 0
            else "Accuracy was nearly identical, while logit error differed."
        ),
    ]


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
    cfg = yaml.safe_load((source / "config.yaml").read_text())
    plan = json.loads((source / "shortlist.json").read_text())
    # Exclude only explicit budget controls outside the shared development grid.
    ancillary = {
        (r["dataset"], r["site"], "raw", (r["raw_width"],))
        for r in plan["budgets"]
        if [r["raw_width"]] not in cfg["grid"]
    }
    lines = [
        "The top panel shows task accuracy (higher is better). The bottom shows teacher-logit RMSE (zero is ideal). "
        "Each dot is one fitted student G, averaged over five paired replicas on previously assessed TEST data. These results are exploratory.",
        "",
        "**Linear** means a fresh G(z) = Az + b with no hidden layer. The frozen encoder can still be nonlinear. "
        "A single number is one hidden width. Brackets give successive widths. Spacing is categorical and carries no compute scale. "
        "Lines connect only evaluated one-hidden-layer points within each method.",
        "",
        "Thin bars show one sample SD. Triangles mark intervals truncated at 0 or 100% accuracy or zero RMSE. The tables retain the unclipped means and SDs. "
        "The dashed line shows teacher accuracy. Behavior qualification uses locked validation means, requiring ≥99% agreement and accuracy no more than 0.5 percentage points below the teacher.",
        "",
        "## Main results · Input x",
        "",
    ]
    for s in SITES:
        if s == "h1":
            lines += [
                "## Secondary results: h1",
                "",
                "<details><summary>Show first hidden activation results</summary>",
                "",
            ]
        for d, dataset in DATA.items():
            panel = points(records, d, s, ancillary)
            stem = f"{d}-{s}"
            teacher = 100 * float(records[d, s, "raw", "teacher", ()]["accuracy"])
            with plt.style.context([str(STYLE), {"savefig.bbox": None, "axes.grid": False}]):
                fig = overview(panel, d, s, teacher)
                for ext in ("png", "pdf"):
                    fig.savefig(figures / f"{stem}.{ext}", dpi=300)
                plt.close(fig)
            depth = len(cfg["shapes"][d]) - 1
            lines += [
                f"### {dataset} · {depth}-layer teacher",
                "",
                f"![{dataset} — {SITES[s]} accuracy and teacher-logit RMSE]({stem}.png)",
                "",
            ]
            if s == "x":
                lines.extend(observations(records, winners, d))
                if d == "recursive-majority" and not any(m == "sae" and len(w) == 1 for m, w in panel):
                    lines += [
                        "",
                        "SAE was evaluated with a linear readout and deeper students only. No one-hidden-layer SAE points were measured here.",
                    ]
                lines.append("")
    lines += [
        "</details>",
        "",
        "## Supporting details",
        "",
        "<details><summary>Methods, coverage and metric definitions</summary>",
        "",
        "RAW uses the site directly. SAE reconstructs it. Output-aware SAE also penalizes teacher output error after reconstruction. TC predicts final teacher logits. "
        "JOINT and JOINT_logits both reconstruct the site. During dictionary training JOINT predicts teacher probabilities and JOINT_logits predicts logits. Every fresh G targets the original logits, the scores before softmax.",
        "",
        "Development shortlists differ by method. Random had a smaller budget. DNF and MNIST each share one teacher, so repeated deterministic RAW linear fits are dependent. "
        "Dictionary and nonlinear student seeds vary. Recursive majority also varies the teacher. DNF reused dictionary SELECT for validation. "
        "RMSE is computed per replica as √(NMSE × summed FIT logit variance / output dimension), then averaged. Compare within a dataset and site.",
        "",
        f"Only the {len(ancillary)} extra cost-matched RAW configurations are omitted from the plots. They remain in the full table. Width alone cannot establish compression because input dimensions and encoder costs vary.",
        "",
        *[
            f"- {DATA[d]} · {SITES[s]} · RAW widths "
            + ", ".join(map(str, sorted(w[0] for ds, st, m, w in ancillary if (ds, st) == (d, s))))
            for d in DATA
            for s in SITES
        ],
        "",
        "</details>",
        "",
    ]
    for title, rows in [
        ("Smallest behavior-qualified G by parameter count across all tested architectures", picks),
        ("All evaluated students · TEST means ± sample SD", details),
        (
            "Dictionary checks · accuracy (%) / logit RMSE",
            [
                "",
                "The existing output decoder reads the frozen code. Probability predictions have no logit RMSE. The original teacher remainder applies the suffix to the original site, including the whole teacher at x. Reconstruction decodes the activation before applying that suffix. N/A marks unavailable measurements.",
                *checks,
            ],
        ),
        ("Efficiency · dense multiply-accumulates per example", costs),
    ]:
        lines += [f"<details><summary>{title}</summary>", *rows, "", "</details>", ""]
    body = "\n".join(lines)
    (dest / "gallery.md").write_text(body)
    summary = (
        body.replace("](dnf-", "](figures/dnf-")
        .replace("](mnist-", "](figures/mnist-")
        .replace("](recursive-majority-", "](figures/recursive-majority-")
    )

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
