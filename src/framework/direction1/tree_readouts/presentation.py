"""Read-only presentation of validation-locked tree readouts, with replica-first errors."""

import ast
import csv
import json
from concurrent.futures import ThreadPoolExecutor
import math
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import yaml

from ..artifacts import digest, read_json
from ..cart.report import write_csv
from ..cart.site_sources import require

STYLE = Path(__file__).resolve().parents[4] / ".agents/skills/research-figures/assets/research.mplstyle"
AV = "absolute-value"
DATA = {
    "dnf": "DNF",
    "mnist": "MNIST",
    "recursive-majority": "Majority T2",
    "majority-t4": "Majority T4",
    AV: "Absolute value",
}
SITES = {"x": "Input x", "h1": "First hidden activation h1"}
ROWS = {
    "cart": "CART",
    "forest": "Random forest",
    "extra": "Extra Trees",
    "coordinate": "Separate tree per output",
    "ridge": "Linear readout (ridge)",
}
FEATURES = dict(
    raw="RAW",
    sae="SAE",
    tc="TC",
    oa="Output-aware SAE",
    joint_probs="JOINT",
    joint_logits="JOINT_logits",
    joint_vector="JOINT",
)
SUPPORT = dict(
    gap="Validation − FIT NMSE",
    bytes="Readout storage (KiB)",
    nodes="Total tree nodes",
    latency="Complete CPU latency (µs per batch of 256)",
)
CAPTION = "Models selected by validation NMSE; TEST mean +/- sample SD across five paired replicas."
COPY = (
    "metrics.csv",
    "aggregates.csv",
    "choices.json",
    "thresholds.csv",
    "references.csv",
    "reference-aggregates.csv",
    "trials.json",
    "source-manifest.json",
    "paired.csv",
)
KEY = ("dataset", "site", "representation")
PAIR = ("replica", "teacher_seed", "tree_seed", "dictionary_seed", "teacher_sha256", "qualified")


def features(d):
    return list(FEATURES)[:4] + (["joint_vector"] if d == AV else ["joint_probs", "joint_logits"])


def read(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return tuple(row[k] for k in KEY)


def checked(rows, field, transform=float):
    require(sorted(int(r["replica"]) for r in rows) == list(range(5)), "Expected five unique paired replicas")
    require(len({r["config"] for r in rows}) == 1, "Mixed configurations")
    if any(r[field] == "" for r in rows):
        return None, None
    values = [transform(float(r[field])) for r in rows]
    require(all(map(math.isfinite, values)), "Nonfinite measurement")
    return mean(values), stdev(values)


def original_units(value):
    return math.sqrt(value)


def summaries(group, absolute):
    fields = {
        "rmse": ("mse", original_units),
        "gap": ("nmse_minus_fit", float),
        "bytes": ("array_bytes", lambda a: a / 1024),
        "nodes": ("nodes", float),
        "latency": ("complete_us_256", float),
    }
    fields["task"] = ("function_mse", original_units) if absolute else ("accuracy", lambda a: 100 * a)
    return {
        k: checked(group["validation" if k == "gap" else "test"], field, fn)
        for k, (field, fn) in fields.items()
    }


def source_records(source):
    meta = read_json(source / "metadata.json")
    cfg = yaml.safe_load((source / "config.yaml").read_text())
    require(
        meta["run_id"] == source.name
        and meta["status"] == "completed"
        and meta["summary_validated_at_utc"]
        and meta["source_branch"] == cfg["protocol"] == "tree-readouts-v1"
        and "source_run" not in meta
        and digest(source / "config.yaml") == meta["config_sha256"]
        and cfg["seeds"] == meta["seeds"],
        "Wrong training source",
    )
    raw = Path(meta["raw"])
    require(
        set(cfg["inventory"]) == set(DATA) and cfg["sites"] == list(SITES) and set(cfg["grid"]) == set(ROWS),
        "Scope",
    )
    cells = [(d, s, f) for d in cfg["inventory"] for s in SITES for f in cfg["inventory"][d]]
    require(len(cells) == 58 and all(cfg["inventory"][d] == features(d) for d in DATA), "Feature inventory")
    choices = read_json(source / "choices.json")
    require(list(map(key, choices)) == cells, "Selection coverage")
    selected = {}
    for j, (cell, c) in enumerate(zip(cells, choices)):
        seal = read_json(raw / f"choices-{j}.json")
        require(seal.items() <= c.items() and set(seal["choices"]) == set(ROWS), "Changed validation lock")
        for alg, pick in seal["choices"].items():
            config = pick["nmse"]
            name, opts = seal["options"][config]
            require(name == alg and opts in cfg["grid"][alg], "Unregistered configuration")
            selected[cell + (alg,)] = (config, opts)
    records = read_json(source / "source-manifest.json")
    sources = {key(a) + (a["replica"],): a for a in records}
    require(len(records) == len(sources) == 290, "Source coverage")
    files = {}
    for a in records:
        teacher = Path(a["teacher_path"])
        files[teacher / "state.pt" if teacher.is_dir() else teacher] = a["teacher_sha256"]
        e = a["entry"]
        if a["representation"] != "raw":
            for kind in ("checkpoint", "encoder"):
                files[Path(e[kind])] = e[kind + "_sha256"]
    # Readout files are separately rehashed by the publisher in the pinned training replay.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for path, actual in zip(files, pool.map(digest, files)):
            require(actual == files[path], f"Source checkpoint changed {path}")
    return meta, selected, sources


def verify_pair(row, src):
    for k in PAIR:
        want = src[k]
        require(row[k] == ("" if want is None else str(want)), f"Pair mismatch {k}")


def derive(source):
    meta, selected, sources = source_records(source)
    groups = defaultdict(lambda: defaultdict(list))
    trials = read_json(source / "trials.json")
    indexed = {key(t) + (t["binding"]["family"], t["config"], t["replica"]): t for t in trials}
    require(len(indexed) == len(trials), "Duplicate trials")
    for r in read(source / "metrics.csv"):
        k = key(r) + (r["family"],)
        if k not in selected:
            continue
        config, options = selected[k]
        require((r["config"] == config) == ("nmse" in r["selected"].split(",")), "Selector mismatch")
        if r["config"] != config:
            continue
        require(
            r["target"] == ("continuous_vector" if k[0] == AV else "logits")
            and ast.literal_eval(r["options"]) == options,
            "Target or options drift",
        )
        replica = int(r["replica"])
        src = sources[key(r) + (replica,)]
        verify_pair(r, src)
        trial = indexed[k + (config, replica)]
        rec = ast.literal_eval(r["checkpoint"])
        require(
            rec.items() <= trial.items()
            and rec["binding"]["source"] == src["sha256"]
            and rec["binding"]["options"] == options
            and rec["binding"]["family"] == k[-1],
            "Checkpoint mismatch",
        )
        for metric, scale in [("", "teacher")] + ([("function_", "task")] if k[0] == AV else []):
            require(
                math.isclose(
                    float(r[metric + "mse"]),
                    float(r[metric + "nmse"]) * src["scale"][scale],
                    rel_tol=1e-9,
                    abs_tol=1e-15,
                ),
                "Raw MSE disagrees with FIT normalization",
            )
        groups[k][r["split"]].append(r)
    teachers = defaultdict(list)
    for r in read(source / "references.csv"):
        if r["route"] == "teacher" and r["split"] == "test" and r["dataset"] != AV:
            verify_pair(r, sources[key(r) + (int(r["replica"]),)])
            teachers[key(r)].append(r)
    references = {}
    for d in DATA:
        if d == AV:
            continue
        scores = [
            checked(teachers[d, s, f], "accuracy", lambda x: x * 100) for s in SITES for f in features(d)
        ]
        require(len(set(scores)) == 1 and scores[0][0] is not None, "Inconsistent teacher references")
        references[d] = scores[0]
    locked = {
        key(r) + (r["family"], r["split"]): r
        for r in read(source / "aggregates.csv")
        if r["family"] in ROWS and "nmse" in r["selected"].split(",")
    }
    results = {}
    for k, (config, _) in selected.items():
        g = groups[k]
        require(set(g) == {"fit", "validation", "test"}, "Split coverage")
        for split, rows in g.items():
            ref = locked[k + (split,)]
            require(ref["config"] == config, "Wrong comparison")
            for field in ["nmse", "mse", "function_mse" if k[0] == AV else "accuracy"]:
                require(
                    checked(rows, field) == (float(ref[field]), float(ref[field + "_sd"])),
                    "Original scores changed",
                )
        results[k] = summaries(g, k[0] == AV)
    require(len(results) == 290, "Incomplete heatmaps")
    return results, references, locked, sources


def label(d, metric):
    if metric == "task":
        return "Function RMSE against |x|" if d == AV else "Task accuracy (%)"
    if metric == "rmse":
        return "Teacher-output RMSE" if d == AV else "Teacher-logit RMSE"
    return SUPPORT[metric]


def display(value, accuracy=False, sd=False):
    if value == 0:
        return "0"
    if accuracy and not sd:
        return "100" if value == 100 else f"{value:.4f}".rstrip("0").rstrip(".")
    if abs(value) < 0.001 or (value < 0 and abs(value) < 0.01):
        coeff, exp = format(value, ".1e" if sd or value < 0 else ".2e").split("e")
        return f"{coeff}e{int(exp)}"
    if abs(value) < 1:
        return format(value, ".2g" if sd else ".3g")
    return f"{value:.{2 if value<100 else 1 if value<1000 else 0}f}"


def draw(results, teachers, d, metric, sites, path):
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LogNorm, PowerNorm
    from matplotlib.ticker import FuncFormatter

    cols = features(d)
    is_acc = d != AV and metric == "task"
    all_values = [results[d, s, f, a][metric][0] for s in SITES for f in cols for a in ROWS]
    valid = [v for v in all_values if v is not None]
    lo, hi = (min(valid), max(valid)) if valid else (0, 1)
    root_scale = metric == "rmse" or (metric == "task" and d == AV)
    log = metric in ("bytes", "latency") and lo > 0 and hi / lo > 50
    if is_acc:
        norm = Normalize(min(95, 5 * math.floor(lo / 5)), 100)
    elif root_scale:
        norm = PowerNorm(0.5, 0, hi or 1)
    elif log:
        norm = LogNorm(lo, hi)
    else:
        norm = Normalize(min(0, lo), hi if hi > 0 else 1)
    cmap = plt.get_cmap("Blues")
    paired = len(sites) == 2
    panel = 1.51 * len(cols)
    width = 3.18 + panel * len(sites) + (0.46 if paired else 0)
    fig = plt.figure(figsize=(width, 9.6))
    title = label(d, metric)
    direction = "higher is better" if is_acc else "lower is better" if metric in ("task", "rmse") else ""
    header = f"{DATA[d]}   ·   {title}"
    if is_acc:
        header += f"   ·   Teacher {teachers[d][0]:.2f}%"
    fig.text(0.5, 0.963, header, ha="center", va="top", fontsize=26, weight="bold", color="#142f47")
    for idx, s in enumerate(sites):
        ax = fig.add_axes([(2.96 + idx * (panel + 0.46)) / width, 0.248, panel / width, 0.503])
        ax.set(xlim=(0, len(cols)), ylim=(5.12, 0))
        ax.set_axis_off()
        ax.set_title(SITES[s], fontsize=24, pad=64, weight="normal")
        for j, f in enumerate(cols):
            col_label = {"oa": "Output-\naware SAE", "joint_logits": "JOINT_\nlogits"}.get(f, FEATURES[f])
            ax.text(j + 0.5, -0.39, col_label, ha="center", va="center", fontsize=20, linespacing=1)
        for i, a in enumerate(ROWS):
            y = i + (0.12 if i == 4 else 0)
            if idx == 0:
                name = {"coordinate": "Separate tree\nper output", "ridge": "Linear readout\n(ridge)"}.get(
                    a, ROWS[a]
                )
                ax.text(-0.12, y + 0.5, name, ha="right", va="center", fontsize=20, linespacing=1.04)
            for j, f in enumerate(cols):
                m, sd = results[d, s, f, a][metric]
                color = cmap(norm(m)) if m is not None else (0.86, 0.87, 0.88, 1)
                ax.add_patch(Rectangle((j, y), 1, 1, fc=color, ec="white", lw=1.5))
                lum = sum(w * ((c + 0.055) / 1.055) ** 2.4 for w, c in zip((0.2126, 0.7152, 0.0722), color))
                ink = "white" if lum < 0.18 else "#07121a"
                kwargs = dict(color=ink, ha="center", va="center")
                if m is None:
                    ax.text(j + 0.5, y + 0.5, "N/A", fontsize=18, **kwargs)
                else:
                    ax.text(j + 0.5, y + 0.339, display(m, is_acc), fontsize=18, weight="bold", **kwargs)
                    ax.text(j + 0.5, y + 0.695, "± " + display(sd, sd=True), fontsize=16, **kwargs)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes([0.215, 0.181, 0.63, 0.025]),
        orientation="horizontal",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=16)
    if is_acc:
        bar.set_ticks(np.arange(norm.vmin, 101, 5))
    elif root_scale:
        bar.set_ticks(hi * np.linspace(0, 1, 6) ** 2)
        bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.3g}"))
    elif not log:
        bar.locator = MaxNLocator(nbins=5)
        bar.update_ticks()
    else:
        # Matplotlib's automatic log minor labels collide on narrow ranges.
        ticks = [m * 10**e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi))+1)
                 for m in (1, 2, 5) if lo <= m * 10**e <= hi]
        bar.set_ticks(ticks[::math.ceil(len(ticks)/7)])
        bar.ax.minorticks_off()
        bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    unit = (
        "logit units"
        if metric == "rmse" and d != AV
        else "output units" if metric == "rmse" or (d == AV and metric == "task") else ""
    )
    note = (
        "√ color scale"
        if root_scale
        else "log color scale" if log else f"color range {norm.vmin:g}–100%" if is_acc else ""
    )
    bar.set_label("  ·  ".join(t for t in (title, unit, direction, note) if t), fontsize=18, labelpad=5)
    footer = (
        CAPTION
        if metric in ("task", "rmse")
        else "Validation NMSE selection  ·  Mean ± sample SD across five paired replicas"
    )
    fig.text(0.5, 0.028, footer, ha="center", fontsize=16, color="#344d60")
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def score(r, field):
    if not r.get(field):
        return "N/A"
    return f"{float(r[field]):.4g} ± {float(r[field+'_sd']):.3g}"


def costs(locked):
    lines = [
        "### Selected configurations and costs",
        "",
        "Each row uses one validation choice across all splits. The configuration key below specifies the grid options. Node counts include every tree. Readout bytes count inference arrays. Total bytes include the frozen encoder and any retained prefix. Latencies include those stages on one CPU thread, in microseconds per batch. A missing timing leaves the performance record intact.",
        "",
    ]
    options = {r["config"]: (ROWS[r["family"]], r["options"]) for r in locked.values()}
    codes = {k: f"G{i:02}" for i, k in enumerate(sorted(options), 1)}
    lines += ["| Key | Readout | Options |", "|---|---|---|"]
    for k, code in codes.items():
        family, opts = options[k]
        lines.append(f"| {code} | {family} | `{opts}` |")
    for d, ds in DATA.items():
        for s, site in SITES.items():
            lines += [
                "",
                f"<details><summary>{ds} · {site} · FIT, validation and deployment</summary>",
                "",
                "| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for a, title in ROWS.items():
                for f in features(d):
                    k = d, s, f, a
                    test = locked[k + ("test",)]
                    values = [score(locked[k + (split,)], "nmse") for split in ("fit", "validation")]
                    values += [
                        score(test, field)
                        for field in (
                            "nodes",
                            "array_bytes",
                            "complete_bytes",
                            "complete_us_1",
                            "complete_us_256",
                        )
                    ]
                    lines.append(
                        "| " + " | ".join([title, FEATURES[f], codes[test["config"]], *values]) + " |"
                    )
            lines += ["", "</details>"]
    return lines


def narrative(results, locked, sources):
    counts = []
    for d in ("recursive-majority", "majority-t4"):
        teachers = {r["teacher_seed"]: r["teacher_val"] for r in sources.values() if r["dataset"] == d}
        require(len(teachers) == 5, "Missing teacher")
        counts.append(f"{DATA[d]} {sum(v>=.98 for v in teachers.values())}/5")
    lines = [
        "Which frozen features help each readout solve the task, and how closely does it reproduce the teacher?",
        "",
        "Read **across a row** to compare features for one learner, **down a column** to compare learners on the same features, and **between panels** to compare input x with the first post-ReLU activation h1. The line separates the linear control. Use the individual site links for larger text.",
        "",
        CAPTION,
        "",
        "Each cell has its own selection from the tested grid. Both metrics use that same model. Sizes and runtimes can differ. TEST examples were previously evaluated, so these comparisons are exploratory. Color shows the mean within a figure and does not establish significance. Gray N/A denotes missing data.",
        "",
        "DNF, MNIST and absolute value each share one teacher. Majority varies the teacher across five pairs at each depth. All seeds are included. Teacher validation accuracy reached 98% or higher for "
        + ", ".join(counts)
        + ". Dictionary seeds vary for learned features, and tree seeds are paired. Deterministic RAW ridge fits with a shared teacher can repeat exactly.",
        "",
        "RAW uses the site directly. The sparse autoencoder (SAE) reconstructs it, and Output-aware SAE also penalizes downstream error. The transcoder (TC) predicts teacher output. JOINT reconstructs and predicts class probabilities or continuous absolute-value outputs. JOINT_logits reconstructs and predicts logits. Linear readout (ridge) fits a new affine map with bias.",
        "",
        "[Diagnostics and efficiency][diagnostics]",
        "",
        "[diagnostics]: #diagnostics-and-efficiency",
        "",
    ]
    for metric in ("task", "rmse"):
        if metric == "task":
            lines += [
                "## Task performance",
                "",
                "TEST accuracy uses true labels. Higher is better. SD is in percentage points. For absolute value, lower function RMSE against the exact elementwise absolute value is better.",
                "",
            ]
        else:
            lines += [
                "## Teacher-output RMSE",
                "",
                "Lower is better. The target is the full logit vector for classification and the continuous teacher vector for absolute value. Compare within each cohort. For each replica, we take the square root of the original mean squared error over examples and coordinates, then summarize the five roots. The square-root color scale spreads small errors apart. Labels remain in raw units.",
                "",
            ]
        for d, ds in DATA.items():
            stem = f"{d}-{metric}"
            lines += [
                f"### {ds} · {label(d,metric)}",
                "",
                " · ".join(f"[{title}]({stem}-{s}.png)" for s, title in SITES.items()),
                "",
                f"![{ds}, {label(d,metric)}]({stem}.png)",
                "",
            ]
        if metric == "task":

            def acc(d, a):
                return results[d, "x", "raw", a]["task"][0]

            lines += [
                f"On RAW input x, random forest reached {acc('mnist','forest'):.2f}% accuracy on MNIST versus {acc('mnist','cart'):.2f}% for CART. On DNF the ordering reversed, with {acc('dnf','forest'):.2f}% versus {acc('dnf','cart'):.2f}%. For absolute value, separate trees per output had function RMSE {acc(AV,'coordinate'):.4f} versus {acc(AV,'cart'):.4f} for shared CART.",
                "",
            ]
    lines += [
        "## Diagnostics and efficiency",
        "",
        "A positive gap means higher NMSE on validation than FIT. Ridge uses zero nodes. Storage and latency use logarithmic color scales where marked. Latency is measured on the same CPU within a comparison. Hardware can differ across cells.",
        "",
        "| Cohort | Gap | Readout | Trees | End to end |",
        "|---|---|---|---|---|",
    ]
    for d, ds in DATA.items():
        lines.append(
            "| " + ds + " | " + " | ".join(f"[{title}]({d}-{k}.png)" for k, title in SUPPORT.items()) + " |"
        )
    return "\n".join(lines + ["", *costs(locked), ""])


def report(source, dest):
    results, teachers, locked, sources = derive(source)
    figures = dest / "figures"
    figures.mkdir()
    table = []
    for (d, s, f, a), scores in results.items():
        r = locked[d, s, f, a, "test"]
        entry = dict(
            dataset=d, site=s, representation=f, family=a, config=r["config"], options=r["options"], n=5
        )
        for field, (avg, sd) in scores.items():
            field = {
                "task": "function_rmse" if d == AV else "accuracy_pct",
                "rmse": "teacher_rmse",
                "bytes": "readout_kib",
                "gap": "validation_minus_fit_nmse",
                "latency": "cpu_us_256",
            }.get(field, field)
            entry.update({field: avg, field + "_sd": sd})
        table.append(entry)
    write_csv(dest / "heatmaps.csv", table)
    for name in COPY:
        shutil.copyfile(source / name, dest / name)
    provenance = dict(
        source=source.name,
        training_commit=read_json(source / "metadata.json")["git_commit"],
        hashes={name: digest(source / name) for name in (*COPY, "config.yaml", "metadata.json")},
    )
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2))
    with plt.style.context([str(STYLE), {"savefig.bbox": None, "axes.grid": False}]):
        for d in DATA:
            for metric in ("task", "rmse", *SUPPORT):
                stem = f"{d}-{metric}"
                draw(results, teachers, d, metric, list(SITES), figures / stem)
                if metric in ("task", "rmse"):
                    for s in SITES:
                        draw(results, teachers, d, metric, [s], figures / (stem + "-" + s))
    body = narrative(results, locked, sources)
    (dest / "gallery.md").write_text(body)
    summary = body
    for p in sorted(figures.glob("*.png")):
        summary = summary.replace(f"]({p.name})", f"](figures/{p.name})")
    summary += (
        "\n## Data and provenance\n\n"
        + f"Training run `{source.name}`, commit `{provenance['training_commit']}`. Recreate on the plotting branch using `python scripts/replot_tree_readouts.py SOURCE_BUNDLE`.\n\n"
    )
    summary += " · ".join(
        f"[{name}]({name})" for name in ("provenance.json", "heatmaps.csv", "config.yaml", *COPY)
    )
    summary += "\n\n### Vector PDFs\n\n" + " · ".join(
        f"[{p.stem}](figures/{p.name})" for p in sorted(figures.glob("*.pdf"))
    )
    (dest / "SUMMARY.md").write_text("# Tree readouts\n\n" + summary + "\n")
