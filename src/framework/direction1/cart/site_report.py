"""Paired reporting after the combined validation lock."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..artifacts import read_json, save_json
from . import batchtopk_report as legacy
from . import batchtopk_study as study
from .report import write_csv
from .site_sources import DATASETS, archive, require
from .site_study import locked

SITES = ("x", "h1")
FIELDS = ("accuracy", "agreement", "nmse", "nodes", "depth", "leaves")
KEY = (*legacy.GROUP_KEYS, "split")
COLORS = legacy.COLORS | {"raw": "#30343b"}
MARKERS = dict(zip(legacy.NAMES, "os^DX"))


def aggregate(rows):
    return [
        r | {"site": site}
        for site in SITES
        for r in legacy.aggregate([item for item in rows if item["site"] == site])
    ]


def paired(rows, raw=False):
    keys = (*KEY, "replication", "tree_seed")
    index = {}
    for r in rows:
        k = tuple(r[field] for field in keys) + (r["site"], study.identity(r["options"]))
        require(k not in index, "Duplicate replica")
        index[k] = r
    result, groups = [], defaultdict(list)
    for key, row in index.items():
        if raw and row["objective"] == "raw" or not raw and row["site"] != "h1":
            continue
        ref = list(key)
        if raw:
            ref[keys.index("objective")] = "raw"
        else:
            ref[-2] = "x"
        other = index[tuple(ref)]
        require(raw or row["seed"] == other["seed"], "Unpaired dictionary seed")
        fields = {k: row[k] for k in (*KEY, "site", "options")}
        delta = {k: row[k] - other[k] for k in FIELDS}
        result.append(fields | {k: row[k] for k in ("seed", "replication", "tree_seed")} | delta)
        groups[study.identity(fields)].append((fields, delta))
    summaries = []
    for group in groups.values():
        out = group[0][0] | {"n": len(group)}
        for k in FIELDS:
            values = [delta[k] for _, delta in group]
            out[k] = mean(values)
            out[k + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(out)
    return result, summaries


def cost(row, architecture):
    d, m, q = architecture
    active = row["nodes"] > 1
    prefix = m if active and row["site"] == "h1" else 0
    width = (row["width"] or 0) if active else 0
    p = row["distinct_mean"] if width else 0
    return {k: row[k] for k in (*KEY, "site", "seed", "tree_seed", "replication", "model_bytes")} | {
        "native_macs": d * m + m * q,
        "native_relu": m,
        "prefix_macs": d * prefix,
        "prefix_relu": prefix,
        "eager_macs": d * prefix + (prefix or d) * width,
        "estimated_demand_macs": d * prefix + (prefix or d) * p,
        "eager_gates": width,
        "estimated_demand_gates": p,
        "traversal": row["comparisons_mean"],
        "center_subtractions": (prefix or d) if width else 0,
        "bias_additions": prefix + width,
    }


def draw(ax, rows, dataset, sweep, x, y, teacher, budgets, families=legacy.NAMES, log=False):
    factor = 100 if y == "accuracy" else 1
    for f in families:
        for site in SITES:
            points = [
                r
                for r in rows
                if r["dataset"] == dataset
                and r["objective"] == f
                and r["site"] == site
                and r["study"] in (sweep, "constant")
                and r["min_samples_leaf"] == 1
            ]
            points.sort(key=lambda r: (r["study"] != "constant", r["budget"] is None, r["budget"] or 0))
            require(points and all(r["n"] == 5 for r in points), "Incomplete series")
            xs = (
                [0 if r["study"] == "constant" else budgets.index(r["budget"]) + 1 for r in points]
                if x == "budget"
                else [r[x] for r in points]
            )
            ax.errorbar(
                xs,
                [factor * r[y] for r in points],
                yerr=[factor * r[y + "_sd"] for r in points],
                xerr=None if x == "budget" else [r[x + "_sd"] for r in points],
                color=COLORS[f],
                marker=MARKERS[f],
                ms=3.8,
                linewidth=1.3,
                elinewidth=0.65,
                linestyle="-" if site == "x" else "--",
                mfc=COLORS[f] if site == "x" else "white",
                label=f"{f} ({site})",
            )
    if y == "accuracy":
        ax.axhline(100 * teacher, color="gray", ls=":", label="Teacher")
    if x == "budget":
        ax.set_xticks(
            range(len(budgets) + 1),
            ["0", *["∞" if b is None else str(b) for b in budgets]],
            fontsize=8,
            rotation=45,
        )
    if x == "nodes":
        ax.set_xscale("log")
    if y == "nodes" or log:
        ax.set_yscale("log")
    ax.set_xlabel(
        {"nodes": "Total nodes", "budget": "Maximum depth allowed (∞ unlimited)", "depth": "Realized depth"}[x]
    )
    ax.set_ylabel({"accuracy": "Task accuracy (%)", "nmse": "Teacher logit NMSE", "nodes": "Total nodes"}[y])
    ax.grid(alpha=0.2)


def plots(folder, rows, refs, plan):
    folder.mkdir(exist_ok=True)
    rows = [r for r in rows if r["split"] == "test"]
    specs = [
        ("depth-accuracy", "depth", "budget", "accuracy"),
        ("depth-nmse", "depth", "budget", "nmse"),
        ("realized-depth-performance", "depth", "depth", "accuracy"),
        ("depth-nodes", "depth", "budget", "nodes"),
        ("nodes-accuracy", "leaf", "nodes", "accuracy"),
        ("nodes-nmse", "leaf", "nodes", "nmse"),
    ]
    specs += [(name + "-log", s, x, y) for name, s, x, y in specs if y == "nmse"]
    specs += [("paired-" + y, "depth", "budget", y) for y in ("accuracy", "nmse")]
    for name, sweep, x, y in specs:
        compact = name.startswith("paired")
        height = 15 if compact else 5.8
        fig, axes = plt.subplots(5 if compact else 1, 2, figsize=(15, height), squeeze=False)
        for i, pair in enumerate(axes):
            families = [list(legacy.NAMES)[i]] if compact else legacy.NAMES
            for d, ax in zip(DATASETS, pair):
                draw(ax, rows, d, sweep, x, y, refs[d], plan["depth_budgets"], families, name.endswith("-log"))
                ax.set_title(d.upper() + (" · " + legacy.NAMES[families[0]] if compact else ""))
        handles = [Line2D([], [], marker=MARKERS[f], color=COLORS[f], label=n) for f, n in legacy.NAMES.items()]
        if y == "accuracy":
            handles.append(Line2D([], [], color="gray", ls=":", label="Teacher"))
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False)
        fig.legend(
            handles=[
                Line2D([], [], color="black", marker="o", label="x"),
                Line2D([], [], color="black", marker="o", mfc="white", ls="--", label="h1"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - 0.34 / height),
            ncol=2,
            title="Site · mean ± 1 sample SD, n = 5",
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.93 / height))
        legacy.export(fig, folder, name)
    return [s[0] for s in specs]


def parity(bundle, aggregates):
    def key(row):
        return tuple("" if row[k] is None else str(row[k]) for k in KEY)

    with (bundle / "aggregates.csv").open() as stream:
        expected = {key(r): r for r in csv.DictReader(stream) if r["dataset"] in DATASETS}
    for r in aggregates:
        if r["site"] == "x":
            recorded = expected.pop(key(r))
            for k, v in r.items():
                if k != "site":
                    require(recorded[k] == ("" if v is None else str(v)), f"Archive mismatch {key(r)} {k}")
    require(not expected, "Missing x aggregates")


def achieved(choices, aggregates):
    for choice in choices:
        if choice["reached"]:
            (r,) = [
                r
                for r in aggregates
                if all(r[k] == choice[k] for k in ("dataset", "site", "objective", "budget"))
                and r["split"] == "test"
                and r["study"] == choice["selected_study"]
                and r["min_samples_leaf"] == choice.get("min_samples_leaf", 1)
            ]
            choice = choice | {"test_" + k: r[k] for f in FIELDS for k in (f, f + "_sd")} | {"n": r["n"]}
        yield choice


def summary(bundle, figures, aggregates, deltas, controls, refs):
    lines = [
        "# Where should CART features come from?",
        "",
        (
            "Exploratory extension with previously assessed TEST sets. Each dataset shares one frozen "
            "OriginalMLP across five paired replicas. Only the encoder input changes. The h1 models replay "
            "the settings selected at x with fresh initialization and independent SELECT checkpoint choice. "
            "K = 64 targets activity. Inference uses the strict FIT cutoff. Trees predict full logits."
        ),
        "",
        (
            "DNF uses SELECT for CART validation. MNIST reserves a separate validation split. "
            "The independent leaf and depth grids include the FIT mean and unrestricted endpoints. "
            "Validation fixed all choices before scoring. Logit NMSE divides mean squared error by mean "
            "FIT population variance over logit coordinates. Accuracy uses labels. Agreement uses teacher argmax."
        ),
        "",
        "## Paired TEST differences",
        "",
        (
            "Each cell gives mean ± sample SD over five seeds. Accuracy changes are percentage points. "
            "Positive accuracy and negative NMSE favor h1. The last columns compare against raw h1."
        ),
        "",
    ]
    for d in DATASETS:
        lines += [f"### {d.upper()} · teacher {refs[d]:.3%}", ""]

        def at(data, cap, site, d=d):
            return {
                r["objective"]: r
                for r in data
                if r["dataset"] == d
                and r["study"] == "depth"
                and r["budget"] == cap
                and r["site"] == site
                and r["split"] == "test"
            }

        for metric in ("accuracy", "nmse"):
            orders = []
            for site in SITES:
                scores = at(aggregates, 12, site)
                ranking = sorted(scores, key=lambda f: scores[f][metric], reverse=metric == "accuracy")
                orders.append(site + "  " + " → ".join(legacy.NAMES[f] for f in ranking))
            lines += [f"Depth 12 {metric} from best to worst", "", *["- " + o for o in orders], ""]
        lines += [
            "| Cap | Family | Δ accuracy | Δ NMSE | Δ nodes | vs raw h1 accuracy | vs raw h1 NMSE |",
            "|---|---|---|---|---|---|---|",
        ]
        for cap in (4, 8, 12, 16):
            diff, added = at(deltas, cap, "h1"), at(controls, cap, "h1")
            for family in legacy.NAMES:

                def cell(row, key, scale=1):
                    if row is None:
                        return "—"
                    return f"{scale * row[key]:+.4g} ± {scale * row[key + '_sd']:.3g}"

                r, a = diff[family], added.get(family)
                cells = [
                    str(cap),
                    legacy.NAMES[family],
                    cell(r, "accuracy", 100),
                    cell(r, "nmse"),
                    cell(r, "nodes"),
                    cell(a, "accuracy", 100),
                    cell(a, "nmse"),
                ]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Limits and use",
        "",
        (
            "Use [matched validation targets](validation-selected.csv) to compare achieved TEST fidelity and "
            "complexity within each sweep. Unreachable targets remain blank. [Own-site controls](within-site.csv) "
            "separate dictionary gains from prefix gains. Tree size alone omits W1 and encoder work. "
            "[Path costs](cost-estimates.csv) are estimates. Replicas share teachers and rows. "
            "Repeat with independent teachers before drawing population conclusions."
        ),
        "",
        (
            "All x aggregates, including sample SDs and counts, matched the archive. "
            "See [per-seed changes](paired-deltas.csv) and [quality flags](dictionary-quality.csv)."
        ),
        "",
    ]
    for name in figures:
        lines += [f"![{name}](figures/{name}.png)", f"[Vector PDF](figures/{name}.pdf)", ""]
    (bundle / "SUMMARY.md").write_text("\n".join(lines))


def report(raw, plan):
    bundle = Path(read_json(raw / "manifest.json")["bundle"])
    old = archive(plan)
    original = Path(read_json(old / "run.json")["bundle"])
    refs, manifest, quality = {}, {}, []
    for d in DATASETS:
        sealed = locked(raw, d)
        src = study.source_for(raw, d)
        _, y, t = study.read_bank(read_json(study.dataset_dir(raw, d) / "test.json"))
        refs[d] = study.quality_metrics(y, y, t, src["scaler"])["accuracy"]
        manifest[d] = {}
        for site, root in zip(SITES, (old, raw)):
            source = study.source_for(root, d)
            manifest[d][site] = source | {"site": site}
            for e in source["entries"]:
                if "quality" not in e:
                    continue
                metrics = read_json(e["metrics_path"])
                (item,) = legacy.quality_table({d: {"entries": [e]}})
                for split in ("fit", "select"):
                    item.update(
                        {split + "_" + k: metrics[split][k] for k in ("l0", "lx", "ly", "oa", "split_inactive")}
                    )
                quality.append(
                    item
                    | {
                        "site": site,
                        "checkpoint": e["checkpoint"],
                        "job": metrics["job"],
                        "gpu": metrics["gpu"],
                    }
                )
    save_json(bundle / "source-manifest.json", manifest)
    save_json(bundle / "validation-lock.json", sealed)
    save_json(bundle / "teacher.json", refs)
    write_csv(bundle / "dictionary-quality.csv", quality)
    rows = []
    for site, root in zip(SITES, (old, raw)):
        for r in legacy.read_rows(root, datasets=DATASETS):
            if site == "x":
                r.update(original_entry=r["entry"], entry="x-" + r["entry"])
            rows.append(r | {"site": site, "origin": "archive" if site == "x" else "replay"})
    aggregates = aggregate(rows)
    parity(original, aggregates)
    require(
        all(r["n"] == 5 for r in aggregates)
        and len(rows) == 3 * sum(map(len, sealed["validation_records"].values())) * 2,
        "Incomplete TEST grid",
    )
    write_csv(bundle / "metrics.csv", rows)
    write_csv(bundle / "aggregates.csv", aggregates)
    write_csv(
        bundle / "coverage.csv", [{k: r[k] for k in (*KEY, "site", "n", "seed_status")} for r in aggregates]
    )
    write_csv(bundle / "validation-selected.csv", list(achieved(sealed["selections"], aggregates)))
    write_csv(
        bundle / "cost-estimates.csv",
        [
            cost(r, manifest[r["dataset"]][r["site"]]["teacher"]["architecture"])
            for r in rows
            if r["split"] == "test"
        ],
    )
    paired_rows, deltas = paired(rows)
    own, controls = paired(rows, True)
    write_csv(bundle / "paired-deltas.csv", paired_rows)
    write_csv(bundle / "paired-aggregates.csv", deltas)
    write_csv(bundle / "within-site-seeds.csv", own)
    write_csv(bundle / "within-site.csv", controls)
    figures = plots(bundle / "figures", aggregates, refs, plan)
    summary(bundle, figures, aggregates, deltas, controls, refs)
