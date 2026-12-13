"""Locked comparisons for the asymmetric single-site CART cohort."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..artifacts import read_json, save_json
from . import batchtopk_report as legacy
from . import batchtopk_sources as src
from . import batchtopk_study as study
from .joint_sources import FINAL, OUTPUTS, base, cells
from .joint_study import locked
from .report import write_csv
from .site_report import FIELDS, KEY, achieved, aggregate, cost
from .site_sources import DATASETS, require

STYLE = {
    "raw": ("Raw CART", "#33383d", "o"),
    "sae": ("SAE", "#2878b5", "s"),
    "tc": ("TC", "#db7720", "^"),
    "oa": ("Output-aware SAE", "#259563", "D"),
    "joint_pre": ("JOINT_pre", "#7041ae", "X"),
    "joint_three": ("JOINT_three", "#bf264c", "P"),
}


FINAL_STYLE = {k: v for k, v in STYLE.items() if k in ("raw", "sae", "tc", "oa")} | {
    "joint_probs": ("JOINT", "#bf264c", "P"),
    "joint_logits": ("JOINT_logits", "#7041ae", "X"),
}
CAPTION = "JOINT targets softmax(ℓ) at T = 1. JOINT_logits targets ℓ = W2(h1). CART predicts ℓ throughout."


def validate_point(root, entry, row):
    require(
        row.get("site") == entry["site"]
        and row.get("entry") == entry["id"]
        and Path(row["artifact"]).parent == study.model_location(root, entry)
        and all(row[k] == entry[k] for k in ("dataset", "objective", "replication", "tree_seed", "seed")),
        "Foreign CART series",
    )


def read_locked(raw, plan):
    manifests, refs, rows, choices, quality = {}, {}, [], [], []
    for site in plan["inventory"]:
        root = raw / site
        manifests[site] = {}
        for d in DATASETS:
            sealed = locked(raw, site, d)
            if d == DATASETS[0]:
                choices.extend(sealed["selections"])
            source = study.source_for(root, d)
            manifests[site][d] = source
            bank = read_json(
                src.verified_file(
                    study.dataset_dir(root, d) / "test.json",
                    read_json(raw / "test-banks.json")[site][d],
                )
            )
            _, y, t = study.read_bank(bank)
            acc = study.quality_metrics(y, y, t, source["scaler"])["accuracy"]
            require(refs.setdefault(d, acc) == acc, "Teacher mismatch")
            expected = [base(plan, *c)["id"] for c in cells(plan) if c[:2] == (d, site)]
            require([e["id"] for e in source["entries"]] == expected, "Bad report inventory")
            for e in source["entries"]:
                if e["objective"] != "raw":
                    record = read_json(src.verified_file(e["metrics_path"], e["metrics_sha256"]))
                    q = e["quality"]
                    values = {
                        k: e[k]
                        for k in (
                            "id",
                            "dataset",
                            "site",
                            "objective",
                            "seed",
                            "width",
                            "k",
                            "selected_step",
                            "cutoff",
                            "checkpoint",
                            "encoder",
                        )
                    }
                    if e["objective"] in ("joint_pre", "joint_three"):
                        values.update(
                            q["select"],
                            dead=q["dead"],
                            selection=q["selection"],
                            **{"variance_" + k: v for k, v in record["variance"].items()},
                        )
                    else:
                        values.update(
                            l0=q["l0"],
                            dead=q["train_dead"],
                            lx=q["input_nmse"],
                            direct=q["direct_nmse"],
                            preserved=q["preservation_nmse"],
                        )
                    if e["objective"] in OUTPUTS:
                        import torch

                        state = torch.load(e["checkpoint"], weights_only=True, map_location="cpu")
                        values.update(
                            target=e["target"]["method"],
                            variance_u=float(state["best"]["variance"][0]),
                            variance_output=float(state["best"]["variance"][1]),
                            selection=state["selection"]["reason"],
                            fit_l0=record["fit"]["l0"],
                            fit_direct=record["fit"]["ly"],
                            fit_lx=record["fit"]["lx"],
                            probe=record["probe"]["selected"]["select"]["nmse"],
                        )
                    quality.append(
                        values
                        | {
                            "flags": q["flags"],
                            "stable": q["stable"],
                            "job": record["job"],
                        }
                    )
                folder = study.model_location(root, e)
                for name, checksum in sealed["validation_records"][e["id"]].items():
                    row = read_json(src.verified_file(folder / name, checksum))
                    validate_point(root, e, row)
                    test = read_json(folder / name.replace(".fit.json", ".test.json"))
                    require(test["fit_record_sha256"] == checksum, "Unpaired TEST record")
                    scores = {k: row.pop(k) for k in ("fit", "validation")}
                    scores["test"] = test["test"]
                    rows.extend(
                        row | v | {"split": k, "test_job": test["test_job"]} for k, v in scores.items()
                    )
    return rows, choices, refs, quality, manifests


def differences(rows, contrast):
    def key(r):
        return tuple(r[k] for k in (*KEY, "site", "replication", "tree_seed")) + (
            study.identity(r["options"]),
        )

    index = {key(r): r for r in rows}
    require(len(index) == len(rows), "Duplicate replica")
    result, groups = [], defaultdict(list)
    for row in rows:
        f, site = row["objective"], row["site"]
        if contrast == "probs-minus-logits":
            if f != "joint_probs":
                continue
            ref = row | {"objective": "joint_logits"}
        elif contrast == "tc":
            if f not in OUTPUTS:
                continue
            ref = row | {"objective": "tc"}
        elif contrast == "three-minus-pre":
            if (site, f) != ("x", "joint_three"):
                continue
            ref = row | {"objective": "joint_pre"}
        elif contrast == "h1-minus-x":
            if site != "h1":
                continue
            require(f != "joint_three", "No h1/three cell")
            ref = row | {"site": "x"}
        else:
            require(contrast in ("raw", "sae"), "Unknown baseline")
            if f == contrast:
                continue
            ref = row | {"objective": contrast}
        other = index[key(ref)]
        if None not in (row["seed"], other["seed"]):
            require(row["seed"] == other["seed"], "Dictionary seed mismatch")
        fields = {k: row[k] for k in (*KEY, "site", "options")}
        fields.update(contrast=contrast, reference_site=ref["site"], reference=ref["objective"])
        delta = {k: row[k] - other[k] for k in FIELDS}
        delta["accuracy_pp"] = 100 * delta.pop("accuracy")
        result.append(fields | {k: row[k] for k in ("replication", "tree_seed", "seed")} | delta)
        groups[study.identity(fields)].append((fields, delta))
    summaries = []
    for group in groups.values():
        out = group[0][0] | {"n": len(group)}
        for k in group[0][1]:
            values = [delta[k] for _, delta in group]
            out[k] = mean(values)
            out[k + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(out)
    return result, summaries


def panel(ax, rows, d, site, families, sweep, x, y, teacher, plan):
    styles = FINAL_STYLE if plan.get("protocol") == FINAL else STYLE
    factor = 100 if y == "accuracy" else 1
    for f in families:
        points = [
            r
            for r in rows
            if r["site"] == site
            and r["dataset"] == d
            and r["objective"] == f
            and r["study"] in (sweep, "constant")
            and r["split"] == "test"
            and r["min_samples_leaf"] == 1
        ]
        points.sort(
            key=lambda r: (
                r["study"] != "constant",
                r["budget"] is None,
                r["budget"] or 0,
            )
        )
        require(points and all(r["n"] == 5 for r in points), "Missing plot points")
        label, color, marker = styles[f]
        bold = f in (*OUTPUTS, "joint_three", "joint_pre")
        ax.errorbar(
            range(len(points)) if x == "budget" else [r[x] for r in points],
            [factor * r[y] for r in points],
            xerr=None if x == "budget" else [r[x + "_sd"] for r in points],
            yerr=[factor * r[y + "_sd"] for r in points],
            label=label,
            color=color,
            marker=marker,
            linewidth=2 if bold else 1,
            elinewidth=0.7,
            ms=5 if bold else 3,
            mfc=color if bold else "white",
            ls="--" if f in ("joint_three", "joint_probs") else "-",
            alpha=1 if bold else 0.82,
        )
    if y == "accuracy":
        ax.axhline(teacher * 100, color="#555555", ls=":", label="Teacher")
    if x == "budget":
        budgets = [0, *plan["depth_budgets"]]
        ax.set_xticks(
            range(len(budgets)),
            ["∞" if n is None else str(n) for n in budgets],
            fontsize=8,
            rotation=45,
        )
    if x == "nodes":
        ax.set_xscale("log")
    if y == "nodes":
        ax.set_yscale("log")
    ax.set_xlabel(
        {
            "budget": "Permitted maximum depth (∞ unrestricted)",
            "depth": "Realized maximum depth",
            "nodes": "Realized total nodes",
        }[x]
    )
    ax.set_ylabel(
        {
            "accuracy": "Task accuracy (%)",
            "nmse": "Teacher-logit NMSE",
            "nodes": "Realized total nodes",
        }[y]
    )
    ax.set_title(f"{d.upper()} · {site}")
    ax.grid(alpha=0.2)


def plots(folder, rows, refs, plan):
    folder.mkdir(exist_ok=True)
    final = plan.get("protocol") == FINAL
    names = []
    for name, sweep, x, y in [
        ("depth-accuracy", "depth", "budget", "accuracy"),
        ("depth-nmse", "depth", "budget", "nmse"),
        ("realized-depth-performance", "depth", "depth", "accuracy"),
        ("depth-nodes", "depth", "budget", "nodes"),
        ("nodes-accuracy", "leaf", "nodes", "accuracy"),
        ("nodes-nmse", "leaf", "nodes", "nmse"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey="row")
        for i, d in enumerate(DATASETS):
            for j, (site, families) in enumerate(plan["inventory"].items()):
                panel(axes[i, j], rows, d, site, families, sweep, x, y, refs[d], plan)
        handles = [
            Line2D(
                [],
                [],
                label=n + (" (x only)" if f == "joint_three" else ""),
                marker=m,
                color=c,
                ls="--" if f in ("joint_three", "joint_probs") else "-",
            )
            for f, (n, c, m) in (FINAL_STYLE if final else STYLE).items()
        ]
        if y == "accuracy":
            handles.append(Line2D([], [], color="#555555", ls=":", label="Teacher"))
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            frameon=False,
            title="Mean ± sample SD across five replicas" + (" · " + CAPTION if final else ""),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        legacy.export(fig, folder, name)
        names.append(name)
    return names


def summary(bundle, paired, choices, figures):
    lines = [
        "# Does parallel postactivation supervision simplify CART?",
        "",
        (
            "At x, each difference subtracts JOINT_pre from JOINT_three within a replica. "
            "Values give means ± sample SD. Positive accuracy and negative NMSE favor JOINT_three. "
            "Depth and node differences use realized trees at the same requested cap."
        ),
        "",
    ]
    for d in DATASETS:
        lines += [
            f"## {d.upper()} at x",
            "",
            "| Depth cap | Pairs | Δ accuracy (pp) | Δ logit NMSE | Δ realized depth | Δ total nodes |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for cap in (4, 8, 12, 16):
            (r,) = [
                r
                for r in paired
                if r["dataset"] == d and r["split"] == "test" and r["study"] == "depth" and r["budget"] == cap
            ]
            values = [f"{r[k]:+.4g} ± {r[k + '_sd']:.3g}" for k in ("accuracy_pp", "nmse", "depth", "nodes")]
            lines.append(f"| {cap} | {r['n']} | " + " | ".join(values) + " |")
        lines.extend(
            [
                "",
                "### Locked validation thresholds",
                "",
                (
                    "Cells give the selected cap, realized TEST depth, nodes, agreement, logit NMSE and accuracy. "
                    "Each value averages five replicas. Unreachable refers to validation."
                ),
                "",
                "| Sweep | Criterion | JOINT_pre | JOINT_three |",
                "|---|---|---|---|",
            ]
        )
        subset = [
            c for c in choices if c["dataset"] == d and c["site"] == "x" and c["sweep"] != "regularization"
        ]
        for item in subset:
            if item["objective"] != "joint_pre":
                continue
            (other,) = [
                c
                for c in subset
                if c["objective"] == "joint_three"
                and all(c[k] == item[k] for k in ("sweep", "criterion", "target"))
            ]

            def cell(c):
                if not c["reached"]:
                    return "Unreachable"
                cap = 0 if c["selected_study"] == "constant" else c["budget"] or "∞"
                return f"{cap} · {c['test_depth']:.1f} · {c['test_nodes']:.1f} · {c['test_agreement']:.3%} · {c['test_nmse']:.4g} · {c['test_accuracy']:.3%}"

            lines.append(
                f"| {item['sweep']} | {item['criterion']} {item['target']} | {cell(item)} | {cell(other)} |"
            )
        lines.append("")
    lines += [
        "## Interpretation and limits",
        "",
        (
            "Exploratory paired comparison on previously assessed TEST sets. All trees predict frozen logits. "
            "Training uses one centered BatchTopK encoder per dictionary and FIT-calibrated inference. "
            "DNF uses SELECT for validation. MNIST uses the separate reserved partition. "
            "The two x models share a reconstruction objective and auxiliary weight. JOINT_pre predicts signed W1 output. "
            "JOINT_three splits auxiliary weight equally between signed and rectified W1 outputs. "
            "At h1, JOINT_pre reconstructs h1 and predicts logits, so its site contrast also changes the target."
        ),
        "",
        (
            "All h1 methods pay W1 and 256 ReLUs per nonconstant prediction, adding 16,384 DNF or 200,704 MNIST MACs. "
            "Tree size alone cannot establish a speedup. Each dataset shares one teacher. Repeat with independent teachers to assess generality."
        ),
        "",
        (
            "[Per-seed differences](paired-deltas.csv) · [Operating points](validation-selected.csv) · "
            "[Raw comparisons](raw-aggregates.csv) · [SAE comparisons](sae-aggregates.csv) · "
            "[Site differences](h1-minus-x-aggregates.csv) · [Dictionary diagnostics](dictionary-quality.csv)"
        ),
        "",
    ]
    for name in figures:
        lines.extend([f"![{name}](figures/{name}.png)", f"[Vector PDF](figures/{name}.pdf)", ""])
    (bundle / "SUMMARY.md").write_text("\n".join(lines))


def report(raw, plan):
    bundle = Path(read_json(raw / "manifest.json")["bundle"])
    rows, selections, refs, quality, manifests = read_locked(raw, plan)
    ag = aggregate(rows)
    require(all(r["n"] == 5 for r in ag), "Incomplete cohort")
    choices = list(achieved(selections, ag))
    save_json(bundle / "source-manifest.json", manifests)
    save_json(bundle / "teacher.json", refs)
    save_json(
        bundle / "validation-lock.json",
        {s: read_json(raw / s / "test-lock.json") for s in plan["inventory"]},
    )
    write_csv(bundle / "metrics.csv", rows)
    write_csv(bundle / "aggregates.csv", ag)
    write_csv(
        bundle / "coverage.csv",
        [{k: r[k] for k in (*KEY, "site", "n", "seed_status")} for r in ag],
    )
    write_csv(bundle / "validation-selected.csv", choices)
    write_csv(bundle / "dictionary-quality.csv", quality)
    write_csv(
        bundle / "cost-estimates.csv",
        [
            cost(r, manifests[r["site"]][r["dataset"]]["teacher"]["architecture"])
            for r in rows
            if r["split"] == "test"
        ],
    )
    final = plan["protocol"] == FINAL
    for contrast in (
        ("tc", "probs-minus-logits") if final else ("raw", "sae", "h1-minus-x", "three-minus-pre")
    ):
        seeds, averages = differences(rows, contrast)
        prefix = "paired" if contrast in ("three-minus-pre", "probs-minus-logits") else contrast
        write_csv(bundle / f"{prefix}-deltas.csv", seeds)
        write_csv(bundle / f"{prefix}-aggregates.csv", averages)
    figures = plots(bundle / "figures", ag, refs, plan)
    if final:
        from .final_report import publish

        publish(bundle, plan, rows, averages, figures)
    else:
        summary(bundle, averages, choices, figures)
