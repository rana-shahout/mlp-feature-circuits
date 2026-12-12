"""Seed-paired reporting for the corrected CART study."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
import subprocess

import matplotlib.pyplot as plt

from src.framework.absolute_value.report import export
from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.dictionary.repair_report import index

from .batchtopk_sources import DATASETS
from .batchtopk_study import dataset_dir, entry_rows, model_location, source_for
from .report import write_csv

HEADING = "## Direction 1 — CART with Corrected BatchTopK"
COLORS = dict(raw="black", sae="#2878b5", tc="#db7720", oa="#259563", joint="#7b48a4")
NAMES = dict(raw="Raw CART", sae="SAE", tc="TC", oa="Output-aware SAE", joint="Joint SAE + TC")
STRUCTURE = ("nodes", "depth", "leaves", "internal", "features_referenced", "comparisons_mean",
             "comparisons_median", "comparisons_p95", "distinct_mean", "distinct_p95")
METRICS = ("mse", "nmse", "accuracy", "balanced_accuracy", "agreement", "function_mse", "function_nmse")
GROUP_KEYS = ("dataset", "cohort", "objective", "study", "budget", "min_samples_leaf")


def read_rows(raw, *, include_test=True, datasets=DATASETS):
    measurements = []
    for dataset in datasets:
        directory = dataset_dir(raw, dataset)
        if not (directory / "source.json").exists():
            continue
        for entry in source_for(raw, dataset)["entries"]:
            folder = model_location(raw, entry)
            for path in sorted(folder.glob("*.fit.json")):
                record = read_json(path)
                outputs = {k: record.pop(k) for k in ("fit", "validation")}
                test = path.with_name(path.name.replace(".fit.json", ".test.json"))
                if include_test and test.exists():
                    extra = read_json(test)
                    if extra["fit_record_sha256"] != digest(path):
                        raise ValueError("TEST result belongs to another validation condition")
                    outputs["test"] = extra["test"]
                    record["test_job"] = extra["test_job"]
                for split, row in outputs.items():
                    measurements.append(record | {"split": split} | row)
    return measurements


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in GROUP_KEYS) + (row["split"],)].append(row)
    result = []
    for keys, group in groups.items():
        identity = dict(zip((*GROUP_KEYS, "split"), keys))
        reps = {r["replication"] for r in group}
        seeds = {r["seed"] for r in group}
        if len(group) != len(reps) or (identity["objective"] != "raw" and len(seeds) != len(reps)):
            raise ValueError("Replications must be independently trained checkpoints")
        for key in ("width", "k"):
            values = {r[key] for r in group}
            if len(values) != 1:
                raise ValueError(f"Curve combines different {key} settings")
            identity[key] = values.pop()
        values = dict(n=len(group), seed_status="complete" if reps == set(range(5)) else "incomplete")
        for key in (*STRUCTURE, *METRICS, "model_bytes", "fit_seconds"):
            if key in group[0]:
                data = [r[key] for r in group]
                values[key] = mean(data)
                values[f"{key}_sd"] = stdev(data) if len(data) >= 2 else None
        result.append(identity | values)
    return result


def validation_choices(raw, config, *, datasets=DATASETS, families=NAMES):
    rows = aggregate([r for r in read_rows(raw, include_test=False, datasets=datasets) if r["split"] == "validation"])
    selections = []
    for dataset in datasets:
        for family in families:
            eligible = [r for r in rows if r["dataset"] == dataset and r["objective"] == family
                        and r["cohort"] == "main" and r["seed_status"] == "complete"]
            for study, complexity in (("depth", "depth"), ("leaf", "nodes")):
                choices = [r for r in eligible if r["study"] in (study, "constant")]
                targets = [("nmse", k) for k in config["nmse_targets"]]
                if dataset != "absolute-value":
                    targets += [("agreement", k) for k in config["agreement_targets"]]
                for metric, target in targets:
                    ok = [r for r in choices if (r[metric] <= target if metric == "nmse" else r[metric] >= target)]
                    best = min(ok, key=lambda r: (r[complexity], r["nodes"], r["nmse"])) if ok else None
                    selections.append(dict(dataset=dataset, objective=family, sweep=study, criterion=metric,
                                           target=target, reached=best is not None,
                                           selected_study=best["study"] if best else None,
                                           budget=best["budget"] if best else None,
                                           validation=best[metric] if best else None,
                                           complexity=best[complexity] if best else None))
            reg = [r for r in eligible if r["study"] in ("secondary", "depth_regularized")]
            if reg:
                best = min(reg, key=lambda r: (r["nmse"], r["nodes"], r["depth"],
                                               r["min_samples_leaf"], r["study"], r["budget"]))
                selections.append(dict(dataset=dataset, objective=family, sweep="regularization",
                                       criterion="nmse", target=None, reached=True, selected_study=best["study"],
                                       budget=best["budget"], min_samples_leaf=best["min_samples_leaf"],
                                       validation=best["nmse"], complexity=best["nodes"]))
    return selections


def coverage(raw, config, rows):
    tested = [r for r in rows if r["split"] == "test"]
    groups = defaultdict(list)
    for row in tested:
        groups[tuple(row[k] for k in ("dataset", "cohort", "objective", "study", "min_samples_leaf"))].append(row)
    output = []
    for (dataset, cohort, family, study, minimum), group in sorted(groups.items()):
        refine = dataset_dir(raw, dataset) / "refinement.json"
        budgets = dict(constant=[1], depth=config["depth_budgets"],
                       leaf=config["leaf_budgets"] + (read_json(refine)["budgets"] if refine.exists() else []),
                       secondary=config["secondary_budgets"], depth_regularized=config["secondary_depth_budgets"])[study]
        counts = {budget: sum(r["budget"] == budget for r in group) for budget in budgets}
        sizes = len({r["nodes"] for r in group})
        by_seed = {seed: len({r["nodes"] for r in group if r["tree_seed"] == seed})
                   for seed in {r["tree_seed"] for r in group}}
        output.append(dict(dataset=dataset, cohort=cohort, objective=family, sweep=study,
                           min_samples_leaf=minimum, requested=json_budget(budgets),
                           completed=json_budget(k for k, v in counts.items() if v == 5),
                           seeds=len(by_seed), point_counts=str(counts),
                           distinct_nodes_pooled=sizes, min_distinct_nodes_per_seed=min(by_seed.values()),
                           distinct_depths=len({r["depth"] for r in group}),
                           structurally_saturated=study == "leaf" and sizes < 20))
    return output


def json_budget(values):
    return ", ".join("unlimited" if v is None else str(v) for v in values)


def plots(folder, aggregate_rows, config, teacher_refs):
    data = [r for r in aggregate_rows if r["split"] == "test"]
    if not data:
        return
    folder.mkdir(exist_ok=True)
    figures = (
        ("depth-accuracy", "depth", "budget", "accuracy"), ("depth-nmse", "depth", "budget", "nmse"),
        ("realized-depth-performance", "depth", "depth", None),
        ("nodes-accuracy", "leaf", "nodes", "accuracy"), ("nodes-nmse", "leaf", "nodes", "nmse"),
        ("depth-nodes", "depth", "budget", "nodes"),
    )

    def comparisons(target, names, sweep, xkey, field, datasets, cohort="main"):
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.6*len(datasets), 4.6),
                                 layout="constrained", squeeze=False)
        for ax, dataset in zip(axes[0], datasets):
            metric = field or ("nmse" if dataset == "absolute-value" else "accuracy")
            for family in NAMES:
                eligible = [r for r in data if r["dataset"] == dataset and r["objective"] == family
                            and r["cohort"] == ("main" if family == "raw" else cohort) and metric in r
                            and r["study"] in (sweep, "constant")]
                if not eligible:
                    continue
                budget_order = [0, *config["depth_budgets"]]
                eligible.sort(key=lambda r: (r["study"] != "constant", r["budget"] is None, r["budget"] or 0))
                xs = ([budget_order.index(0 if r["study"] == "constant" else r["budget"]) for r in eligible]
                      if xkey == "budget" else [r[xkey] for r in eligible])
                label = NAMES[family]
                point = eligible[-1]
                if family != "raw":
                    label += f" (w={point['width']}, K={point['k']})"
                n = {r["n"] for r in eligible}
                label += f", n={next(iter(n))}" if len(n) == 1 else f", n={min(n)}–{max(n)}"
                ax.errorbar(xs, [r[metric] for r in eligible],
                            xerr=None if xkey == "budget" else [r.get(f"{xkey}_sd") or 0 for r in eligible],
                            yerr=[r.get(f"{metric}_sd") or 0 for r in eligible], fmt="o-", linewidth=.8,
                            markersize=2.6, color=COLORS[family], alpha=.88, label=label)
            if metric == "accuracy" and dataset in teacher_refs:
                ax.axhline(teacher_refs[dataset]["accuracy"], color="gray", linestyle=":", label="Teacher")
            xlabel = {"budget": "Permitted maximum depth", "nodes": "Realized total nodes",
                      "depth": "Realized maximum depth"}[xkey]
            ylabel = {"accuracy": "Task accuracy", "nmse": "Teacher-output NMSE", "nodes": "Realized total nodes",
                      "agreement": "Teacher-label agreement", "function_nmse": "Absolute-value NMSE",
                      "comparisons_mean": "Mean executed comparisons", "distinct_mean": "Mean distinct features"}[metric]
            ax.set(title=dataset, xlabel=xlabel, ylabel=ylabel)
            if xkey == "budget":
                ticks = [0, 1, 4, 8, 12, 16, 20, 22, 24, 26, 27]
                ax.set_xticks(ticks, [str(budget_order[i]) if budget_order[i] is not None else "Unlimited" for i in ticks],
                              rotation=35)
            if xkey == "nodes":
                ax.set_xscale("log")
            if metric == "nodes":
                ax.set_yscale("log")
            ax.legend(fontsize=7)
        export(fig, target, names)

    for name, sweep, xkey, metric in figures:
        datasets = [d for d in DATASETS if metric != "accuracy" or d != "absolute-value"]
        datasets = [d for d in datasets if any(r["dataset"] == d for r in data)]
        if datasets:
            comparisons(folder, name, sweep, xkey, metric, datasets)
    supplement = folder / "supplementary"
    supplement.mkdir(exist_ok=True)
    for name, metric, datasets in (
        ("teacher-agreement", "agreement", ("dnf", "mnist")),
        ("absolute-value-error", "function_nmse", ("absolute-value",)),
        ("path-length", "comparisons_mean", DATASETS),
        ("distinct-features", "distinct_mean", DATASETS),
    ):
        available = [d for d in datasets if any(r["dataset"] == d for r in data)]
        if available:
            comparisons(supplement, name, "leaf", "nodes", metric, available)
    for cohort in sorted({r["cohort"] for r in data if r["cohort"] != "main"}):
        datasets = sorted({r["dataset"] for r in data if r["cohort"] == cohort})
        comparisons(supplement, f"{cohort}-nodes-nmse", "leaf", "nodes", "nmse", datasets, cohort)



def quality_table(sources):
    rows = []
    for source in sources.values():
        for entry in source["entries"]:
            if "quality" not in entry:
                continue
            q = entry["quality"].copy()
            gaps = q.pop("gaps")
            rows.append({k: entry[k] for k in ("dataset", "objective", "seed", "cohort", "width", "k",
                                               "role", "selected_step", "cutoff")} | q
                        | {"flags": ", ".join(q["flags"])} | {f"gap_{k}": v for k, v in gaps.items()})
    return rows

def outcomes(meta):
    for job in meta["jobs"]:
        response = subprocess.run(["sacct", "-nPX", "-j", str(job["id"]), "-o", "JobID,Partition,State,ExitCode,Elapsed,End"],
                                  text=True, capture_output=True, check=True).stdout.strip()
        job["outcomes"] = [dict(zip(("id", "partition", "state", "exit", "elapsed", "end"), r.split("|")))
                           for r in response.splitlines()]


def publish(raw, config):
    register = read_json(raw / "run.json")
    bundle = Path(register["bundle"])
    metadata_path = bundle / "metadata.json"
    meta = read_json(metadata_path)
    sources = {d: source_for(raw, d) for d in DATASETS if (dataset_dir(raw, d) / "source.json").exists()}
    rows = read_rows(raw)
    aggregates = aggregate(rows)
    write_csv(bundle / "metrics.csv", rows)
    write_csv(bundle / "aggregates.csv", aggregates)
    write_csv(bundle / "coverage.csv", coverage(raw, config, rows))
    save_json(bundle / "source-manifest.json", sources)
    failures = [dict(dataset=d, **f) for d, source in sources.items() for f in source["failures"]]
    write_csv(bundle / "invalid-artifacts.csv", failures)
    costs = []
    for dataset, source in sources.items():
        d, h, o = source["teacher"]["architecture"]
        for r in aggregates:
            if r["dataset"] != dataset or r["split"] != "test" or r["study"] not in ("depth", "leaf", "constant"):
                continue
            if (r["study"] == "depth" and r["budget"] not in (8, 16, None)) or (
                r["study"] == "leaf" and r["budget"] not in (64, 1024, None)
            ):
                continue
            width = r["width"] or 0
            costs.append({k: r[k] for k in (*GROUP_KEYS, "n")} | dict(
                native_affine_macs=d*h+h*o, native_relu_comparisons=h,
                eager_encoder_macs=d*width, eager_gate_comparisons=width,
                traversal_comparisons=r["comparisons_mean"],
                estimated_path_encoder_macs=d*r["distinct_mean"] if width else 0,
                estimated_path_gate_comparisons=r["distinct_mean"] if width else 0))
    write_csv(bundle / "dictionary-quality.csv", quality_table(sources))
    write_csv(bundle / "cost-estimates.csv", costs)
    choices = []
    if (raw / "test-lock.json").exists():
        locked = read_json(raw / "test-lock.json")
        for selection in locked["selections"]:
            candidates = [r for r in aggregates if r["split"] == "test" and r["cohort"] == "main"
                          and all(r[k] == selection[k] for k in ("dataset", "objective", "budget"))
                          and r["study"] == selection["selected_study"]
                          and r["min_samples_leaf"] == selection.get("min_samples_leaf", 1)]
            if candidates:
                row = candidates[0]
                key = selection["criterion"]
                selection |= dict(test=row[key], test_sd=row[f"{key}_sd"], n=row["n"], nodes=row["nodes"], depth=row["depth"])
            choices.append(selection)
    write_csv(bundle / "validation-selected.csv", choices)
    refs = {}
    for dataset, source in sources.items():
        test_bank = dataset_dir(raw, dataset) / "test.json"
        if test_bank.exists() and dataset != "absolute-value":
            from .batchtopk_study import quality_metrics, read_bank
            _, y, task = read_bank(read_json(test_bank))
            refs[dataset] = quality_metrics(y, y, task, source["scaler"])
    plots(bundle / "figures", aggregates, config, refs)

    terminal = {row["entry"] for row in rows if row["split"] == "test"}
    expected_entries = {e["id"] for source in sources.values() for e in source["entries"]}
    counts = {e: sum(r["entry"] == e and r["split"] == "test" for r in rows) for e in expected_entries}
    missing = [{"entry": e, "test_points": counts[e], "validation_points": len(entry_rows(raw, {"id": e}))}
               for e in sorted(expected_entries) if e not in terminal or counts[e] != len(entry_rows(raw, {"id": e}))]
    write_csv(bundle / "incomplete-entries.csv", missing)
    complete = len(sources) == 3 and not failures and not missing and (raw / "test-lock.json").exists()
    lines = ["# Direction 1 — CART with Corrected BatchTopK", "",
             "Each tree predicts the complete frozen teacher output from raw inputs or independently gated BatchTopK "
             "features. Depth and leaf budgets were controlled separately. The model's output is the tree leaf vector.", "",
             f"TEST results are present for {len(terminal)} of {len(expected_entries)} registered representations and seeds. "
             f"Invalid or missing dictionary artifacts: {len(failures)}. Incomplete tree replicas: {len(missing)}.", "",
             "Uncertainty is mean ± sample SD across paired training seeds, conditional on a frozen teacher and "
             "data split. Curves retain all evaluated points, including ties and nonmonotonic regions. Arithmetic "
             "and selected-feature costs are estimates.", "", "## Source and quality notes", ""]
    for dataset, source in sources.items():
        main = [e for e in source["entries"] if e["cohort"] == "main" and "quality" in e]
        sizes = ", ".join(f"{NAMES[f]} w={next((r['width'] for r in main if r['objective']==f), 'missing')}"
                          for f in NAMES if f != "raw")
        limitations = sum(bool(e["quality"]["flags"]) for e in main)
        lines.append(f"- **{dataset}** uses {source['source_run_id']}. Main K={config['sources'][dataset]['primary_k']}. "
                     f"{sizes}. {limitations}/{len(main)} main dictionary seeds have a quality flag. "
                     f"{source['test_exposure']}")
    lines += ["", "## Validation-selected operating points", "",
              "| Dataset | Curve | Target | Method | Validation complexity | TEST performance |",
              "| --- | --- | --- | --- | ---: | ---: |"]
    for row in choices:
        if row["criterion"] != "nmse" or row["sweep"] not in ("depth", "leaf") or row["target"] != .05:
            continue
        score = f"{row['test']:.4g} ± {row['test_sd']:.2g}" if row.get("test_sd") is not None else "Pending"
        complexity = f"{row['complexity']:.1f}" if row["reached"] else "Not reached"
        lines.append(f"| {row['dataset']} | {row['sweep']} | NMSE ≤ 0.05 | {NAMES[row['objective']]} | {complexity} | {score} |")
    lines += ["", "## Figures", ""]
    for name in ("depth-accuracy", "depth-nmse", "realized-depth-performance", "nodes-accuracy", "nodes-nmse", "depth-nodes"):
        if (bundle / "figures" / f"{name}.png").exists():
            lines.extend((f"![{name}](figures/{name}.png)", "", f"[PDF](figures/{name}.pdf)", ""))
    lines += ["[Per-seed metrics](metrics.csv) · [Aggregates](aggregates.csv) · [Coverage](coverage.csv) · "
              "[Dictionary quality](dictionary-quality.csv) · [Validation choices](validation-selected.csv) · "
              "[Costs](cost-estimates.csv) · [Sources](source-manifest.json) · [Logs](logs/) · [Resume](RESUME.md)", ""]
    atomic(bundle / "SUMMARY.md", lambda p: p.write_text("\n".join(lines)))
    outcomes(meta)
    meta.update(status="incomplete", review_pending=complete, tested_entries=len(terminal),
                expected_entries=len(expected_entries), collected_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint_paths=[e["checkpoint"] for source in sources.values() for e in source["entries"]
                                  if e.get("checkpoint")])
    save_json(metadata_path, meta)
    index(bundle, meta["status"], HEADING)
