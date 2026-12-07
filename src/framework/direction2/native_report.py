"""Paired CART aggregation at matched budgets and validation-selected targets."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re
from statistics import mean, stdev
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..absolute_value.quality_report import update_latest
from ..direction1.artifacts import atomic, read_json, save_json
from ..direction1.cart import batchtopk_report as report
from ..direction1.cart import batchtopk_study as cart
from ..direction1.cart.batchtopk_sources import DATASETS, FAMILIES
from ..direction1.dictionary.repair_report import index

HEADING = "## Direction 2 — Native C Constraints and CART"
ARMS = {"dense": "-", "sparse": "--", "raw": "-"}
MARKERS = {"dense": "o", "sparse": "^", "raw": "x", "source": "s",
           "supplementary-dense": "D", "supplementary-sparse": "v"}
NAMES = report.NAMES | {"tc": "TC — output-C constraints", "joint": "Joint — input-C constraints"}


def read_rows(raw, include_test=True):
    entry_map = {e["id"]: e for dataset in DATASETS
                 if (cart.dataset_dir(raw, dataset) / "source.json").exists()
                 for e in cart.source_for(raw, dataset)["entries"]}
    return [row | {"arm": entry_map[row["entry"]].get("arm", "raw"),
                   "density": entry_map[row["entry"]].get("quality", {}).get("achieved_density")}
            for row in report.read_rows(raw, include_test=include_test)]


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        identity = tuple(row[key] for key in report.GROUP_KEYS) + (row["split"], row["arm"])
        groups[identity].append(row)
    result = []
    for identity, group in groups.items():
        densities = [r["density"] for r in group if r.get("density") is not None]
        result.append(report.aggregate(group)[0] | {"arm": identity[-1],
                                                    "density": mean(densities) if densities else None})
    return result


def curve_label(point):
    arm = point["arm"]
    name = {"raw": "Raw CART", "dense": "Dense", "sparse": "C-sparse",
            "source": "Source", "supplementary-dense": "Dense, earlier stage",
            "supplementary-sparse": "C-sparse, earlier stage"}[arm]
    density = point.get("density")
    suffix = f", C density {density:.1%}" if density is not None else ""
    return f"{name}{suffix}"


def depth_overview(folder, rows, config, refs, *, split="test", realized=False):
    """Give each family its own panel and each measured sparsity its own curve."""
    created = []
    budgets = config["depth_budgets"]
    unlimited = max(n for n in [0, *budgets] if n is not None) + 6
    for dataset in DATASETS:
        for k in [*config["primary_k"][dataset], *config["supplementary_k"].get(dataset, [])]:
            candidates = [r for r in rows if r["dataset"] == dataset and r["split"] == split and r["k"] == k
                          and r["study"] in ("depth", "constant")
                          and r["arm"] not in ("raw", "source")]
            if not candidates:
                continue
            metrics = ("nmse",) if dataset == "absolute-value" else ("accuracy", "nmse")
            for metric in metrics:
                fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False, layout="constrained")
                for ax, family in zip(axes.flat, FAMILIES):
                    series = defaultdict(list)
                    for point in candidates:
                        if point["objective"] == family:
                            series[point["arm"], point["cohort"]].append(point)
                    sparse_index = 0
                    for (arm, cohort), points in sorted(series.items()):
                        points.sort(key=lambda r: (r["study"] != "constant", r["budget"] is None,
                                                   r["budget"] or 0))
                        x = [0 if p["study"] == "constant" else
                             (unlimited if p["budget"] is None else p["budget"]) for p in points]
                        sparse = arm.endswith("sparse")
                        if sparse:
                            marker = ("^", "v", "P", "*")[sparse_index % 4]
                            style = ("--", "-.", ":", "--")[sparse_index % 4]
                            sparse_index += 1
                            density = points[0].get("density")
                            label = (f"{1 - density:.1%} C-sparse ({density:.1%} retained)"
                                     if density is not None else "C-sparse")
                        else:
                            marker, style = MARKERS[arm], "-"
                            label = "Dense" if arm == "dense" else "Dense (matched earlier stage)"
                        if realized:
                            x = [p["depth"] for p in points]
                        counts = [r["n"] for r in points]
                        count = str(counts[0]) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
                        ax.errorbar(x, [r[metric] for r in points],
                                    yerr=[r.get(f"{metric}_sd") or 0 for r in points],
                                    xerr=[r.get("depth_sd") or 0 for r in points] if realized else None,
                                    color=report.COLORS[family], marker=marker, linestyle=style,
                                    markersize=4, linewidth=1, label=f"{label} · n={count}")
                    if metric == "accuracy" and dataset in refs:
                        ax.axhline(refs[dataset], color="gray", linestyle=":", label="Teacher")
                    ticks = [n for n in (0, 4, 8, 12, 16, 20, 32, 48, 64) if n == 0 or n in budgets]
                    if any(r["budget"] is None and r["study"] == "depth" for r in candidates):
                        ticks.append(unlimited)
                    if not realized:
                        ax.set_xticks(ticks, ["∞" if x == unlimited else str(x) for x in ticks])
                    ax.set(title=NAMES[family], xlabel="Realized maximum CART depth" if realized
                           else "Permitted maximum CART depth",
                           ylabel="Teacher-output NMSE" if metric == "nmse" else "Task accuracy")
                    if series:
                        ax.legend(fontsize=8)
                    else:
                        ax.text(.5, .5, "No qualified dictionary pair", transform=ax.transAxes, ha="center")
                fig.suptitle(f"{dataset} · K={k} · {split.title()}" +
                             (" (partial sweeps)" if split == "validation" else ""))
                depth = "realized-depth" if realized else "depth"
                token = f"{dataset}-k{k}-{split}-family-{depth}-{metric}"
                report.export(fig, folder, token)
                created.append(token)
    return created


def validation_choices(raw, config):
    groups = defaultdict(list)
    for row in read_rows(raw, include_test=False):
        if row["split"] == "validation" and row["arm"] in ("dense", "sparse"):
            groups[(row["dataset"], row["objective"], row["k"], row["seed"], row["arm"])].append(row)
    selections = []
    for (dataset, family, k, seed, arm), rows in sorted(groups.items()):
        for sweep, complexity in (("depth", "depth"), ("leaf", "nodes")):
            candidates = [r for r in rows if r["study"] in (sweep, "constant")]
            metrics = [("nmse", target) for target in config["nmse_targets"]]
            if dataset != "absolute-value":
                metrics += [("agreement", target) for target in config["agreement_targets"]]
            for metric, target in metrics:
                qualified = [r for r in candidates if
                             (r[metric] <= target if metric == "nmse" else r[metric] >= target)]
                chosen = min(qualified, default=None, key=lambda r: (r[complexity], r["nodes"], r["nmse"]))
                selection = dict(dataset=dataset, objective=family, k=k, seed=seed, arm=arm,
                                 sweep=sweep, criterion=metric, target=target, reached=chosen is not None)
                if chosen is not None:
                    selection.update({key: chosen[key] for key in ("entry", "study", "budget", "min_samples_leaf",
                                                                   "nodes", "depth")}, validation=chosen[metric])
                selections.append(selection)
    return selections


def paired_differences(selections):
    pairs = defaultdict(dict)
    for row in selections:
        key = tuple(row[k] for k in ("dataset", "objective", "k", "seed", "sweep", "criterion", "target"))
        pairs[key][row["arm"]] = row
    per_seed, groups = [], defaultdict(list)
    for key, arms in pairs.items():
        row = dict(zip(("dataset", "objective", "k", "seed", "sweep", "criterion", "target"), key))
        for arm in ("dense", "sparse"):
            row[f"{arm}_reached"] = arms.get(arm, {}).get("reached", False)
        if row["dense_reached"] and row["sparse_reached"]:
            for field in ("nodes", "depth", "test"):
                if all(field in arm for arm in arms.values()):
                    row[f"delta_{field}"] = arms["sparse"][field] - arms["dense"][field]
        per_seed.append(row)
        groups[key[:3] + key[4:]].append(row)
    pooled = []
    for key, rows in groups.items():
        row = dict(zip(("dataset", "objective", "k", "sweep", "criterion", "target"), key))
        row.update(successful_seeds=len(rows), both_reached=sum(
            r["dense_reached"] and r["sparse_reached"] for r in rows))
        for field in ("delta_nodes", "delta_depth", "delta_test"):
            values = [r[field] for r in rows if field in r]
            row[field] = mean(values) if values else None
            row[f"{field}_sd"] = stdev(values) if len(values) > 1 else None
        pooled.append(row)
    return per_seed, pooled


def quality_records(raw):
    quality, audit, decisions = [], [], []
    for mode in ("development", "evaluation"):
        for path in sorted((raw / mode).glob("*/pair.json")):
            result = read_json(path)
            entry = result["parent"]
            keys = {key: entry[key] for key in ("dataset", "objective", "k", "seed")}
            width = entry["width"] if "width" in entry else entry["settings"]["width"]
            base = keys | {"width": width, "phase": mode, "parent_sha256": entry["checkpoint_sha256"],
                           "job": result.get("job"), "gpu": result.get("gpu"),
                           "peak_gpu_bytes": result.get("peak_gpu_bytes"), "seconds": result.get("seconds")}
            stages = result["stages"]
            if result["failure"] or not stages:
                decisions.append(base | dict(accepted=False, failure=result["failure"]))
            for row in stages:
                common = base | {key: row[key] for key in ("stage", "requested_density", "accepted")}
                decisions.append(common | dict(issues=row.get("issues"), dense=row.get("dense", {}).get("issues"),
                                               sparse=row.get("sparse", {}).get("issues")))
                for arm in ("dense", "sparse"):
                    if arm not in row:
                        continue
                    item = row[arm]
                    identity = common | {"arm": arm}
                    for split in ("fit", "validation"):
                        quality.append(identity | {"split": split} | item[split] | {
                            k: item[k] for k in ("train_dead", "dead_window", "native_replacement_nmse",
                                                  "native_replacement_pass", "gaps")})
                    audit.append(identity | {k: v for k, v in item.items() if k not in ("fit", "validation", "gaps")})
    return quality, audit, decisions


def figures(folder, rows, quality, audit, config, refs):
    folder.mkdir(exist_ok=True)
    created = depth_overview(folder, rows, config, refs)
    created.extend(depth_overview(folder, rows, config, refs, realized=True))
    specs = (("permitted-depth-accuracy", "depth", "budget", "accuracy"),
             ("permitted-depth-nmse", "depth", "budget", "nmse"),
             ("realized-depth-mse", "depth", "depth", "mse"),
             ("nodes-accuracy", "leaf", "nodes", "accuracy"),
             ("nodes-nmse", "leaf", "nodes", "nmse"),
             ("realized-depth", "depth", "depth", None))
    for dataset in DATASETS:
        for k in [*config["primary_k"][dataset], *config["supplementary_k"].get(dataset, [])]:
            supplementary = [
                ("source-reference", "leaf", "nodes", "nmse", ("raw", "dense", "sparse", "source")),
                ("stage-1-strength", "leaf", "nodes", "nmse", ("raw", "supplementary-dense", "supplementary-sparse")),
            ]
            studies = [(*spec, tuple(ARMS)) for spec in specs] + supplementary
            for name, sweep, xfield, metric, selected_arms in studies:
                metric = metric or ("nmse" if dataset == "absolute-value" else "accuracy")
                if metric == "accuracy" and dataset == "absolute-value":
                    continue
                candidate = [r for r in rows if r["dataset"] == dataset and r["split"] == "test"
                             and r["arm"] in selected_arms and (r["k"] == k or r["arm"] == "raw")
                             and r["study"] in (sweep, "constant")]
                if not candidate or (name == "source-reference" and not any(r["arm"] == "source" for r in candidate)
                                     or name == "stage-1-strength" and not any(
                                         r["arm"].startswith("supplementary-") for r in candidate)):
                    continue
                fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
                budgets = [0, *config["depth_budgets"]]
                for ax, family in zip(axes.flat, FAMILIES):
                    for arm in selected_arms:
                        base_arm = arm.removeprefix("supplementary-")
                        style = ARMS.get(base_arm, ":")
                        points = [r for r in candidate if r["arm"] == arm and
                                  r["objective"] == (family if arm != "raw" else "raw")]
                        points.sort(key=lambda r: (r["study"] != "constant", r["budget"] is None, r["budget"] or 0))
                        if not points:
                            continue
                        xs = [budgets.index(0 if r["study"] == "constant" else r["budget"]) if xfield == "budget"
                              else r[xfield] for r in points]
                        label = curve_label(points[0])
                        ax.errorbar(xs, [r[metric] for r in points],
                                    xerr=None if xfield == "budget" else [r[f"{xfield}_sd"] or 0 for r in points],
                                    yerr=[r[f"{metric}_sd"] or 0 for r in points], linestyle=style,
                                    color=report.COLORS[family if arm != "raw" else "raw"],
                                    linewidth=1 if arm != "raw" else .6, marker=MARKERS[arm], markersize=3,
                                    label=f"{label} (n={points[0]['n']})")
                    if not any(r["objective"] == family and r["arm"] != "raw" for r in candidate):
                        ax.text(.5, .85, "No qualified pair", transform=ax.transAxes, ha="center")
                    if metric == "accuracy" and dataset in refs:
                        ax.axhline(refs[dataset], color="gray", linestyle=":", label="Teacher")
                    if metric == "nmse":
                        ax.axhline(0, color="gray", linestyle=":", label="Teacher")
                    if xfield == "nodes":
                        ax.set_xscale("log")
                    if xfield == "budget":
                        ticks = sorted(set(range(0, len(budgets), 4)) | {len(budgets) - 1})
                        ax.set_xticks(ticks, [budgets[i] if budgets[i] is not None else "Unlimited" for i in ticks])
                    ax.set(title=NAMES[family], xlabel={"budget": "Permitted maximum depth", "depth": "Realized depth",
                                                       "nodes": "Realized total nodes"}[xfield],
                           ylabel={"nmse": "Teacher-output NMSE", "mse": "Teacher-output MSE", "accuracy": "Task accuracy"}[metric])
                    if ax.get_legend_handles_labels()[0]:
                        ax.legend(fontsize=7)
                fig.suptitle(f"{dataset}, K={k}")
                token = f"{dataset}-k{k}-{name}"
                report.export(fig, folder, token)
                created.append(token)
            samples = [r for r in quality if r["dataset"] == dataset and r["k"] == k and r["split"] == "validation"
                       and r["phase"] == "development"]
            structural = {(r["objective"], r["seed"], r["stage"], r["arm"]): r["achieved_density"] for r in audit
                          if r["dataset"] == dataset and r["k"] == k and r["phase"] == "development"}
            if samples:
                fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
                for ax, family in zip(axes.flat, FAMILIES):
                    fields = {"sae": ("lx",), "tc": ("ly",), "joint": ("lx", "ly"), "oa": ("lx", "oa")}[family]
                    family_samples = [r for r in samples if r["objective"] == family]
                    if not family_samples:
                        ax.text(.5, .5, "No continued development pair", transform=ax.transAxes, ha="center")
                    values = []
                    for metric in fields:
                        limit = config["quality"]["input_nmse" if metric == "lx" else "output_nmse"]
                        label = {"lx": "Input reconstruction", "ly": "Direct teacher prediction",
                                 "oa": "Teacher through reconstructed input"}[metric]
                        for arm in ("dense", "sparse"):
                            series = [r for r in family_samples if r["arm"] == arm]
                            if not series:
                                continue
                            xs = [structural[(family, r["seed"], r["stage"], arm)] for r in series]
                            ys = [r[metric] for r in series]
                            values.extend(val for val in ys if val > 0)
                            ax.plot(xs, ys, ARMS[arm], marker=MARKERS[arm], markersize=3,
                                    color=report.COLORS[family], alpha=.95 if metric == fields[0] else .65,
                                    label=f"{label}, {arm}")
                        ax.axhline(limit, linestyle=":", color="gray")
                        values.append(limit)
                    if max(values) >= 50 * min(values):
                        ax.set_yscale("log")
                    ax.set(title=NAMES[family], xlabel="Achieved structural C density", ylabel="Validation NMSE",
                           xlim=(min(config["densities"]) - .02, 1.02))
                    if family_samples:
                        ax.legend(fontsize=7)
                fig.suptitle(f"{dataset}, K={k}. Dotted lines show absolute quality limits.")
                token = f"{dataset}-k{k}-dictionary-density"
                report.export(fig, folder, token)
                created.append(token)
    return created


def publish(raw, config):
    registration = read_json(raw / "run.json")
    bundle = Path(registration["bundle"])
    meta_path = bundle / "metadata.json"
    meta = read_json(meta_path)
    rows = read_rows(raw)
    pooled = aggregate(rows)
    quality, audit, decisions = quality_records(raw)
    test = {(r["entry"], r["study"], r["budget"], r["min_samples_leaf"]): r for r in rows if r["split"] == "test"}
    locked = read_json(raw / "test-lock.json")["selections"] if (raw / "test-lock.json").exists() else []
    for choice in locked:
        if choice["reached"]:
            selected = test.get(tuple(choice[k] for k in ("entry", "study", "budget", "min_samples_leaf")))
            if selected:
                choice["test"] = selected[choice["criterion"]]
    differences, delta_pooled = paired_differences(locked)
    outputs = {"metrics": rows, "aggregates": pooled, "dictionary-quality": quality, "constraint-audit": audit,
               "accepted-and-rejected-settings": decisions, "validation-selected": locked,
               "paired-complexity-differences": differences, "paired-complexity-aggregates": delta_pooled,
               "coverage": report.coverage(raw, config, [r | {"objective": r["objective"] + "/" + r["arm"]}
                                                        for r in rows])}
    for name, data in outputs.items():
        report.write_csv(bundle / f"{name}.csv", data)
    sources = {dataset: cart.source_for(raw, dataset) for dataset in DATASETS
               if (cart.dataset_dir(raw, dataset) / "source.json").exists()}
    save_json(bundle / "source-manifest.json", sources)
    refs = {}
    for dataset, source in sources.items():
        path = cart.dataset_dir(raw, dataset) / "test.json"
        if path.exists() and dataset != "absolute-value":
            _, teacher, task = cart.read_bank(read_json(path))
            refs[dataset] = cart.quality_metrics(teacher, teacher, task, source["scaler"])["accuracy"]
    images = figures(bundle / "figures", pooled, quality, audit, config, refs)
    expected = {e["id"] for source in sources.values() for e in source["entries"]}
    fit_counts = Counter(r["entry"] for r in rows if r["split"] == "validation")
    test_counts = Counter(r["entry"] for r in rows if r["split"] == "test")
    completed = {entry for entry in expected if test_counts[entry] and fit_counts[entry] == test_counts[entry]}
    by_id = {entry["id"]: entry for source in sources.values() for entry in source["entries"]}
    paired_activity = []
    for entry in by_id.values():
        if entry.get("arm") != "sparse":
            continue
        dense = by_id[entry["id"].replace("-sparse-stage", "-dense-stage")]
        paired_activity.append(dict(dataset=entry["dataset"], objective=entry["objective"], k=entry["k"],
                                    seed=entry["seed"], width=entry["width"], stage=entry["stage"],
                                    dense_l0=dense["quality"]["validation"]["l0"],
                                    sparse_l0=entry["quality"]["validation"]["l0"],
                                    active_c_density=entry["quality"]["active_density"],
                                    c_density=entry["quality"]["achieved_density"], interface=entry["quality"]["interface"]))
    report.write_csv(bundle / "paired-activity.csv", paired_activity)
    counts = Counter((r["dataset"], r["objective"], r["k"]) for source in sources.values()
                     for r in source["entries"] if r.get("arm") == "sparse" and r["id"] in completed
                     and r["id"].replace("-sparse-stage", "-dense-stage") in completed)
    lines = ["# Native decoder-induced C constraints and CART", "",
             "The comparison tests whether encoder adaptation under decoder-induced constraints reduces the "
             "complexity of a multi-output tree at comparable frozen-teacher fidelity.", "",
             "CART consumes independently thresholded codes of the original input. TC uses the identifiable "
             "output-C interface. Joint constrains the reconstruction branch and preserves the independent "
             "prediction head. Error bars show sample SD across paired seeds.", "",
             f"Complete TEST sweeps: {len(completed)} of {len(expected)} registered representations.", "",
             "| Dataset | Family | K | Complete paired seeds |", "| --- | --- | ---: | ---: |"]
    for dataset in DATASETS:
        for k in [*config["primary_k"][dataset], *config["supplementary_k"].get(dataset, [])]:
            for family in FAMILIES:
                lines.append(f"| {dataset} | {NAMES[family]} | {k} | {counts[(dataset, family, k)]}/5 |")
    lines += ["", "## Quality and complexity", "",
              "Negative differences indicate fewer nodes or less realized depth for constrained continuations. "
              "Operating points were chosen on validation. Rows with either arm below the target are recorded as "
              "not reached in the per-seed file.", ""]
    if delta_pooled:
        lines += ["| Dataset | Family | K | Target | Both reached | Sparse − dense |",
                  "| --- | --- | ---: | --- | ---: | --- |"]
        for row in delta_pooled:
            if row["criterion"] != "nmse" or row["target"] != .05:
                continue
            field = "nodes" if row["sweep"] == "leaf" else "depth"
            value, sd = row[f"delta_{field}"], row[f"delta_{field}_sd"]
            effect = "Not reached" if value is None else f"{value:+.2f} {field}"
            if sd is not None:
                effect += f" (SD {sd:.2f})"
            lines.append(f"| {row['dataset']} | {NAMES[row['objective']]} | {row['k']} | NMSE ≤ .05 | "
                         f"{row['both_reached']}/{row['successful_seeds']} | {effect} |")
    else:
        lines.append("No paired complexity estimate is available.")
    rejected = Counter(reason for row in decisions if not row["accepted"]
                       for reason in ([row["failure"]] if row.get("failure") else
                                      sum((row.get(key) or [] for key in ("issues", "dense", "sparse")), [])))
    if rejected:
        lines += ["", "Recorded quality or feasibility failures", ""]
        lines.extend(f"- {reason} ({n})" for reason, n in rejected.most_common())
    lines += ["", "## TEST exposure", ""]
    lines.extend(f"- {dataset}. {source['test_exposure']}" for dataset, source in sources.items())
    lines += ["", "The independent Direction 1 CART campaign targets the same established TEST partitions."]
    lines += ["", "## Results files", ""]
    lines.extend(f"- [{name}]({name}.csv)" for name in outputs)
    lines += ["- [Paired activity and C density](paired-activity.csv)", "- [Source manifest](source-manifest.json)", "- [Logs](logs/)", "- [Resume](RESUME.md)", "",
              "## Figures", ""]
    for token in images:
        lines.extend((f"![{token}](figures/{token}.png)", "", f"[PDF](figures/{token}.pdf)", ""))
    atomic(bundle / "SUMMARY.md", lambda p: p.write_text("\n".join(lines)))
    report.outcomes(meta)
    meta.update(status="incomplete", review_pending=bool(expected and expected == completed),
                complete_test_entries=len(completed), expected_entries=len(expected),
                collected_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint_paths=[e["native_checkpoint"] for source in sources.values()
                                  for e in source["entries"] if "native_checkpoint" in e])
    save_json(meta_path, meta)
    index(bundle, meta["status"], HEADING)


def finalize(bundle):
    """Record publication after the summary and the figure formats are reviewed."""
    path = bundle / "metadata.json"
    meta = read_json(path)
    if not meta.get("review_pending"):
        raise ValueError("The experiment has no complete report awaiting review")
    required = ["config.yaml", "SUMMARY.md", "metrics.csv", "source-manifest.json", "logs", "figures",
                "dictionary-quality.csv", "constraint-audit.csv", "accepted-and-rejected-settings.csv",
                "paired-complexity-differences.csv"]
    summary = (bundle / "SUMMARY.md").read_text()
    for relative in required + re.findall(r"\]\(([^:)]+)\)", summary):
        if not (bundle / relative).exists():
            raise ValueError(f"Missing published artifact: {relative}")
    for plot in (bundle / "figures").glob("*.png"):
        if not plot.with_suffix(".pdf").is_file():
            raise ValueError(f"Missing PDF: {plot.name}")
    if not any(job["stage"] == "report" for job in meta["jobs"]):
        raise ValueError("No registered report job is available for review")
    report.outcomes(meta)
    pending = [str(job["id"]) for job in meta["jobs"] if not job["outcomes"] or any(
        row["state"] != "COMPLETED" or row["exit"] != "0:0" for row in job["outcomes"])]
    if pending:
        raise ValueError(f"Slurm stages without successful completion: {', '.join(pending)}")
    completed = max(datetime.fromisoformat(row["end"]).replace(tzinfo=ZoneInfo("America/New_York"))
                    for job in meta["jobs"] for row in job["outcomes"])
    meta.update(status="completed", completed_at_utc=completed.astimezone(timezone.utc).isoformat(),
                summary_validated_at_utc=datetime.now(timezone.utc).isoformat(), review_pending=False)
    save_json(path, meta)
    index(bundle, "completed", HEADING)
    update_latest(bundle.parents[2])
