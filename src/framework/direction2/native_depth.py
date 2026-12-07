"""Versioned native-C depth study over original dictionaries and individual stages."""

import argparse
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from matplotlib import pyplot as plt

from ..direction1.artifacts import digest, read_json, save_json, atomic
from ..direction1.cart import batchtopk_report as report, batchtopk_study as cart
from ..direction1.cart.batchtopk_sources import (
    DATASETS, FAMILIES, checked_encoder, frozen_teacher, verified_file, verify_invariance,
)
from ..direction1.dictionary.repair_report import index
from .native_campaign import evaluation_parents, group_key, parent_source, run_pair, source_directory
from .native_report import NAMES
from .native_training import NativeDictionary, certificate, configure

HEADING = "## Direction 2 — Native C CART Depth by Sparsity"
COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#A6761D", "#6A3D9A")
MARKERS = ("^", "s", "D", "v", "P", "h", "*")


def freeze(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Frozen record changed: {path}")
    else:
        save_json(path, payload)


def planned_stages(result, diagnostic):
    return [row["stage"] for row in result["stages"]
            if all(arm in row for arm in ("dense", "sparse"))
            and (row["accepted"] or diagnostic)]


def previous_stage(prior, entry, stage, density):
    location = prior / "evaluation" / entry["id"]
    path = location / f"stage-{stage}.json"
    if not path.exists():
        return None
    row = read_json(path)
    if row["requested_density"] != density or row["stage"] != stage:
        raise ValueError("Prior density differs")
    for arm in ("dense", "sparse"):
        item = row[arm]
        state = torch.load(verified_file(item["checkpoint"], item["checkpoint_sha256"]),
                           map_location="cpu", weights_only=True)
        parent = state["identity"]["parent"]
        if parent["source_sha256"] != entry["checkpoint_sha256"] or parent["arm"] != arm or parent["stage"] != stage:
            raise ValueError("Prior checkpoint lineage differs")
    return row


def plan(raw, config):
    prior = Path(config["prior_raw"])
    choices = {}
    for dataset in DATASETS:
        source = parent_source(prior, dataset)
        path = source_directory(raw, dataset)
        path.parent.mkdir(parents=True, exist_ok=True)
        freeze(path, source)
        for family in FAMILIES:
            for k in config["primary_k"][dataset] + config["supplementary_k"].get(dataset, []):
                name = f"{dataset}-{family}-k{k}"
                record = prior / "development" / name / "pair.json"
                result = read_json(record)
                qualified = planned_stages(result, False)
                runnable = planned_stages(result, config["diagnostic_completed_stages"])
                choices[name] = dict(stage=max(runnable), stages=runnable, qualified=qualified,
                                     supplementary_stages=[], evidence_sha256=digest(record)) if runnable else None
    freeze(raw / "recipe-lock.json", dict(config_sha256=digest(raw / "config.yaml"), choices=choices))


def recovered_entry(row, entry, arm):
    stage = row["stage"]
    item = row[arm]
    path = Path(item["checkpoint"]).parent
    cp = path / "cart-checkpoint.pt"
    encoder = path / "encoder.pt"
    adapter = torch.load(cp, map_location="cpu", weights_only=True)
    native = verified_file(item["checkpoint"], item["checkpoint_sha256"])
    metadata = adapter["identity"]["provenance"]
    if metadata["parent_sha256"] != entry["checkpoint_sha256"] or metadata["native_checkpoint_sha256"] != digest(native):
        raise ValueError("Continuation adapter lineage differs")
    verified_file(path / "native-c.pt", metadata["native_export_sha256"])
    state = torch.load(native, map_location="cpu", weights_only=True)
    for key in adapter["best"]:
        torch.testing.assert_close(adapter["best"][key], state["selected"][key], rtol=0, atol=0)
    return entry | dict(id=f"{entry['id']}-{arm}-stage{stage}", arm=arm, stage=stage,
                        cohort=f"k{entry['k']}-stage{stage}", checkpoint=str(cp), checkpoint_sha256=digest(cp),
                        encoder=str(encoder), encoder_sha256=digest(encoder), checkpoint_provenance=metadata,
                        selected_index=adapter["best_index"], cutoff=float(state["selected"]["encoder.cutoff"]),
                        native_checkpoint=str(native), native_checkpoint_sha256=digest(native), quality=item,
                        cumulative_updates=stage * state["step"])


def check_native(entry, teacher, fit, protocol):
    model = NativeDictionary(*fit, entry["settings"])
    parent = torch.load(entry["parent_checkpoint"], map_location="cpu", weights_only=True)["best"]
    configure(model, teacher, fit[0], parent, protocol)
    state = torch.load(entry["native_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["selected"])
    audit = certificate(model, teacher, fit[0], state["support"], protocol)
    stored = torch.load(Path(entry["encoder"]).with_name("native-c.pt"), map_location="cpu", weights_only=True)
    for key in ("C", "sparse_C", "bias"):
        torch.testing.assert_close(audit[key], stored[key], atol=protocol["structural_atol"],
                                   rtol=protocol["structural_rtol"])
    density = float(state["support"].double().mean())
    if density != entry["quality"]["achieved_density"]:
        raise ValueError("Structural density differs from stored mask")
    return 1 - density


def register_dataset(raw, config, dataset):
    source = parent_source(raw, dataset)
    old = Path(config["prior_raw"])
    choices = read_json(raw / "recipe-lock.json")["choices"]
    x, y, _ = cart.read_bank(source["banks"]["fit"])
    teacher = frozen_teacher(dataset, source["teacher"])
    fit = tuple(torch.from_numpy(np.array(a)) for a in (x, y))
    representations, coverage = [], []
    for entry in evaluation_parents(raw, dataset):
        base = {k: entry[k] for k in ("id", "dataset", "objective", "k", "width", "seed", "checkpoint_sha256")}
        try:
            verified_file(entry["metrics_path"], entry["metrics_sha256"])
            verify_invariance(checked_encoder(entry), x)
        except (ValueError, OSError, AssertionError, RuntimeError) as exc:
            coverage.append(base | dict(stage=0, status="invalid", reason=str(exc)))
            baseline_valid = False
        else:
            baseline_valid = True
            flags = entry["quality"]["flags"]
            representations.append(entry | dict(arm="ordinary", stage=0, requested_sparsity=0.,
                                                achieved_sparsity=0., cumulative_updates=0,
                                                quality_pass=not flags, quality_flags=flags))
            coverage.append(base | dict(stage=0, requested_sparsity=0., achieved_sparsity=0.,
                                        status="ordinary" if not flags else "ordinary flagged", reason=flags))
        plan_entry = choices[group_key(entry)]
        pair_path = raw / "evaluation" / entry["id"] / "pair.json"
        result = read_json(pair_path) if pair_path.exists() else dict(stages=[], failure=None)
        stages = {r["stage"]: r for r in result["stages"]}
        for stage, density in enumerate(config["densities"][1:], 1):
            wanted = round(1 - density, 6)
            info = base | dict(stage=stage, requested_sparsity=wanted)
            try:
                row = stages.get(stage) or previous_stage(old, entry, stage, density)
            except (ValueError, OSError, AssertionError, RuntimeError) as exc:
                coverage.append(info | dict(status="invalid", reason=str(exc)))
                continue
            if not baseline_valid or row is None or any(arm not in row for arm in ("dense", "sparse")):
                reason = (result["failure"] or ("No certified development checkpoint" if not plan_entry
                          else "Stage unavailable or constrained path stopped"))
                coverage.append(info | dict(status="missing", reason=reason))
                continue
            try:
                arms = {}
                for arm in ("dense", "sparse"):
                    variant = recovered_entry(row, entry, arm) | {"parent_checkpoint": entry["checkpoint"]}
                    verify_invariance(checked_encoder(variant), x)
                    achieved = check_native(variant, teacher, fit, config["training"])
                    arms[arm] = variant | dict(requested_sparsity=wanted, achieved_sparsity=achieved)
            except (ValueError, OSError, AssertionError, RuntimeError) as exc:
                coverage.append(info | dict(status="invalid", reason=str(exc)))
                continue
            if arms["sparse"]["achieved_sparsity"] <= 0:
                coverage.append(info | dict(status="infeasible", reason="No verified structural zeros"))
                continue
            flags = list(dict.fromkeys(row["dense"]["issues"] + row["sparse"]["issues"] + row["issues"]))
            is_qualified = bool(plan_entry and stage in plan_entry["qualified"] and row["accepted"]
                                and not entry["quality"]["flags"])
            if not is_qualified and not flags:
                flags = ["Source or development setting did not meet quality gate"]
            for arm, variant in arms.items():
                representations.append(variant | dict(quality_pass=is_qualified, quality_flags=flags))
            coverage.append(info | dict(status="qualified" if is_qualified else "diagnostic", reason=flags,
                                        achieved_sparsity=arms["sparse"]["achieved_sparsity"],
                                        checkpoint_sha256=arms["sparse"]["checkpoint_sha256"],
                                        cumulative_updates=arms["sparse"]["cumulative_updates"]))
    for failure in source["failures"]:
        if failure["id"] in {r["id"] for r in coverage}:
            continue
        fields = failure["id"].removeprefix(dataset + "-").split("-")
        if len(fields) != 3:
            continue
        family, k, seed = fields
        for stage, density in enumerate(config["densities"]):
            coverage.append(dict(id=failure["id"], dataset=dataset, objective=family, k=int(k[1:]),
                                 seed=int(seed[1:]), stage=stage, requested_sparsity=round(1-density, 6),
                                 status="missing", reason=failure["reason"]))
    directory = cart.dataset_dir(raw, dataset)
    freeze(directory / "source.json", source | dict(entries=representations))
    freeze(directory / "coverage.json", coverage)


def reuse_fit(raw, entry, config):
    """Reuse only a verified tree with the same encoder, targets, settings and seed."""
    source = cart.source_for(raw, entry["dataset"])
    folder = cart.model_location(raw, entry)
    folder.mkdir(parents=True, exist_ok=True)
    for old in map(Path, config["reuse_cart_runs"]):
        old_path = cart.dataset_dir(old, entry["dataset"]) / "source.json"
        if not old_path.exists():
            continue
        old_source = read_json(old_path)
        if any(old_source["banks"][role][kind]["array_sha256"] != source["banks"][role][kind]["array_sha256"]
               for role in ("fit", "validation") for kind in ("x", "teacher", "task")):
            continue
        candidates = [item for item in old_source["entries"] if all(
            item.get(key) == entry.get(key) for key in ("encoder_sha256", "tree_seed", "checkpoint_sha256"))]
        for candidate in candidates:
            old_folder = cart.model_location(old, candidate)
            for record in old_folder.glob("*.fit.json"):
                row = read_json(record)
                wanted = {(s, b, cart.identity(o)) for s, b, o in cart.points(config, 100_000)}
                if (row["study"], row["budget"], cart.identity(row["options"])) not in wanted:
                    continue
                key = cart.fit_key(row["options"], row["study"])
                original = read_json(old_folder / f"{key}.model.json")
                if (original["identity"] != cart.model_identity(candidate, old_source, row["options"], row["study"])
                        or original["sha256"] != row["artifact_sha256"]):
                    continue
                verified_file(Path(row["artifact"]), original["sha256"])
                destination = folder / record.name
                if not destination.exists():
                    save_json(destination, row | {k: entry[k] for k in ("cohort", "seed", "replication")}
                              | dict(entry=entry["id"], reused_fit=str(record)))
            old_features = old / "features" / candidate["id"]
            for role in ("fit", "validation"):
                new_features = raw / "features" / entry["id"]
                new_features.mkdir(parents=True, exist_ok=True)
                for suffix in (".npy", ".identity.json"):
                    dest = new_features / (role + suffix)
                    src = old_features / dest.name
                    if src.is_file() and not dest.exists():
                        dest.symlink_to(src)


def validate_choices(raw, config):
    selections = []
    for entry in cart.entries_for(raw):
        rows = cart.entry_rows(raw, entry)
        for metric, targets in (("nmse", config["nmse_targets"]), ("accuracy", config["accuracy_targets"])):
            for target in targets:
                eligible = [r for r in rows if r["study"] in ("constant", "depth")
                            and metric in r["validation"] and
                            (r["validation"][metric] <= target if metric == "nmse" else
                             r["validation"][metric] >= target)]
                chosen = min(eligible, default=None, key=lambda r: (r["validation"]["depth"],
                             r["validation"]["nodes"], r["validation"]["nmse"]))
                selections.append(dict(entry=entry["id"], stage=entry["stage"], criterion=metric, target=target,
                                       chosen=chosen, checkpoint_sha256=entry["checkpoint_sha256"]))
    return selections


def seal(raw, config):
    for dataset in DATASETS:
        freeze(cart.dataset_dir(raw, dataset) / "refinement.json", dict(budgets=[], split="validation"))
    cart.seal(raw, config, select=validate_choices)


def observations(raw):
    entries = {e["id"]: e for e in cart.entries_for(raw)}
    for row in report.read_rows(raw):
        entry = entries[row["entry"]]
        yield row | {k: entry[k] for k in ("arm", "stage", "requested_sparsity", "achieved_sparsity",
                                            "quality_pass", "cumulative_updates", "checkpoint_sha256")}


def series(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "objective", "k", "width", "stage", "arm",
                                      "requested_sparsity", "split", "study", "budget"))
        groups[key].append(row)
    for group in groups.values():
        values = report.aggregate(group)[0]
        density = [r["achieved_sparsity"] for r in group]
        yield values | {k: group[0][k] for k in ("arm", "stage", "requested_sparsity", "cumulative_updates")} | dict(
            achieved_sparsity=mean(density), achieved_min=min(density), achieved_max=max(density))


def curves(folder, rows, config, sources, *, diagnostic=False, complete=False, split="TEST"):
    folder.mkdir(parents=True, exist_ok=True)
    rendered = []
    for dataset, source in sources.items():
        reference = source.get("teacher_accuracy")
        for k in config["primary_k"][dataset] + config["supplementary_k"].get(dataset, []):
            for metric in (("nmse",) if dataset == "absolute-value" else ("accuracy", "nmse")):
                for requested in (True, False):
                    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharey=True)
                    cohort = [r for r in rows if r["dataset"] == dataset and r["k"] == k]
                    if not cohort:
                        plt.close(fig)
                        continue
                    plotted = []
                    for ax, family in zip(axes.flat, FAMILIES):
                        candidates = [r for r in cohort if r["objective"] == family and metric in r
                                      and (r["arm"] == "ordinary" or (r["arm"] == "sparse" and
                                           (complete or round(100*r["requested_sparsity"], 3)
                                            in config["primary_sparsity_percent"])))]
                        widths = {r["width"] for r in candidates}
                        grouped = defaultdict(list)
                        for row in candidates:
                            grouped[row["stage"], row["width"]].append(row)
                        for (stage, width), points in sorted(grouped.items()):
                            points.sort(key=lambda p: (p["study"] != "constant", p["budget"] is None, p["budget"] or 0))
                            sparsity = points[0]["requested_sparsity"]
                            counts = sorted({r["n"] for r in points})
                            n = str(counts[0]) if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"
                            label = ("Ordinary" if stage == 0 else f"{sparsity:.0%} C-sparse"
                                     if sparsity != .225 else "22.5% C-sparse")
                            color = "black" if stage == 0 else COLORS[stage-1]
                            style = "-" if stage == 0 else ("--", "-.", ":")[(stage-1)%3]
                            marker = "o" if stage == 0 else MARKERS[stage-1]
                            numeric, unlimited = [], []
                            for row in points:
                                x = (0 if row["study"] == "constant" else row["budget"]) if requested else row["depth"]
                                plotted.append(row | dict(curve=label, x=x, y=row[metric],
                                                          x_sd=None if requested else row["depth_sd"],
                                                          y_sd=row[f"{metric}_sd"]))
                                (numeric if x is not None else unlimited).append((x, row))
                            ax.plot([x for x, _ in numeric], [r[metric] for _, r in numeric], label=f"{label}, n={n}",
                                    color=color, linestyle=style, marker=marker, markersize=3)
                            errors = [(x, r) for x, r in numeric if r[f"{metric}_sd"] is not None]
                            if errors:
                                ax.errorbar([x for x, _ in errors], [r[metric] for _, r in errors], fmt="none",
                                            yerr=[r[f"{metric}_sd"] for _, r in errors], alpha=.45, color=color,
                                            xerr=None if requested else [r["depth_sd"] for _, r in errors])
                            for _, row in unlimited:
                                ax.scatter([1.015], [row[metric]], transform=ax.get_yaxis_transform(),
                                           clip_on=False, color=color, marker=marker, s=14)
                        if reference is not None and metric == "accuracy":
                            ax.axhline(reference, color="gray", linestyle=":", linewidth=.8, label="Teacher")
                        if grouped:
                            ax.legend(fontsize=6)
                        else:
                            ax.text(.5, .5, "No eligible CART curves", ha="center", transform=ax.transAxes)
                        ax.set(title=NAMES[family] + (f" · W={next(iter(widths))}" if len(widths)==1 else ""),
                               xlabel="Requested maximum CART depth" if requested else "Realized maximum CART depth",
                               ylabel="Task accuracy" if metric == "accuracy" else "Teacher-output NMSE")
                    if requested:
                        fig.supxlabel("Unconnected markers beyond the right axis show unlimited-depth fits.", fontsize=8)
                    label = "Diagnostic · quality failures included" if diagnostic else "Quality-qualified sparse comparisons"
                    fig.suptitle(f"{dataset} · K={k} · {split} · {label}", fontsize=12)
                    suffix = "max-depth" if requested else "depth"
                    name = f"{dataset}-k{k}-cart-{suffix}-{metric}"
                    report.export(fig, folder, name)
                    report.write_csv(folder / f"{name}.csv", plotted)
                    rendered.append((folder.name, name))
    return rendered


def publish(raw, config):
    registration = read_json(raw / "run.json")
    bundle = Path(registration["bundle"])
    meta_path = bundle / "metadata.json"
    meta = read_json(meta_path)
    sources = {d: cart.source_for(raw, d) for d in DATASETS}
    for dataset, source in sources.items():
        bank = cart.dataset_dir(raw, dataset) / "test.json"
        if bank.exists() and dataset != "absolute-value":
            _, teacher, target = cart.read_bank(read_json(bank))
            source["teacher_accuracy"] = float((teacher.argmax(axis=1) == target).mean())
    rows = list(observations(raw))
    tested = [r for r in rows if r["split"] == "test" and r["study"] in ("depth", "constant")]
    primary = list(series([r for r in tested if r["arm"] == "ordinary" or r["quality_pass"]]))
    diagnostics = list(series(tested))
    images = curves(bundle / "figures", primary, config, sources)
    images += curves(bundle / "supplementary", primary, config, sources, complete=True)
    images += curves(bundle / "diagnostics", diagnostics, config, sources, diagnostic=True, complete=True)
    coverage = [r for d in DATASETS for r in read_json(cart.dataset_dir(raw, d) / "coverage.json")]
    counts = defaultdict(int)
    for row in tested:
        counts[row["entry"]] += 1
    expected = 1 + len(config["depth_budgets"])
    by_setting = defaultdict(list)
    for entry in cart.entries_for(raw):
        by_setting[(entry["dataset"], entry["objective"], entry["k"], entry["seed"], entry["stage"])].append(entry)
    for row in coverage:
        variants = by_setting[(row["dataset"], row["objective"], row["k"], row["seed"], row["stage"])]
        row["test_depth_points"] = min((counts[entry["id"]] for entry in variants), default=0)
        row["test_depth_complete"] = row["test_depth_points"] == expected
    selections = read_json(raw / "test-lock.json")["selections"] if (raw / "test-lock.json").exists() else []
    index_test = {(r["entry"], r["study"], r["budget"]): r for r in tested}
    chosen = {}
    entries = {e["id"]: e for e in cart.entries_for(raw)}
    for selection in selections:
        entry = entries[selection["entry"]]
        tree = selection.pop("chosen")
        key = tuple(entry[k] for k in ("dataset", "objective", "k", "seed", "stage"))
        key += selection["criterion"], selection["target"]
        if tree:
            test = index_test.get((entry["id"], tree["study"], tree["budget"]))
            selection.update(depth=tree["validation"]["depth"], nodes=tree["validation"]["nodes"],
                             validation=tree["validation"][selection["criterion"]],
                             test=test[selection["criterion"]] if test else None)
        chosen.setdefault(key, {})[entry["arm"]] = selection
    differences = []
    for key, pair in chosen.items():
        if {"dense", "sparse"} <= pair.keys():
            d, s = pair["dense"], pair["sparse"]
            entry = entries[s["entry"]]
            differences.append(dict(zip(("dataset", "objective", "k", "seed", "stage", "criterion", "target"), key))
                               | dict(quality_pass=entry["quality_pass"], dense_depth=d.get("depth"),
                                      sparse_depth=s.get("depth"), dense_test=d.get("test"), sparse_test=s.get("test"),
                                      delta_depth=s["depth"]-d["depth"] if "depth" in s and "depth" in d else None))
    report.write_csv(bundle / "metrics.csv", rows)
    report.write_csv(bundle / "coverage.csv", coverage)
    report.write_csv(bundle / "aggregates.csv", diagnostics)
    report.write_csv(bundle / "stage-matched-depth.csv",
                     [r for r in diagnostics if r["arm"] in ("dense", "sparse")])
    report.write_csv(bundle / "paired-depth.csv", differences)
    paired_groups = defaultdict(list)
    for row in differences:
        keys = ("dataset", "objective", "k", "stage", "criterion", "target", "quality_pass")
        paired_groups[tuple(row[k] for k in keys)].append(row)
    paired_aggregates = []
    for group, pair_rows in paired_groups.items():
        values = [r["delta_depth"] for r in pair_rows if r["delta_depth"] is not None]
        paired_aggregates.append(dict(zip(keys, group)) | dict(
            n_pairs=len(pair_rows), n_reaching_both=len(values), delta_depth=mean(values) if values else None,
            delta_depth_sd=stdev(values) if len(values) > 1 else None))
    report.write_csv(bundle / "paired-depth-aggregates.csv", paired_aggregates)
    report.write_csv(bundle / "validation-selected.csv", selections)
    save_json(bundle / "source-manifest.json", sources)
    finished = bool(entries) and all(counts[e] == expected for e in entries)
    effects = [r["delta_depth"] for r in differences if r["quality_pass"] and r["delta_depth"] is not None
               and r["sparse_test"] is not None and r["dense_test"] is not None]
    answer = ("The matched comparisons are pending or did not reach the same validation target."
              if not effects else f"At validation-selected targets, {sum(x < 0 for x in effects)} of {len(effects)} "
              "qualified paired operating points used shallower sparse trees. See paired-depth.csv for TEST fidelity.")
    summary = ["# Native C sparsity and CART depth", "", answer, "",
               "Ordinary curves use the original checkpoints and include audited sources with recorded quality flags. "
               "Sparse main curves passed the original criteria. Diagnostic figures include finite certified checkpoints "
               "that failed those criteria. Stages differ in training budget. Use the matched continuation table "
               "to assess the effect of C constraints.", "",
               f"Completed depth sweeps: {sum(counts[e] == expected for e in entries)} / {len(entries)}.", ""]
    for folder, name in images:
        if folder != "figures":
            continue
        summary += [f"![{name}]({folder}/{name}.png)", "",
                    f"[PDF]({folder}/{name}.pdf) · [Plotted CSV]({folder}/{name}.csv)", ""]
    summary += ["## Coverage and diagnostics", "", "| Dataset | Qualified stage-seeds | Diagnostic stage-seeds |",
                "| --- | ---: | ---: |"]
    for dataset in DATASETS:
        group = [r for r in coverage if r["dataset"] == dataset]
        summary.append(f"| {dataset} | {sum(r['status']=='qualified' for r in group)} | "
                       f"{sum(r['status']=='diagnostic' for r in group)} |")
    summary += ["", "The DNF SAE and output-aware development parents failed the training-dead gate. "
                "The DNF TC and joint runs that could continue had dense-control activity near 8 after "
                "margin calibration at nominal K=64. Those stages are diagnostic. "
                "The protocol preserves the original calibration and quality thresholds.", "",
                *[f"- **{d}**. {s['test_exposure']}" for d, s in sources.items()], "",
                "- [All seed and stage statuses](coverage.csv)", "- [Stage-matched comparisons](paired-depth.csv)",
                "- [Stage-matched depth curves as data](stage-matched-depth.csv)",
                "- [Paired mean differences and sample SD](paired-depth-aggregates.csv)",
                "- [Independent seed metrics](metrics.csv)", "- [Supplementary figures](supplementary/)",
                "- [Diagnostic figures](diagnostics/)", "- [Source identities](source-manifest.json)",
                "- [Run instructions](RESUME.md)", "- [Logs](logs/)"]
    atomic(bundle / "SUMMARY.md", lambda p: p.write_text("\n".join(summary) + "\n"))
    report.outcomes(meta)
    meta.update(status="incomplete", review_pending=finished,
                checkpoint_paths=[e["checkpoint"] for e in entries.values()],
                complete_test_entries=sum(counts[e] == expected for e in entries), expected_entries=len(entries))
    save_json(meta_path, meta)
    index(bundle, "incomplete", HEADING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "dictionary", "register", "fit", "seal", "prepare", "test", "report"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    raw, stage, dataset = args.raw, args.stage, args.dataset
    config = cart.plan_for(raw)
    task = args.offset + int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if stage == "plan":
        plan(raw, config)
    elif stage == "dictionary":
        run_pair(raw, config, dataset, task, "evaluation")
    elif stage == "register":
        register_dataset(raw, config, dataset)
    elif stage == "seal":
        seal(raw, config)
    elif stage == "prepare":
        cart.prepare_test(raw, dataset)
    elif stage == "report":
        publish(raw, config)
    else:
        entries = cart.entries_for(raw)
        if task >= len(entries):
            return
        if stage == "fit":
            reuse_fit(raw, entries[task], config)
            cart.fit_stage(raw, config, task, "base", require_finite=True)
        else:
            cart.test_stage(raw, task)


if __name__ == "__main__":
    main()
