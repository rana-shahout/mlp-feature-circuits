"""Read-only matched-stage reporting for native C continuation runs."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from math import isfinite, nan
from os.path import relpath
from pathlib import Path
from statistics import mean, stdev
from uuid import uuid4

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
import yaml

from ..direction1.artifacts import digest, read_json
from ..direction1.cart.batchtopk_report import COLORS, NAMES, export
from ..direction1.cart.report import write_csv

METRICS = {
    "lx": "Input reconstruction NMSE",
    "ly": "Direct teacher-output prediction NMSE",
    "oa": "Teacher-output NMSE through\nreconstructed input",
    "native_replacement_nmse": "Native replacement NMSE",
}
FIELDS = {"sae": ("lx",), "tc": ("ly",), "oa": ("lx", "oa"), "joint": ("lx", "ly")}
INTERFACES = {"input-C": "Input-C constraints · $C_{in} = W_1 D_x$",
              "output-C": "Output-C constraints · $C_{out} = W_2 D_{tc}$"}
ARMS = ("dense", "sparse")
CAPTION = ("The x-axis describes the sparse member of each pair. Dense controls retain 0% imposed structural "
           "sparsity and receive matched continuation training.")
KEYS = ("dataset", "objective", "k", "width", "seed", "phase", "split")


def finite(value):
    return value is not None and isfinite(value)


def verify_stage(item, arm, base, stage, config, config_hashes, previous):
    path = Path(item["checkpoint"])
    if digest(path) != item["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for {path}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    identity = saved["identity"]
    expected = dict(source_sha256=base["parent_sha256"], seed=base["seed"], stage=stage, arm=arm,
                    previous_sha256=previous)
    if identity["parent"].get("config_sha256") not in config_hashes or any(
        identity["parent"].get(key) != val for key, val in expected.items()
    ):
        raise ValueError(f"Continuation lineage mismatch for {path}")
    if identity["protocol"] != config["training"] or saved["step"] != config["training"]["steps"]:
        raise ValueError(f"Continuation training budget mismatch for {path}")
    if identity["density"] != item["requested_density"] or (
        float(saved["support"].double().mean()) != item["achieved_density"]
    ):
        raise ValueError(f"Requested density mismatch for {path}")
    for key in ("width", "seed", "k"):
        if identity["settings"][key] != base[key]:
            raise ValueError(f"Continuation {key} mismatch for {path}")
    return identity["settings"], identity["parent"]["benchmark"]


def paired_rows(raw, config, source_bundle=None):
    """Verify checkpoint lineage and keep recorded validation values and decisions verbatim."""
    config_hashes = {digest(raw / "config.yaml")}
    if config.get("prior_raw"):
        config_hashes.add(digest(Path(config["prior_raw"]) / "config.yaml"))
    rows, coverage = [], []
    seen = set()
    if source_bundle:
        quality, audit, decisions = read_exports(source_bundle)
    for phase in ("development", "evaluation"):
        for path in sorted((raw / phase).glob("*/pair.json")):
            result = read_json(path)
            parent = result["parent"]
            base = {key: parent[key] for key in ("dataset", "objective", "k", "seed")}
            base.update(width=parent["settings"]["width"], phase=phase, split="validation",
                        parent_sha256=parent["checkpoint_sha256"])
            identity = tuple(base[key] for key in KEYS)
            if identity in seen:
                raise ValueError(f"Duplicate continuation record {identity}")
            seen.add(identity)
            common = base | {"source_pair": str(path)}
            counts = Counter()
            previous = dict.fromkeys(ARMS)
            start = len(rows)
            for stage, record in enumerate(result["stages"], 1):
                density = config["densities"][stage]
                if (record["stage"], record["requested_density"]) != (stage, density):
                    raise ValueError(f"Unexpected continuation stage in {path}")
                items = {arm: record[arm] for arm in ARMS if arm in record}
                counts["unpaired stages"] += len(items) != 2
                if len({item["interface"] for item in items.values()}) > 1:
                    raise ValueError(f"Paired constrained interfaces differ in {path}")
                verified = {}
                for arm, item in items.items():
                    if item["requested_density"] != (1. if arm == "dense" else density):
                        raise ValueError(f"Unexpected arm density in {path}")
                    verified[arm] = verify_stage(item, arm, base, stage, config, config_hashes, previous[arm])
                    previous[arm] = item["checkpoint_sha256"]
                if len(verified) == 2 and verified["dense"] != verified["sparse"]:
                    raise ValueError(f"Paired continuation settings differ in {path}")
                sparse = items.get("sparse", {})
                achieved = sparse.get("achieved_density")
                status = "accepted" if record["accepted"] else "rejected"
                counts[status] += 1
                stage_row = common | dict(
                    stage=stage, updates_per_arm=stage * config["training"]["steps"],
                    requested_c_sparsity_pct=100 * (1 - density),
                    achieved_c_sparsity_pct=100 * (1 - achieved) if achieved is not None else None,
                    acceptance=status, matched=len(items) == 2, interface=next(
                        (item["interface"] for item in items.values()), None),
                    pair_issues=record.get("issues"), failure=result["failure"])
                for arm in ARMS:
                    item = items.get(arm, {})
                    stage_row[f"{arm}_issues"] = item.get("issues")
                    stage_row[f"{arm}_l0"] = item.get("validation", {}).get("l0")
                    stage_row[f"{arm}_checkpoint_sha256"] = item.get("checkpoint_sha256")
                    stage_row[f"{arm}_native_replacement_pass"] = item.get("native_replacement_pass")
                if source_bundle:
                    check_exports(identity, stage, base, record, items, quality, audit, decisions)
                for metric in (*FIELDS[base["objective"]], "native_replacement_nmse"):
                    values = {arm: item.get(metric) if metric == "native_replacement_nmse"
                              else item["validation"].get(metric) for arm, item in items.items()}
                    if not any(value is not None for value in values.values()):
                        continue
                    dense, sparse_nmse = (values.get(arm) for arm in ARMS)
                    counts["nonfinite measurements"] += sum(v is not None and not finite(v) for v in values.values())
                    rows.append(stage_row | dict(metric=metric, dense_nmse=dense, sparse_nmse=sparse_nmse,
                                                 sparse_minus_dense_nmse=sparse_nmse - dense
                                                 if finite(dense) and finite(sparse_nmse) else None))
            warm = path.with_name("parent.json")
            if len(rows) > start and warm.exists():
                validation = read_json(warm)["metrics"]["select"]
                for metric in FIELDS[base["objective"]]:
                    if validation.get(metric) is not None:
                        rows.append(common | dict(stage=0, updates_per_arm=0, achieved_c_sparsity_pct=0,
                                                  acceptance="common parent", metric=metric,
                                                  parent_nmse=validation[metric], parent_l0=validation["l0"]))
            coverage.append(common | dict(
                accepted=counts["accepted"], rejected=counts["rejected"],
                unpaired=counts["unpaired stages"], nonfinite=counts["nonfinite measurements"],
                reason=result["failure"]))
    if source_bundle and (quality or audit or decisions):
        raise ValueError("Frozen CSV exports contain unmatched validation records")
    return rows, coverage


def read_exports(bundle):
    keys = (*KEYS, "stage", "arm")
    exports = []
    for name, fields in (("dictionary-quality", keys),
                         ("constraint-audit", (*KEYS[:-1], "stage", "arm")),
                         ("accepted-and-rejected-settings", (*KEYS[:-1], "stage"))):
        indexed = {}
        with (bundle / f"{name}.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                if row.get("split", "validation") != "validation" or not row.get("stage"):
                    continue
                key = tuple(row[field] for field in fields)
                if key in indexed:
                    raise ValueError(f"Duplicate {name} record {key}")
                indexed[key] = row
        exports.append(indexed)
    return exports


def check_exports(identity, stage, base, record, items, quality, audit, decisions):
    key = (*map(str, identity), str(stage))
    stage_key = (*key[:-2], key[-1])
    decision = decisions.pop(stage_key)
    for field, value in dict(accepted=record["accepted"], requested_density=record["requested_density"],
                             issues=record.get("issues"), dense=items.get("dense", {}).get("issues"),
                             sparse=items.get("sparse", {}).get("issues"),
                             parent_sha256=base["parent_sha256"]).items():
        if decision[field] != ("" if value is None else str(value)):
            raise ValueError(f"Decision differs from frozen JSON for {stage_key}")
    for arm, item in items.items():
        measurement = quality.pop((*key, arm))
        structure = audit.pop((*stage_key, arm))
        fields = {k: item["validation"].get(k) for k in ("lx", "ly", "oa", "l0")}
        fields["native_replacement_nmse"] = item["native_replacement_nmse"]
        for row, values in ((measurement, fields), (structure, {"achieved_density": item["achieved_density"]})):
            for field, value in (values | {"parent_sha256": base["parent_sha256"]}).items():
                if row[field] != ("" if value is None else str(value)):
                    raise ValueError(f"Frozen export differs for {stage_key}, {arm}, {field}")


def plot_panel(ax, samples, metric, config):
    first = samples[0]
    family = first["objective"]
    limit = config["quality"]["input_nmse" if metric == "lx" else "output_nmse"]
    groups = defaultdict(list)
    for row in samples:
        groups[(row["stage"], row.get("requested_c_sparsity_pct"))].append(row)
    points = []
    for (stage, _), group in sorted(groups.items()):
        matched = [r for r in group if r.get("matched")]
        eligible = [r for r in matched if all(finite(r[f"{arm}_nmse"]) for arm in ARMS)]
        points.append((stage, eligible))
        for r in group:
            if stage == 0:
                continue
            for arm in ARMS:
                val = r[f"{arm}_nmse"]
                if val is not None and not finite(val):
                    x = r.get("achieved_c_sparsity_pct")
                    text = f"Stage {stage} {arm}: {val} (nonfinite)"
                    ax.annotate(text, (x if x is not None else 0, .97), xycoords=ax.get_xaxis_transform(),
                                ha="left", va="top", fontsize=8)
                elif finite(val) and r not in eligible:
                    x = r.get("achieved_c_sparsity_pct")
                    if x is not None:
                        ax.scatter(x, val, marker="x", color="#333333", zorder=4)
        if eligible:
            n = len(eligible)
            x = mean(r["achieved_c_sparsity_pct"] for r in eligible)
            if n != len({r["seed"] for r in samples if r.get("matched")}):
                ax.text(x, -.12, f"n={n}", transform=ax.get_xaxis_transform(), ha="center",
                        va="top", fontsize=8)
            if any(r["acceptance"] == "rejected" for r in eligible):
                ax.text(x, .98, "×", color="#993d34", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=12)
    for arm in ARMS:
        xs, ys = [], []
        for stage, group in points:
            if stage == 0:
                continue
            values = [r[f"{arm}_nmse"] for r in group]
            x = mean(r["achieved_c_sparsity_pct"] for r in group) if group else nan
            y = mean(values) if values else nan
            xs.append(x)
            ys.append(y)
            if len(group) > 1:
                ax.errorbar(x, y, yerr=stdev(values), color="#444444" if arm == "dense" else COLORS[family],
                            linewidth=1.1, capsize=3, zorder=3)
        ax.plot(xs, ys, "--o" if arm == "dense" else "-^", color="#444444" if arm == "dense" else COLORS[family],
                markerfacecolor="none" if arm == "dense" else COLORS[family],
                linewidth=1.7, markersize=7.5 if arm == "dense" else 5.5,
                zorder=5 if arm == "dense" else 4)
    parents = [r["parent_nmse"] for r in groups.get((0, None), []) if finite(r["parent_nmse"])]
    if parents:
        ax.errorbar(0, mean(parents), yerr=stdev(parents) if len(parents) > 1 else None,
                    fmt="D", color="#333333", capsize=3, markersize=5)
    values = [r[key] for r in samples for key in ("dense_nmse", "sparse_nmse", "parent_nmse")
              if finite(r.get(key))]
    extreme = values and max(values) >= 100 * max(limit, sorted(values)[len(values) // 2])
    compressed = values and 0 < max(values) < limit / 4
    if extreme or compressed:
        ax.set_yscale("symlog", linthresh=max(values) / 3 if compressed else limit)
    rule = "Input fidelity limit" if metric == "lx" else "Output fidelity limit"
    ax.axhline(limit, linestyle=":", color="#6c6c6c", linewidth=1.2)
    ax.annotate(f"{rule} {limit:g}", (.98, limit), xycoords=ax.get_yaxis_transform(),
                xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
    seeds = len({r["seed"] for r in samples if r.get("matched")})
    title = METRICS[metric]
    if family == "joint" and metric == "ly":
        title += "\nIndependent Joint output head"
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation NMSE" + (" (symlog)" if extreme or compressed else ""))
    ax.set_ylim(bottom=min(-limit * .015, min(values, default=0)))
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    interface = next(r["interface"] for r in samples if r.get("interface"))
    ax.text(0, -.18, f"{NAMES[family]} · {INTERFACES[interface]} · width {first['width']} · n={seeds}",
            transform=ax.transAxes, fontsize=9, color=COLORS[family])


def quality_figures(folder, rows, config):
    folder.mkdir(parents=True, exist_ok=True)
    bundles = defaultdict(lambda: defaultdict(list))
    measured = {(r["dataset"], r["k"], r["phase"], r["objective"], r["width"], r["metric"])
                for r in rows if r["stage"]}
    for row in rows:
        dataset, k, phase, family, width, metric = (
            row[key] for key in ("dataset", "k", "phase", "objective", "width", "metric"))
        if metric in FIELDS[family] and (dataset, k, phase, family, width, metric) in measured:
            bundles[(dataset, k, phase)][(family, width, metric)].append(row)
    tokens = []
    for (dataset, k, phase), panels in sorted(bundles.items()):
        height = (len(panels) + 1) // 2
        fig = plt.figure(figsize=(11, 2.60 * height + 2.3))
        grid = fig.add_gridspec(height, 2, left=.09, right=.97, bottom=1.43 / fig.get_figheight(),
                                top=1 - .95 / fig.get_figheight(), wspace=.34, hspace=.7)
        for i, ((family, width, metric), samples) in enumerate(panels.items()):
            cell = grid[i // 2, :] if i == len(panels) - 1 and i % 2 == 0 else grid[i // 2, i % 2]
            plot_panel(fig.add_subplot(cell), samples, metric, config)
        title = "DNF" if dataset == "dnf" else "MNIST" if dataset == "mnist" else "Absolute value"
        fig.suptitle(f"{title} · K={k} · {phase.title()} cohort · Validation split",
                     fontsize=16, fontweight="bold", y=1 - .18 / fig.get_figheight())
        fig.supxlabel("C sparsity of the paired sparse model (%)", y=.65 / fig.get_figheight(), fontsize=11)
        handles = [
            Line2D([], [], color="#444444", linestyle="--", marker="o", markerfacecolor="white",
                   label="Dense continuation control"),
            Line2D([], [], color="#555555", linestyle="-", marker="^", label="C-sparse dictionary (method color)"),
            Line2D([], [], color="#333333", linestyle="none", marker="D", label="Common parent"),
            Line2D([], [], color="#993d34", linestyle="none", marker="x", label="Rejection recorded"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .34 / fig.get_figheight()),
                   ncols=4, frameon=False, fontsize=9)
        fig.text(.5, .16 / fig.get_figheight(), CAPTION, ha="center", fontsize=8.5)
        fig.text(.5, .02 / fig.get_figheight(), "Markers show means ± sample SD when n > 1. "
                 "Sparsity is averaged across the same paired seeds. Each stage adds "
                 f"{config['training']['steps']} updates per arm.", ha="center", fontsize=8.5)
        suffix = "" if phase == "development" else f"-{phase}"
        token = f"{dataset}-k{k}-dictionary-density{suffix}"
        export(fig, folder, token)
        tokens.append(token)
    return tokens


def write_report(destination, rows, coverage, config, source=None):
    tokens = quality_figures(destination / "figures", rows, config)
    write_csv(destination / "paired-quality.csv", rows)
    groups = defaultdict(list)
    for row in coverage:
        groups[tuple(row[key] for key in ("dataset", "k", "objective", "width", "phase", "split"))].append(row)
    compact = []
    for key, cohort in sorted(groups.items()):
        item = dict(zip(("dataset", "k", "family", "width", "phase", "split"), key))
        item.update(measured_seeds=sum(r["accepted"] + r["rejected"] > r["unpaired"] for r in cohort),
                    registered_seeds=len(cohort))
        item.update({field: sum(r[field] for r in cohort) for field in ("accepted", "rejected", "unpaired", "nonfinite")})
        reasons = Counter(r["reason"] for r in cohort if r["reason"])
        item["missing_or_failed_reason"] = "; ".join(f"{reason} ({n} seeds)" for reason, n in reasons.items())
        compact.append(item)
    write_csv(destination / "quality-coverage.csv", compact)
    lines = ["# Direction 2 matched dictionary quality", "",
             CAPTION, "",
             "The figures use the validation split and identify the development and evaluation parent cohorts separately. "
             "Each panel reports its seed count. Stages are repeated measurements on those seeds. "
             "Stage zero uses the configured common parent's saved validation measurements.", "",
             "Input-C constrains C_in = W1 D_x. TC constrains C_out = W2 D_tc in the output interface. "
             "For Joint, direct teacher-output prediction evaluates the independent head. The paired table also "
             "reports native replacement NMSE. For input-C this runs the literal-zero affine export on the "
             "independently gated code and then applies ReLU and frozen W2. For TC the export predicts "
             "teacher outputs directly. The table preserves the recorded native export check alongside stage acceptance.", "",
             "C sparsity is measured on the structural support. L0 measures feature activity separately. "
             "Positive sparse-minus-dense NMSE indicates worse sparse fidelity. Rejected stages remain in the "
             "figures and table. The DNF Joint panels use a symmetric log scale where the dense run diverges "
             "to extreme finite values. Full values are in the paired table.", "",
             "- [Paired numerical table](paired-quality.csv)",
             "- [Coverage and failures](quality-coverage.csv)"]
    if source:
        lines += ["- [Frozen configuration](config.yaml)", f"- [Original run and exports]({source})"]
    lines += ["", "## Figures", ""]
    for token in tokens:
        lines.extend([f"- {token} · [PNG](figures/{token}.png) · [PDF](figures/{token}.pdf)"])
    (destination / "INDEX.md").write_text("\n".join(lines) + "\n")
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_bundle", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    source = args.source_bundle.absolute()
    raw = Path(read_json(source / "metadata.json")["raw"])
    config = yaml.safe_load((source / "config.yaml").read_text())
    if config != yaml.safe_load((raw / "config.yaml").read_text()):
        raise ValueError("Frozen configurations differ")
    rows, coverage = paired_rows(raw, config, source)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid4())
    destination = args.output_root / run_id
    args.output_root.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    (destination / "config.yaml").write_bytes((source / "config.yaml").read_bytes())
    write_report(destination, rows, coverage, config, relpath(source / "SUMMARY.md", destination))
    print(destination.absolute())


if __name__ == "__main__":
    main()
