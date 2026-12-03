"""Aggregate frozen Direction 1 results and diagnose saved deployments."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.evaluation import timer
from src.framework.direction1.models import FeatureLearner
from src.framework.direction1.reporting import NAMES
from src.framework.direction1.run import config_for, csv_write, load_teacher, split
from src.framework.methods import topk

COLORS = dict(zip(NAMES, ("#242424", "#747474", "#147cb3", "#d27812", "#238159", "#914a91")))
MARKERS = dict(zip(NAMES, ("D", "X", "o", "s", "^", "P")))


def identity(candidate):
    feature = candidate["feature"]
    settings = {"family": candidate["family"], "tree": candidate["tree"],
                "feature": None if feature is None else {k: v for k, v in feature.items() if k != "seed"}}
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def aggregate(candidates, metrics, batches):
    groups = defaultdict(list)
    for row in candidates:
        groups[identity(row)].append(row)
    aggregates, points = [], []
    for configuration, replicas in sorted(groups.items()):
        key = hashlib.sha256(configuration.encode()).hexdigest()[:16]
        family = replicas[0]["family"]
        seeds = [r["feature"]["seed"] for r in replicas if r["feature"] is not None]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed for {configuration}")
        summary = dict(id=key, family=family, n=len(replicas), seeds=seeds,
                       configuration=json.loads(configuration))
        measurements = ("select_nmse", "nodes", "test_nmse", *(f"latency_us_{b}" for b in batches))
        for name in measurements:
            values = [float(metrics[r["artifact"]][name]) for r in replicas]
            summary[name] = statistics.mean(values)
            summary[f"{name}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        aggregates.append(summary)
        points.extend(r | {"group_id": key, **{k: metrics[r["artifact"]][k] for k in
                       ("test_nmse", *(f"latency_us_{b}" for b in batches))}} for r in replicas)
    return aggregates, points


def frontiers(aggregates):
    fronts = {}
    for family in NAMES:
        frontier = []
        for row in sorted((r for r in aggregates if r["family"] == family),
                          key=lambda r: (r["nodes"], r["select_nmse"], r["id"])):
            if not frontier or row["select_nmse"] < frontier[-1]["select_nmse"]:
                frontier.append(row)
        fronts[family] = frontier
    return fronts


def figures(output, fronts, points, trials, native, batches):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import NullFormatter

    folder = output / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ext}", dpi=300)
        plt.close(fig)

    def draw(ax, x, latency=False):
        for family, name in NAMES.items():
            if family == "teacher" and latency:
                ax.scatter(float(native[x]), 0, c=COLORS[family], marker=MARKERS[family], label=name)
            rows = fronts[family]
            if rows:
                ax.errorbar([r[x] for r in rows], [r["test_nmse"] for r in rows],
                            xerr=[r[f"{x}_sd"] or 0 for r in rows],
                            yerr=[r["test_nmse_sd"] or 0 for r in rows], capsize=2,
                            marker=MARKERS[family], color=COLORS[family], label=name,
                            linestyle="none" if latency else "-", linewidth=1)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.2)

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    draw(ax, "nodes")
    ax.set(xlabel="Total tree nodes", ylabel="Held-out final-logit NMSE")
    ax.legend(fontsize=8)
    save(fig, "error-vs-nodes")

    fig, axes = plt.subplots(1, len(batches), figsize=(4.8 * len(batches), 4.4),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, batch in zip(axes[0], batches):
        draw(ax, f"latency_us_{batch}", True)
        ax.set(xlabel="Median complete CPU latency (µs)", title=f"Batch {batch}")
    axes[0][0].set_ylabel("Held-out final-logit NMSE")
    axes[0][-1].legend(fontsize=8)
    save(fig, "error-vs-latency")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for family in tuple(NAMES)[1:]:
        for ax, records, score in zip(axes, (trials, points), ("select_nmse", "test_nmse")):
            rows = [r for r in records if r["family"] == family]
            ax.scatter([int(r["nodes"]) for r in rows], [float(r[score]) for r in rows],
                       label=NAMES[family], marker=MARKERS[family], c=COLORS[family], alpha=0.6)
    for ax, name in zip(axes, ("All trial SELECT NMSE", "All locked TEST NMSE")):
        ax.set(xscale="log", xlabel="Total tree nodes", ylabel=name)
    axes[1].legend(fontsize=8)
    save(fig, "supplement-all-scatter")


def representative_rows(groups, points, ceilings):
    result = {}
    for family in tuple(NAMES)[1:]:
        rows = [row for row in groups if row["family"] == family]
        choices = [("Lowest SELECT error", min(rows, key=lambda row: row["select_nmse"]))]
        for limit in ceilings:
            candidates = [row for row in rows if row["select_nmse"] <= limit]
            if candidates:
                chosen = min(candidates, key=lambda row: (row["nodes"], row["select_nmse"]))
                choices.append((f"SELECT NMSE ≤ {limit:g}", chosen))
        for reason, chosen in choices:
            # Use the original exploration seed (or the lowest recorded seed) for diagnostics.
            row = min((r for r in points if r["group_id"] == chosen["id"]),
                      key=lambda r: r["feature"]["seed"] if r["feature"] else 0)
            entry = result.setdefault(row["artifact"], (row, []))
            entry[1].append(reason)
    return list(result.values())


@torch.inference_mode()
def diagnostics(run, config, selected, variance):
    data = read_json(run / "data.json")
    teacher = load_teacher(run, config, "cpu")
    select, _ = split(run, data, "select")
    test, _ = split(run, data, "test")
    reference = teacher(torch.from_numpy(test)).numpy()
    select_reference = teacher(torch.from_numpy(select)).numpy()
    timing = config["timing"]
    results, samples = [], []

    def profile(identifier, predict, replacement=None):
        for batch in timing["batches"]:
            x = test[np.arange(batch) % len(test)]
            calls = {"total": lambda: predict(x), "input conversion": lambda: torch.from_numpy(x)}
            if replacement is not None:
                codes = replacement.encode(x)
                calls["tree prediction"] = lambda: replacement.tree.predict(codes)
                if replacement.encoder is not None:
                    encoder = replacement.encoder
                    tensor = torch.from_numpy(x)
                    scores = encoder.affine(tensor - encoder.center)
                    activations = scores.relu() if encoder.k is None else topk(scores, encoder.k)
                    calls.update({"center + affine": lambda: encoder.affine(tensor - encoder.center),
                                  "activation + TopK": lambda: scores.relu() if encoder.k is None else topk(scores, encoder.k),
                                  "output conversion": lambda: activations.numpy()})
                else:
                    del calls["input conversion"]
            for phase, fn in calls.items():
                values = timer(fn, timing["warmup"], timing["repeats"])
                p10, median, p90 = np.percentile(values, [10, 50, 90])
                samples.append(dict(candidate=identifier, batch=batch, phase=phase, median_us=float(median),
                                    p10_us=float(p10), p90_us=float(p90), samples_us=values))

    profile("teacher", lambda x: teacher(torch.from_numpy(x)).numpy())
    for row, reasons in selected:
        path = run / row["artifact"]
        if digest(path) != row["artifact_hash"]:
            raise ValueError(f"Changed deployment artifact: {path}")
        replacement = joblib.load(path)
        codes = replacement.encode(test)
        used = replacement.tree.tree_.feature
        feature = row["feature"] or {}
        record = dict(family=row["family"], artifact=row["artifact"], group_id=row["group_id"], reasons=reasons,
                      width=feature.get("width"), topk=feature.get("k"), alpha=feature.get("alpha"),
                      beta=feature.get("beta"), seed=feature.get("seed"), tree=row["tree"],
                      fitted_ccp_alpha=row["ccp_alpha"], select_nmse=row["select_nmse"],
                      test_nmse=float(row["test_nmse"]), nodes=row["nodes"],
                      distinct_tree_features=len(set(used[used >= 0])),
                      mean_active_features=float(np.count_nonzero(codes, axis=1).mean()))
        if row["family"] in ("tc", "joint"):
            state = torch.load(path.parent / "fit-state.pt", map_location="cpu", weights_only=True)["best"]
            encoder = replacement.encoder
            model = FeatureLearner(test.shape[1], feature["width"], feature["k"], encoder.center,
                                   row["family"], reference.shape[1])
            model.load_state_dict(state)
            if not all(torch.equal(value, model.encoder.state_dict()[name])
                       for name, value in encoder.state_dict().items()):
                raise ValueError("Saved head checkpoint encoder differs from deployment")
            for name, x, target in (("select", select, select_reference), ("test", test, reference)):
                z = model.encoder(torch.from_numpy(x))
                pred = model.prediction(z).numpy()
                record[f"direct_{name}_nmse"] = float(np.square(pred - target).mean() / variance)
        profile(row["artifact"], replacement.predict, replacement)
        results.append(record)
    return results, samples


def analyze(run, output):
    config = config_for(run)
    digits = config["data"].get("benchmark") == "digits8x8"
    lock = read_json(run / "selection_lock.json")
    teacher = read_json(run / "teacher.json")
    evaluation = read_json(run / "evaluation.json")
    if lock["teacher_hash"] != teacher["checkpoint_hash"]:
        raise ValueError("Selection and teacher checkpoint differ")
    with (run / "metrics.csv").open() as stream:
        measured = {r["candidate"]: r for r in csv.DictReader(stream)}
    with (run / "trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    batches = config["timing"]["batches"]
    aggregates, points = aggregate(lock["candidates"], measured, batches)
    fronts = frontiers(aggregates)
    frontier_ids = {row["id"] for rows in fronts.values() for row in rows}
    for row in aggregates:
        row["select_frontier"] = row["id"] in frontier_ids
    figures(output, fronts, points, trials, measured["teacher"], batches)
    torch.set_num_threads(config["timing"]["threads"])
    representatives = representative_rows(aggregates, points, (0.05, 0.1, 0.4))
    inspected, breakdown = diagnostics(run, config, representatives, lock["fit_logit_variance"])
    save_json(output / "point-configurations.json", points)
    save_json(output / "seed-aggregates.json", aggregates)
    save_json(output / "representatives.json", inspected)
    save_json(output / "latency-components.json", breakdown)
    csv_write(output / "metrics.csv", aggregates)
    import shutil
    for name in ("config.yaml", "trials.csv", "timing.json", "selection_lock.json", "teacher.json", "data.json"):
        shutil.copyfile(run / name, output / name)
    data = read_json(run / "data.json")
    counts = data["counts"]
    native = measured["teacher"]
    title = "Digits8x8" if digits else "Signed DNF"
    table = ["| Family | Mean SELECT NMSE | TEST NMSE | Nodes | Batch 1 / 256 µs |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for family in tuple(NAMES)[1:]:
        row = fronts[family][-1]
        table.append(f"| {NAMES[family]} | {row['select_nmse']:.4f} | {row['test_nmse']:.4f} | "
                     f"{row['nodes']:,.0f} | {row['latency_us_1']:.1f} / {row['latency_us_256']:.1f} |")
    summary = (
        f"# Direction 1 — {title}\n\n"
        f"The 64 → 256 → {10 if digits else 2} teacher reached "
        f"{teacher['select_balanced_accuracy']:.2%} SELECT balanced accuracy and "
        f"{evaluation['teacher_test_accuracy']:.2%} TEST accuracy. FIT / SELECT / TEST contain "
        f"{counts['fit']:,} / {counts['select']:,} / {counts['test']:,} examples. "
        f"The teacher took {float(native['latency_us_1']):.1f} / {float(native['latency_us_256']):.1f} µs "
        "per CPU batch of 1 / 256 in the original timing.\n\n"
        "Main-figure points are exact encoder-training and tree hyperparameter configurations. "
        "Each underlying observation is one fitted encoder seed and its fitted tree. "
        "Repeated seeds share the teacher and split. The tree seed is fixed. FIT-path pruning "
        "quantiles are part of the configuration, and their fitted alphas can vary between seeds. "
        "Points show arithmetic means with sample standard deviations on both axes when repeated. "
        "Single observations have no uncertainty bar. The node frontier uses mean SELECT NMSE "
        "and mean node count among the previously locked configurations. Both figures show the "
        "corresponding held-out TEST results. Lines in the node figure follow SELECT frontier order. "
        "The table shows the lowest mean SELECT error per family within that lock.\n\n"
        + "\n".join(table) + "\n\n"
        "![Final-logit error against tree size](figures/error-vs-nodes.png)\n\n"
        "![Final-logit error against complete CPU latency](figures/error-vs-latency.png)\n\n"
        "[PDF Figure 1](figures/error-vs-nodes.pdf) · [PDF Figure 2](figures/error-vs-latency.pdf) · "
        "[Supplementary scatter](figures/supplement-all-scatter.pdf) · [All trials](trials.csv) · "
        "[Point settings and seeds](point-configurations.json) · [Seed means and SDs](seed-aggregates.json) · "
        "[Selection lock](selection_lock.json) · [Representative diagnostics](representatives.json) · "
        "[Original timings](timing.json) · [Fresh component timings](latency-components.json) · "
        "[Config](config.yaml) · [Dataset and split IDs](data.json) · [Teacher training](teacher.json)\n\n"
        "Representative diagnostics use the original seed and choose configurations by SELECT only. "
        "They report achieved activity on TEST, distinct split features, loss weights and all CART "
        "settings. Direct-head scores are diagnostic and use the saved selected checkpoint. "
        "Fresh timings use a common CPU and contiguous float32 inputs. Component medians are "
        "measured separately and should not be added to estimate total latency. "
        "Tree prediction includes sklearn call overhead.\n"
    )
    (output / "SUMMARY.md").write_text(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if (args.out / "SUMMARY.md").exists():
        raise ValueError("Report already exists. Use a fresh destination.")
    analyze(args.run_dir.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
