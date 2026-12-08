"""Evaluate sealed layer-wise exports and publish seed-paired source data."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import itertools
import math
from pathlib import Path
import re
import statistics
import subprocess

import torch
from torch.nn import functional as F

from ..direction1.artifacts import atomic, digest, read_json, save_json
from .campaign import layerwise_banks
from .layerwise import context, seal
from .local import Deployment, compose, variance
from .report import COLORS, csvfile, index, timing


MODES = ("L1-only", "L2-only", "Both")
NAMES = dict(sae="SAE", tc="TC", oa="Output-aware SAE", joint="Joint")


def quality(pred, teacher, labels, teacher_scale, truth_scale=None):
    metrics = {"output_nmse": float(F.mse_loss(pred, teacher) / teacher_scale)}
    if truth_scale is not None:
        metrics.update(true_nmse=float(F.mse_loss(pred, labels) / truth_scale),
                       mae=float((pred - labels).abs().mean()))
    else:
        metrics.update(accuracy=float(pred.argmax(1).eq(labels).float().mean()),
                       agreement=float(pred.argmax(1).eq(teacher.argmax(1)).float().mean()))
    return metrics


def costs(teacher, deployments):
    affines = (teacher.W1, teacher.W2)
    native = sum(layer.in_features * layer.out_features for layer in affines)
    info = dict(native_macs=native, reference_macs=0, executed_macs=0,
                preprocessing_subtractions=0, gate_features=0,
                bias_additions=sum(layer.out_features for layer in affines),
                relu_units=teacher.W1.out_features, csr_index_bytes=0, readout_storage_bytes=0)
    for affine, deployment in zip(affines, deployments):
        if deployment is None:
            macs = affine.in_features * affine.out_features
            info["reference_macs"] += macs
            info["executed_macs"] += macs
            continue
        encoder = deployment.encoder.affine
        columns = encoder.out_features if deployment.columns is None else len(deployment.columns)
        c = deployment.c
        if c.layout == torch.sparse_csr:
            nnz = c.values().numel()
            index_bytes = sum(t.numel() * t.element_size() for t in (c.col_indices(), c.crow_indices()))
            info["csr_index_bytes"] += index_bytes
            storage = nnz * c.element_size() + index_bytes
            executed_edges = nnz
        else:
            nnz = int(c.count_nonzero())
            storage = c.numel() * c.element_size()
            executed_edges = c.numel()
        info["readout_storage_bytes"] += storage
        info["reference_macs"] += encoder.in_features * encoder.out_features + nnz
        info["executed_macs"] += encoder.in_features * columns + executed_edges
        info["gate_features"] += columns
        info["bias_additions"] += columns
        info["preprocessing_subtractions"] += encoder.in_features if columns else 0
    return info | {"mac_ratio": info["executed_macs"] / native}


def sparse_deployment(payload):
    return Deployment(payload, static=True, sparse=True)


@torch.inference_mode()
def evaluate_dataset(raw, dataset, pilot):
    plan, manifest = context(raw)
    lock_path = raw / ("pilot-lock.json" if pilot else "evaluation-lock.json")
    frozen = read_json(lock_path)
    if frozen["manifest"] != digest(raw / "manifest.json") or frozen["cohort"] != digest(raw / "cohort.json"):
        raise ValueError("Evaluation lock identity mismatch")
    device = torch.device("cpu")
    teacher, banks = layerwise_banks(dataset, manifest["identity"][dataset], device)
    if not pilot:
        _, test = layerwise_banks(dataset, manifest["identity"][dataset], device, test=True)
        banks.update(test)
    else:
        banks = {role: (tuple(tuple(t[:plan["pilot"][f"{role}_rows"]] for t in pair) for pair in local),
                        y[:plan["pilot"][f"{role}_rows"]], labels[:plan["pilot"][f"{role}_rows"]])
                 for role, (local, y, labels) in banks.items()}
    role = "select" if pilot else "test"
    fit_pairs, fit_y, fit_truth = banks["fit"]
    local_scale = [variance(pair[1]) for pair in fit_pairs]
    hidden_scale = variance(fit_pairs[1][0])
    teacher_scale = variance(fit_y)
    truth_scale = variance(fit_truth) if dataset == "absolute-value" else None
    bench_x = banks[role][0][0][0]
    baseline = {key: quality(y, y, labels, teacher_scale, truth_scale)
                for key, (_, y, labels) in banks.items()}
    baseline["timing"] = timing(teacher, bench_x, plan["latency_repetitions"])
    locals_, points, coverage = [], [], []
    gpu_teacher = None
    gpu_x = None
    if torch.cuda.is_available():
        import copy
        gpu_teacher = copy.deepcopy(teacher).cuda()
        gpu_x = bench_x[:256].cuda()
        baseline["cuda_timing"] = timing(gpu_teacher, gpu_x, plan["latency_repetitions"])
        baseline["cuda_device"] = torch.cuda.get_device_name()
    baseline["cpu_model"] = next((line.split(":", 1)[1].strip()
                                  for line in Path("/proc/cpuinfo").read_text().splitlines()
                                  if line.startswith("model name")), "unknown")
    by_replica = defaultdict(list)
    for row in frozen["points"]:
        if row["dataset"] == dataset:
            by_replica[row["family"], row["seed"]].append(row)
    for (family, seed), rows in by_replica.items():
        hidden_cache = {}
        teacher_hidden_cache = {}
        models = {}
        for row in rows:
            coverage.append(row)
            if row["status"] != "completed":
                continue
            layer = row["layer"]
            try:
                path = Path(row["checkpoint"])
                if digest(path) != row["sha256"]:
                    raise ValueError(f"Changed export {path}")
                payload = torch.load(path, map_location="cpu", weights_only=False)
                eager = Deployment(payload)
                compact = sparse_deployment(payload)
                c = payload["C"]
                record = dict(dataset=dataset, family=family, seed=seed, layer=layer, arm=row["arm"],
                              zero_percent=row["zero_percent"], width=row["width"], target_l0=row["target_l0"],
                              achieved_zero_percent=100 * (1 - int(c.count_nonzero()) / c.numel()),
                              rows=c.shape[0], cols=c.shape[1], nnz=int(c.count_nonzero()),
                              nonzero_columns=int(c.ne(0).any(0).sum()),
                              zero_columns=int((~c.ne(0).any(0)).sum()),
                              forbidden_residual=payload["residual"], parity_error=payload["parity_error"],
                              training_dead_fraction=payload["training_dead"] / c.shape[1],
                              checkpoint=str(path), sha256=row["sha256"],
                              forbidden_row_rank=None if payload["rank"] is None else payload["rank"].tolist())
                local_rows = []
                for split, (pairs, _, _) in banks.items():
                    u, target = pairs[layer - 1]
                    sample = u[:32]
                    normal = eager(sample)
                    for changed in (torch.cat([eager(x) for x in sample.split(1)]),
                                    eager(sample.flip(0)).flip(0),
                                    eager(torch.cat((u[-32:], sample)))[-len(sample):], compact(sample)):
                        torch.testing.assert_close(changed, normal, atol=3e-5, rtol=3e-5)
                    z = payload["encoder"](u)
                    local = compact(u)
                    rec = payload.get("reconstruction")
                    local_rows.append(record | dict(split=split,
                        local_nmse=float(F.mse_loss(local, target) / local_scale[layer - 1]),
                        reconstruction_nmse=None if rec is None else
                        float(F.mse_loss(F.linear(z, **rec), u) / payload["variance"][0]),
                        l0=float(z.ne(0).sum(1).float().mean()),
                        deployed_l0=float(z[:, compact.columns].ne(0).sum(1).float().mean()),
                        split_inactive_fraction=float(z.ne(0).sum(0).eq(0).float().mean()),
                        analytical_active_edges=float((z.ne(0).float() @ c.ne(0).sum(0).float()).mean())))
                gpu = None
                if gpu_teacher is not None:
                    import copy
                    gpu = sparse_deployment(dict(encoder=copy.deepcopy(payload["encoder"]).cuda(),
                                                 C=c.cuda(), bias=payload["bias"].cuda()))
                    torch.testing.assert_close(gpu(sample.cuda()).cpu(), normal, atol=1e-4, rtol=1e-4)
                models[layer, row["arm"], row["zero_percent"]] = (compact, record, gpu)
                locals_.extend(local_rows)
            except (AssertionError, ValueError, RuntimeError, OSError) as error:
                coverage[-1] = row | dict(status="failed", reason=f"Export evaluation: {error}")

        def combinations():
            for arm in ("main", "control"):
                first, second = ([key for key in models if key[:2] == (layer, arm)] for layer in (1, 2))
                for key in first:
                    yield key, None
                for key in second:
                    yield None, key
                for first_key, second_key in itertools.product(first, second):
                    if arm == "main" or first_key[-1] == second_key[-1]:
                        yield first_key, second_key

        for keys in combinations():
            mode = MODES[0] if keys[1] is None else MODES[1] if keys[0] is None else MODES[2]
            chosen = [models[key] if key is not None else (None, {}, None) for key in keys]
            first, second = (item[0] for item in chosen)
            records = [item[1] for item in chosen if item[1]]
            percent = [key[-1] if key else None for key in keys]
            arm = records[0]["arm"]
            record = dict(dataset=dataset, family=family, seed=seed, mode=mode, arm=arm,
                          requested_l1=percent[0], requested_l2=percent[1],
                          matching=mode != "Both" or percent[0] == percent[1],
                          achieved_l1=chosen[0][1].get("achieved_zero_percent"),
                          achieved_l2=chosen[1][1].get("achieved_zero_percent"),
                          achieved_zero_percent=100 * (1 - sum(r["nnz"] for r in records) /
                                                       sum(r["rows"] * r["cols"] for r in records)),
                          l1_checkpoint=chosen[0][1].get("checkpoint"),
                          l2_checkpoint=chosen[1][1].get("checkpoint"))
            record |= costs(teacher, (first, second))
            if record["matching"]:
                record |= timing(lambda x: compose(teacher, x, first, second), bench_x, plan["latency_repetitions"])
                if gpu_teacher is not None:
                    f, s = (item[2] for item in chosen)
                    record |= {f"cuda_{key}": value for key, value in timing(
                        lambda x: compose(gpu_teacher, x, f, s), gpu_x, plan["latency_repetitions"]).items()}
            for split, (pairs, target, labels) in banks.items():
                if split != role and not record["matching"]:
                    continue
                x, a = pairs[0]
                h = pairs[1][0]
                pre_key = split, keys[0]
                if pre_key not in hidden_cache:
                    pre = a if first is None else first(x)
                    hidden = h if first is None else pre.relu()
                    hidden_cache[pre_key] = (
                        hidden, teacher.W2(hidden) if first is not None else target,
                        float(F.mse_loss(pre, a) / local_scale[0]),
                        float(F.mse_loss(hidden, h) / hidden_scale),
                        float((pre.gt(0) != a.gt(0)).float().mean()))
                hidden, hybrid_target, pre_nmse, hidden_nmse, sign_changes = hidden_cache[pre_key]
                if second is not None:
                    second_key = split, keys[1]
                    if second_key not in teacher_hidden_cache:
                        teacher_hidden_cache[second_key] = second(h)
                    teacher_hidden_pred = teacher_hidden_cache[second_key]
                    if first is None:
                        pred = teacher_hidden_pred
                    elif gpu_teacher is not None:
                        pred = chosen[1][2](hidden.cuda()).cpu()
                    else:
                        pred = second(hidden)
                else:
                    pred = hybrid_target
                points.append(record | quality(pred, target, labels, teacher_scale, truth_scale) | dict(
                    split=split, pre_nmse=pre_nmse, hidden_nmse=hidden_nmse,
                    relu_sign_changes=sign_changes,
                    layer2_teacher_hidden_nmse=None if second is None else
                    float(F.mse_loss(teacher_hidden_pred, target) / local_scale[1]),
                    layer2_on_replaced_hidden_nmse=None if second is None or first is None else
                    float(F.mse_loss(pred, hybrid_target) / local_scale[1])))
    return coverage, locals_, points, baseline


def aggregate(points):
    groups = defaultdict(list)
    keys = ("dataset", "family", "mode", "arm", "split", "requested_l1", "requested_l2", "matching")
    measures = ("accuracy", "output_nmse", "true_nmse", "mae", "agreement", "mac_ratio",
                "achieved_zero_percent", "achieved_l1", "achieved_l2", "latency_us_1",
                "latency_us_256", "cuda_latency_us_1", "cuda_latency_us_256")
    for row in points:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, rows in groups.items():
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError("Duplicate seed in aggregate")
        result = dict(zip(keys, key)) | {"n": len(rows)}
        for measure in measures:
            values = [r[measure] for r in rows if r.get(measure) is not None]
            if values:
                result[measure] = statistics.mean(values)
                result[f"{measure}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        yield result


def plots(bundle, dataset, rows, baseline, percentages, role):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    out = bundle / "figures"
    out.mkdir(exist_ok=True)
    rows = [r for r in rows if r["split"] == role and r["dataset"] == dataset]
    plotted = []
    figures = []

    def save(fig, stem):
        name = f"{dataset}-{stem}"
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=300)
        plt.close(fig)
        figures.append(name)

    def curves(stem, x, y, xlabel, ylabel, reference=None):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained", sharey=True)
        for mode, ax in zip(MODES, axes):
            for family, color in COLORS.items():
                for arm, style in (("main", "o-"), ("control", "x:")):
                    subset = sorted((r for r in rows if r["matching"] and (r["mode"], r["family"], r["arm"]) ==
                                     (mode, family, arm) and x in r and y in r),
                                    key=lambda r: max(r["requested_l1"] or 0, r["requested_l2"] or 0))
                    if not subset:
                        continue
                    ax.errorbar([r[x] for r in subset], [r[y] for r in subset],
                                xerr=[r.get(f"{x}_sd") or 0 for r in subset],
                                yerr=[r.get(f"{y}_sd") or 0 for r in subset],
                                fmt=style, color=color, markersize=3, capsize=2, linewidth=1)
                    plotted.extend(r | {"figure": stem, "x": x, "y": y} for r in subset)
            ax.axhline(baseline[role][y], ls=":", color="#666", lw=1)
            if reference is not None:
                ax.axvline(reference, ls=":", color="#666", lw=1)
            ax.set(title=mode, xlabel=xlabel)
            ax.grid(alpha=.2)
        axes[0].set_ylabel(ylabel)
        fig.legend(handles=[Line2D([], [], color=color, marker="o", label=NAMES[f]) for f, color in COLORS.items()]
                   + [Line2D([], [], color="#777", marker="x", ls=":", label="Dense continuation")],
                   loc="outside lower center", ncol=5)
        save(fig, stem)

    regression = dataset == "absolute-value"
    if not regression:
        curves("accuracy-sparsity", "achieved_zero_percent", "accuracy", "Zero entries (%)", "Task accuracy")
    curves("teacher-nmse-sparsity", "achieved_zero_percent", "output_nmse", "Zero entries (%)", "Teacher-output NMSE")
    if regression:
        curves("target-nmse-sparsity", "achieved_zero_percent", "true_nmse", "Zero entries (%)", "True-target NMSE")
    metric, ylabel = ("true_nmse", "True-target NMSE") if regression else ("accuracy", "Task accuracy")
    curves("quality-macs", "mac_ratio", metric, "Executed MACs / teacher MACs", ylabel, 1.)
    curves("quality-latency", "latency_us_1", metric, "CPU latency (µs, batch 1)", ylabel,
           baseline["timing"]["latency_us_1"])
    if "cuda_timing" in baseline:
        curves("quality-cuda-latency", "cuda_latency_us_1", metric, "CUDA latency (µs, batch 1)", ylabel,
               baseline["cuda_timing"]["latency_us_1"])

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), layout="constrained", sharey=True)
    scale = [r[metric] for r in rows if r["mode"] == "Both" and r["arm"] == "main"]
    lo, hi = (min(scale), max(scale)) if scale else (0, 1)
    for (family, ax) in zip(NAMES, axes):
        grid = np.full((len(percentages), len(percentages)), np.nan)
        counts = np.zeros(grid.shape, dtype=int)
        for r in rows:
            if (r["mode"], r["arm"], r["family"]) != ("Both", "main", family):
                continue
            i, j = (percentages.index(r[key]) for key in ("requested_l2", "requested_l1"))
            grid[i, j], counts[i, j] = r[metric], r["n"]
            plotted.append(r | {"figure": "both-grid", "y": metric})
        palette = plt.colormaps["viridis"].with_extremes(bad="#e4e6ea")
        mesh = ax.imshow(grid, cmap=palette, vmin=lo, vmax=hi, origin="lower")
        for i, j in np.ndindex(grid.shape):
            if not np.isfinite(grid[i, j]):
                ax.text(j, i, "×", ha="center", va="center", color="#4b5160", fontsize=8)
                plotted.append(dict(dataset=dataset, family=family, figure="both-grid", n=0,
                                    requested_l1=percentages[j], requested_l2=percentages[i]))
            else:
                color = "white" if grid[i, j] <= (lo + hi) / 2 else "#17191d"
                ax.text(j, i, str(counts[i, j]), ha="center", va="center", color=color, fontsize=7)
        ax.set(title=NAMES[family], xlabel="L1 requested zeros (%)",
               xticks=range(len(percentages)), xticklabels=percentages,
               yticks=range(len(percentages)), yticklabels=percentages)
    axes[0].set_ylabel("L2 requested zeros (%)")
    fig.colorbar(mesh, ax=axes, label=ylabel)
    fig.supxlabel("Numbers give valid seeds. × indicates no valid paired checkpoint.", fontsize=9)
    save(fig, "both-grid")
    csvfile(bundle / f"{dataset}-plot-data.csv", plotted)
    return figures


def finish(raw, pilot=False):
    plan, manifest = context(raw)
    bundle = Path(manifest["bundle"])
    if pilot:
        bundle /= "pilot"
        bundle.mkdir(exist_ok=True)
    role = "select" if pilot else "test"
    coverage, local, points = [], [], []
    baselines = {}
    for dataset in plan["sources"]:
        part = read_json(raw / ("pilot-evaluation" if pilot else "evaluation") / f"{dataset}.json")
        c, l, p, baseline = part
        coverage.extend(c)
        local.extend(l)
        points.extend(p)
        baselines[dataset] = baseline
    aggregates = list(aggregate(points))
    csvfile(bundle / "metrics.csv", points)
    csvfile(bundle / "local-metrics.csv", local)
    csvfile(bundle / "aggregated-metrics.csv", aggregates)
    csvfile(bundle / "coverage.csv", [{k: v for k, v in r.items() if k != "history"} for r in coverage])
    save_json(bundle / "training-details.json", coverage)
    save_json(bundle / "teacher.json", baselines)
    counts = Counter(r["status"] for r in coverage)
    summary = ["# Layer-wise Direction 2", "",
               f"{len(coverage)} expected exports. {counts['completed']} completed, "
               f"{counts['failed']} failed and {counts['blocked']} blocked.", "",
               "Composed inference keeps the frozen ReLU and runs the independently calibrated L2 encoder on "
               "the replaced hidden activations. Uncertainty is sample SD across replacement seeds for one fixed teacher.", "",
               "CPU and available CUDA timings use complete float32 inference at batch sizes 1 and 256. "
               "PyTorch CSR multiplies stored edges. The analytical active-edge count is recorded separately.", "",
               "Pilot uses reduced FIT and SELECT only." if pilot else "TEST is exploratory because its partitions have prior exposure.", ""]
    percentages = plan["pilot"]["zero_percent"] if pilot else plan["zero_percent"]
    for dataset, baseline in baselines.items():
        summary.extend([f"## {dataset}", ""])
        figures = plots(bundle, dataset, aggregates, baseline, percentages, role)
        metric = "true_nmse" if dataset == "absolute-value" else "accuracy"
        for mode in MODES:
            rows = [r for r in aggregates if (r["dataset"], r["mode"], r["split"], r["arm"]) ==
                    (dataset, mode, role, "main") and r["matching"]]
            if not rows:
                continue
            best = min(rows, key=lambda r: (r[metric] if metric == "true_nmse" else -r[metric], r["mac_ratio"]))
            summary.append(f"- {mode} best mean {metric} was {best[metric]:.5g} with {NAMES[best['family']]} "
                           f"at {best['achieved_zero_percent']:.2f}% zeros ({best['n']} seeds). "
                           f"Teacher {metric} was {baseline[role][metric]:.5g}. "
                           f"The minimum observed MAC ratio was {min(r['mac_ratio'] for r in rows):.3g}. "
                           f"Fastest mean CPU batch-1 latency was {min(r['latency_us_1'] for r in rows):.2f} µs "
                           f"versus {baseline['timing']['latency_us_1']:.2f} µs for the teacher.")
        summary.append("")
        for name in figures:
            summary.extend([f"![{name}](figures/{name}.png)", "", f"[PDF](figures/{name}.pdf)", ""])
        summary.extend([f"[Plot source data]({dataset}-plot-data.csv)", ""])
    summary.extend(["[Per-seed metrics](metrics.csv) · [Aggregates](aggregated-metrics.csv) · "
                    "[Local metrics](local-metrics.csv) · [Coverage](coverage.csv) · "
                    "[Teacher references](teacher.json) · [Training details](training-details.json)", ""])
    report = "\n".join(summary)
    for link in re.findall(r"\]\(([^)]+)\)", report):
        if not (bundle / link).is_file():
            raise ValueError(f"Missing report artifact {link}")
    atomic(bundle / "SUMMARY.md", lambda p: p.write_text(report))
    if pilot:
        if counts["completed"] != len(coverage) or any(not r for r in (points, aggregates)):
            raise ValueError("Pilot did not complete every selected checkpoint and evaluation path")
        save_json(raw / "pilot-validated.json", dict(coverage=dict(counts), metrics=len(points)))
        return
    meta = read_json(bundle / "metadata.json")
    meta.update(status="completed" if counts["completed"] else "failed",
                completed_utc=datetime.now(timezone.utc).isoformat(), coverage=dict(counts),
                checkpoint_paths=[r["checkpoint"] for r in coverage if r["status"] == "completed"],
                slurm_accounting=subprocess.check_output(["sacct", "-X", "-Pn", "-j",
                    ",".join(map(str, meta["slurm_job_ids"])), "-o",
                    "JobID,Partition,State,ExitCode,Elapsed,NodeList"], text=True).splitlines())
    save_json(bundle / "metadata.json", meta)
    index(bundle, meta["status"])
