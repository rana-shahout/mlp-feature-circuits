"""Evaluate locked trees and publish dataset-specific sensitivity curves."""

import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

import joblib
import numpy as np
import torch

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.evaluation import timer
from src.framework.direction1.run import config_for, csv_write, load_teacher, lock, split
from src.framework.direction1.sensitivity import context
from src.framework.direction1.trees import costs

FAMILY = dict(sae="SAE", tc="TopK-TC", output_aware_sae="Output-aware SAE",
              joint="Joint SAE + TC", l1_tc="L1-TC", raw="Raw input")
AXES = {"A": ("K", ("sae", "tc", "output_aware_sae", "joint")),
        "B": ("Width", ("sae", "tc", "output_aware_sae", "joint")),
        "C": ("β", ("output_aware_sae", "joint")), "D": ("λ", ("l1_tc",))}
METRICS = {"task_accuracy": "Task accuracy", "agreement": "Teacher agreement", "nmse": "Output NMSE"}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def cross_method(rows):
    groups = {}
    for row in rows:
        family = row["params"]["family"] if row["params"] else "raw"
        key = family, row["budget"], row["id"]
        groups.setdefault(key, []).append(row)
    choices = {}
    for (family, budget, candidate), items in sorted(groups.items()):
        rank = (-statistics.mean(r["select_accuracy"] for r in items),
                statistics.mean(r["select_nmse"] for r in items), candidate)
        key = f"{family}:{budget}"
        if key not in choices or rank < choices[key][0]:
            choices[key] = (rank, candidate)
    return {key: value for key, (_, value) in choices.items()}


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["id"], row["budget"]), []).append(row)
    output = []
    for (candidate, budget), items in groups.items():
        point = dict(id=candidate, budget=budget, n=len(items), params=items[0]["params"],
                     curves=items[0].get("curves", []))
        for name in ("nodes", *METRICS, "select_accuracy", "select_nmse", "test_active", "test_dead"):
            values = [r[name] for r in items]
            point[name] = statistics.mean(values)
            point[name + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        output.append(point)
    return output


def budget_order(row):
    return int(row["budget"]) if row["budget"] != "unrestricted" else float("inf")


def plot(bundle, aggregates, metric, reference, choices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    def draw(ax, points, label, color, style="-"):
        points = sorted(points, key=budget_order)
        if points:
            ax.errorbar([r["nodes"] for r in points], [r[metric] for r in points],
                        yerr=[r[metric+"_sd"] or 0 for r in points], color=color,
                        marker="o", markersize=3, linewidth=1.15, capsize=2,
                        linestyle=style, label=label)

    def decorate(ax):
        ax.set(xscale="log", xlabel="Mean realized total nodes", ylabel=METRICS[metric])
        ax.xaxis.set_minor_formatter(NullFormatter())
        if metric == "nmse":
            ax.set_ylim(0, max(.05, max(r[metric] + (r[metric+"_sd"] or 0) for r in aggregates)) * 1.05)
        else:
            ymin = min(r[metric] - (r[metric+"_sd"] or 0) for r in aggregates)
            ax.set_ylim(max(0, ymin-.03), 1.03)
        ax.grid(alpha=.2)

    def save(fig, stem):
        for suffix in ("png", "pdf"):
            atomic(bundle / "figures" / f"{stem}.{suffix}",
                   lambda target: fig.savefig(target, format=suffix, dpi=300))
        plt.close(fig)

    raw = [r for r in aggregates if r["id"] == "raw"]
    for axis, (label, families) in AXES.items():
        columns = 2 if len(families) > 1 else 1
        fig, panels = plt.subplots((len(families)+1)//2, columns, squeeze=False,
                                  figsize=(5.3*columns, 3.7*((len(families)+1)//2)),
                                  sharex=True, sharey=True, layout="constrained")
        for ax, family in zip(panels.flat, families):
            members = [(value["value"], row) for row in aggregates if row["params"] is not None
                       and row["params"]["family"] == family for value in row["curves"] if value["axis"] == axis]
            values = sorted({number for number, _ in members})
            colors = plt.get_cmap("viridis")(np.linspace(.12, .87, len(values)))
            for value, color in zip(values, colors):
                draw(ax, [r for v, r in members if v == value], f"{label} {value:g}", color)
            draw(ax, raw, "Raw", "#444444", "--")
            ax.axhline(reference, color="#777777", ls=":", label="Teacher")
            decorate(ax)
            ax.set_title(FAMILY[family])
            ax.legend(fontsize=7, ncol=2)
        save(fig, f"{axis}-{metric}")
    if metric == "task_accuracy":
        fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
        for (family, label), color in zip(FAMILY.items(), plt.get_cmap("tab10").colors):
            points = [r for r in aggregates if choices.get(f'{family}:{r["budget"]}') == r["id"]]
            draw(ax, points, label, color)
        ax.axhline(reference, color="#777777", ls=":", label="Teacher")
        decorate(ax)
        ax.legend(fontsize=8)
        save(fig, "cross-method")


def observations(rows):
    """Summarize one-factor changes at a common capacity with paired seeds."""
    index = {(row["id"], row["budget"], row["seed"]): row for row in rows}
    groups = {}
    for row in rows:
        for axis in row.get("curves", []):
            key = axis["axis"], row["params"]["family"]
            groups.setdefault(key, {}).setdefault(axis["value"], row["id"])
    result = []
    for (axis, family), settings in sorted(groups.items()):
        lo, hi = min(settings), max(settings)
        budgets = sorted({r["budget"] for r in rows if r["id"] == settings[lo]
                          and r["budget"] != "unrestricted"}, key=int)
        budget = str(64) if str(64) in budgets else budgets[-1]
        seeds = sorted({r["seed"] for r in rows if r["id"] == settings[lo]})
        diffs = [index[settings[hi], budget, seed]["task_accuracy"] -
                 index[settings[lo], budget, seed]["task_accuracy"] for seed in seeds]
        result.append(dict(axis=axis, family=family, low=lo, high=hi, budget=budget,
                           delta=statistics.mean(diffs), sd=statistics.stdev(diffs),
                           positive=sum(d > 0 for d in diffs), negative=sum(d < 0 for d in diffs)))
    return result


def update_index(bundle, metadata, findings):
    root = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    index = root / "INDEX.md"
    relative = bundle.relative_to(root)
    with (root / ".index.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        text = index.read_text()
        heading = "## Direction 1 — controlled sensitivity"
        if heading not in text:
            header, body = text.split("\n\n", 1)
            text = header + "\n\n" + heading + "\n\n| Dataset / run | Status | Summary | Figures |\n| --- | --- | --- | --- |\n\n" + body
        lines = [line for line in text.splitlines(keepends=True) if f"/{bundle.name}/metadata.json)" not in line]
        border = lines.index("| --- | --- | --- | --- |\n", lines.index(heading+"\n"))+1
        summary = f"[Summary]({relative}/SUMMARY.md)" if (bundle/"SUMMARY.md").is_file() else "—"
        figures = f"[A]({relative}/figures/A-task_accuracy.pdf)" if (bundle/"figures/A-task_accuracy.pdf").is_file() else "—"
        lines.insert(border, f'| [{metadata["dataset"]} / {bundle.name}]({relative}/metadata.json) | '
                             f'{metadata["status"]} · {findings} | {summary} | {figures} |\n')
        atomic(index, lambda path: path.write_text("".join(lines)))


def finish(raw):
    meta, config, _, source, info, data = context(raw)
    bundle = Path(meta["bundle"])
    with lock(raw / ".finish.lock"):
        if (bundle / "SUMMARY.md").exists():
            return
        tasks = read_json(raw / "plan.json")
        extra_plan = raw / "extra-plan.json"
        if not extra_plan.is_file():
            status = read_json(bundle/"metadata.json") | {"status": "incomplete"}
            save_json(bundle/"metadata.json", status)
            update_index(bundle, status, "Waiting for successful SELECT activity calibration")
            raise ValueError("Missing SELECT calibration")
        tasks += read_json(extra_plan)
        save_json(bundle/"calibration.json", read_json(raw/"calibration.json"))
        selected = []
        skipped = {}
        for task in tasks:
            name = "raw" if task["seed"] is None else f'{task["id"]}-{task["seed"]}'
            path = raw / "trials" / name / "selected.json"
            if not path.is_file():
                status = read_json(bundle/"metadata.json") | {"status": "incomplete", "missing_task": name}
                save_json(bundle/"metadata.json", status)
                update_index(bundle, status, "At least one fit task did not finish")
                raise ValueError(f"Missing task {name}. Resubmit missing array indices.")
            saved = read_json(path)
            if saved["teacher_hash"] != info["checkpoint_hash"]:
                raise ValueError(f"Changed teacher reference in {name}")
            selected.extend(saved["rows"])
            skipped[name] = saved["skipped"]
        cross = cross_method(selected)
        selection = dict(rows=selected, skipped=skipped, cross_method=cross,
                         teacher_hash=info["checkpoint_hash"])
        path = raw/"selection_lock.json"
        if path.exists() and read_json(path) != selection:
            raise ValueError("Selection changed since it was locked")
        save_json(path, selection)
        # No TEST arrays are loaded until every selection is durably locked.
        torch.set_num_threads(2)
        x, labels = split(source, data, "test")
        teacher = load_teacher(source, config_for(source), "cpu")

        @torch.inference_mode()
        def native(x):
            return teacher(torch.from_numpy(x)).numpy()

        target = native(x)
        truth = target.argmax(1)
        reference = dict(task_accuracy=float((truth == labels).mean()), agreement=1., nmse=0.)

        def timing(fn):
            timings = {}
            for batch in config["timing_batches"]:
                sample = x[np.arange(batch) % len(x)]
                timings[f"latency_us_{batch}"] = statistics.median(timer(lambda: fn(sample), 3, 9))
            return timings

        save_json(bundle/"teacher.json", reference | timing(native) | {"checkpoint_hash": info["checkpoint_hash"]})
        measurements = raw/"measurements"
        measurements.mkdir(exist_ok=True)
        rows = []
        for row in selected:
            model_path = Path(row["artifact"])
            if digest(model_path) != row["artifact_sha256"]:
                raise ValueError(f"Tree export changed: {model_path}")
            cache = measurements/f'{row["id"]}-{row["seed"]}-{row["budget"]}.json'
            if cache.exists():
                rows.append(read_json(cache))
                continue
            model = joblib.load(model_path)
            codes = model.encode(x)
            pred = model.tree.predict(codes)
            observed = row | dict(task_accuracy=float((pred.argmax(1) == labels).mean()),
                                  agreement=float((pred.argmax(1) == truth).mean()),
                                  nmse=float(np.square(pred-target).mean()/info["fit_logit_variance"]),
                                  test_active=float(np.count_nonzero(codes, axis=1).mean()),
                                  test_dead=float((~np.any(codes != 0, axis=0)).mean()))
            observed.update(costs(teacher, model, x), **timing(model.predict))
            save_json(cache, observed)
            rows.append(observed)
        csv_write(bundle/"metrics.csv", rows)
        aggregates = summarize(rows)
        csv_write(bundle/"aggregates.csv", aggregates)
        save_json(bundle/"selection_lock.json", selection)
        effects = observations(rows)
        save_json(bundle/"effects.json", effects)
        (bundle/"figures").mkdir(exist_ok=True)
        for metric in METRICS:
            plot(bundle, aggregates, metric, reference[metric], cross)
        activity = {}
        l1 = [row for row in aggregates if row["params"] and row["params"]["family"] == "l1_tc"]
        for row in l1:
            if row["budget"] == "2":
                activity[str(row["params"]["l1"])] = row["test_active"]
        notes = [f"- {item['axis']} · {FAMILY[item['family']]} · {item['low']:g} → {item['high']:g}: "
                 f"{100*item['delta']:+.2f} ± {100*item['sd']:.2f} percentage points at "
                 f"{item['budget']} leaves ({item['positive']} positive and {item['negative']} negative seed differences)."
                 for item in effects]
        text = (f"# Direction 1 sensitivity — {meta['dataset']}\n\n"
                f"Frozen teacher accuracy {reference['task_accuracy']:.2%} on TEST. "
                f"{len(tasks)-1} feature fits across three paired seed IDs plus the raw baseline. "
                "Trees predict full teacher logits. Within each budget the leaf-size setting "
                "is chosen by SELECT logit NMSE. Cross-method points choose the configuration "
                "with the highest mean SELECT task accuracy at each budget. Each point averages "
                "realized size and TEST score across seeds, with sample SD bars for the score.\n\n")
        for axis in AXES:
            text += (f"![{axis}, task accuracy](figures/{axis}-task_accuracy.png)\n\n"
                     f"[PDF](figures/{axis}-task_accuracy.pdf) · "
                     f"[Teacher agreement](figures/{axis}-agreement.pdf) · [Logit NMSE](figures/{axis}-nmse.pdf)\n\n")
        text += ("[Cross-method comparison](figures/cross-method.pdf) · [Per-seed metrics](metrics.csv) · "
                 "[Aggregates](aggregates.csv) · [Selection and skipped budgets](selection_lock.json) · "
                 "[Frozen configuration](config.yaml) · [L1 SELECT calibration](calibration.json) · [Teacher reference](teacher.json)\n\n"
                 "Endpoint contrasts at a common leaf budget summarize paired seed changes. "
                 "The complete curves retain nonmonotonic and interior effects.\n\n" +
                 "\n".join(notes) + f"\n\nL1-TC mean active features by λ: {json.dumps(activity)}. "
                 "One teacher and split per dataset. Seed SD characterizes feature-training variation.\n")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if not (bundle/link).is_file():
                raise ValueError(f"Broken report link: {link}")
        from PIL import Image
        for png in (bundle/"figures").glob("*.png"):
            with Image.open(png) as image:
                if round(image.info["dpi"][0]) != 300 or not png.with_suffix(".pdf").is_file():
                    raise ValueError(f"Invalid figure pair: {png}")
                image.verify()
        atomic(bundle/"SUMMARY.md", lambda target: target.write_text(text))
        status = read_json(bundle/"metadata.json")
        job_ids = ",".join(map(str, status["slurm_job_ids"]))
        accounting = subprocess.check_output(["sacct", "-j", job_ids, "-n", "-P",
                                              "-o", "JobID,Partition,State,ExitCode,ElapsedRaw"], text=True)
        status.update(status="completed", completed_at_utc=timestamp(),
                      slurm_accounting=accounting.splitlines(), feature_fits=len(tasks)-1,
                      tree_measurements=len(rows), gpu_type=sorted({r["gpu"] for r in rows if r["gpu"]}),
                      artifact_checks_at_utc=timestamp(), visual_review="pending interactive preview")
        save_json(bundle/"metadata.json", status)
        update_index(bundle, status, f"{len(rows)} locked tree measurements")


def compare(first, second):
    a, b = [(read_json(raw/"run.json")["dataset"], Path(read_json(raw/"run.json")["bundle"]))
            for raw in (first, second)]
    effects = [{(r["axis"], r["family"]): r for r in read_json(bundle/"effects.json")} for _, bundle in (a,b)]
    out = first/"CROSS_DATASET.md"
    rows = ["# Cross-dataset sensitivity", "",
            "Endpoint contrasts at the common 64-leaf budget. Values are paired feature-seed changes in TEST accuracy. Positive/negative signs describe robustness across the three seeds.", "",
            f"| Axis / family | {a[0]} mean ± SD, signs | {b[0]} mean ± SD, signs |",
            "| --- | --- | --- |"]
    for key in sorted(effects[0].keys() & effects[1].keys()):
        values = [table[key] for table in effects]
        cells = [f"{r['delta']*100:+.2f} ± {r['sd']*100:.2f} pp, +{r['positive']}/−{r['negative']}" for r in values]
        rows.append(f"| {key[0]} / {FAMILY[key[1]]} | {cells[0]} | {cells[1]} |")
    stable = [f"{axis} / {FAMILY[family]}" for axis, family in effects[0].keys() & effects[1].keys()
              if any(all(table[axis, family][direction] == 3 for table in effects)
                     for direction in ("positive", "negative"))]
    rows.extend(("", "Direction matched across all seeds on both datasets: " +
                 (", ".join(sorted(stable)) if stable else "none at this budget") + ".",
                 "Each dataset contributes one frozen teacher and one partition. The end points describe the controlled contrasts, while the dataset reports retain every intermediate setting."))
    atomic(out, lambda target: target.write_text("\n".join(rows)+"\n"))
    # Cross-dataset summary is a separate artifact, leaving dataset summaries immutable.
    for _, bundle in (a,b):
        atomic(bundle/"CROSS_DATASET.md", lambda target: target.write_bytes(out.read_bytes()))
