"""Locked TEST evaluation and matched end-to-end CPU latency."""

import time

import joblib
import numpy as np
import torch

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.models import FAMILIES
from src.framework.direction1.run import csv_write, load_teacher, lock, split
from src.framework.direction1.trees import costs


def timer(fn, warmup, repetitions):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - started) / 1000)
    return samples


def evaluate(run, config):
    with lock(run / ".evaluate.lock"):
        if (run / "evaluation.json").exists():
            return
        teacher_meta = read_json(run / "teacher.json")
        records = [read_json(run / family / "complete.json") for family in ("raw", *FAMILIES)]
        if any(record["checkpoint_hash"] != teacher_meta["checkpoint_hash"] for record in records):
            raise ValueError("Search groups used different teacher checkpoints")
        exploration = [row for record in records for row in record["exploration"]]
        selected = [row for record in records for kind in ("selected", "repeated") for row in record[kind]]
        # Use a common validation fidelity budget achievable by every family.
        families = ("raw", *FAMILIES)
        tolerance = max(min(row["select_nmse"] for row in exploration if row["family"] == family)
                        for family in families)
        matched = {}
        for family in families:
            best = min((row for row in exploration if row["family"] == family and row["select_nmse"] <= tolerance),
                       key=lambda row: (row["nodes"], row["select_nmse"], row["macs"]))
            matched[family] = best["artifact"]
            if best["artifact"] not in {row["artifact"] for row in selected}:
                selected.append(best)
        data = read_json(run / "data.json")
        teacher = load_teacher(run, config, "cpu")
        variance = teacher_meta["fit_logit_variance"]
        selection = dict(teacher_hash=teacher_meta["checkpoint_hash"], fit_logit_variance=variance,
                         matched_select_nmse=tolerance, matched_candidates=matched,
                         candidates=[row | {"artifact_hash": digest(run / row["artifact"])} for row in selected])
        lock_path = run / "selection_lock.json"
        if lock_path.exists() and selection != read_json(lock_path):
            raise ValueError("Selection or selected artifacts changed after lock")
        save_json(lock_path, selection)
        csv_write(run / "trials.csv", exploration + [row for record in records for row in record["repeated"]])

        # This is the first TEST read in the training/evaluation pipeline.
        x, labels = split(run, data, "test")
        options = config["timing"]
        torch.set_num_threads(options["threads"])

        @torch.inference_mode()
        def native(a):
            return teacher(torch.from_numpy(a)).numpy()

        target = native(x)
        timings = []

        def measure(identifier, inference, replacement=None):
            medians = {}
            for size in options["batches"]:
                try:
                    sample = x[np.arange(size) % len(x)]
                    calls = [("total", lambda: inference(sample))]
                    if replacement is not None:
                        codes = replacement.encode(sample)
                        calls.append(("tree", lambda: replacement.tree.predict(codes)))
                        if replacement.encoder is not None:
                            calls.append(("encoder", lambda: replacement.encode(sample)))
                    for component, fn in calls:
                        samples = timer(fn, options["warmup"], options["repeats"])
                        p10, med, p90 = np.percentile(samples, (10, 50, 90))
                        timings.append(dict(candidate=identifier, batch=size, component=component,
                                            unit="microseconds", dtype="float32 inputs",
                                            threads=options["threads"], p10=p10, median=med, p90=p90,
                                            samples=samples))
                        if component == "total":
                            medians[size] = float(med)
                except ValueError as error:
                    raise ValueError(f"Timing failed for {identifier} batch={size}") from error
            return medians

        native_times = measure("teacher", native)
        tested = [dict(family="teacher", candidate="teacher", test_mse=0.0, test_nmse=0.0,
                       agreement=1.0, task_accuracy=float((target.argmax(1) == labels).mean()),
                       **costs(teacher, None, x), **{
                           f"{key}_{size}": value for size, latency in native_times.items()
                           for key, value in (("latency_us", latency), ("speedup", 1.0))})]
        for row in selection["candidates"]:
            replacement = joblib.load(run / row["artifact"])
            pred = replacement.predict(x)
            mse = float(np.square(pred - target).mean())
            times = measure(row["artifact"], replacement.predict, replacement)
            tested.append(row | dict(candidate=row["artifact"], test_mse=mse, test_nmse=mse/variance,
                        agreement=float((pred.argmax(1) == target.argmax(1)).mean()),
                        task_accuracy=float((pred.argmax(1) == labels).mean())) |
                        costs(teacher, replacement, x) | {
                            f"{key}_{size}": value for size, latency in times.items()
                            for key, value in (("latency_us", latency), ("speedup", native_times[size]/latency))})
        csv_write(run / "metrics.csv", tested)
        save_json(run / "timing.json", timings)
        save_json(run / "evaluation.json", dict(test_rows=len(x), selected=len(selected),
                  fit_logit_variance=variance, teacher_test_accuracy=tested[0]["task_accuracy"]))
