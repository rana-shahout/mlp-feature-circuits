"""Read-only report replay. Run with the generating commit on PYTHONPATH."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import yaml

from src.framework.direction1.artifacts import digest, read_json
from src.framework.direction1.cart.report import write_csv


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_csv(bundle, dest, name, rows):
    write_csv(dest / name, rows)
    check(digest(dest / name) == digest(bundle / name), f"Locked records differ from {name}")


def local(bundle, raw, plan, dest):
    from src.framework.direction2.dnf_joint import report as rep

    scores = read_json(raw / "scores.json")
    check(scores["lock_sha256"] == digest(raw / "test-lock.json"), "Local lock")
    identity = rep.lock_identity(raw, plan)
    rep.require_identity(scores, identity, "Scores")
    rep.require_identity(read_json(raw / "test-lock.json"), identity, "TEST")
    rep.validate_records(scores["records"], plan, identity["config"])
    check(len(set(plan["seeds"])) == len(plan["seeds"]) == 5, "Missing local seeds")
    records = rep.metric_records(scores, plan)
    with (bundle / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    reference = dict(family="teacher", status="reference", accuracy=scores["teacher_accuracy"])
    for row, record in zip(rows, [*records, reference], strict=True):
        for field, value in row.items():
            want = record.get(field)
            check(value == ("" if want is None else str(want)), f"Wrong {field}")
        for key, _, _ in rep.METRICS:
            if record is not reference:
                check(record["status"] == "fitted" and math.isfinite(record[key]), "Missing score")
    folder = dest / "figures"
    folder.mkdir()
    for key, name, title in rep.METRICS:
        rep.draw(scores, plan, folder, key, name, title)


def check_cart(rows, plan, vector, raw):
    from src.framework.direction1.cart.batchtopk_study import points as grid

    methods = {"raw", "sae", "tc", "oa"}
    datasets = {"absolute-value", "recursive-majority"} if vector else {"dnf", "mnist"}
    check(set(plan["datasets"]) == datasets, "Unexpected datasets")
    check(len(set(plan["cart_seeds"])) == 5, "Duplicate CART seeds")
    if vector:
        check(len(set(plan["teachers"])) == 5, "Duplicate majority teachers")
    grids = {}
    for d in datasets:
        seeds = plan["dictionary_seeds"][d] if vector else plan["dictionary_seeds"]
        check(len(set(seeds)) == 5, "Duplicate dictionary seeds")
        extra = (read_json(raw / "refinement.json")[d] if vector else
                 read_json(raw / "x" / "banks" / d / "refinement.json")["budgets"])
        grids[d] = {(s, k, 1, json.dumps(opts, sort_keys=True))
                    for s, k, opts in grid(plan, 100000) + grid(plan, 0, extra)}

    expected = set()
    for d in plan["datasets"]:
        for site in ("x", "h1"):
            actual = plan["inventory"][d if vector else site]
            joint = {"joint_vector"} if d == "absolute-value" else {"joint_probs", "joint_logits"}
            check(set(actual) == methods | joint, "Unexpected dictionary family")
            for family in actual:
                expected.add((d, site, family))
    seen = defaultdict(set)
    points = defaultdict(set)
    for row in rows:
        d, s, f = cell = tuple(row[k] for k in ("dataset", "site", "objective"))
        i = row["replication"]
        seeds = plan["dictionary_seeds"][d] if vector else plan["dictionary_seeds"]
        check(0 <= i < 5 and row["tree_seed"] == plan["cart_seeds"][i], "CART seed")
        check(row["seed"] == (None if f == "raw" else seeds[i]), "Dictionary seed")
        if vector and d == "recursive-majority":
            check(row["teacher_seed"] == plan["teachers"][i], "Teacher pairing")
        point = (row["study"], row["budget"], row.get("trees", 1), json.dumps(row["options"], sort_keys=True))
        key = cell, row["split"], point
        check(i not in seen[key], "Duplicate replica")
        seen[key].add(i)
        points[cell, row["split"]].add(point)
        for metric in ("nmse", "nodes", "function_nmse" if d == "absolute-value" else "accuracy"):
            check(math.isfinite(row[metric]), "Nonfinite score")
    check(all(len(g) == 5 for g in seen.values()), "Incomplete seeds")
    check(set(points) == {(c, r) for c in expected for r in ("fit", "validation", "test")}, "Scope")
    for (cell, split), group in points.items():
        check(group == points[(cell[0], "x", "raw"), "test"], "Unmatched grids")
        check({p for p in group if p[0] != "forest"} == grids[cell[0]], "Wrong CART grid")
        if cell[0] == "absolute-value":
            check({p[1:3] for p in group if p[0] == "forest"} ==
                  {(k, n) for k in (16, 64, 256) for n in (8, 32, 128)}, "Forest coverage")


def cart(bundle, raw, plan, dest, vector):
    if vector:
        from src.framework.direction1.cart import vector_report as rep

        lock = rep.check_lock(raw)
        entries = read_json(raw / "inventory.json")
        check(entries == read_json(bundle / "source-manifest.json"), "Source manifest")
        for entry in entries:
            name = entry["id"]
            check(digest(raw / "trees" / name / "checked.json") == lock["checks"][name], name)
        rows = list(rep.read_rows(raw, entries, True))
        teachers = {}
        for e in entries:
            if e["teacher_sha256"] in teachers:
                continue
            info, _ = rep.source(raw, e)
            _, y, t = rep.study.read_bank(read_json(rep.folder(raw, e) / "test.json")["x"])
            teachers[e["teacher_sha256"]] = (e["dataset"], rep.treescores(y, t, info["scaler"]))
        check(len(teachers) == 6, "Teacher inventory")
        refs = {d: mean(a["function_nmse" if d == rep.AV else "accuracy"]
                        for dataset, a in teachers.values() if dataset == d) for d in plan["datasets"]}
    else:
        from src.framework.direction1.cart import joint_report as rep

        rows, _, refs, _, sources = rep.read_locked(raw, plan)
        check(sources == read_json(bundle / "source-manifest.json"), "Source manifest")
        check(refs == read_json(bundle / "teacher.json"), "Teacher reference")
        lock = {s: read_json(raw / s / "test-lock.json") for s in plan["inventory"]}
    check_cart(rows, plan, vector, raw)
    ag = rep.aggregate(rows)
    check_csv(bundle, dest, "metrics.csv", rows)
    check_csv(bundle, dest, "aggregates.csv", ag)
    reported = read_json(bundle / "validation-lock.json")
    if vector:
        # The vector report appends achieved TEST metrics to a copy of each choice.
        for row in reported["selections"]:
            for key in list(row):
                if key.startswith("test_"):
                    del row[key]
        check(rep.select(plan, [r for r in ag if r["split"] == "validation"]) == lock["selections"],
              "Changed validation choices")
    check(lock == reported, "Validation lock mismatch")
    if vector:
        rep.plots(dest, plan, ag, refs)
    else:
        rep.plots(dest / "figures", ag, refs, plan)


if __name__ == "__main__":
    b, run, tmp = map(Path, sys.argv[1:])
    config = yaml.safe_load((b / "config.yaml").read_text())
    if config["protocol"] == "tree-readouts-v1":
        from src.framework.direction1.tree_readouts.report import report, FILES
        report(run, config, tmp)
        for filename in FILES:
            check(digest(tmp / filename) == digest(b / filename), filename)
    elif config["protocol"] == "feature-mlp-distillation-v1":
        from src.framework.direction1.feature_distillation.report import report
        report(run,config,tmp)
        for filename in ("metrics.csv","choices.json","shortlist.json","aggregates.csv","smallest.csv","latency.csv","ridge.csv","development.csv","budgets.csv","source-manifest.json","SUMMARY.md"):
            check(digest(tmp/filename)==digest(b/filename),filename)
    elif config["protocol"] == "decoder-check-v1":
        from src.framework.direction1.cart.decoder_check import report
        report(run,config,tmp)
        for filename in ("metrics.csv","choices.json","coverage.json","aggregates.csv","fidelity.csv","paired-deltas.csv","paired-aggregates.csv"):
            check(digest(tmp/filename)==digest(b/filename),filename)
    elif config["protocol"] == "dnf-joint-variants":
        local(b, run, config, tmp)
    else:
        cart(b, run, config, tmp, config["protocol"] == "cart-vector-majority-v1")
