"""Five-replica summaries and pre-TEST operating points for native vector predictors."""

import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

from src.framework.absolute_value.report import export

from ..artifacts import digest, read_json, save_json
from ..dictionary.repair_report import index
from . import batchtopk_study as study
from .joint_report import FINAL_STYLE
from .report import write_csv
from .site_sources import require
from .vector_run import check_lock, read_rows
from .vector_sources import AV, RM, folder, source

STYLES = FINAL_STYLE | {"joint_vector": FINAL_STYLE["joint_probs"]}
KEY = ("dataset", "site", "objective", "learner", "study", "trees", "budget", "split")
METRICS = (
    "accuracy",
    "agreement",
    "nmse",
    "function_nmse",
    "active_function_mse",
    "nodes",
    "depth",
    "leaves",
    "comparisons_mean",
    "comparisons_p95",
    "model_bytes",
    "leaf_parameters",
)
HEADING = "## Direction 1 — Absolute value and recursive majority"


def key(row):
    return tuple(row[k] for k in KEY) + (study.identity(row["options"]),)


def summarize(group, fields):
    require(sorted(r["replication"] for r in group) == list(range(5)), "Incomplete paired replicas")
    out = {"n": len(group)}
    for field in fields:
        if group[0].get(field) is None:
            continue
        values = [r[field] for r in group]
        out[field] = mean(values)
        out[field + "_sd"] = stdev(values)
    return out


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return [{k: g[0][k] for k in (*KEY, "options")} | summarize(g, METRICS) for g in groups.values()]


def difference(a, b):
    require(
        all(a[k] == b[k] for k in ("dataset", "split", "replication", "teacher_sha256", "tree_seed")),
        "Wrong paired teacher",
    )
    require(a["seed"] is None or b["seed"] is None or a["seed"] == b["seed"], "Wrong paired seed")
    return {
        ("accuracy_pp" if k == "accuracy" else k): (a[k] - b[k]) * (100 if k == "accuracy" else 1)
        for k in METRICS
        if a.get(k) is not None and b.get(k) is not None
    }


def paired(rows):
    lookup = {(key(r), r["replication"]): r for r in rows}
    require(len(lookup) == len(rows), "Duplicate record")
    pairs = []
    groups = defaultdict(list)
    for r in rows:
        d, s, f = r["dataset"], r["site"], r["objective"]
        refs = []
        if f != "raw":
            refs.append(("minus-raw", s, "raw"))
        if s == "h1":
            refs.append(("h1-minus-x", "x", f))
        if d == RM and f == "joint_probs":
            refs.append(("probs-minus-logits", s, "joint_logits"))
        for contrast, site, method in refs:
            other = lookup[key(r | {"site": site, "objective": method}), r["replication"]]
            common = {k: r[k] for k in (*KEY, "options")} | {
                "contrast": contrast,
                "reference_site": site,
                "reference": method,
            }
            delta = difference(r, other)
            row = common | delta | {k: r[k] for k in ("teacher_seed", "tree_seed", "replication", "seed")}
            pairs.append(row)
            groups[study.identity(common)].append((common, row, delta))
    return pairs, [g[0][0] | summarize([x[1] for x in g], g[0][2]) for g in groups.values()]


def select(plan, vals):
    require(all(r["split"] == "validation" for r in vals), "Validation only")
    groups = defaultdict(list)
    for r in vals:
        groups[(r["dataset"], r["site"], r["objective"], r["learner"])].append(r)
    result = []
    for (d, s, f, learner), group in groups.items():

        def choose(sweep, criterion, target, eligible, order, d=d, s=s, f=f, learner=learner):
            best = min(eligible, key=order) if eligible else None
            row = {
                "dataset": d,
                "site": s,
                "objective": f,
                "learner": learner,
                "sweep": sweep,
                "criterion": criterion,
                "target": target,
                "reached": bool(best),
            }
            if best:
                row.update({k: best[k] for k in ("study", "budget", "options", "trees")})
                row.update({"validation_" + k: best[k] for k in METRICS if k in best})
            result.append(row)

        for sweep in ["depth", "leaf"] if learner == "cart" else ["forest"]:
            choices = [r for r in group if r["study"] in (sweep, "constant")]
            for metric in ["nmse", "agreement"] if d == RM else ["nmse"]:
                for target in plan[metric + "_targets"]:
                    ok = [
                        r
                        for r in choices
                        if (r[metric] <= target if metric == "nmse" else r[metric] >= target)
                    ]
                    choose(
                        sweep,
                        metric,
                        target,
                        ok,
                        lambda r, sweep=sweep: (
                            r["depth"] if sweep == "depth" else r["nodes"],
                            r["nodes"],
                            r["nmse"],
                        ),
                    )
        for budget in plan["node_budgets"]:
            ok = [r for r in group if r["study"] in ("constant", "leaf", "forest") and r["nodes"] <= budget]
            choose("node_limit", "nodes", budget, ok, lambda r: (r["nmse"], r["nodes"], r["trees"]))
        if learner == "cart":
            choose(
                "regularization",
                "nmse",
                None,
                [r for r in group if r["study"] in ("secondary", "depth_regularized")],
                lambda r: (r["nmse"], r["nodes"], r["depth"]),
            )
    return result


def operating(choices, ag, rows):
    table = {key(a): a for a in ag}
    lookup = {(key(r), r["replication"]): r for r in rows}
    selected = {}
    for item in choices:
        if not item["reached"]:
            continue
        point = key(item | {"split": "test"})
        test = table[point]
        item.update({"test_" + k: v for k, v in test.items() if k not in (*KEY, "options")})
        selected[
            tuple(
                item[k] for k in ("dataset", "site", "objective", "learner", "sweep", "criterion", "target")
            )
        ] = point
    seeds = []
    summaries = []
    for (d, s, f, learner, sweep, metric, target), point in selected.items():
        refs = []
        if f != "raw":
            refs.append(("minus-raw", s, "raw", learner))
        if s == "h1":
            refs.append(("h1-minus-x", "x", f, learner))
        if learner == "forest" and sweep == "node_limit":
            refs.append(("forest-minus-cart", s, f, "cart"))
        for contrast, site, method, other in refs:
            match = selected.get((d, site, method, other, sweep, metric, target))
            if match is None:
                continue
            g = []
            for i in range(5):
                a, b = lookup[point, i], lookup[match, i]
                delta = difference(a, b)
                common = {
                    "dataset": d,
                    "site": s,
                    "objective": f,
                    "learner": learner,
                    "sweep": sweep,
                    "criterion": metric,
                    "target": target,
                    "contrast": contrast,
                    "reference_site": site,
                    "reference": method,
                    "reference_learner": other,
                    "options": a["options"],
                    "reference_options": b["options"],
                    "trees": a["trees"],
                    "reference_trees": b["trees"],
                }
                g.append(
                    common | delta | {k: a[k] for k in ("teacher_seed", "tree_seed", "replication", "seed")}
                )
            summaries.append(common | summarize(g, delta))
            seeds.extend(g)
    return seeds, summaries


def curve(ax, pts, x, y, label, color, marker, ls="-"):
    factor = 100 if y == "accuracy" else 1
    ax.errorbar(
        range(len(pts)) if x == "budget" else [r[x] for r in pts],
        [factor * r[y] for r in pts],
        xerr=None if x == "budget" else [r[x + "_sd"] for r in pts],
        yerr=[factor * r[y + "_sd"] for r in pts],
        color=color,
        label=label,
        marker=marker,
        ms=4,
        linewidth=1.4,
        elinewidth=0.7,
        ls=ls,
    )


def plots(bundle, plan, ag, refs):
    dest = bundle / "figures"
    dest.mkdir(exist_ok=True)
    figures = []
    labels = {
        "nmse": "Teacher-output NMSE",
        "function_nmse": "Function NMSE",
        "accuracy": "Task accuracy (%)",
        "nodes": "Total nodes",
        "depth": "Realized maximum depth",
        "budget": "Permitted maximum depth (∞ unrestricted)",
        "comparisons_mean": "Mean total split tests per input",
    }

    def finish(fig, name):
        handles, names = fig.axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            names,
            ncol=min(len(names), 7),
            frameon=False,
            loc="upper center",
            title="Mean ± sample SD across five paired replicas",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.935 if len(fig.axes) > 2 else 0.86))
        export(fig, dest, name)
        figures.append(name)

    for d in plan["datasets"]:
        task = "accuracy" if d == RM else "function_nmse"
        sub = [a for a in ag if a["dataset"] == d and a["split"] == "test"]
        for name, x, y in [
            ("depth-" + task, "budget", task),
            ("depth-nmse", "budget", "nmse"),
            ("realized-depth-performance", "depth", task),
            ("depth-nodes", "budget", "nodes"),
            ("nodes-" + task, "nodes", task),
            ("nodes-nmse", "nodes", "nmse"),
        ]:
            fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), sharey=True)
            for ax, site in zip(axes, plan["sites"]):
                for f in plan["inventory"][d]:
                    sweep = "leaf" if x == "nodes" else "depth"
                    pts = [
                        a
                        for a in sub
                        if a["site"] == site and a["objective"] == f and a["study"] in (sweep, "constant")
                    ]
                    pts.sort(key=lambda a: (a["study"] != "constant", a["budget"] is None, a["budget"] or 0))
                    require(pts and all(p["n"] == 5 for p in pts), "Incomplete figure")
                    curve(ax, pts, x, y, *STYLES[f], ls="--" if f == "joint_logits" else "-")
                if x == "budget":
                    ticks = [0, *plan["depth_budgets"]]
                    ax.set_xticks(
                        range(len(ticks)), ["∞" if t is None else t for t in ticks], rotation=50, fontsize=8
                    )
                if x == "nodes":
                    ax.set_xscale("log")
                if y == "nodes":
                    ax.set_yscale("log")
                if y in ("accuracy", "function_nmse"):
                    ax.axhline(
                        refs[d] * (100 if y == "accuracy" else 1), ls=":", color="#222222", label="Teacher"
                    )
                ax.set(title=f"{d} · {site}", xlabel=labels[x], ylabel=labels[y])
                ax.grid(alpha=0.2)
            finish(fig, d + "-" + name.replace("function_nmse", "function-nmse"))
    for x in ("nodes", "comparisons_mean"):
        for y in ("nmse", "function_nmse"):
            fig, axes = plt.subplots(5, 2, figsize=(14, 18), sharex=True)
            for i, f in enumerate(plan["inventory"][AV]):
                for ax, site in zip(axes[i], plan["sites"]):
                    pts = [
                        a
                        for a in ag
                        if a["dataset"] == AV
                        and a["site"] == site
                        and a["objective"] == f
                        and a["split"] == "test"
                    ]
                    cart = sorted(
                        [a for a in pts if a["study"] in ("constant", "leaf")], key=lambda a: a["nodes"]
                    )
                    curve(ax, cart, x, y, "CART", "#30343b", "o")
                    for cap, color, marker in zip(
                        plan["forest"]["max_leaf_nodes"], ["#2673b4", "#d3621b", "#158258"], "s^D"
                    ):
                        group = sorted(
                            [a for a in pts if a["study"] == "forest" and a["budget"] == cap],
                            key=lambda a: a["trees"],
                        )
                        require(len(group) == 3, "Missing forest prefix")
                        curve(ax, group, x, y, f"Forest · {cap} leaves per tree", color, marker, "--")
                    if y == "function_nmse":
                        ax.axhline(refs[AV], ls=":", color="#555555", label="Teacher")
                    if x == "nodes":
                        ax.set_xscale("log")
                    else:
                        ax.set_xscale("symlog", linthresh=1)
                    ax.set(title=f"{STYLES[f][0]} · {site}", xlabel=labels[x], ylabel=labels[y])
                    ax.grid(alpha=0.2)
            finish(fig, "absolute-forest-" + x.replace("_", "-") + "-" + y.replace("_", "-"))
    return figures


def diagnostics(raw, e):
    row = {
        k: e[k]
        for k in (
            "id",
            "dataset",
            "site",
            "objective",
            "teacher_seed",
            "seed",
            "output_type",
            "width",
            "k",
            "selected_step",
            "cutoff",
            "checkpoint",
            "encoder",
        )
    }
    q = e["quality"]
    if "original_id" in e:
        record = read_json(e["metrics_path"])
        q = record["metrics"]
        row.update(
            reused=True,
            dead=record["summary"]["training_dead"],
            flags=e["quality"]["flags"],
            stable=record["summary"]["stable"],
            selection=record["history"][record["selected"]]["selection"]["reason"],
        )
    else:
        row.update(
            reused=False,
            dead=q["training"]["dead"],
            flags=e["flags"],
            stable=e["stable"],
            selection=e["selection"],
            job=e["job"],
            gpu=e["gpu"],
        )
    for split in ("fit", "select"):
        a = q[split]
        row[split + "_l0"] = a["l0"]
        row[split + "_inactive"] = a["inactive"] if row["reused"] else round(a["split_inactive"] * e["width"])
        for k, v in (("lx", "reconstruction"), ("ly", "direct_teacher"), ("oa", "preserved_teacher")):
            value = (a[v]["nmse"] if a[v] else None) if row["reused"] else a[k]
            row[split + "_" + k] = value
            if split == "select" and value is not None:
                row["gap_" + k] = value - row["fit_" + k]
    return row


def report(raw, plan, entries, bundle):
    sealed = check_lock(raw)
    for e in entries:
        require(
            digest(study.model_location(raw, e) / "checked.json") == sealed["checks"][e["id"]],
            "Changed validation records",
        )
    rows = list(read_rows(raw, entries, True))
    ag = aggregate(rows)
    require(
        select(plan, [a for a in ag if a["split"] == "validation"]) == sealed["selections"],
        "Changed validation choices",
    )
    choices = sealed["selections"]
    diffs, avg = paired(rows)
    op, opavg = operating(choices, ag, rows)
    teachers = []
    seen = set()
    for e in entries:
        if e["teacher_sha256"] in seen:
            continue
        seen.add(e["teacher_sha256"])
        info, _ = source(raw, e)
        _, y, t = study.read_bank(read_json(folder(raw, e) / "test.json")["x"])
        teachers.append(
            {
                k: info[k]
                for k in ("dataset", "teacher_sha256", "teacher_seed", "readiness", "qualified", "threshold")
            }
            | treescores(y, t, info["scaler"])
        )
    refs = {
        d: mean(t["function_nmse" if d == AV else "accuracy"] for t in teachers if t["dataset"] == d)
        for d in (AV, RM)
    }
    costs = []
    for r in rows:
        if r["split"] != "test":
            continue
        d = 64 if r["dataset"] == AV else 27
        constant = r["nodes"] == r["trees"]
        costs.append(
            {
                k: r[k]
                for k in (
                    *KEY,
                    "id",
                    "options",
                    "comparisons_mean",
                    "comparisons_p95",
                    "nodes",
                    "model_bytes",
                    "leaf_parameters",
                )
            }
            | {
                "prefix_macs": d * 256 if r["site"] == "h1" and not constant else 0,
                "prefix_relu": 256 if r["site"] == "h1" and not constant else 0,
                "encoder_macs": (d if r["site"] == "x" else 256) * (r["width"] or 0) if not constant else 0,
            }
        )
    for name, records in {
        "metrics": rows,
        "aggregates": ag,
        "validation-selected": choices,
        "paired-deltas": diffs,
        "paired-aggregates": avg,
        "operating-deltas": op,
        "operating-aggregates": opavg,
        "teacher-quality": teachers,
        "dictionary-quality": [diagnostics(raw, e) for e in entries if e["objective"] != "raw"],
        "cost-estimates": costs,
        "profiles": [read_json(p) for p in raw.glob("profile-*.json")],
        "coverage": [{k: r[k] for k in (*KEY, "options", "n")} for r in ag],
    }.items():
        write_csv(bundle / (name + ".csv"), records)
    save_json(bundle / "source-manifest.json", entries)
    save_json(bundle / "validation-lock.json", sealed)
    figures = plots(bundle, plan, ag, refs)
    lines = [
        "# CART on absolute value and recursive majority",
        "",
        "Can a frozen dictionary reduce tree complexity at comparable output fidelity? These exploratory TEST splits were previously assessed. Each curve shows five replicas. Absolute value shares one teacher. Majority varies T2 teacher and dictionary together. Its teacher accuracy is a reference. Agreement measures class fidelity. Mechanistic faithfulness remains untested.",
        "",
        "Absolute JOINT regresses the continuous teacher vector. Probability versus logit supervision is inapplicable here. Majority JOINT regresses teacher probabilities at temperature one and JOINT_logits regresses final logits. All trees predict the full untransformed teacher output. Both sites use one encoder per learned method.",
        "",
        "Depth limits and leaf limits are independent sweeps. Forest markers correspond to 8, 32 and 128 trees at fixed per-tree leaf caps. Forest complexity sums across trees. Node-budget choices minimize mean validation teacher NMSE within each limit. Unreachable limits and fidelity thresholds remain in the operating table.",
        "",
        "The h1 prefix adds 256 ReLUs and 16,384 MACs for absolute value or 6,912 for majority before any dictionary encoding. A smaller tree alone does not establish a speedup.",
        "",
        "[Metrics](metrics.csv) · [Paired curves](paired-aggregates.csv) · [Per seed](paired-deltas.csv) · [Validation selections](validation-selected.csv) · [Operating differences](operating-aggregates.csv) · [Costs](cost-estimates.csv) · [Teachers](teacher-quality.csv) · [Dictionaries](dictionary-quality.csv)",
        "",
        f"[Earlier DNF and MNIST study](../../../{plan['previous']}/SUMMARY.md)",
        "",
    ]
    for name in figures:
        lines.extend([f"![{name}](figures/{name}.png)", f"[Vector PDF](figures/{name}.pdf)", ""])
    (bundle / "SUMMARY.md").write_text("\n".join(lines))


def treescores(y, t, scaler):
    from .vector_tree import scores

    return scores(y, y, t, scaler)


def status(raw):
    bundle = Path(read_json(raw / "manifest.json")["bundle"])
    m = read_json(bundle / "metadata.json")
    if m["status"] == "completed":
        return
    records = subprocess.check_output(
        [
            "sacct",
            "-X",
            "-nP",
            "-j",
            ",".join(map(str, m["slurm_job_ids"])),
            "-o",
            "JobID,Partition,State,ExitCode,Elapsed,NodeList,AllocTRES,End",
        ],
        env=dict(os.environ, TZ="UTC"),
        text=True,
    )
    (bundle / "slurm.txt").write_text(records)
    fits = [read_json(p) for p in raw.glob("fits/*/metrics.json")]
    m.update(
        slurm_records=records.splitlines(),
        gpu_type=sorted({e["gpu"] for e in fits}),
        checkpoint_paths=[e["checkpoint"] for e in fits],
        trials=[{k: e[k] for k in ("id", "job", "settings", "checkpoint", "teacher_seed")} for e in fits],
    )
    failures = [
        r
        for r in records.splitlines()
        if r.split("|")[2] not in ("PENDING", "RUNNING", "COMPLETED", "COMPLETING")
    ]
    save_json(bundle / "failures.json", failures)
    if failures or (bundle / "SUMMARY.md").exists():
        m["status"] = "incomplete"
    save_json(bundle / "metadata.json", m)
    index(bundle, m["status"], HEADING)
    print(m["status"], len(fits), failures)
