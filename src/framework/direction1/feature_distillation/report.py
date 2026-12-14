"""Rebuild all published values from validation-locked per-replica records."""

from collections import defaultdict
from statistics import mean, stdev, median
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from ..artifacts import read_json, save_json, digest
from ..cart.report import write_csv
from ..cart.site_sources import require
from ..cart.batchtopk_sources import verified_file
from . import sources as S, students as G, core as C

names = dict(
    raw="RAW",
    sae="SAE",
    tc="TC",
    joint_probs="JOINT",
    joint_logits="JOINT_logits",
    oa="OA",
    random="Random",
)
colors = dict(zip(names, ["#252525", "#1976ba", "#c95a00", "#76349b", "#cb2063", "#168545", "#747b8f"]))
plots = [
    ("accuracy-g", "accuracy", "g_params"),
    ("nmse-g", "nmse", "g_params"),
    ("nmse-total", "nmse", "total_macs"),
]


def draw(rows, cfg, dest):
    dest.mkdir(exist_ok=True)
    for stem, metric, cost in plots:
        fig, axes = plt.subplots(3, 2, figsize=(15, 13))
        for ax, (d, s) in zip(axes.flat, G.panels(cfg)):
            panel = [a for a in rows if a["dataset"] == d and a["site"] == s and a["split"] == "test"]
            scale = 100 if metric == "accuracy" else 1
            ax.set_xscale("log")
            if metric == "nmse":
                ax.set_yscale("log")
                ax.set_ylim(bottom=1e-6, top=max(2, max(a.get("nmse", 0) * 2 for a in panel)))
            ref = panel[0]["teacher"] * 100 if metric == "accuracy" else 1e-6
            ax.axhline(ref, ls=":", color="black", lw=1.4)
            for a in panel:
                if (
                    metric not in a
                    or a["route"] == "teacher"
                    or (a["route"] == "suffix" and a["method"] != "raw")
                ):
                    continue
                y = a[metric] * scale
                err = a[metric + "_sd"] * scale
                if metric == "nmse":
                    y = max(y, 1e-6)
                    err = [[min(y - 1e-6, err)], [err]]
                m = {"native": "*", "suffix": "P", "reconstruction": "X"}.get(a["route"]) or "os^D"[
                    len(a["shape"])
                ]
                color = colors[a["method"]]
                ax.errorbar(
                    a[cost],
                    y,
                    yerr=err,
                    marker=m,
                    ms=7 if a["route"] == "student" else 9,
                    mfc="none" if a["route"] == "student" else color,
                    color=color,
                    alpha=0.8,
                    elinewidth=0.8,
                    capsize=2,
                    ls="none",
                )
            ax.grid(True, alpha=0.15)
            ax.set_title(f"{d}   ·   {s}")
            ax.set_xlabel(
                "G parameters (diagnostics include retained head)"
                if cost == "g_params"
                else "Total dense MACs per example"
            )
            ax.set_ylabel("Task accuracy (%)" if metric == "accuracy" else "Teacher logit NMSE")
        fig.legend(
            handles=[Line2D([], [], color=c, label=names[f], lw=4) for f, c in colors.items()],
            loc="upper center",
            ncol=7,
            frameon=False,
        )
        fig.legend(
            handles=[
                Line2D([], [], color="#333333", marker=m, ls="none", label=k)
                for m, k in zip(
                    "os^D*PX",
                    ["Affine", "1 hidden", "2 hidden", "3 hidden", "Native", "Suffix", "Reconstruction"],
                )
            ]
            + [Line2D([], [], color="k", ls=":", label="Teacher")],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.977),
            ncol=8,
            frameon=False,
        )
        fig.text(
            0.5,
            0.012,
            "TEST mean ± sample SD, five paired replicas. Random has a smaller search budget."
            + (
                " Values ≤ 10⁻⁶ shown at the floor. Native probability heads omitted."
                if metric == "nmse"
                else ""
            ),
            ha="center",
        )
        fig.tight_layout(rect=(0, 0.027, 1, 0.945))
        for ext in ("png", "pdf"):
            fig.savefig(dest / (stem + "." + ext), dpi=300)
        plt.close(fig)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "site", "method", "split", "route")) + (str(row["shape"]),)
        groups[key].append(row)
    for values in groups.values():
        require(sorted(a["replica"] for a in values) == [1, 2, 3, 4, 5], "missing replica")
        a = {
            k: v
            for k, v in values[0].items()
            if k
            not in (
                "replica",
                "student",
                "teacher_seed",
                "dictionary_seed",
                "curve",
                "path",
                "sha256",
                "ridge",
                "epoch",
                "steps",
                "V",
            )
        }
        for k in ("accuracy", "drop", "drop_pp", "teacher", "agreement", "nmse"):
            if k in a:
                data = [r[k] for r in values]
                a[k] = mean(data)
                a[k + "_sd"] = stdev(data)
        yield a | dict(n=5)


def report(raw, cfg, b):
    seal = S.check_seal(raw)
    short = read_json(verified_file(raw / "shortlist.json", seal["shortlist"]))
    rows = []
    times = []
    dev = []
    provenance = []
    ridge = []
    for cell in G.cells(cfg, True) + G.cells(cfg):
        d, s, f, i = cell
        folder = S.cellpath(raw, cell)
        verified_file(
            folder / "fits.json", seal["files"][folder.name] if i else short["development"][G.name(cell)]
        )
        a = read_json(folder / "fits.json")
        verified_file(folder / "cache.json", a["cache"])
        ridge.extend(a["ridge_trials"])
        provenance.append(
            dict(
                cache=read_json(folder / "cache.json"),
                source=read_json(S.bankdir(raw, d, i) / "source.json"),
                fit_job=a["job"],
                seconds=a["seconds"],
            )
        )
        if not i:
            dev.extend(a["records"])
            continue
        t = read_json(folder / "test-results.json")
        require(
            t["lock"] == digest(raw / "seal.json") and t["test"] == digest(folder / "test-cache.json"),
            "stale TEST",
        )
        provenance[-1].update(
            test=read_json(folder / "test-cache.json"),
            test_source=read_json(S.bankdir(raw, d, i) / "test.json"),
        )
        require(
            {r["sha256"] for r in a["records"] if r["route"] == "student"}
            == {r["sha256"] for r in t["rows"] if r["route"] == "student"},
            "changed TEST model",
        )
        for row in a["records"] + t["rows"]:
            require(
                (row["dataset"], row["site"], row["method"], row["replica"]) == cell
                and row["student"] == cfg["students"][i]
                and row["teacher_seed"] == S.seeds(cfg, d, i)[0],
                "unpaired",
            )
            rows.append(row)
        times.extend(t["timing"])
    ag = list(aggregate(rows))
    idx = {
        (G.name((a["dataset"], a["site"], a["method"])), a["route"], str(a["shape"]), a["split"]): a
        for a in ag
    }
    final = []
    lines = [
        "# Can a frozen dictionary simplify the remaining MLP?",
        "",
        "Exploratory repeated TEST evaluation. A single development repair floors each input RMS at pooled FIT RMS for all nonlinear students to limit amplification of rare coordinates. Points are independently trained shortlists chosen on development data. Reported winners use validation only. No TEST envelope. Each mean and sample SD uses five paired runs. DNF and MNIST share one teacher each. Repeated deterministic RAW affine controls are dependent. Majority varies T4 teachers as well as dictionary and student seeds. DNF reuses SELECT for validation.",
        "",
        "Behavior requires mean accuracy within 0.5 percentage points of the teacher or better and agreement ≥ 99%. Logit preservation additionally requires normalized squared error ≤ 0.01. Smallest refers to student parameters found within the finite search. Robust and minimum total MAC choices appear in [all choices](smallest.csv).",
        "",
        "G reads only the deployed codes or RAW site. TC and JOINT_logits predict final logits. JOINT predicts probabilities directly. Every fresh G targets full logits. Reconstruction retains the teacher suffix. OA is secondary. Random uses a smaller search. Costs are dense and include the prefix at h1. Latency is single-thread FP32 CPU time with warmup and 51 repetitions on qualified routes only.",
    ]
    for stem, _, _ in plots:
        lines += ["", f"![{stem}](figures/{stem}.png) · [PDF](figures/{stem}.pdf)"]
    for d, s in G.panels(cfg):
        lines += [
            "",
            f"## {d} · {s}",
            "",
            "| Method | Target | G widths | G / total parameters | G / total MACs | TEST accuracy % ± SD | Drop pp | Agreement % | NMSE | Pass n |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for f in names:
            key = G.name((d, s, f))
            for target in ("behavior", "logit"):
                for rule in ("smallest", "robust", "total"):
                    pick = seal["winners"][key].get(target + "_" + rule)
                    row = dict(dataset=d, site=s, method=f, target=target, rule=rule, met=bool(pick))
                    if pick:
                        shape = str(pick["shape"])
                        a = idx[key, "student", shape, "test"]
                        fit = idx[key, "student", shape, "fit"]
                        val = idx[key, "student", shape, "validation"]
                        row.update(
                            a,
                            passed=pick["count"],
                            worst_nmse=pick["worst_nmse"],
                            worst_drop=pick["worst_drop"],
                            worst_agreement=pick["worst_agreement"],
                            val_nmse=val["nmse"],
                            val_accuracy=val["accuracy"],
                            val_agreement=val["agreement"],
                            nmse_gap=val["nmse"] - fit["nmse"],
                            accuracy_gap=fit["accuracy"] - val["accuracy"],
                        )
                        for batch in (1, 256):
                            qualified = [
                                x
                                for x in times
                                if G.name(x["cell"]) == key
                                and str(x["shape"]) == shape
                                and x["qualified"]
                                and x["batch"] == batch
                            ]
                            row[f"qualified_{batch}"] = len(qualified)
                            for route in ("g", "online", "teacher"):
                                row[f"{route}_{batch}_us"] = (
                                    median(x[route]["us"] for x in qualified) if qualified else None
                                )
                    final.append(row)
                    if rule == "smallest":
                        lines.append(
                            f"| {names[f]} | {target} | "
                            + (
                                f"{shape} | {a['g_params']} / {a['total_params']} | {a['g_macs']} / {a['total_macs']} | {100 * a['accuracy']:.3f} ± {100 * a['accuracy_sd']:.3f} | {a['drop_pp']:.3f} | {100 * a['agreement']:.3f} | {a['nmse']:.4g} | {pick['count']} |"
                                if pick
                                else "unmet | — | — | — | — | — | — | — |"
                            )
                        )
        teacher = idx[G.name((d, s, "raw")), "teacher", "None", "test"]
        lines += [
            "",
            f"Teacher accuracy {teacher['accuracy'] * 100:.3f}%, {teacher['total_params']} parameters, {teacher['total_macs']} MACs.",
        ]
        for target in ("behavior", "logit"):
            choices = [
                a
                for a in final
                if a["dataset"] == d
                and a["site"] == s
                and a["target"] == target
                and a["rule"] == "smallest"
                and a["met"]
                and a["method"] not in ("raw", "random")
            ]
            if choices:
                best = min(choices, key=C.rank)
                lines.append(
                    f"- {target} · {names[best['method']]} {best['shape']} uses {best['g_params']} G parameters and {best['total_macs'] / teacher['total_macs']:.3f}× teacher MACs in total."
                )
    lines += [
        "",
        "## Interpretation",
        "",
        "An affine pass supports linear readout. A nonlinear pass after affine failure suggests a benefit from added computation. Persistent FIT errors warrant optimization and capacity checks. Held-out gaps can indicate poor generalization. A finite failure cannot establish information loss. Class agreement measures output fidelity only. Compare full timing separately, especially where the encoder alone exceeds teacher cost. See [timings](latency.csv), [aggregates](aggregates.csv), [matched controls](budgets.csv) and [per-replica metrics](metrics.csv).",
    ]
    for name, values in [
        ("metrics", rows),
        ("aggregates", ag),
        ("latency", times),
        ("smallest", final),
        ("development", dev),
        ("ridge", ridge),
        ("budgets", short["budgets"]),
    ]:
        write_csv(b / (name + ".csv"), values)
    save_json(b / "source-manifest.json", provenance)
    for key in ("seal.json", "choices.json", "shortlist.json"):
        shutil.copyfile(raw / key, b / key)
    draw(ag, cfg, b / "figures")
    (b / "SUMMARY.md").write_text("\n".join(lines) + "\n")
