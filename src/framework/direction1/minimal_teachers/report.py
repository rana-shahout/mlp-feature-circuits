"""Reproduce the validation-only handoff and paired plots without opening TEST."""

import os, sys, subprocess
from statistics import mean, stdev
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import yaml
from .data import require, digest, read_json, save_json, split, ROOT, PLAN
from .learn import restore
from .search import passes, score, meets, cutoff
from ..cart.report import write_csv

STYLE = ROOT / ".agents/skills/research-figures/assets/research.mplstyle"
FILES = ["metrics.csv", "decoders.csv", "decisions.json", "SUMMARY.md", "curves.csv", "teacher_manifest.json"]
NAMES = {
    "or": "Signed DNF · OR",
    "exactly-one": "Signed clauses · Exactly one",
    "overlap-or": "Higher overlap · OR",
    "overlap-exactly-one": "Higher overlap · Exactly one",
    "mnist": "MNIST",
    "majority-t2": "Majority T2",
    "majority-t4": "Majority T4",
    "absolute": "Absolute value",
}


def export(fig, path):
    for ext in ["png", "pdf"]:
        fig.savefig(path.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def plots(folder, d, t, rows):
    reg = d == "absolute"
    scale = 1 if reg else 100
    metric = "Function NMSE ↓" if reg else "Accuracy (%) ↑"
    w = t["selected_width"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), layout="constrained")
    for i, ax in enumerate(axes):
        for label, points, col, marker in [
            ("Screen (2 seeds)", [(int(n), v, 0) for n, v in t["screen"].items()], "#6491af", "o"),
            (
                "Scratch (5 seeds)",
                [(int(n), r["mean"], r["sd"]) for n, r in t["confirmations"].items()],
                "#143456",
                "s",
            ),
            (
                "Deletion + refit (5 seeds)",
                [
                    (
                        r["parent_width"] - 1,
                        score(r["options"]["None"]),
                        stdev(m["measurements"]["width"]["score"] for m in r["options"]["None"]),
                    )
                    for r in t["compression"]
                ],
                "#b44718",
                "D",
            ),
        ]:
            points = sorted(p for p in points if not i or abs(p[0] - w) <= 3)
            if points:
                x, y, err = np.array(points).T
                ax.errorbar(
                    x,
                    y * scale,
                    yerr=err * scale if label != "Screen (2 seeds)" else None,
                    label=label,
                    fmt=marker,
                    color=col,
                    alpha=0.9,
                )
        ax.axhline(t["target"] * scale, color="#247441", ls="--", label="Target")
        ax.axvline(w, color=".45", ls=":")
        if reg:
            ax.set_yscale("log")
        if i:
            ax.set_xticks(range(max(0, w - 3), w + 4))
            ax.set_xlim(max(-0.5, w - 3.5), w + 3.5)
        else:
            ax.set_xscale("symlog", linthresh=2)
            ax.set_xticks(
                [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                labels=[0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                rotation=35,
            )
            ax.set_xlim(-0.2, 560)
            if not reg:
                ax.set_ylim(-1, 102)
        ax.set(
            xlabel="Common hidden width" if d == "majority-t4" else "Hidden width",
            ylabel=metric + (" (log)" if reg else ""),
            title="Local zoom" if i else "Screen · nonlinear width scale",
        )
    fig.suptitle(
        f"{NAMES[d]}   ·   Width validation   ·   w = {w}   ·   "
        + ("Qualified" if t["qualified"] else "Exploratory")
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=16)
    export(fig, folder / (d + "-width"))
    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for k, (route, col) in enumerate(
        zip(["ridge", "native", "reconstruction + teacher"], ["#143456", "#b44718", "#247441"])
    ):
        for i, m in enumerate(methods):
            vals = [r["score"] * scale for r in rows if r["method"] == m and r["route"] == route]
            if vals:
                ax.scatter(vals, [i + (k - 1) * 0.24], s=100, color=col)
            else:
                ax.text(
                    0.012,
                    i + (k - 1) * 0.24,
                    "N/A",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=col,
                    fontsize=14,
                )
        ax.scatter([], [], color=col, label=route)
    if reg:
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, 102)
    ax.set_yticks(range(len(methods)), [m.upper().replace("JOINT_LOGITS", "JOINT_logits") for m in methods])
    ax.invert_yaxis()
    ax.set(
        xlabel=metric + (" (log)" if reg else ""), title=NAMES[d] + "   ·   Input x   ·   SELECT, one seed"
    )
    fig.legend(loc="outside lower center", ncol=3)
    export(fig, folder / (d + "-decoder"))


def recount(t, cfg, n):
    """Recount ties without inventing training runs or changing a pruning parent."""
    reg = t["task"] == "absolute"

    def threshold(gap):
        return (
            t["target"]
            if reg
            else cutoff(t["reference_mean"], cfg["tasks"][t["task"]][-1], gap, n, len(cfg["seeds"]["screen"]))
        )

    t["target"] = threshold(cfg["gap"])

    def count(models):
        return passes(models, t["target"], reg)

    for group in [t["wide"], t["selected"], *t["confirmations"].values(), t["imperfect"]]:
        if group:
            group["passes"] = count(group["models"])
    for step in t["compression"]:
        step["passes"] = {k: count(g) for k, g in step["options"].items()}
    t["recorded_screen_start"] = t["screen_start"]
    t["screen_start"] = min(
        (int(w) for w, v in t["screen"].items() if meets(v, t["target"], reg)), default=None
    )
    t["smallest_observed_scratch"] = min(
        (int(w) for w, v in t["confirmations"].items() if v["passes"] >= cfg["reliable"]), default=None
    )
    require(
        t["qualified"] == (t["wide_floor_pass"] and t["selected"]["passes"] >= cfg["reliable"]),
        "Qualification changed",
    )
    for gap, v in t["sensitivity"].items():
        value = threshold(float(gap))
        v.update(
            target=value,
            selected_passes=passes(t["selected"]["models"], value, reg),
            eligible=sorted(
                int(k)
                for k, g in t["confirmations"].items()
                if passes(g["models"], value, reg) >= cfg["reliable"]
            ),
        )
    t["development_pass"] = meets(t["development"]["measurements"]["width"]["score"], t["target"], reg)


def report(raw, bundle):
    cfg = yaml.safe_load(PLAN.read_text())
    reg = read_json(raw / "manifest.json")
    require(digest(PLAN) == reg["config_sha256"] == digest(raw / "config.yaml"), "protocol")
    report_id = raw.name
    if "source_run" in reg:
        raw = raw.parent / reg["source_run"]
        require(
            digest(raw / "teacher_manifest.json") == reg["source_sha256"]
            and read_json(raw / "manifest.json")["git_commit"] == reg["training_commit"],
            "Source lineage",
        )
    require(digest(raw / "data.json") == read_json(raw / "seal.json")["data"], "split manifest")
    data = read_json(raw / "data.json")
    manifest = dict(
        schema="minimal-teachers-v1.1",
        run_id=report_id,
        source_run=raw.name,
        training_commit=reg.get("training_commit", reg["git_commit"]),
        git_commit=reg["git_commit"],
        snapshot=reg["snapshot"],
        config_sha256=digest(PLAN),
        tasks=cfg["tasks"],
        data=data,
        seeds=cfg["seeds"],
        audit_recipe=cfg["audit"],
        paired=[["or", "exactly-one"], ["overlap-or", "overlap-exactly-one"]],
        labels={
            "or": "count >= 1",
            "exactly-one": "count == 1",
            "majority": "three successive contiguous majority-of-three reductions",
            "absolute": "elementwise abs",
            "mnist": "official class",
        },
        cohorts={},
        dictionaries={},
    )
    figures = bundle / "figures"
    figures.mkdir(exist_ok=True)
    rows = []
    audits = []
    curves = []
    lines = [
        "# Minimal teachers · validation only",
        "",
        "How narrow can a biased ReLU network be at fixed depth? Width zero is affine. The dotted line marks the retained width. Qualification requires four of five fresh seeds and a passing wide reference. Exploratory rows retain the reference when the floor fails. Untested widths remain open. These boundaries apply to this optimizer and search budget.",
        "",
        "Each point represents a measured width. Error bars show sample SD over five paired teacher seeds. Screen means use two other seeds. Empty positions are untested. The target uses the stronger development reference minus 0.5 percentage points with a task floor, or 0.001 NMSE against |x| using FIT variance. T4 width changes three layers.",
        "",
        "Teacher fitting, tuning, width validation, dictionary FIT, SELECT and student validation have separate roles. MNIST shares TRAIN and FIT, with pixel groups kept together. Its official test set has historical exposure. All TEST and held-out challenge data remain sealed.",
        "",
        "The decoder audit uses one separate development teacher and dictionary seed on SELECT. TC predicts teacher outputs. JOINT predicts probabilities and JOINT_logits predicts logits alongside reconstruction. Continuous JOINT has one vector target. OA uses the intact teacher on reconstruction. Reconstruction retains the teacher. N/A means the route is unavailable.",
        "",
        "The OR hinge construction uses 12 units. On oracle clause bits the two-hinge count control solves exactly-one. On every balanced quartet the two class diagonals intersect, so affine accuracy is at most 75%. The signed absolute-value construction uses 128 units. These are separate analytical controls.",
    ]
    for group, info in data["formulas"].items():
        a = data["splits"][group]
        lines += [
            "",
            f"{group} has {info['relevant']} relevant bits, {len(info['shared'])} shared pairs, {len(info['incompatible'])} incompatible pairs and {len(a['CHALLENGE_VAL']['pairs'])} quartet pairs. TRAIN counts for zero, one and multiple active clauses are {a['TRAIN']['zero_one_multiple']}.",
        ]
    lines += [
        "",
        "All-zero regression rows by role "
        + str({k: v["zero_rows"] for k, v in data["splits"]["absolute"].items()})
        + ".",
    ]
    if "source_run" in reg:
        lines.extend(
            [
                "",
                f"Recount of training run {raw.name} at {reg['training_commit']}. Classification cutoff ties count as passes. Original search paths and checkpoints are unchanged. The lowest passing scratch width observed anywhere can differ from the local starting width for compression.",
            ]
        )
    lines.extend(
        [
            "",
            "The width zoom shows sample SD even above 100%. The full view clips bars outside −1 to 102%. On log axes a nonpositive lower endpoint is outside the display. The decoder audit measures one development seed, which may itself miss the threshold. See [activity and error by route](decoders.csv).",
        ]
    )
    for d in cfg["tasks"]:
        root = raw / d
        t = read_json(root / "lock.json")
        recount(t, cfg, data["splits"][cfg["tasks"][d][0]]["WIDTH"]["rows"])
        audit = read_json(root / "audit.json")
        require(t["task"] == d and audit["teacher"] == t["development"]["sha256"], "teacher binding")
        for role in ("TRAIN", "TUNE", "WIDTH", "FIT", "SELECT", "STUDENT_VAL"):
            split(manifest, d, role)
        if d in ("or", "exactly-one", "overlap-or", "overlap-exactly-one"):
            split(manifest, d, "CHALLENGE_VAL")
        trial = {}
        require(
            set(audit["artifacts"])
            == set(cfg["audit"]["methods"]) - ({"joint_logits"} if d == "absolute" else set()),
            "audit scope",
        )
        require(set(cfg["widths"]) <= set(map(int, t["screen"])), "screen scope")
        require(len(audit["rows"]) == (10 if d == "absolute" else 13), "routes")
        for path in (root / "lock.json", root / "audit.json"):
            receipt = read_json(
                raw
                / (
                    ("train-" if path.name == "lock.json" else "audit-")
                    + str(list(cfg["tasks"]).index(d))
                    + ".json"
                )
            )
            require(digest(path) == receipt["result_hash"], "changed decision")
        for f in sorted(root.glob("*.json")):
            if f.name in ("lock.json", "audit.json"):
                continue
            r = read_json(f)
            identity = r["identity"]
            require(
                identity["task"] == d
                and identity["source"] == digest(raw / "data.json")
                and identity["config"] == digest(PLAN),
                "stale",
            )
            restore(r)
            trial[r["sha256"]] = r
            rows.append(
                identity
                | {
                    k: r[k]
                    for k in [
                        "architecture",
                        "params",
                        "neurons",
                        "macs",
                        "epochs",
                        "best_epoch",
                        "early_stop",
                        "converged",
                        "gap",
                        "job",
                        "gpu",
                        "seconds",
                        "path",
                        "sha256",
                    ]
                }
                | {role + "_" + k: v for role, m in r["measurements"].items() for k, v in m.items()}
            )
            curves.extend(dict(trial=f.name, task=d, **h) for h in r["history"])
        for r in trial.values():
            if r["identity"]["parent"]:
                require(r["identity"]["parent"] in trial, "Missing pruning parent")
        for cohort in [t["selected"], t["wide"], *t["confirmations"].values()]:
            models = cohort["models"]
            require(
                [r["identity"]["seed"] for r in models] == cfg["seeds"]["paired"]
                and cohort["passes"] == passes(models, t["target"], d == "absolute")
                and score(models) == cohort["mean"],
                "paired selection",
            )
            for m in models:
                require(all(trial[m["sha256"]][k] == v for k, v in m.items()), "changed selection")
        require(t["development"]["identity"]["seed"] == cfg["seeds"]["development"], "development seed")
        for m in audit["artifacts"].values():
            for prefix in ("", "ridge_"):
                if prefix + "path" in m:
                    require(digest(m[prefix + "path"]) == m[prefix + "sha256"], "decoder hash")
        manifest["cohorts"][d] = t
        manifest["dictionaries"][d] = audit["artifacts"]
        audits.extend(audit["rows"])
        w = t["selected_width"]
        a = t["selected"]
        p = t["confirmations"].get(str(w - 1))
        with plt.style.context(str(STYLE)):
            plots(figures, d, t, audit["rows"])
        lines += [
            "",
            "## " + NAMES[d],
            "",
            f"Development teacher meets target {t['development_pass']}. Wide development mean {t['reference_mean']:.6g} at {t['reference_width']}. Target {t['target']:.6g}. Constant TRAIN score {t['constant']:.5g}. Qualification {t['qualified']}. Local scratch crossing resolved {t['scratch_resolved']}. Compression cap reached {t['compression_capped']}. Nonmonotone intervals {t['nonmonotonic']}.",
            "",
            "| Cohort | Hidden widths | Neurons | Params | MACs | Natural mean ± SD | Pass / 5 | Quartet mean ± SD |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]

        def row(label, g):
            m = g[0]

            def stats(role):
                values = [u["measurements"][role]["score"] for u in g]
                return f"{mean(values):.6g} ± {stdev(values):.3g}"

            lines.append(
                f"| {label} | {m['architecture'][1:-1]} | {m['neurons']} | {m['params']} | {m['macs']} | {stats('width')} | {passes(g,t['target'],d=='absolute')} | {stats('challenge') if 'challenge' in m['measurements'] else 'N/A'} |"
            )

        row("Wide", t["wide"]["models"])
        if t["smallest_observed_scratch"] is not None:
            row(
                "Smallest observed reliable scratch",
                t["confirmations"][str(t["smallest_observed_scratch"])]["models"],
            )
        row("Compression starting point", t["confirmations"][str(t["scratch_width"])]["models"])
        row("Retained " + t["route"], a["models"])
        if p:
            row("Scratch predecessor", p["models"])
        for step in t["compression"]:
            for layer, g in step["options"].items():
                row(
                    "Refit from "
                    + str(step["parent_width"])
                    + " · "
                    + ("all layers" if layer == "None" else "layer " + str(int(layer) + 1)),
                    g,
                )
        wide_group = t["wide"]["models"]
        train = score(wide_group, "train")
        natural = score(wide_group)
        lines.extend(
            [
                "",
                f"Wide confirmation mean on TRAIN {train:.6g} and WIDTH {natural:.6g}. The convergence check passed for {sum(r['converged'] for r in wide_group)}/5 teachers.",
            ]
        )
        if not t["wide_floor_pass"]:
            lines.extend(
                [
                    "",
                    "Primary floor unmet. Wide development convergence flags by learning rate and width "
                    + str(t["wide_convergence"])
                    + ". Check the training gap and tuning trajectory before attributing failure to width.",
                ]
            )
        if d == "mnist" and not t["imperfect"]:
            lines.extend(["", "No converged smaller cohort."])
        if t["imperfect"]:
            lines.append(
                f"Lower MNIST width {t['imperfect']['width']} has validation gap {100*t['imperfect']['gap']:.3g} points. Band match {t['imperfect']['matched']}."
            )
        lines += ["", "| Gap | Target | Retained passes | Reliable scratch widths |", "|---|---|---|---|"]
        for gap, v in t["sensitivity"].items():
            lines.append(f"| {gap} | {v['target']:.6g} | {v['selected_passes']} | {v['eligible']} |")
        lines += [
            "",
            "Linear routes meeting the working task target on SELECT only "
            + str([r["method"] + " " + r["route"] for r in audit["rows"] if r["linear_solved"]])
            + ".",
        ]
        for name in ["width", "decoder"]:
            stem = d + "-" + name
            lines += ["", f"![{stem}](figures/{stem}.png)", "", f"[Vector PDF](figures/{stem}.pdf)"]
    write_csv(bundle / "metrics.csv", rows)
    write_csv(bundle / "decoders.csv", audits)
    write_csv(bundle / "curves.csv", curves)
    save_json(bundle / "decisions.json", manifest["cohorts"])
    save_json(bundle / "teacher_manifest.json", manifest)
    (bundle / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def review(bundle, raw):
    root = Path(os.environ["MLP_RUNS"]) / "direction1"
    sys.path.append(str(next(root.glob("cart-joint-final-v1/*/review-tools"))))
    import pymupdf
    from PIL import Image, ImageChops, ImageStat

    renderer = next(root.glob("decoder-check-v1/*/renderer")).read_text().splitlines()
    subprocess.run([*renderer, bundle / "SUMMARY.md", raw / "preview.html"], check=True)
    require((raw / "preview.html").read_text().count("<img ") == 16, "Markdown")
    for pdf in (bundle / "figures").glob("*.pdf"):
        with pymupdf.open(pdf) as doc, Image.open(pdf.with_suffix(".png")) as im:
            page = doc[0]
            require(
                len(doc) == 1
                and all(
                    0 <= x[0] < x[2] <= page.rect.width and 0 <= x[1] < x[3] <= page.rect.height
                    for x in page.get_text("words")
                ),
                "margins",
            )
            pix = page.get_pixmap()
            a = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            require(
                max(ImageStat.Stat(ImageChops.difference(a, im.convert("RGB").resize(a.size))).mean) < 14,
                "PDF mismatch",
            )
            a.save(raw / pdf.with_suffix(".png").name)
