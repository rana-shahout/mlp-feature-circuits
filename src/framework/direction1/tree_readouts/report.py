"""Rebuild all tables and figures from per-replica sealed records."""

from collections import defaultdict
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..artifacts import save_json, read_json, digest
from ..cart.report import write_csv
from ..cart.site_sources import require
from ..cart.batchtopk_study import verified_file, identity
from ...absolute_value.report import export
from . import run as R, models as M
from .sources import T4, check_pair

FILES = (
    "metrics.csv",
    "aggregates.csv",
    "history.csv",
    "history-aggregates.csv",
    "source-manifest.json",
    "choices.json",
    "thresholds.csv",
    "references.csv",
    "reference-aggregates.csv",
    "development.csv",
    "controls.json",
    "SUMMARY.md",
    "paired.csv",
    "trials.json",
)
TITLES = {
    "dnf": "DNF",
    "mnist": "MNIST",
    "absolute-value": "Absolute value",
    "recursive-majority": "Majority T2",
    "majority-t4": "Majority T4",
}
STYLE = {
    "ridge": ("Ridge", "#184e77"),
    "cart": ("CART", "#cb5b20"),
    "forest": ("Random forest", "#008270"),
    "extra": ("Extra Trees", "#764398"),
    "coordinate": ("Coordinate", "#ab2948"),
}
FIELDS = "mse nmse function_mse function_nmse accuracy agreement balanced_accuracy centered_nmse centered_mse probability_nmse nodes depth leaves leaf_parameters comparisons_mean comparisons_p95 array_bytes model_bytes prefix_bytes encoder_bytes complete_bytes prefix_macs e_macs readout_macs shift_share".split()
FIELDS += [
    f"{k}_{b}"
    for b in (1, 256)
    for k in ("teacher_us", "prefix_us", "encoder_us", "readout_us", "complete_us")
]


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["config"], r["split"]].append(r)
    out = []
    for (k, s), g in groups.items():
        require(sorted(r["replica"] for r in g) == list(range(5)), "incomplete group")
        a = {
            name: g[0][name]
            for name in (
                "dataset",
                "site",
                "representation",
                "family",
                "config",
                "options",
                "target",
                "selected",
                "control",
                "split",
                "budget",
            )
            if name in g[0]
        }
        for field in FIELDS:
            vals = [r.get(field) for r in g]
            if None not in vals:
                a[field] = mean(vals)
                a[field + "_sd"] = stdev(vals)
        a["qualified_count"] = sum(r["qualified"] for r in g)
        out.append(a)
    return out


def annotate(rows, choices):
    fit = {(r["config"], r["replica"]): r for r in rows if r["split"] == "fit"}
    for r in rows:
        for k in ("nmse", "accuracy", "agreement", "function_nmse"):
            if k in r:
                r[k + "_minus_fit"] = r[k] - fit[r["config"], r["replica"]][k]
        r["selected"] = ",".join(k for k, v in choices.get(r["family"], {}).items() if v == r["config"])


FIELDS.extend(k + "_minus_fit" for k in ("nmse", "accuracy", "agreement", "function_nmse"))


def retrieve(raw, cfg, j, cell):
    d, s, f = cell
    label = dict(dataset=d, site=s, representation=f)
    seal = read_json(raw / f"choices-{j}.json")
    require(seal == R.selection(raw, cfg, j), "modified selection")
    screen = read_json(raw / f"screen-{j}.json")
    dev = screen["development"]
    require(
        len(dev) == 2 * len(R.candidates(cfg))
        and screen["finalists"]
        == [k for family in cfg["grid"] for k in M.finalists([r for r in dev if r["family"] == family])],
        "screen drift",
    )
    records, hist, refs, manifest, trials = [], [], [], [], []
    for i in range(5):
        root = R.folder(raw, j, i)
        src = R.source(raw, j, i)
        e = src["entry"]
        check_pair(cfg, cell, i, e)
        ev = read_json(root / "evaluated.json")
        require(
            ev["seal"] == identity(seal)
            and (d not in ("recursive-majority", T4) or src["qualified"] == (src["teacher_val"] >= 0.98)),
            "evaluation seal",
        )
        meta = label | dict(
            replica=i,
            qualified=src["qualified"],
            teacher_val=src["teacher_val"],
            teacher_sha256=src["teacher_sha256"],
            dictionary_seed=e["seed"],
            tree_seed=e["tree_seed"],
            teacher_seed=e.get("teacher_seed", 2043),
            shift_share=src["scale"].get("shift_share"),
        )
        manifest.append(
            meta
            | dict(
                source=str(root / "source.json"),
                sha256=identity(src),
                entry=e,
                teacher_path=src["teacher_path"],
                scale=src["scale"],
                banks=src["banks"],
                test=ev["test_source"],
                origin=src.get("origin"),
                historical_choice=src.get("historical_choice"),
                evaluation=digest(root / "evaluated.json"),
            )
        )
        if j < 46:
            history = read_json(verified_file(root / "history.json", src["history"]))
            hist.extend(meta | r for r in history)
        ref = src["reference"] + (ev["test_source"]["reference"] if j >= 46 else [])
        for r in ref:
            if r["split"] != "select" and r["route"] != "cart":
                refs.append(r | meta | dict(family=r["route"], config=r["route"], target=r["target_space"]))
        target = "continuous_vector" if d == "absolute-value" else "logits"
        for role, row in ev["constant"].items():
            refs.append(meta | row | dict(family="constant", config="constant", split=role, target=target))
        validation = read_json(root / "validation.json")
        expected = set(screen["finalists"])
        if d != "absolute-value":
            expected.update(
                identity([family, R.candidates(cfg)[k][1]])
                for family in R.DIAG
                for k in seal["choices"]["cart"].values()
            )
        for role in R.S.ROLES:
            actual = [r["config"] for r in validation + ev["rows"] if r["split"] == role]
            require(set(actual) == expected and len(actual) == len(expected), "partial grid")
        for r in validation + ev["rows"]:
            rec = r["checkpoint"]
            mode = r["family"]
            if r["split"] == "test":
                verified_file(rec["path"], rec["sha256"])
                trials.append(meta | rec | dict(config=r["config"], test_job=ev["job"]))
            extra = dict(
                target=mode if mode in R.DIAG else target,
                cpu=ev["cpu"],
                host=ev["host"],
                complete_bytes=ev["size"]["prefix_bytes"] + ev["size"]["encoder_bytes"] + r["array_bytes"],
            )
            for b, t in ev["timing"].get(r["config"], {}).items():
                extra.update({k + "_" + b: v for k, v in t.items()})
                if not t["qualified"]:
                    extra["complete_us_" + b] = None
            records.append(meta | ev["size"] | r | extra)
    annotate(records, seal["choices"])
    if hist:
        seal["archive"] = {
            family: M.choose([r for r in hist if r["family"] == family], 5)
            for family in sorted(set(r["family"] for r in hist))
        }
        seal["archive_all"] = M.choose(hist, 5)
        annotate(hist, seal["archive"])
    seal["all"] = M.choose([r for r in records if r["family"] in STYLE], 5)
    return records, hist, refs, manifest, trials, label | seal, [label | r for r in dev]


def plots(bundle, cfg, ag):
    folder = bundle / "figures"
    folder.mkdir(exist_ok=True)
    for d, title in TITLES.items():
        av = d == "absolute-value"
        fig, axes = plt.subplots(4, 2, figsize=(11, 13), layout="constrained")
        fig.suptitle(title + "   ·   Validation-selected readouts", fontsize=16)
        for col, s in enumerate(cfg["sites"]):
            ax = axes[:, col]
            rows = [
                r
                for r in ag
                if r["dataset"] == d
                and r["site"] == s
                and r["family"] in STYLE
                and r["split"] == "test"
                and "nmse" in r["selected"]
            ]
            require(len(rows) == 5 * len(cfg["inventory"][d]), "panel coverage")
            for a in ax:
                a.grid(alpha=0.18)
                a.spines[["top", "right"]].set_visible(False)
            ax[0].set_title(s + "   ·   " + ("retains first layer" if col else "no retained prefix"))
            ax[0].set(
                xscale="log",
                xlabel="Readout arrays (bytes)",
                ylabel="Function NMSE" if av else "Task accuracy",
            )
            ax[1].set_xscale("symlog", linthresh=1)
            ax[1].set(xlabel="Total nodes (ridge at zero)", ylabel="Teacher output NMSE", yscale="log")
            ax[2].set(xlabel="FIT NMSE", ylabel="Validation NMSE")
            ax[3].set(
                yscale="log", xlabel="Representation", ylabel="Complete CPU latency (µs / batch of 256)"
            )
            ax[3].set_xticks(
                range(len(cfg["inventory"][d])),
                [
                    f.replace("joint_probs", "joint").replace("joint_vector", "joint")
                    for f in cfg["inventory"][d]
                ],
                rotation=15,
            )
            for r in rows:
                color = STYLE[r["family"]][1]
                idx = cfg["inventory"][d].index(r["representation"])
                marker = "os^DPX"[idx]

                def point(a, x, y, sd):
                    a.errorbar(
                        x,
                        max(y, 1e-12) if a.get_yscale() == "log" else y,
                        yerr=sd,
                        color=color,
                        marker=marker,
                        ms=5,
                        alpha=0.8,
                        lw=0.8,
                        capsize=2,
                    )

                task = "function_nmse" if av else "accuracy"
                point(ax[0], r["array_bytes"], r[task], r[task + "_sd"])
                point(ax[1], r["nodes"], r["nmse"], r["nmse_sd"])
                fit, val = [
                    next(
                        q
                        for q in ag
                        if all(q[k] == r[k] for k in ("dataset", "site", "representation", "config"))
                        and q["split"] == sp
                    )
                    for sp in ("fit", "validation")
                ]
                point(ax[2], fit["nmse"], val["nmse"], val["nmse_sd"])
                pos = idx + 0.14 * (list(STYLE).index(r["family"]) - 2)
                if "complete_us_256" in r:
                    point(ax[3], pos, r["complete_us_256"], r["complete_us_256_sd"])
                else:
                    ax[3].plot(pos, 0.04, marker="x", color=color, transform=ax[3].get_xaxis_transform())
            lim = max(ax[2].get_xlim()[1], ax[2].get_ylim()[1])
            ax[2].plot([0, lim], [0, lim], ls="--", color=".55", lw=1)
        handles = [Line2D([], [], color=c, label=l) for l, c in STYLE.values()] + [
            Line2D([], [], color=".25", ls="", marker="os^DPX"[i], label=f)
            for i, f in enumerate(cfg["inventory"][d])
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=6,
            fontsize=9,
            title="TEST mean ± sample SD   ·   Readout size excludes encoder and prefix. Latency includes both. × unavailable.",
        )
        export(fig, folder, d)


def report(raw, cfg, bundle):
    require(len(R.cells(cfg)) == 58 and set(cfg["grid"]) == set(STYLE), "protocol")
    rows = []
    history = []
    refs = []
    sources = []
    trials = []
    choices = []
    dev = []
    ag = []
    past = []
    refag = []
    targets = []
    paired = []
    for j, cell in enumerate(R.cells(cfg)):
        rec, h, ref, src, tr, choice, development = retrieve(raw, cfg, j, cell)
        for total, part in zip(
            (rows, history, refs, sources, trials, dev), (rec, h, ref, src, tr, development)
        ):
            total.extend(part)
        choices.append(choice)
        summary = aggregate(rec)
        ag.extend(summary)
        past.extend(aggregate(h))
        refag.extend(aggregate(ref))
        for family in STYLE:
            vals = [r for r in summary if r["family"] == family and r["split"] == "validation"]
            for metric in ("nmse", "agreement"):
                if metric not in vals[0]:
                    continue
                for threshold in cfg[metric + "_targets"]:
                    valid = [
                        r
                        for r in vals
                        if (r[metric] <= threshold if metric == "nmse" else r[metric] >= threshold)
                    ]
                    best = min(valid, key=lambda r: (r["array_bytes"], r["nodes"], r["config"]), default=None)
                    test = next(
                        (
                            r
                            for r in summary
                            if best and r["config"] == best["config"] and r["split"] == "test"
                        ),
                        None,
                    )
                    targets.append(
                        dict(
                            dataset=cell[0],
                            site=cell[1],
                            representation=cell[2],
                            family=family,
                            metric=metric,
                            threshold=threshold,
                            status="reached" if best else "unreached",
                            config=best and best["config"],
                            test=test and test[metric],
                        )
                    )
            for metric in ("nmse", "accuracy", "agreement", "function_nmse"):
                if metric not in vals[0]:
                    continue

                def values(f):
                    return {
                        r["replica"]: r[metric]
                        for r in rec
                        if r["config"] == choice["choices"][f]["nmse"] and r["split"] == "test"
                    }

                a, b = values(family), values("cart")
                diff = [a[i] - b[i] for i in range(5)]
                paired.append(
                    dict(
                        dataset=cell[0],
                        site=cell[1],
                        representation=cell[2],
                        family=family,
                        metric=metric,
                        minus_cart=mean(diff),
                        sd=stdev(diff),
                        deltas=diff,
                    )
                )
    for name, table in [
        ("metrics", rows),
        ("history", history),
        ("references", refs),
        ("aggregates", ag),
        ("history-aggregates", past),
        ("reference-aggregates", refag),
        ("development", dev),
        ("thresholds", targets),
        ("paired", paired),
    ]:
        write_csv(bundle / (name + ".csv"), table)
    controls = read_json(raw / "controls.json")
    for name, value in [
        ("source-manifest", sources),
        ("choices", choices),
        ("trials", trials),
        ("controls", controls),
    ]:
        save_json(bundle / (name + ".json"), value)
    plots(bundle, cfg, ag)
    summary_text(bundle, ag, sources, choices, controls, targets)


def summary_text(bundle, ag, sources, choices, controls, targets):
    lines = [
        "# Tree readouts on frozen features",
        "",
        "Can the same representation support a smaller readout without losing teacher fidelity or task performance? All TEST results are exploratory because prior work used these splits.",
        "",
        "## Correctness and selection",
        "",
        "The archived CART and absolute-value forest predictions passed native versus manual replay on FIT, validation and TEST. No historical prediction bug was confirmed by these checks. The previous orange points minimized five-replica validation NMSE across primary leaf and depth sweeps. They excluded regularized sweeps and forests by design. The historical choices and a separate all-configuration ranking are preserved.",
        "",
        "The historical forest-specific measurement function does not support Extra Trees or lists of scalar trees. The new adapter averages vector trees and concatenates coordinate predictions. Its one-column contract is (N, 1). Affine models include bias. No boosting backend was included.",
        "",
        "Each cell uses five paired replicas. DNF, MNIST and absolute value each share one T2 teacher. Majority pairs dictionary and tree seeds with five distinct teachers at each depth. Error bars are sample SD across these pairs. T2 screening reuses replica zero and T4 uses a separate development teacher. The development and evaluation estimates therefore overlap on T2.",
        "",
        "All primary models target full teacher logits or continuous vectors. NMSE uses mean per-coordinate FIT variance. Function NMSE uses the separate absolute-value target. Probability heads have probability NMSE only. Reconstruction retains the suffix, including the full teacher at x. Centered regression and class trees use the selected CART settings and cannot reconstruct raw logits.",
        "",
        "## Validation-selected comparisons",
        "",
        "The table shows RAW at x for orientation. Each family uses its own validation NMSE choice. All sites and encoders appear below. Positive validation minus FIT differences indicate a measured generalization gap. Large FIT errors already present before evaluation limit what generalization alone can explain.",
        "",
        "| Task | Family | FIT NMSE | Validation − FIT | TEST NMSE ± SD | Task accuracy or function NMSE ± SD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for d, title in TITLES.items():
        for f, (name, _) in STYLE.items():
            points = {
                r["split"]: r
                for r in ag
                if r["dataset"] == d
                and r["site"] == "x"
                and r["representation"] == "raw"
                and r["family"] == f
                and "nmse" in r["selected"]
            }
            test = points["test"]
            task = "function_nmse" if d == "absolute-value" else "accuracy"
            lines.append(
                f"| {title} | {name} | {points['fit']['nmse']:.4g} | {points['validation']['nmse_minus_fit']:+.4g} | {test['nmse']:.4g} ± {test['nmse_sd']:.3g} | {test[task]:.4g} ± {test[task+'_sd']:.3g} |"
            )
    lines.extend(["", "## Capacity and unresolved questions", ""])
    for d, title in TITLES.items():
        selected = [
            r
            for r in ag
            if r["dataset"] == d
            and r["family"] == "cart"
            and r["split"] == "test"
            and "nmse" in r["selected"]
        ]
        lines.append(
            f"**{title}** across {len(selected)} sites and representations. "
            + " ".join(
                f"{name} had lower TEST NMSE than CART in {sum(r['nmse']<c['nmse'] for c in selected for r in ag if r['dataset']==d and r['family']==f and r['site']==c['site'] and r['representation']==c['representation'] and r['split']=='test' and 'nmse' in r['selected'])} cells."
                for f, (name, _) in STYLE.items()
                if f != "cart"
            )
        )
        if d != "absolute-value":
            lines.append(
                f"Mean row-shift share of FIT logit variance was {mean(r['shift_share'] for r in selected):.3%}."
            )
        lines.extend(["", f"![{title}](figures/{d}.png) · [Vector PDF](figures/{d}.pdf)", ""])
    for d in ("recursive-majority", T4):
        scores = {r["teacher_seed"]: r["teacher_val"] for r in sources if r["dataset"] == d}
        lines.append(
            TITLES[d]
            + " teacher-validation accuracy by seed, qualified at 0.98 or higher. "
            + ", ".join(f"{k} = {v:.5f}" + (" (unqualified)" if v < 0.98 else "") for k, v in scores.items())
            + "."
        )
    lines.extend(
        [
            "",
            f"{sum(t['status']=='unreached' for t in targets)} of {len(targets)} validation thresholds were unreached. Separate accuracy, agreement and NMSE choices use validation only, then inference bytes, nodes and the full configuration hash. All three outcomes remain distinct.",
            "",
            f"One-dimensional absolute-value MSE at 4, 16 and 64 leaves was {controls['abs_resolution']}. Matched 128-leaf vector checks yielded {controls['vector']}. The unrestricted tree memorized all 512 nine-bit inputs, including {controls['exhaustive_512_flat_disagreements']} where flat majority differs. This exhaustive check says nothing about generalization. The synthetic common-shift stump agreements {controls['shift_fixture']} establish a possible mechanism only.",
            "",
            "The bounded grids do not identify an optimal learner. Representation, threshold effects and finite FIT coverage may all contribute. Before transferring to transformers, bind the selected MLP output as the vector target, repeat row and deployment parity, and keep all coordinates. Vocabulary logits and class-only centering are outside that target.",
            "",
            "## Measurement and provenance",
            "",
            "Node, leaf and path totals include every evaluated tree. Coordinate leaves store one scalar each. Readout array bytes count native node and value buffers or affine coefficients and intercept. Complete array storage adds prefix and encoder parameters and buffers. Joblib protocol 5 without compression gives separate serialized sizes for new models. Historical sizes use original joblib defaults. MACs remain separate from branch tests.",
            "",
            "Each comparison times all its models and the teacher together on one CPU thread with float32 inputs, native sklearn tree arithmetic and float64 ridge coefficients. Medians use 10 warmups and 51 calls per batch at 1 and 256. A failed batch parity check excludes that latency from the mean. Hardware is paired within each cell and can differ between cells.",
            "",
            "[Replica metrics](metrics.csv) · [Means and sample SD](aggregates.csv) · [Paired differences](paired.csv) · [Archive replay](history.csv) · [Archive aggregates](history-aggregates.csv) · [References](references.csv) · [Thresholds](thresholds.csv) · [Choices](choices.json) · [Sources](source-manifest.json) · [Trials](trials.json) · [Configuration](config.yaml) · [Slurm and revision](metadata.json)",
        ]
    )
    (bundle / "SUMMARY.md").write_text("\n".join(lines) + "\n")
