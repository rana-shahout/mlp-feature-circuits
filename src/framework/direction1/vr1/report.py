"""Rebuild both VR1 panels and the local handoff from locked per-seed tables."""
import csv
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from matplotlib.lines import Line2D

from ..sd13.report import COLOR, STYLE, plt, save

STEMS = ("verifier", "reuse")
SEEDS = (716221, 716227, 716231, 716237, 716241)
REPS = ("RAW", "RANDOM", "TC", "JOINT")
VERIFY = REPS + ("MATCHED", "SHARED")
TASKS = {"A": "Repeat", "B": "Pronoun", "X": "Exactly one"}
COLORS = {**COLOR, "MATCHED": "#b04d73", "SHARED": "#157ab2", "LAST": "#475569"}
MARK = dict(zip(VERIFY + ("LAST",), "osDX^vP"))
NAMES = dict(zip(VERIFY + ("LAST",),
                 ("RAW", "Random", "TC", "JOINT", "Matched RAW", "Shared fields", "Last token")))
CAPS = (8, 32, 128)


def _settings(task):
    widths = (16, 32, 64, 128) if task == "V" else (4, 16, 64)
    return ([("logistic", 0)] + [("cart", n) for n in CAPS] + [("mlp", n) for n in widths])


def _expected():
    keys = {("V", "SHARED", "confidence", 0), ("V", "TC", "native", 0),
            ("V", "JOINT", "native", 0)}
    for task in ("V", *TASKS):
        if task != "V":
            keys.add((task, "LAST", "lookup", 0))
        for family, size in _settings(task):
            for rep in VERIFY if task == "V" else REPS:
                if rep != "MATCHED" or family == "mlp":
                    keys.add((task, rep, family, size))
    return keys


def _read(bundle, name):
    with (bundle / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _flag(value):
    return {"0": False, "1": True, "false": False, "true": True}[str(value).lower()]


def _load(bundle):
    rows = _read(bundle, "metrics.csv")
    seeds = tuple(sorted({int(r["seed"]) for r in rows}))
    if seeds not in (SEEDS, SEEDS[:1]):
        raise ValueError("Render the first complete seed or the entire paired pilot")
    groups = defaultdict(dict)
    for r in rows:
        key = (r["task"], r["rep"], r["family"], int(r["size"]))
        seed = int(r["seed"])
        if seed in groups[key]:
            raise ValueError(f"Duplicate seed {seed} for {key}")
        groups[key][seed] = r
    if set(groups) != _expected() or any(tuple(sorted(g)) != seeds for g in groups.values()):
        raise ValueError("Incomplete or unexpected program grid")
    support = {}
    for r in _read(bundle, "support.csv"):
        key = (int(r["seed"]), r["split"], int(r["a"]), int(r["b"]))
        counts = int(r["count"]), int(r["docs"])
        if key in support or not 0 <= counts[1] <= counts[0]:
            raise ValueError(f"Invalid cell support {key}")
        support[key] = counts
    if set(support) != set(product(seeds, ("fit", "tune", "eval"), (0, 1), (0, 1))):
        raise ValueError("Incomplete split coverage")
    cells = {k[1:]: v for k, v in support.items() if k[0] == seeds[0]}
    if any(cells[k[1:]] != v for k, v in support.items()):
        raise ValueError("Cell support changed across paired seeds")
    supported = all(docs >= 50 for _, docs in cells.values())
    if any(_flag(r["eligible"]) != supported for r in rows if r["task"] in TASKS):
        raise ValueError("Check four-cell eligibility")
    return {k: [g[s] for s in seeds] for k, g in groups.items()}, seeds, cells, supported


def _values(rows, metric):
    vals = [float(r[metric]) for r in rows]
    if not all(map(isfinite, vals)):
        raise ValueError(f"Undefined {metric}")
    return vals


def _fmt(vals):
    return f"{mean(vals):.2f}" + (f" ± {stdev(vals):.2f}" if len(vals) > 1 else "")


def _rate(rows, metric):
    factor = 1 if metric.startswith(("filtered", "lost")) else 100
    return _fmt([factor * v for v in _values(rows, metric)])


def _passes(rows, metric, target):
    return sum(v >= target for v in _values(rows, metric))


def _minimums(groups, supported):
    """Minima index tested leaf caps and widths separately, never pooled units."""
    found = {}
    for (task, rep, family, size), rows in sorted(groups.items()):
        if task != "V" and not supported:
            continue
        if family not in ("logistic", "mlp", "cart"):
            continue
        metric, target = ("precision50", .74) if task == "V" else ("balanced", .8)
        if _passes(rows, metric, target) >= (4 if len(rows) == 5 else 1):
            found.setdefault((task, rep, family), size)
    return found


def _coverage(found, rep, family=None):
    return sum(any((t, rep, f) in found for f in ([family] if family else ("logistic", "cart", "mlp")))
               for t in TASKS)


def _smallest(found, task, rep, family):
    n = found.get((task, rep, family))
    if n is None:
        return "—"
    return "yes" if family == "logistic" else str(n)


def _total(groups, found, rep, family):
    if _coverage(found, rep, family) < 3:
        return "—"
    field = "nodes" if family == "cart" else "params"
    rows = [groups[t, rep, family, found[t, rep, family]] for t in TASKS]
    sums = [sum(int(r[field]) for r in seed) for seed in zip(*rows)]
    return f"{sums[0]:,}" if len(set(sums)) == 1 else _fmt(sums)


def _legend(fig, reps, y):
    handles = [Line2D([], [], color=COLORS[r], marker=MARK[r], linestyle="none",
                      markersize=10, label=NAMES[r]) for r in reps]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center",
               bbox_to_anchor=(.5, y), columnspacing=1.1, handlelength=.9, handletextpad=.4)


def _strip(ax, groups, task, metric):
    verification = task == "V"
    reps = VERIFY if verification else REPS
    settings = ([("confidence", 0), ("native", 0)] if verification else [("lookup", 0)]) + _settings(task)
    ticks = (["Confidence", "Native", "Logistic"] if verification else ["Last", "LR"])
    ticks += [str(n) for f, n in settings if n]
    cart = settings.index(("cart", 8))
    mlp = settings.index(("mlp", 16 if verification else 4))
    ax.set_xlim(-.55, len(settings) - .45)
    ax.set_xticks(range(len(ticks)), ticks, fontsize=17)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.axvspan(cart - .5, mlp - .5, color="#edf2f7", zorder=-3)
    for start, end, text in [(cart, mlp, "CART leaf cap"), (mlp, len(settings), "MLP width")]:
        ax.text((start + end - 1) / 2, -.15, text, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=16, color="#354962")
    if metric != "filtered90":
        ax.axhline(74 if verification else 80, ls=":", color="#495361", lw=2, zorder=1)
    for j, (family, size) in enumerate(settings):
        methods = {"lookup": ("LAST",), "confidence": ("SHARED",), "native": ("TC", "JOINT")}.get(
            family, [r for r in reps if (task, r, family, size) in groups])
        for idx, rep in enumerate(methods):
            rows = groups[task, rep, family, size]
            vals = [(1 if metric == "filtered90" else 100) * v for v in _values(rows, metric)]
            x = j + (idx - (len(methods) - 1) / 2) * (.14 if verification else .21)
            hollow = metric == "filtered90" and _passes(rows, "recall90", .90) < (4 if len(rows) == 5 else 1)
            c = COLORS[rep]
            ax.errorbar(x, mean(vals), yerr=stdev(vals) if len(vals) > 1 else None, fmt=MARK[rep],
                        color=c, ms=9 if verification else 7.5, mew=1.6, mfc="white" if hollow else c,
                        capsize=3, elinewidth=1.8)
    ax.margins(y=.12)


def _figures(out, groups, found, full, supported):
    note = "Mean ± sample SD across five paired seeds" if full else "Preliminary · first seed only"
    rule = "in ≥4 of 5 seeds" if full else "in the first seed"
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(15, 11))
        fig.subplots_adjust(left=.10, right=.98, bottom=.145, top=.805, hspace=.69)
        fig.suptitle("Can a small verifier filter incorrect first drafts?  ·  Layer 13", y=.99)
        _legend(fig, VERIFY, .946)
        for ax, metric, title, label in zip(
            axes, ("filtered90", "precision50"),
            ("Tune threshold targeting 90% recall", "Forwarding the top half  ·  dotted line at 74%"),
            ("Incorrect drafts\nfiltered per 100", "Precision (%)"),
        ):
            _strip(ax, groups, "V", metric)
            ax.set_title(title, fontsize=21)
            ax.set_ylabel(label, fontsize=20)
        fig.text(.5, .027, f"{note}  ·  Filled upper markers retain ≥90% of correct drafts {rule}.",
                 ha="center", fontsize=16)
        save(fig, out, STEMS[0])

        fig, axes = plt.subplots(1, 3, figsize=(19, 9), sharey=True)
        fig.subplots_adjust(left=.065, right=.985, top=.763, bottom=.365, wspace=.075)
        fig.suptitle("One frozen representation, three independent programs  ·  Layer 13", y=.99)
        _legend(fig, REPS + ("LAST",), .94)
        for ax, (task, title) in zip(axes, TASKS.items()):
            _strip(ax, groups, task, "balanced")
            ax.set_title(title, fontsize=22)
        axes[0].set_ylabel("Four-cell accuracy (%)", fontsize=20)
        title = f"Tasks reaching 80% {rule}   ·   logistic / CART / MLP   ·   each out of three"
        if not supported:
            title = "Coverage inconclusive   ·   one or more cells have fewer than 50 documents"
        fig.text(.5, .217, title, ha="center", fontsize=19)
        for i, rep in enumerate(REPS):
            totals = " / ".join(str(_coverage(found, rep, f)) for f in ("logistic", "cart", "mlp"))
            fig.text(.15 + .23 * i, .135, NAMES[rep] + "    " + (totals if supported else "—"),
                     ha="center", color=COLORS[rep], fontsize=19, weight="bold")
        fig.text(.5, .038, f"{note}  ·  LR = logistic regression  ·  Dotted line at 80%",
                 ha="center", fontsize=16)
        save(fig, out, STEMS[1])


def _table(lines, columns, values):
    lines.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
    for row in values:
        if len(row) != len(columns):
            raise ValueError("Report table column count")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def _paired(lines, groups, bundle, full):
    path = bundle / "contrasts.csv"
    if not full and (not path.exists() or not path.stat().st_size):
        return
    records = _read(bundle, path.name)
    if not full and not records:
        return
    lines += ["## Prespecified paired differences", "",
              "Left minus right at 32 leaves or width 16. Differences use percentage points except "
              "filtered drafts per 100 prefixes. Exploratory pointwise intervals use 1,000 paired "
              "whole-document bootstrap draws with common multiplicities across seeds and fresh "
              "rankings or cell means in each draw. They describe document uncertainty only."]
    rows = []
    seen = set()
    for x in records:
        t, f, left, right, metric = [x[k] for k in ("task", "family", "left", "right", "metric")]
        n = int(x["size"])
        key = t, f, n, left, right, metric
        if key in seen:
            raise ValueError(f"Duplicate contrast {key}")
        seen.add(key)
        scale = 1 if metric == "filtered90" else 100
        a, b = (_values(groups[t, rep, f, n], metric) for rep in (left, right))
        diff = [i - j for i, j in zip(a, b)]
        if abs(mean(diff) - float(x["mean"])) > 1e-8 or (
                full and abs(stdev(diff) - float(x["sd"])) > 1e-8):
            raise ValueError(f"Unpaired contrast {key}")
        lo, hi = (scale * float(x[k]) for k in ("low", "high"))
        interval = f"[{lo:.2f}, {hi:.2f}]" if isfinite(lo + hi) else "undefined"
        rows.append([t, f, n, metric, left, right, _fmt([scale * d for d in diff]), interval])
    _table(lines, ["Task", "Family", "Size", "Metric", "Left", "Right", "Difference", "95% interval"], rows)


def _historical(lines):
    lines += [
        "## Historical comparison only", "",
        "SD1.4 (source f84ff31, gallery e2eddc2) used shared candidate scoring on "
        "100,000 other validation prefixes. These are its four confirmed sites. Each width "
        "met 74% precision in the forwarded half for at least four of five seeds. "
        "The last three columns give token-specific linear precision in percent, mean ± sample SD.",
    ]
    _table(lines, ["Site", "RAW width", "Matched width", "Random width", "TC width", "JOINT width",
                   "RAW linear", "TC linear", "JOINT linear"], [
        [13, 128, 128, "—", 64, 128, "72.984 ± 0.172", "74.636 ± 0.140", "73.708 ± 0.143"],
        [24, 32, 32, 128, 32, 32, "76.451 ± 0.586", "77.512 ± 0.031", "77.014 ± 0.157"],
        [29, 64, 32, 128, 32, 32, "76.462 ± 0.647", "77.225 ± 0.093", "76.990 ± 0.141"],
        ["Final", 64, 64, "—", 32, 64, "76.604 ± 0.650", "76.834 ± 0.098", "76.960 ± 0.264"],
    ])
    lines += [
        "TC passed with a separate linear weight vector per vocabulary token at every confirmed "
        "site. Binary logistic regression here fits one vector. A miss by the smaller head "
        "cannot establish nonlinear necessity. No historical FIT scorer was evaluated again. "
        "Exposure, objectives, fitting budgets and evaluation populations differ, so these "
        "historical scores cannot quantify the effect of dedicated training.", "",
    ]


def _fixed_readout(groups, supported):
    """Always show the same width and methods, irrespective of performance."""
    lines = ["## Results at the common width of 16", "",
             "The verifier columns give incorrect drafts filtered per 100 prefixes and "
             "achieved recall at the locked tune threshold. The last three columns show "
             "four-cell accuracy on the three independent tasks. All rates are percentages. "
             "Only verification has a supervision-matched RAW control."]
    rows = []
    for rep in REPS + ("MATCHED",):
        v = groups["V", rep, "mlp", 16]
        tasks = (["n/a"] * 3 if rep == "MATCHED" else
                 [_rate(groups[t, rep, "mlp", 16], "balanced") for t in TASKS])
        rows.append([NAMES[rep], _rate(v, "filtered90"), _rate(v, "recall90"), *tasks])
    _table(lines, ["Input", "Filtered", "Recall", *TASKS.values()], rows)
    if supported:
        deltas = []
        for t in TASKS:
            joint, tc = (_values(groups[t, rep, "mlp", 16], "balanced") for rep in ("JOINT", "TC"))
            deltas.append(f"{TASKS[t]} {100 * (mean(joint) - mean(tc)):+.2f}")
        lines += ["At this width JOINT minus TC averaged " + ", ".join(deltas) +
                  " percentage points. See paired intervals below before interpreting small differences.", ""]
    else:
        lines += ["Four-cell results are inconclusive because of limited document support.", ""]
    return lines


def _summary(bundle, groups, seeds, cells, supported, found):
    full = seeds == SEEDS
    lines = [
        "# Layer 13 · Verification and computational reuse", "",
        "Can a single frozen representation support several small programs? "
        "SmolLM2-135M supplies the normalized layer 13 MLP input on TinyStories. "
        "RAW has 576 coordinates. Random, TC (token prediction) and JOINT "
        "(token prediction plus reconstruction) each have 512. The same code for each "
        "prefix and seed serves both experiments. All four representations use different "
        "independently fitted heads for each task.", "",
        "Pilot fit, tune and evaluation use separate documents inside the historical SD1.4 "
        "FIT pool. This exploratory analysis reuses previously exposed data. TEST remains sealed.",
        "", "Seeds " + ", ".join(map(str, seeds)) + ".",
        "Values are means ± sample SD across paired seeds. A fixed configuration must pass "
        "in at least four of five seeds." if full else
        "**Incomplete pilot.** First seed only. Every count, threshold crossing and minimum "
        "below is descriptive. No reliability or seed uncertainty is inferred.",
        "", *_fixed_readout(groups, supported), "## Dedicated verification", "",
        "The verifier scores only the original first proposal against the dense model’s first "
        "unknown greedy token. Confidence uses the draft score alone. Shared uses history and "
        "candidate fields without the activation or code. Fresh RAW, Random, TC and JOINT heads "
        "append those same fields. Native uses the original vocabulary decoder including "
        "the known emission. Matched RAW adds TRAIN exposure with cross-fitted proposals and "
        "the encoder update budget before pilot fitting. Its binary supervision differs "
        "from vocabulary learning and reconstruction.", "",
        "![Verification at two operating points](figures/verifier.png)", "[Vector PDF](figures/verifier.pdf)", "",
        "Upper panel shows incorrect drafts removed per 100 prefixes at each program’s highest "
        "tune threshold retaining at least 90% of correct drafts. Hollow symbols flag missed "
        "evaluation recall under the stated seed rule. Lower panel shows precision in the "
        "top half with fixed ties. Logistic denotes regularized binary logistic regression. "
        "Spacing is categorical. Leaf caps and hidden widths have different units.", "",
        "### Smallest tested programs at 74% precision in the forwarded half", "",
        "A dash denotes no qualifying setting. Matched RAW was tested only with MLPs.",
    ]
    _table(lines, ["Representation", "Logistic", "CART leaf cap", "MLP width"],
           [[NAMES[r], *[("n/a" if r == "MATCHED" and f != "mlp" else _smallest(found, "V", r, f))
                         for f in ("logistic", "cart", "mlp")]] for r in VERIFY])
    lines += ["### Tune threshold targeting 90% retention", "",
              "Filtered and lost count incorrect drafts removed and correct drafts discarded per "
              "100 prefixes. Hits count seeds reaching the recall target. Other rates are percentages. "
              "The sizes are CART leaf caps or MLP hidden widths."]
    v = [([r, f, n or "—"], rows) for (t, r, f, n), rows in sorted(groups.items()) if t == "V"]
    _table(lines, ["Input", "Family", "Size", "Filtered", "Recall", "Hits", "Lost", "Precision", "Forwarded"],
           [[*key, _rate(rows, "filtered90"), _rate(rows, "recall90"), _passes(rows, "recall90", .9),
             *[_rate(rows, name) for name in ("lost90", "precision90", "forward90")]] for key, rows in v])
    lines += ["### Top half by score", "", "Hits count seeds reaching 74% precision."]
    _table(lines, ["Input", "Family", "Size", "Precision", "Hits", "Recall", "Lost", "Filtered"],
           [[*key, _rate(rows, "precision50"), _passes(rows, "precision50", .74),
             *[_rate(rows, name) for name in ("recall50", "lost50", "filtered50")]] for key, rows in v])
    lines += [
        "## Three independent programs", "",
        "Repeat (A) checks whether the last ID occurred among the preceding 15. Pronoun (B) "
        "checks the same preceding slice against the frozen whole-word list. Exactly one (X) "
        "learns the XOR label directly from the code without the other labels. "
        "A four-leaf tree and a two-ReLU construction solve XOR on the oracle bits. "
        "With equal cell weights the affine ceiling on those two bits is 75%. "
        "A representation may already encode X linearly.", "",
        "![Accuracy and task coverage](figures/reuse.png)", "[Vector PDF](figures/reuse.pdf)", "",
        "Last denotes a fit-only last-token lookup with fallback. Each point gives the "
        "mean accuracy over four equally weighted (A, B) cells. The dotted line marks the "
        "80% exploratory goal. Coverage counts distinct tasks with any qualifying setting "
        "in the indicated family.", "",
        "### Sample support", "",
        "Each split has identical supports across seeds. Percentages use all prefixes in that split.",
    ]
    _table(lines, ["Split", "A", "B", "Prefixes", "Share (%)", "Documents"],
           [[s, a, b, count, f"{100*count/sum(v[0] for k,v in cells.items() if k[0]==s):.2f}", docs]
            for (s, a, b), (count, docs) in sorted(cells.items())])
    if supported:
        lines += ["### Smallest tested settings and coverage", "",
                  "A dash indicates an unmet target or an unavailable sum. Each total uses "
                  "the three smallest qualifying settings in its family for one representation. "
                  "CART columns are leaf caps and totals are realized nodes. MLP columns are "
                  "hidden widths and totals are head parameters. Linear totals count head parameters."]
        _table(lines, ["Input", "Family", "Repeat", "Pronoun", "Exactly one", "Reached", "Total"],
               [[NAMES[r], f, *[_smallest(found, t, r, f) for t in TASKS],
                 f"{_coverage(found, r, f)}/3", _total(groups, found, r, f)]
                for r in REPS for f in ("logistic", "cart", "mlp")])
        lines += ["Coverage across families is " + ", ".join(
            f"{NAMES[r]} {_coverage(found, r)}/3" for r in REPS) + ".", ""]
    else:
        lines += ["**Inconclusive.** At least one split and cell has fewer than 50 documents. "
                  "Descriptive cell scores cannot qualify a collection.", ""]
    lines += ["### Program scores", "", "Accuracies are percentages. Hits count observed 80% crossings."]
    _table(lines, ["Task", "Input", "Family", "Size", "Four-cell", "Natural", "Hits"],
           [[t, rep, f, n or "—", _rate(rows, "balanced"), _rate(rows, "accuracy"),
             _passes(rows, "balanced", .8)] for (t, rep, f, n), rows in sorted(groups.items()) if t != "V"])
    lines += ["## Optimization and realized sizes", "",
              "Counts show replicas meeting the convergence check. Retain every fit. "
              "Unresolved optimization weakens negative conclusions. Each tree entry reports "
              "the realized node count and depth. Head parameters exclude feature extraction."]
    _table(lines, ["Task", "Input", "Family", "Size", "Converged", "Parameters", "Nodes", "Depth"],
           [[t, rep, f, n or "—", sum(_flag(r["converged"]) for r in rows),
             int(rows[0]["params"]) if f != "cart" else "—",
             _fmt(_values(rows, "nodes")) if f == "cart" else "—",
             _fmt(_values(rows, "depth")) if f == "cart" else "—"]
            for (t, rep, f, n), rows in sorted(groups.items()) if f in ("mlp", "cart", "logistic")])
    _paired(lines, groups, bundle, full)
    _historical(lines)
    lines += [
        "## Interpretation and next decision", "",
        "Compare TC and JOINT at fixed capacity and inspect the two primitive tasks before "
        "attributing an XOR failure to composition. A smaller nonlinear program requires an "
        "adequately optimized linear miss, a nonlinear pass and a smaller tested size than "
        "a qualifying RAW program. Unmet RAW gives only one-sided evidence. These correlated "
        "tasks cannot establish general transfer, semantic understanding or decoding speed. "
        "Prioritize independent replication of any reuse advantage over RAW and Random before "
        "generalizing beyond these prefixes.", "",
        "## Source tables", "",
        "Per-seed records include cell accuracies in order 00, 01, 10, 11. "
        "To replay the two figures, call `framework.direction1.vr1.report.render(bundle)` "
        "with the directory containing the following tables. SHA-256 digests follow.", "",
    ]
    for name in ("metrics.csv", "support.csv", "contrasts.csv"):
        source = bundle / name
        if source.is_file():
            lines.append(f"- [{name}]({name}) `{sha256(source.read_bytes()).hexdigest()}`")
    (bundle / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def render(bundle):
    bundle = Path(bundle)
    out = bundle / "figures"
    out.mkdir(exist_ok=True)
    groups, seeds, cells, supported = _load(bundle)
    found = _minimums(groups, supported)
    _summary(bundle, groups, seeds, cells, supported, found)
    _figures(out, groups, found, seeds == SEEDS, supported)
