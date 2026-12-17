"""Validation-only, paired comparisons of fixed leaf budgets."""
import csv
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from matplotlib.ticker import NullFormatter, FixedLocator, FuncFormatter

from ..minimal_cart.report import COLORS, METHODS, STYLE, TASKS, pair, passes, plt, require

TREES = dict(cart="CART", rf="Random forest", extra="Extra Trees", separate="Per output")
HEADS = dict(ridge="Ridge", native="Native")
FAMILIES = {**TREES, **HEADS}
KINDS = ("task", "agreement", "error", "task-cost", "error-cost", "smallest", "readouts")
STEMS = [f"{t}-{k}" for t in TASKS for k in KINDS if t != "absolute" or k != "agreement"]
CAPS = (4, 16, 64, 256, 1024)
LEARNED = ("sae", "oa", "tc", "joint", "joint_logits")


def prepare(rows):
    groups = defaultdict(list)
    for row in rows:
        require(row["split"] == "STUDENT_VAL", row["split"])
        key = row["task"], row["method"], row["family"], int(row["cap"] or 0)
        groups[key].append(row)
    for (t, m, family, cap), g in groups.items():
        g.sort(key=lambda r: int(r["replica"]))
        require([int(r["replica"]) for r in g] == list(range(5)), (t, m, family, cap))
        require(family in FAMILIES and t in TASKS and m in METHODS, (t, m, family))
        require(cap in (CAPS if family in TREES else (0,)), cap)
        base = groups[t, "raw", "cart", CAPS[-1]]
        require({(r["replica"], r["seed"]) for r in g} ==
                {(r["replica"], r["seed"]) for r in base}, "unpaired seeds")
    return dict(groups)


def lock(groups, method, family, criterion):
    for cap in CAPS if family in TREES else (0,):
        g = groups.get((method, family, cap))
        if not g:
            continue
        if criterion == "strict" and not g[0]["nmse"]:
            return "N/A"
        count = sum(passes(r, criterion) for r in g)
        if count >= 4:
            return f"{cap} ({count}/5)" if cap else f"{count}/5"
    return "UNMET" if any(k[:2] == (method, family) for k in groups) else "N/A"


def curves(title, methods, groups, kind, regression):
    cost = kind.endswith("-cost")
    x = "full_us" if cost else "nodes"
    if kind.startswith("task"):
        y, label = ("gt_nmse", "Ground-truth NMSE") if regression else ("accuracy", "Accuracy (%)")
    elif kind == "agreement":
        y, label = "agreement", "Teacher agreement (%)"
    else:
        y, label = "nmse", "Teacher-output NMSE"
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharey=True, sharex=True)
    handles = {}
    for ax, (family, name) in zip(axes.flat, TREES.items()):
        for method, marker in zip(methods, "os^vDPX*"):
            data = [groups[method, family, c] for c in CAPS if (method, family, c) in groups]
            if not data or not data[0][0][x]:
                continue
            xs = [pair(g, x)[0] for g in data]
            ys, sd = zip(*(pair(g, y) for g in data))
            handles[method] = ax.errorbar(xs, ys, yerr=sd, color=COLORS[method], marker=marker,
                                         linestyle="none" if cost else "-", linewidth=1.8,
                                         elinewidth=1, capsize=2)
        ax.set_xscale("log")
        ax.set_title(name)
    axis = axes[0, 0]
    lo, hi = axis.get_xlim()
    ticks = [10.0**n * scale for n in range(-5, 7) for scale in (1, 2, 5)
             if lo <= 10.0**n * scale <= hi]
    axis.xaxis.set_major_locator(FixedLocator(ticks[::max(1, (len(ticks) + 5) // 6)]))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    fig.suptitle(title + " · Input x")
    fig.supylabel(label, fontsize=21)
    fig.supxlabel("Dense end-to-end latency (µs/example)" if cost else "Realized total nodes",
                  fontsize=21, y=.122)
    fig.legend(list(handles.values()), [METHODS[m] for m in handles], ncol=4, loc="lower center")
    fig.subplots_adjust(left=.10, bottom=.21, top=.88, hspace=.24, wspace=.09)
    return fig


def matrix(title, methods, groups, kind, regression):
    smallest = kind == "smallest"
    labels = (["Regression"] if regression else ["Behavioral", "Strict"]) if smallest else [
        "Ground-truth NMSE" if regression else "Accuracy (%)", "Teacher-output NMSE"]
    fig, axes = plt.subplots(len(labels), 1, figsize=(16, 5.8 * len(labels)), squeeze=False)
    fig.suptitle(title + (" · First qualifying leaf cap (passes)" if smallest else
                          f" · Input x · Trees at {CAPS[-1]} leaves maximum"))
    for i, label in enumerate(labels):
        ax = axes[i, 0]
        ax.axis("off")
        ax.set_title(label, fontsize=19, pad=3)
        cells, colors = [], []
        for m in methods:
            row, shade = [METHODS[m]], ["#edf1f6"]
            for f in FAMILIES:
                g = groups.get((m, f, CAPS[-1] if f in TREES else 0))
                metric = "nmse" if i else ("gt_nmse" if regression else "accuracy")
                value = "N/A"
                if smallest:
                    value = lock(groups, m, f, label.lower())
                elif g and g[0][metric]:
                    avg, sd = pair(g, metric)
                    display = "<100" if metric == "accuracy" and avg < 100 and f"{avg:.4g}" == "100" else f"{avg:.4g}"
                    value = f"{display} ± {sd:.2g}"
                row.append(value)
                shade.append("#dddddd" if value == "N/A" else
                             "#bfe7d6" if smallest and value != "UNMET" else "white")
            cells.append(row)
            colors.append(shade)
        tab = ax.table(cellText=cells, cellColours=colors, cellLoc="center",
                       colLabels=["Features", *FAMILIES.values()], bbox=[0, 0, 1, .98])
        tab.auto_set_font_size(False)
        tab.set_fontsize(14)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("#b3c0cd")
            if not r:
                cell.set_facecolor("#dbe6f3")
    fig.subplots_adjust(top=.85 if len(labels) == 1 else .91, bottom=.02, left=.01, right=.99, hspace=.14)
    return fig


def comparison(groups, family, methods):
    """Count signed differences without selecting a winner configuration."""
    wins = []
    raw_wins = []
    for (m, f, c), g in groups.items():
        if f != family or m not in methods:
            continue
        for ref, bucket in [(groups[m, "cart", c], wins), (groups["raw", f, c], raw_wins)]:
            diff = [float(a["nmse"]) - float(b["nmse"]) for a, b in zip(g, ref)]
            bucket.append(mean(diff) < 0)
    return [f"{sum(v)}/{len(v)}" for v in (wins, raw_wins)]


def report(raw: Path, bundle: Path):
    out = bundle / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if raw.resolve() != bundle.resolve():
        shutil.copyfile(raw / "metrics.csv", bundle / "metrics.csv")
    with (bundle / "metrics.csv").open(newline="") as stream:
        data = prepare(csv.DictReader(stream))
    lines = ["# Ensemble trees on minimal teachers", "",
             "Can ensembles improve on CART at a common total leaf cap? Each fraction below counts "
             "learned feature × feasible cap cells with lower mean teacher NMSE than the comparator. "
             "The RAW comparison uses the same family. These dependent counts describe direction only. "
             "The final column gives paired differences for TC minus RAW at the largest cap, mean ± sample SD.", "",
             "| Cohort | Family | Below CART | Below RAW | TC − RAW NMSE |",
             "| --- | --- | --- | --- | --- |"]
    details = []
    for t, name in TASKS.items():
        regression = t == "absolute"
        title = name + (" (exploratory)" if "exactly-one" in t else "")
        groups = {k[1:]: v for k, v in data.items() if k[0] == t}
        methods = [m for m in METHODS if (m, "ridge", 0) in groups]
        for f, family in TREES.items():
            if f == "cart":
                continue
            cart, baseline = comparison(groups, f, LEARNED)
            diff = [float(a["nmse"]) - float(b["nmse"]) for a, b in zip(
                groups["tc", f, CAPS[-1]], groups["raw", f, CAPS[-1]])]
            lines.append(f"| {title} | {family} | {cart} | {baseline} | {mean(diff):.4g} ± {stdev(diff):.3g} |")
        details.extend(["", f"## {title}", ""])
        for criterion in (["regression"] if regression else ["behavioral", "strict"]):
            successes = [f"{METHODS[m]} {FAMILIES[f]} {result}" for m in methods for f in FAMILIES
                         if (result := lock(groups, m, f, criterion)) not in ("UNMET", "N/A")]
            details.extend([f"**{criterion.title()}** — " + (", ".join(successes) or "UNMET"), ""])
        for f in TREES:
            missing = [str(c) for c in CAPS if ("raw", f, c) not in groups]
            if missing:
                details.extend([f"{TREES[f]} infeasible at total leaf caps {', '.join(missing)}.", ""])
        for kind in KINDS:
            stem = f"{t}-{kind}"
            if stem not in STEMS:
                continue
            with plt.style.context(STYLE):
                draw = matrix if kind in ("smallest", "readouts") else curves
                fig = draw(title, methods, groups, kind, regression)
                for ext in ("png", "pdf"):
                    fig.savefig(out / f"{stem}.{ext}", dpi=300)
                plt.close(fig)
            details.extend([f"![{title} {kind}](figures/{stem}.png)", f"[PDF](figures/{stem}.pdf)", ""])
    lines.extend(["", "## Interpretation and limits", "",
                  "STUDENT_VAL is reused across studies. Each point averages five paired teachers and dictionaries. "
                  "Vertical bars and ± show sample SD. TEST and held-out challenges stayed sealed. "
                  "The Phase 1.5 source run is 20261216t173350z-8241384f-546a-4ab5-bfde-6725b93a4aa3. "
                  "CART, ridge and native heads are reused. The privileged oracle uses known clauses. "
                  "Classification JOINT native predicts probabilities, so logit error and strict success are unavailable.", "",
                  f"Total leaf caps are {', '.join(map(str, CAPS))}. A common setting must pass on at least four pairs. "
                  "Behavior requires ≥99% agreement and ≤0.5 percentage points of accuracy loss. Strict also "
                  "requires teacher NMSE ≤0.01. Regression requires teacher NMSE ≤0.01 and ground-truth NMSE "
                  "increase ≤0.001. Tree entries show the first qualifying cap and count. Heads show counts alone. "
                  "N/A marks unavailable comparisons. UNMET means no tested setting qualified.", "",
                  "Cost plots use log-scaled latency including extraction and aggregation. CART oracle latency "
                  "is unavailable. Hosts can differ across families. See metrics.csv for cached and teacher timings, "
                  "total bytes, decisions and distinct queried features. Dense encoding charges every row. "
                  "Smaller trees alone cannot establish cheaper prediction. Review linear successes separately. "
                  "165 of 195 learned dictionaries used activity fallbacks. A fixed ridge (penalty 1e-5) miss alone cannot establish nonlinear necessity. Review the paired costs before choosing "
                  "a replacement.", *details])
    (bundle / "SUMMARY.md").write_text("\n".join(lines) + "\n")
