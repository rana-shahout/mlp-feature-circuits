"""SDV1 figures and numerical handoff, replayed from the locked evidence."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from matplotlib.lines import Line2D

from ..sd12.report import COLORS, STYLE, plt, save

STEMS = ("agreement", "filtering")
FILES = ("metrics.csv", "curves.csv", "rounds.json", "contrasts.csv", "screen.csv")
SEEDS = (73101, 73103, 73109, 73121, 73127)
ARMS = ("COMMON", "L13", "BEST", "FINAL", "H", "U")
CONTROLS = ("ALWAYS", "CONFIDENCE")
SETTINGS = (("logistic", 0), ("cart", 32), ("mlp", 16), ("mlp", 64))
PRIMARY = ("H", "BEST", "FINAL", "CONFIDENCE")
COLOR = dict(H="#1269af", BEST=COLORS["tc"], FINAL=COLORS["joint"],
             CONFIDENCE=COLORS["raw"], COMMON=COLORS["random"], U="#00846b",
             L13="#ad4b77", ALWAYS="#666666")
LABEL = dict(H="All inputs", U="All writes", COMMON="Common only", FINAL="Final state",
             CONFIDENCE="Confidence", ALWAYS="Forward all", L13="Block 13")


def _require(test, message):
    if not test:
        raise ValueError(message)


def _rows(bundle, filename):
    with (bundle / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def _flag(value):
    return {"1": True, "true": True, "0": False, "false": False}[str(value).lower()]


def _read(bundle):
    totals = json.loads((bundle / "rounds.json").read_text())
    counts = totals["accepted"]
    rejection = totals["rejection"]
    n = totals["rounds"]
    depth = totals["position"]
    _require(len(counts) == len(rejection) == 5 and sum(counts) == sum(rejection) == n, "Rounds")
    _require([row["step"] for row in depth] == [1, 2, 3, 4], "Draft positions")
    _require(sum(row["n"] for row in depth) == totals["eligible"], "Eligible count")
    hits = sum(row["hits"] for row in depth)
    _require(isclose(hits/n, totals["mean_length"]), "Accepted length")
    for i, row in enumerate(depth, 1):
        _require(sum(counts[i:]) == row["hits"] and row["n"] - row["hits"] == rejection[i],
                 f"Position {i} disagrees with the length histogram")

    screen = sorted(_rows(bundle, "screen.csv"), key=lambda x: int(x["layer"]))
    _require([int(r["layer"]) for r in screen] == list(range(30)), "Missing layer")
    best = max(range(30), key=lambda i: float(screen[i]["tune_filtered"]))
    _require([r for r in screen if _flag(r["best"])] == [screen[best]], "TUNE lock")

    groups = defaultdict(dict)
    def key(row):
        return row["rep"], row["family"], int(row["size"])
    for row in _rows(bundle, "metrics.csv"):
        k, seed = key(row), int(row["seed"])
        _require(seed not in groups[k], f"Duplicate {k} {seed}")
        groups[k][seed] = row
        _require(isclose(float(row["kept_length"])+float(row["lost_length"]), totals["mean_length"],
                         abs_tol=1e-7), f"Round replay {k}")
        _require(isclose(float(row["lost"])+float(row["filtered"]), 100*(1-float(row["forward"])),
                         abs_tol=1e-5), f"Filter accounting {k}")
    keys = [(r, "score", 0) for r in CONTROLS] + [(r, f, w) for r in ARMS for f, w in SETTINGS]
    _require(set(groups) == set(keys), "Incomplete comparison")
    for k, group in groups.items():
        _require(tuple(sorted(group)) == (SEEDS if k[1] == "mlp" else (0,)), f"Seed lock {k}")

    curves = defaultdict(dict)
    for row in _rows(bundle, "curves.csv"):
        k, seed = key(row), int(row["seed"])
        _require(k in groups and seed in groups[k], "Unknown curve")
        point = float(row["retention"])
        _require(point not in curves[k, seed], "Duplicate retention")
        curves[k, seed][point] = float(row["filtered"])
    for k in keys:
        for seed, row in groups[k].items():
            curve = curves[k, seed]
            _require(len(curve) == 21 and np.allclose(sorted(curve), np.linspace(.8, 1., 21)),
                     f"Retention grid {k}")
            _require(isclose(curve[sorted(curve)[15]], float(row["exact95"]), abs_tol=1e-6),
                     f"Descriptive 95% point {k}")
    return (totals, screen, best, {k: [groups[k][s] for s in sorted(groups[k])] for k in keys},
            curves, _rows(bundle, "contrasts.csv"))


def _agreement(out, totals):
    position = totals["position"]
    points = [100 * p["hits"] / p["n"] for p in position]
    lengths = 100 * np.array(totals["accepted"]) / totals["rounds"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 7))
    fig.subplots_adjust(bottom=.25, top=.77, wspace=.28, left=.085, right=.98)
    fig.suptitle("How many greedy proposals does the target accept?", y=.98)
    left.set_title("Agreement among eligible drafts")
    left.set_xlabel("Position within draft")
    left.set_ylabel("Agreement (%)")
    bars = left.bar(range(1, 5), points, width=.65, color=COLOR["H"])
    for i, p in enumerate(position, 1):
        lo, hi = 100*p["low"], 100*p["high"]
        left.vlines(i, lo, hi, color="#1c2431", linewidth=2)
        left.hlines([lo, hi], i-.08, i+.08, color="#1c2431", linewidth=2)
        left.text(i, max(hi, points[i-1])+1.8, f"{points[i-1]:.1f}%", ha="center", fontsize=17)
    left.set_xticks([b.get_x()+b.get_width()/2 for b in bars],
                    [f"{p['step']}\nn={p['n']:,}" for p in position], fontsize=16)
    left.set_ylim(0, 112)
    left.set_yticks(range(0, 101, 20))
    right.set_title("Accepted length per round")
    right.set_ylabel("Share of rounds (%)")
    right.set_xlabel("Accepted draft tokens")
    right.set_xticks(range(5))
    right.bar(range(5), lengths, width=.69, color=COLOR["U"])
    right.set_ylim(0, max(lengths)*1.22)
    for i, p in enumerate(lengths):
        right.text(i, p+max(lengths)*.025, f"{p:.1f}%", ha="center", fontsize=17)
    for ax in (left, right):
        ax.grid(False, axis="x")
    fig.text(.5, .028, f"{totals['documents']:,} stories  ·  {totals['rounds']:,} ungated rounds"
             f"  ·  Mean length {totals['mean_length']:.2f}  ·  Whiskers show 95% document bootstrap intervals",
             ha="center", fontsize=16)
    save(fig, out, "agreement")


def _values(rows, field):
    return [float(r[field]) for r in rows]


def _sd(xs):
    return stdev(xs) if len(xs) > 1 else None


def _focus(rep):
    return (rep, "score", 0) if rep in CONTROLS else (rep, "mlp", 16)


def _filtering(out, groups, curves, labels):
    fig, (left, right) = plt.subplots(1, 2, figsize=(18, 9), gridspec_kw={"width_ratios":[1.27, 1]})
    fig.subplots_adjust(left=.065, right=.865, top=.75, bottom=.21, wspace=.42)
    fig.suptitle("Can direct verifiers filter errors while retaining correct drafts?", y=.975)
    left.set_title("Evaluation curves")
    left.set_ylabel("Wrong drafts filtered per 100 eligible", fontsize=20)
    left.set_xlabel("Correct drafts retained (%)")
    left.axvline(95, color="#727b85", linestyle=":", linewidth=2)
    left.set_xlim(79.5, 100.5)
    left.set_xticks([80, 85, 90, 95, 100])
    for rep, style in zip(PRIMARY, ("-", "--", "-.", ":")):
        k = _focus(rep)
        group = groups[k]
        matrix = [dict(sorted(curves[k, int(r["seed"])].items())) for r in group]
        x = 100*np.array(list(matrix[0]))
        y = np.array([list(d.values()) for d in matrix])
        center = y.mean(0)
        left.plot(x, center, style, color=COLOR[rep], label=labels[rep], linewidth=3)
        if len(group) > 1:
            spread = y.std(0, ddof=1)
            left.fill_between(x, center-spread, center+spread, color=COLOR[rep], alpha=.12)
        left.scatter([95], [center[15]], marker="D", edgecolor=COLOR[rep], facecolor="white",
                     s=110, linewidth=2, zorder=5)
        left.scatter([100*mean(_values(group, "retention"))], [mean(_values(group, "filtered"))],
                     color=COLOR[rep], s=90, edgecolor="white", linewidth=1, zorder=6)
    left.legend(loc="best", fontsize=16)
    left.set_ylim(bottom=min(0, left.get_ylim()[0]))
    right.set_title("Calibrated cutoffs")
    reps = (*CONTROLS, *ARMS)
    right.set_yticks(range(len(reps)), [labels[r] for r in reps], fontsize=16)
    right.set_xlabel("Wrong drafts filtered per 100", fontsize=20)
    right.set_ylim(len(reps)-.4, -.6)
    right.grid(False, axis="y")
    right.text(1.06, -.81, "Retained     ≥95%", transform=right.get_yaxis_transform(), fontsize=16)
    for i, rep in enumerate(reps):
        rows = groups[_focus(rep)]
        ys = _values(rows, "filtered")
        ret = _values(rows, "retention")
        right.errorbar(mean(ys), i-.09, xerr=_sd(ys), fmt="o", color=COLOR[rep], markersize=10)
        right.plot(mean(_values(rows, "exact95")), i+.13, marker="D", markeredgewidth=2,
                   markerfacecolor="white", color=COLOR[rep], markersize=9)
        hit = sum(x>=.95 for x in ret)
        tag = f"{hit}/5" if len(rows)==5 else ("yes" if hit else "no")
        right.text(1.06, i, f"{100*mean(ret):.2f}%", transform=right.get_yaxis_transform(),
                   va="center", fontsize=16)
        right.text(1.36, i, tag, transform=right.get_yaxis_transform(), va="center",
                   fontsize=16, ha="center")
    handles = [Line2D([], [], color="k", marker=m, markerfacecolor=c, ls="", label=t, markersize=10)
               for m, c, t in [("o","k","Cutoff fixed on calibration"),("D","white","Interpolated at 95% retention")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.913), ncol=2, fontsize=18)
    fig.text(.5, .055, "Width-16 MLPs use five paired fits  ·  Bands and whiskers show ±1 seed SD"
             "  ·  Confidence and forward-all are deterministic", ha="center", fontsize=16)
    save(fig, out, "filtering")


def _table(lines, headers, rows):
    lines.extend(["| "+" | ".join(headers)+" |", "|"+"---|"*len(headers)])
    for row in rows:
        _require(len(row) == len(headers), "Malformed summary")
        lines.append("| "+" | ".join(map(str, row))+" |")
    lines.append("")


def _estimate(xs, digits=2):
    if not all(isfinite(x) for x in xs):
        return "undefined"
    x = f"{mean(xs):.{digits}f}"
    return x if len(xs) == 1 else x+f" ± {stdev(xs):.{digits}f}"


def _field(rows, key, scale=1, digits=2):
    return _estimate([scale*x for x in _values(rows, key)], digits)


def _comparison(groups, contrasts, labels):
    checked, results = set(), []
    for row in contrasts:
        left, right, field = [row[k] for k in ("left", "right", "metric")]
        token = left, right, field
        _require(token not in checked, "Duplicate contrast")
        checked.add(token)
        scale = {"retention":100, "filtered":1}[field]
        a, b = [_values(groups[_focus(name)], field) for name in (left, right)]
        diff = np.subtract(a, b).tolist()
        for column, value in (("mean", mean(diff)), ("sd", stdev(diff))):
            _require(isclose(value, float(row[column]), abs_tol=1e-8), "Paired difference")
        lo, hi = [float(row[k])*scale for k in ("low", "high")]
        _require(lo <= hi, "Document interval")
        results.append([labels[left], labels[right], field, _estimate([scale*d for d in diff]),
                        f"[{lo:.2f}, {hi:.2f}]"])
    _require(("H", "BEST", "filtered") in checked, "Primary contrast")
    return results


def _summary(bundle, totals, screen, best, groups, contrasts, labels):
    lines = [
        "# Transformer drafting and direct verification", "",
        "Can raw drafter states help identify incorrect proposals before target verification? "
        "SmolLM2-135M greedily drafted up to four tokens at a time on TinyStories. SmolLM2-1.7B "
        "alone accepted or corrected those proposals. The target also supplied a bonus after a "
        "fully accepted block when the generation limit and EOS allowed it. The trace audit "
        "requires token-for-token equality with target-only generation on each prompt. TEST stayed sealed.",
        "", "## Ungated speculation", "",
        f"Evaluation covers {totals['documents']:,} documents, {totals['rounds']:,} rounds "
        f"and {totals['eligible']:,} eligible proposals. Average accepted draft length was "
        f"{totals['mean_length']:.3f} tokens per round, excluding corrections and bonuses. "
        "Every matching prefix and its first mismatch count. Later proposals in the same "
        "round are masked. Later positions therefore condition on surviving earlier checks.",
        "", "![Ungated agreement and accepted length](figures/agreement.png)",
        "[Vector PDF](figures/agreement.pdf)", "",
    ]
    _table(lines, ["Step", "Eligible", "Agreements", "Agreement (%)", "95% interval (%)", "First mismatches"], [
        [x["step"], x["n"], x["hits"], f"{100*x['hits']/x['n']:.2f}",
         f"[{100*x['low']:.2f}, {100*x['high']:.2f}]", totals["rejection"][x["step"]]]
        for x in totals["position"]])
    _table(lines, ["Accepted tokens", "Rounds", "Share (%)"], [
        [i, n, f"{100*n/totals['rounds']:.2f}"] for i, n in enumerate(totals["accepted"])])
    lines.extend([
        f"Rounds without rejection numbered {totals['rejection'][0]:,}. "
        "These can end early at EOS or at the token limit.", "",
        "## Direct verification", "",
        f"The prespecified comparison uses a width-16 ReLU MLP with all 30 normalized MLP inputs "
        f"against one using only block {best}, selected on TUNE. All trained heads receive the same "
        "candidate encoding, confidence, entropy, margin and proposal position. Final state adds "
        "the normalized output of the drafter. All inputs and all writes separately add 17,280 "
        "coordinates. Writes are actual MLP outputs before residual addition. No target state is a predictor.",
        "", "![Filtering and correct retention](figures/filtering.png)",
        "[Vector PDF](figures/filtering.pdf)", "",
        "Each filled point uses its scorer’s highest calibration cutoff retaining at least 95% of "
        "correct drafts, including ties. The right panel reports mean retention and the number "
        "of fits meeting 95% on evaluation. Four of five at a common setting are required for "
        "reliable retention. Fixed scores, logistic regression and CART are deterministic comparisons "
        "with one result each. The evaluation curves and open diamonds interpolate within a tied score "
        "at the first crossing. Those are descriptive only, with no threshold selected on evaluation. "
        "For the constant forward-all score interpolation corresponds to random thinning, while the "
        "calibrated policy forwards every proposal.", "",
        "The tables report means and sample SD across five paired MLP fit seeds on identical traces. "
        "Percentages are in percentage units. Filtered and lost count wrong proposals withheld and "
        "correct proposals withheld per 100 eligible positions respectively. Exact 95 gives interpolated "
        "filtered errors on that same scale. CART uses at most 32 leaves.", "",
    ])
    if best == 13:
        lines += ["The selected block coincided with block 13. Those rows reuse one fit per setting.", ""]
    summary, replay, complexity = [], [], []
    for (rep, family, size), rows in groups.items():
        prefix = [labels[rep], {"score":"Fixed", "logistic":"Logistic", "cart":"CART", "mlp":f"MLP {size}"}[family]]
        hits = sum(x >= .95 for x in _values(rows, "retention"))
        hit = f"{hits}/5" if len(rows) == 5 else ("yes" if hits else "no")
        summary.append(prefix + [_field(rows, "filtered"), _field(rows, "lost"), _field(rows, "retention", 100),
                                  hit, _field(rows, "forward", 100), _field(rows, "precision", 100),
                                  _field(rows, "exact95"), _field(rows, "brier", digits=4)])
        replay.append(prefix + [_field(rows, "kept_length", digits=3), _field(rows, "lost_length", digits=3),
                                _field(rows, "empty", 100)])
        status = "fixed" if family in ("score", "cart") else f"{sum(_flag(r['converged']) for r in rows)}/{len(rows)}"
        complexity.append(prefix + [_field(rows, k, digits=0) for k in ("params","nodes","depth","coordinates","layers")]
                          + [status])
    _table(lines, ["Inputs", "Program", "Filtered", "Lost", "Retention (%)", "≥95%", "Forward (%)",
                   "Precision (%)", "Exact 95", "Brier"], summary)
    lines += ["## Paired width-16 contrasts", "",
              "Left minus right, in filtered errors per 100 or retention percentage points. Confidence "
              "is paired as the same score across fits. Pointwise percentile intervals use 1,000 "
              "paired whole-document bootstrap draws with common multiplicities across fitted seeds. "
              "These intervals describe document uncertainty. The SD column component reflects fit variability. "
              "Compare retention alongside filtering because realized retention can differ.", ""]
    _table(lines, ["Left", "Right", "Metric", "Mean ± SD", "95% interval"],
           _comparison(groups, contrasts, labels))
    lines += ["## Stop at the first withheld proposal", "",
              "On each fixed reference round, retain only the preceding proposals for target checking. "
              "An empty block falls back to the target. Accepted draft tokens kept and lost per round "
              "include the effect on later matching tokens after an early stop. This diagnostic does "
              "not simulate new round boundaries or measure online speed.", ""]
    _table(lines, ["Inputs", "Program", "Kept", "Lost", "Empty (%)"], replay)
    lines += ["## Program diagnostics", "",
              "Coordinates count distinct input indices used, including common fields. Layer counts "
              "refer to MLP blocks. Zeros for unsupported size measures indicate that no such components "
              "are present. A fit missing the convergence heuristic is retained. Its performance "
              "does not establish a capacity limit.", ""]
    _table(lines, ["Inputs", "Program", "Parameters", "Nodes", "Depth", "Coordinates", "Layers", "Converged"],
           complexity)
    lines += ["## Development layer screen", "",
              "One fresh development fit per block with width 16. Take the largest filtered count per 100 "
              "at the TUNE retention cutoff, breaking ties by lower block index. Confirmation uses new seeds.", ""]
    _table(lines, ["Block", "Filtered", "Retention (%)", "Selected"], [
        [r["layer"], f"{float(r['tune_filtered']):.3f}", f"{100*float(r['tune_retention']):.3f}",
         "yes" if _flag(r["best"]) else ""] for r in screen])
    lines += ["## Locked inputs", "", "Reproduce the report with "
              "`src.framework.direction1.sdv1.report.render(bundle)` on these files. Digests use SHA-256.", ""]
    for name in FILES:
        lines.append(f"- [{name}]({name}) `{sha256((bundle/name).read_bytes()).hexdigest()}`")
    (bundle/"SUMMARY.md").write_text("\n".join(lines)+"\n")


def render(bundle):
    bundle = Path(bundle)
    out = bundle / "figures"
    out.mkdir(exist_ok=True)
    totals, screen, best, groups, curves, contrasts = _read(bundle)
    labels = dict(LABEL, BEST=f"Selected ({best})")
    _summary(bundle, totals, screen, best, groups, contrasts, labels)
    with plt.style.context(STYLE):
        _agreement(out, totals)
        _filtering(out, groups, curves, labels)
