"""SD1.1. Render from audited records and a development lock only."""
from collections import defaultdict
from html import escape
from math import isclose
from statistics import mean, stdev

from ..minimal_cart.report import COLORS, STYLE, plt

STEMS = ("history-length", "comparisons", "corrections")
LENGTHS = (1, 2, 3, 5, 8, 16)
LABEL = {"Current": "Current TC", "A": "Current TC + IDs", "B": "TC history",
         "C": "TC history + IDs", "D": "RAW history", "E": "Token IDs",
         "F": "RAW history + IDs"}
COLOR = {"Current": "#906645", "A": "#94519e", "B": COLORS["tc"], "C": COLORS["tc"],
         "D": COLORS["raw"], "E": "#157ab2", "F": COLORS["raw"]}
FIELDS = ("arm", "L", "method", "kind", "recipe")


def key(row):
    return tuple(row[k] for k in FIELDS)


def save(fig, out, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def stats(group, metric="agreement"):
    values = [100 * r[metric] for r in group]
    return mean(values), stdev(values) if len(values) > 1 else None


def fmt(group, metric="agreement"):
    m, sd = stats(group, metric)
    return f"{m:.3f}" if sd is None else f"{m:.3f} ± {sd:.3f}"


def screen(out, rows):
    grid = {}
    for r in rows:
        if (r["n"], r["kind"], r["recipe"]) != (100000, "tree", 0) or r["method"] == "RANDOM":
            continue
        k = r["arm"], r["L"]
        if k in grid:
            raise ValueError(f"Duplicate SCREEN point {k}")
        grid[k] = 100 * r["agreement"]
    grid["B", 1] = grid["Current", 1]
    grid["C", 1] = grid["A", 1]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(15, 7.5), layout="constrained")
    for ax, title, arms in zip(axes, ("Contextual history", "With explicit token IDs"), ("BD", "ACEF")):
        for arm, marker, style in zip(arms, "os^D", ("-", "--", "-.", ":")):
            ax.plot(range(len(LENGTHS)), [grid[arm, L] for L in LENGTHS],
                    color=COLOR[arm], label=LABEL[arm], marker=marker, linestyle=style)
        ax.set_xticks(range(len(LENGTHS)), LENGTHS)
        ax.set_xlabel("Processed positions (L)")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=2, columnspacing=1)
    axes[0].set_ylabel("Top-1 agreement (%)")
    fig.suptitle("Layer 13  ·  Development forests on SCREEN")
    save(fig, out, STEMS[0])


def confirmed(rows, lock):
    groups = defaultdict(list)
    for r in rows:
        if r["n"] == 500000:
            groups[key(r)].append(r)
    hist = key(lock["history"])
    seeds = sorted(r["seed"] for r in groups[key(lock["primary"])])
    if len(set(seeds)) != 5 or len(seeds) != 5:
        raise ValueError("Expected five paired confirmation seeds")
    for k, g in groups.items():
        g.sort(key=lambda r: r["seed"])
        if k[3].startswith("suffix-"):
            if len(g) != 1:
                raise ValueError("Count deterministic controls once")
        elif [r["seed"] for r in g] != seeds:
            raise ValueError(f"Unpaired confirmation {k}")
    for k, g in groups.items():
        delta = stats(g)[0] - stats(groups[hist])[0]
        if not isclose(delta, stats(g, "corrections")[0] - stats(g, "regressions")[0], abs_tol=1e-8):
            raise ValueError(f"Corrections and regressions disagree with top-1 gain {k}")
    return dict(groups)


def panel(lock):
    a, L, _, _, recipe = key(lock["primary"])
    raw = lock["raw"]["arm"]
    items = {}
    for arm in LABEL:
        method = "TOKEN" if arm == "E" else "RAW" if arm in "DF" else "TC"
        k = (arm, 1 if arm == "Current" else L, method, "tree", recipe)
        items[k] = LABEL[arm], COLOR[arm]
    items[key(lock["pooled"])] = LABEL[raw] + " pooled", COLORS["raw"]
    items[a, L, "RANDOM", "tree", recipe] = LABEL[a].replace("TC", "Random"), COLORS["random"]
    items[a, L, "TC", "mlp", 0] = LABEL[a] + " MLP", COLOR[a]
    items[raw, L, "RAW", "pooled-mlp", 0] = LABEL[raw] + " pooled MLP", COLORS["raw"]
    hist = key(lock["history"])
    items[hist] = f"Token baseline ({hist[3]}, L={hist[1]})", COLOR["E"]
    return items


def comparisons(out, groups, lock):
    items = panel(lock)
    primary, hist = key(lock["primary"]), key(lock["history"])
    for flips in (False, True):
        keys = [k for k in items if not flips or k != hist]
        fig, ax = plt.subplots(figsize=(15, 8.6), layout="constrained")
        for i, k in enumerate(keys):
            label, color = items[k]
            if k == primary:
                ax.axhspan(i-.45, i+.45, color=color, alpha=.1)
            series = (("corrections", -.13, "#007b64", "o"), ("regressions", .13, "#ac3c55", "s")) if flips else (
                ("agreement", 0., color, "D" if k == hist else "o"),)
            for metric, offset, c, marker in series:
                m, sd = stats(groups[k], metric)
                ax.errorbar(m, i+offset, xerr=sd, fmt=marker, color=c, markersize=10,
                            label=metric.capitalize() if i == 0 and flips else None)
        ax.set_yticks(range(len(keys)), [items[k][0] for k in keys])
        ax.invert_yaxis()
        ax.grid(False, axis="y")
        ax.margins(x=.07, y=.06)
        if flips:
            ax.set_xlabel("Share of all validation positions (%)")
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2)
            title = "Changes relative to the locked token baseline"
        else:
            ax.axvline(stats(groups[hist])[0], color=COLOR["E"], linestyle="--", lw=1.7)
            ax.set_xlabel("Top-1 agreement with the dense model (%)")
            title = f"Layer 13  ·  Locked comparisons at L = {primary[1]}"
        ax.set_title(title)
        save(fig, out, STEMS[2 if flips else 1])


def path_table(example):
    def code(s):
        return "<code>" + escape(repr(s)).replace("|", "&#124;") + "</code>"
    lines = ["## Worked prediction", "",
             f"Seed {example['seed']}, example {example['index']}, component {example['component']}.",
             "", f"Prefix {code(example['prefix'])} followed by known token {code(example['b'])}.",
             f"The component proposed {code(example['tree_proposal'])}, the full predictor proposed "
             f"{code(example['proposed'])} and the dense model emitted {code(example['y'])}.",
             "", "Lag 0 denotes the end of the processed prefix. Z denotes TC features, H denotes RAW "
             "activations, X denotes token IDs and b denotes the known token embedding. "
             "One component path illustrates routing, without establishing causal importance.", "",
             "| Node | Group | Lag | Coordinate | Value | Test | Branch |",
             "|---:|---|---:|---:|---:|---|---|"]
    for p in example["path"]:
        lag = "—" if p["group"] == "b" else p["lag"]
        coord = "—" if p["group"] == "X" else p["feature"]
        lines.append(f"| {p['node']} | {p['group']} | {lag} | {coord} | {p['value']} | "
                     f"{code(p['op'] + ' ' + str(p['threshold']))} | {p['branch']} |")
    return lines


def render(bundle, rows, lock, example):
    groups = confirmed(rows, lock)
    out = bundle / "figures"
    out.mkdir(exist_ok=True)
    with plt.style.context(str(STYLE)):
        screen(out, rows)
        comparisons(out, groups, lock)
    primary = key(lock["primary"])
    hist = key(lock["history"])
    delta = stats(groups[primary])[0] - stats(groups[hist])[0]
    lines = ["# SD1.1 · Temporal history at layer 13", "",
             "Can earlier transcoder (TC) features improve prediction of the first unknown greedy token? "
             "Frozen SmolLM2-135M supplied the already emitted token b and the reference token after b "
             "on TinyStories. L counts processed positions through the prefix end and excludes b. "
             "Agreement measures dense-model imitation across 49,152 IDs. TEST stayed sealed.", "",
             f"Locked arm {primary[0]} at L={primary[1]}, recipe {primary[4]}, reached "
             f"{fmt(groups[primary])}% top-1 versus {fmt(groups[hist])}% for {hist[3]} "
             f"at L={hist[1]}. The difference was {delta:+.3f} percentage points. "
             f"The one-point goal was {'met' if delta >= 1-1e-10 else 'unmet'}.", "",
             *lock.get("decisions", []), "",
             "## Paired validation differences", "",
             "Differences and paired 95% document-bootstrap intervals in percentage points. "
             "Temporal evidence requires at least four positive seeds and a positive lower bound "
             "against both the token baseline and the corresponding current control. Dictionary "
             "advantage also requires this evidence against matched RAW and pooled RAW.", "",
             "| Contrast | Difference | 95% interval | Wins / 5 |", "|---|---:|---:|---:|"]
    for c in lock["contrasts"]:
        lines.append(f"| {c['label']} | {100*c['delta']:+.3f} | "
                     f"[{100*c['low']:+.3f}, {100*c['high']:+.3f}] | {c['wins']} |")
    captions = [
        "Development agreement by history length. Each point is one eight-tree forest with a "
        "16,384-leaf total budget, 100,000 examples per training stage and 8,192 SCREEN positions. "
        "At L=1 the TC curves reuse equivalent current fits. The horizontal axis shows discrete settings.",
        "Validation agreement. The shaded row marks the locked primary and the dashed line marks "
        "the token baseline selected on SCREEN. Current uses one position. The baseline can use "
        "another L. Pooled models also use TRAIN. Non-MLP rows are trees except where indicated.",
        "Corrections recover positions missed by the token baseline. Regressions lose positions it got "
        "right. Both use all positions as denominator. Their difference equals the top-1 gain."]
    lines.extend(["", "## Figures", "", "Confirmation uses 500,000 positions per training stage "
                  "and 100,000 fresh validation positions. Points and error bars show mean and sample SD "
                  "over five paired seeds. Deterministic suffix counts appear once.", ""])
    for stem, caption in zip(STEMS, captions):
        lines.extend([f"![{stem}](figures/{stem}.png)", "", f"{caption} [PDF](figures/{stem}.pdf)", ""])
    lines.extend(["## Development improvements", ""])
    if not lock["rounds"]:
        lines.append("No additional improvement round was run.")
    for r in lock["rounds"]:
        lines.extend([f"### Round {r['number']}", ""])
        lines.extend(f"- **{k.capitalize()}** {r[k]}" for k in
                     ("weakness", "hypothesis", "change", "baseline", "criterion", "result"))
        lines.append("")
    lines.extend(["", *path_table(example), "", "## All confirmed routes", "",
                  "Percentage means ± sample SD. Top-5 coverage counts positions where the dense token "
                  "appeared among the five proposals.", "",
                  "| Arm | Input | L | Method | Head | Recipe | Top-1 | Top-5 | Corrections | Regressions |",
                  "|---|---|---:|---|---|---:|---:|---:|---:|---:|"])
    for (a, L, m, kind, recipe), group in sorted(groups.items()):
        desc = LABEL[a].replace("TC", "Random") if m == "RANDOM" else LABEL[a]
        if kind.startswith("suffix-"):
            desc = "Suffix counts"
        values = " | ".join(fmt(group, metric) for metric in ("agreement", "coverage", "corrections", "regressions"))
        lines.append(f"| {a} | {desc} | {L} | {m} | {kind} | {recipe} | {values} |")
    lines.extend(["", "## Limits and recommendation", "",
                  "One model, one layer and one corpus restrict generalization. This single-token study "
                  "cannot establish multi-token behavior or speed. Review paired effects against token, "
                  "current, RAW and neural controls together before deciding whether to proceed.", ""])
    (bundle / "SUMMARY.md").write_text("\n".join(lines))
