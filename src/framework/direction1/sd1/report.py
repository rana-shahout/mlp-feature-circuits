"""SD1 locked plots. All internal agreement and coverage fields are fractions."""
from collections import defaultdict
from statistics import mean, stdev

from ..minimal_cart.report import plt, STYLE, COLORS

METHODS = ("RAW", "RANDOM", "SAE", "TC", "JOINT")
ARMS = {"B": "First unknown token", "A": "Direct · greedy training",
        "O": "Direct · story training"}
STEMS = ("tree-size", "comparisons", "coverage")
SEEDS = [71311, 71317, 71321, 71327, 71333]


def save(fig, out, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def group(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["n"] == 500000:
            groups[tuple(r[k] for k in ("arm", "method", "kind", "role", "width", "cap", "count"))].append(r)
    for key, values in groups.items():
        values.sort(key=lambda x: x["seed"])
        if key[1] == "TOKEN" and len(values) == 1:
            values.extend([values[0]] * 4)
            continue
        if [r["seed"] for r in values] != SEEDS:
            raise ValueError(f"Unpaired results {key}")
    return dict(groups)


def stats(values, metric):
    x = [100 * r[metric] for r in values]
    return mean(x), stdev(x)


def operating(groups, arm, plan):
    def find(m, k, role="plain"):
        choices = [v for (a, method, kind, r, *_), v in groups.items()
                   if (a, method, kind, r) == (arm, m, k, role)]
        if len(choices) != 1:
            raise ValueError((arm, m, k, role, len(choices)))
        return choices[0]
    k = plan["kind"]
    panel = [(m.title() if m == "RANDOM" else m, find(m, k)) for m in METHODS]
    panel += [("RAW pooled", find("RAW", k, "pooled")),
              ("Token history", find("TOKEN", plan["token"], "history")),
              ("Direct affine", find("RAW", "pooled-affine", "head")),
              ("Direct MLP", find("RAW", "pooled-mlp", "head"))]
    return panel


def sizes(rows, plan, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), layout="constrained")
    for ax, m in zip(axes, ["RAW", plan["method"]]):
        w = plan["widths"][m]
        for k, count, name, col, marker in [
                ("CART", 1, "CART", "#333333", "o"),
                ("RF", 16, "Random Forest (16)", "#176eaa", "s"),
                ("ET", 16, "Extra Trees (16)", "#aa4b00", "^")]:
            series = sorted((r for r in rows if r["n"] == 100000 and r["arm"] == "B"
                             and r["method"] == m and r["width"] == w and r["kind"] == k
                             and r["count"] == count), key=lambda r: r["cap"])
            if len(series) != (5 if k == "CART" else 2):
                raise ValueError((m, k))
            ax.plot([r["nodes"] for r in series], [100*r["agreement"] for r in series],
                    marker=marker, label=name, color=col, ms=10)
        ax.set_xscale("log", base=2)
        ax.set_xticks([128, 512, 2048, 8192, 32768], ["128", "512", "2,048", "8,192", "32,768"])
        ax.set_title(m if not w else f"{m} · width {w:,}")
        ax.set_xlabel("Total realized nodes (log scale)")
    lo = min(ax.get_ylim()[0] for ax in axes)
    hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(lo, hi)
    axes[0].set_ylabel("Top-1 agreement (%)")
    fig.suptitle("First unknown token · development sample, one seed", fontsize=25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, out, STEMS[0])


def compare(groups, lock, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 7.8), sharey=True, sharex=True, layout="constrained")
    for ax, (arm, title) in zip(axes, ARMS.items()):
        plan = lock[arm]
        panel = operating(groups, arm, plan)
        for i, (label, values) in enumerate(panel):
            x, sd = stats(values, "agreement")
            color = COLORS.get(values[0]["method"].lower(), "#685142")
            ax.errorbar(x, -i, xerr=sd, marker="o" if i < 6 else "D", ms=11,
                        color=color, linestyle="none", elinewidth=2)
        ax.set_yticks(range(0, -len(panel), -1), [p[0] for p in panel])
        ax.set_title(f"{title}\n{plan['kind']} · {plan['count']} {'tree' if plan['count']==1 else 'trees'} · cap {plan['cap']:,}", fontsize=19)
        ax.axhline(-5.5, color="0.6", lw=1)
        ax.set_xlabel("Agreement (%)", fontsize=19)
        ax.margins(y=.1, x=.12)
    fig.suptitle("Layer 13 · locked validation comparisons\nMean top-1 agreement ± sample SD across five paired fits", fontsize=22)
    save(fig, out, STEMS[1])


def coverage(groups, plan, out):
    panel = operating(groups, "B", plan)
    fig, ax = plt.subplots(figsize=(13, 7), layout="constrained")
    for i, (label, values) in enumerate(panel):
        (x, sx), (y, sy) = [stats(values, metric) for metric in ("agreement", "coverage")]
        ax.plot([x, y], [-i, -i], color="0.77", lw=3)
        for metric, point, sd, col, symbol in [("Top-1 agreement", x, sx, "#165687", "o"),
                                               ("Top-5 coverage", y, sy, "#ac4900", "s")]:
            ax.errorbar(point, -i, xerr=sd, color=col, marker=symbol, ms=11,
                        label=metric if i == 0 else None, linestyle="none")
    ax.set_yticks(range(0, -len(panel), -1), [p[0] for p in panel])
    ax.set_xlabel("Fraction of validation prefixes (%)")
    ax.set_title("First unknown token · one proposal versus five candidates\nMean ± sample SD across five paired fits", fontsize=22)
    fig.legend(loc="outside lower center", ncol=2)
    save(fig, out, STEMS[2])


def token(x):
    return repr(x).replace("|", "&#124;")


def render(bundle, rows, lock, example):
    out = bundle / "figures"
    out.mkdir(exist_ok=True)
    groups = group(rows)
    plan = lock["B"]
    with plt.style.context(str(STYLE)):
        sizes(rows, plan, out)
        compare(groups, lock, out)
        coverage(groups, plan, out)
    primary = operating(groups, "B", plan)[METHODS.index(plan["method"])][1]
    point, spread = stats(primary, "agreement")
    lines = ["# Can one layer 13 state predict the first unknown token?", "",
             f"The development finalist was {plan['method']} at width {plan['width']:,} with "
             f"{plan['kind']} ({plan['count']} trees, total leaf cap {plan['cap']:,}). "
             f"Validation agreement was **{point:.3f}% ± {spread:.3f} pp**.", "",
             "SmolLM2-135M is frozen. The primary experiment appends the embedding of the known "
             "greedy emission b to the head input. Its target is the dense greedy ID on the prefix "
             "extended with b. Only that unknown token counts. Direct experiments estimate b from "
             "the original layer input or its features alone. Token history controls use IDs. "
             "Terminal b cases are excluded. Terminal targets remain valid. TEST stayed sealed.", "",
             "## Primary paired evidence", ""]
    clear = True
    for ref, label in (("raw", "Matched RAW"), ("token", "Locked token history"), ("pooled", "Pooled RAW sensitivity")):
        d = [r["delta_"+ref] for r in primary]
        lo, hi = (primary[0][ref+"_"+side] for side in ("low","high"))
        wins = sum(v > 0 for v in d)
        if ref != "pooled":
            clear &= wins >= 4 and lo > 0
        lines.append(f"- {label} · {mean(d)*100:+.3f} pp, paired 95% document bootstrap "
                     f"[{lo*100:+.3f}, {hi*100:+.3f}] pp, {wins}/5 positive differences.")
    lines += ["", ("The feature advantage criterion passed." if clear else
                   "The evidence did not meet the feature advantage criterion."), "",
              "The criterion compares matched RAW and history. Check pooled RAW before attributing any gain to supervised features.", "",
              "## Screening and confirmation", ""]
    for stem, caption in zip(STEMS, [
            "Development agreement on SCREEN, one seed and 100,000 positions per training stage. "
            "The selected feature width and RAW use the full CART grid and the 16-tree slices "
            "of Random Forest and Extra Trees. All ensemble counts are in metrics.csv.",
            "Fresh validation after 500,000 positions per training stage. Each panel uses its own "
            "locked tree family and total leaf cap. RAW pooled and both direct neural controls "
            "use TRAIN and FIT. Direct diagnostics earn no proposal credit.",
            "First unknown token on the same validation prefixes. Coverage counts the dense ID "
            "anywhere in the five ranked candidates. Only the first choice contributes to agreement."]):
        lines += [f"![{stem}](figures/{stem}.png)", "", caption + f" [PDF](figures/{stem}.pdf)", ""]
    lines += ["## One CART proposal", "",
              f"Validation row {example['index']} · {example['method']} width {example['width']} · seed {SEEDS[0]}.",
              "", f"Prefix {token(example['prefix'])}", "",
              f"Known b {token(example['b'])}. Proposal {token(example['proposed'])} "
              f"(ID {example['proposal']}). Dense target {token(example['y'])}.", "",
              "| Node | Coordinate | Value | Threshold | Branch |", "|---:|---|---:|---:|---|"]
    for s in example["path"]:
        j = s["feature"]
        coord = f"Feature {j}" if j < example["width"] else f"Embedding {j-example['width']}"
        lines.append(f"| {s['node']} | {coord} | {s['value']:.8g} | {s['threshold']:.8g} | {s['branch']} |")
    lines += ["", "## Confirmation details", "",
              "Agreement and coverage use all eligible positions. Story accuracy in the primary "
              "arm is conditional on b matching the observed continuation and a following token "
              f"being available ({primary[0]['observed_n']:,} positions). Direct arms use all eligible "
              "next tokens. Values show means ± sample SD over five paired seeds. Deterministic "
              "history controls are repeated identically. Depth is the maximum over component trees "
              "before averaging across fits. Ceilings use empirical top-L target mass for a single "
              "tree with L realized leaves. RF denotes Random Forest and ET denotes Extra Trees.", ""]
    for arm, title in ARMS.items():
        lines += [f"### {title}", "",
                  "| Program | Width | Trees | Leaf cap | Top-1 % | Top-5 % | Story % | Nodes | Depth | Unique proposals | Ceiling % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for (a,m,k,r,w,l,c), v in sorted(groups.items()):
            if a != arm:
                continue
            cells = [f"{m} {k} {r}",w or "–",c or "–",l or "–"]
            for metric in ("agreement","coverage","accuracy"):
                avg, sd = stats(v, metric)
                cells.append(f"{avg:.3f} ± {sd:.3f}")
            for field in ("nodes","depth","distinct","ceiling"):
                cells.append(f"{mean(x[field] for x in v)*(100 if field=='ceiling' else 1):.2f}"
                             if field in v[0] else "–")
            lines.append("| " + " | ".join(map(str,cells)) + " |")
        lines.append("")
    lines += ["## Decision", "",
              "Review the paired tree results against direct neural and token history controls before "
              "deciding whether a further experiment is justified. This offline study of one layer "
              "and one corpus cannot establish sequence acceptance, nonlinear necessity, distribution "
              "preservation or speedup. Await Rana’s scientific review.", ""]
    (bundle/"SUMMARY.md").write_text("\n".join(lines))
