"""Offline first-unknown-token plots. SCREEN settings and VAL decisions stay separate."""
from collections import defaultdict
from math import isclose
from statistics import mean, stdev

from ..minimal_cart.report import COLORS, STYLE, plt

STEMS = ("coverage", "reranking", "verifier")
KS = (5, 10, 20, 50)
RATES = (25, 50, 75, 100)
REPS = ("TC", "RAW", "RANDOM", "history")
NAMES = {"TC": "TC", "RAW": "RAW", "RANDOM": "Random features", "history": "History only"}
PALETTE = dict(TC=COLORS["tc"], RAW=COLORS["raw"], RANDOM=COLORS["random"], history="#157ab2")


def save(fig, out, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def ident(task, plan, rep):
    return f"{task}-{plan['source']}-{plan['k']}-{rep}-{plan['kind']}"


def coverage(dev, plan, out):
    # Only the original forest was evaluated over the entire nested grid.
    rep = plan["rep"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4), layout="constrained", sharey=True)
    for ax, source in zip(axes, ("suffix", "forest")):
        rows = [dev[f"R-{source}-{k}-{rep}-rf"] for k in KS]
        base = dev[f"original-{source}"]["agreement"]
        for row in rows:
            if not isclose(row["coverage"] * row["conditional"], row["agreement"], abs_tol=1e-10):
                raise ValueError("Inconsistent conditional agreement")
        for field, label, marker, color, style in [
            ("coverage", "List coverage", "o", "#007561", "-"),
            ("conditional", "Correct if present", "^", "#754492", "--"),
            ("agreement", "Selected top-1", "s", PALETTE[rep], "-"),
        ]:
            ax.plot(KS, [100*r[field] for r in rows], label=label, marker=marker,
                    color=color, linestyle=style)
        ax.axhline(100*base, label="Original top-1", color="#595959", ls=":")
        ax.set_title("Suffix counts" if source == "suffix" else "Token forest")
        ax.set_xticks(KS)
        ax.set_xlabel("Candidate list size (K)")
    axes[0].set_ylabel("Share of prefixes (%)")
    fig.suptitle(f"SCREEN  ·  Initial random forest with {NAMES[rep]}  ·  One seed")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, out, STEMS[0])


def reranking(full, lock, out):
    plan = lock["R"]
    source = plan["source"]
    base = "original-" + source
    best = "original-" + lock["V"]["source"]
    routes = [(base, f"Original ({source})", "#515151")]
    if best != base:
        routes.append((best, f"Best token ({lock['V']['source']})", "#515151"))
    routes.extend((ident("R", plan, rep), NAMES[rep] + " tree", PALETTE[rep]) for rep in REPS)
    routes.extend((ident("R", dict(plan, kind=("evidence_" if plan["kind"]=="evidence" else "")+k), plan["rep"]), NAMES[plan["rep"]] + label,
                   PALETTE[plan["rep"]]) for k, label in (("affine", " affine"), ("mlp", " MLP")))
    routes.append(("direct-mlp", "Full vocabulary MLP", "#252525"))
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True, layout="constrained")
    primary = ident("R", plan, plan["rep"])
    origin = [100*r["agreement"] for r in full[base]]
    for i, (key, name, color) in enumerate(routes):
        values = [100*r["agreement"] for r in full[key]]
        diff = [x-y for x, y in zip(values, origin, strict=True)]
        deterministic = key == "original-suffix"
        if deterministic and len(set(values)) != 1:
            raise ValueError("Suffix predictions changed across seeds")
        for ax, points in zip(axes, (values, diff)):
            if key == primary:
                ax.axhspan(i-.43, i+.43, color=color, alpha=.11)
            single = deterministic and (ax is axes[0] or base == key)
            ax.errorbar(mean(points), i, xerr=None if single else stdev(points),
                        fmt="D" if key == primary else "o", color=color, markersize=9)
    axes[0].set_yticks(range(len(routes)), [label for _, label, _ in routes])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Top-1 agreement (%)")
    axes[1].set_xlabel("Gain over original (pp)")
    axes[1].axvline(0, color="#555555", ls="--", lw=1.5)
    for ax in axes:
        ax.grid(False, axis="y")
        ax.margins(x=.09, y=.07)
        ax.axhline(len(routes)-1.5, lw=1, color="#777777")
    fig.suptitle(f"VAL  ·  {source.title()} list, K = {plan['k']}  ·  Mean ± SD over 5 seeds")
    save(fig, out, STEMS[1])


def verifier(full, plan, out):
    prefix = "baseline-" + plan["source"] + "-"
    routes = [(ident("V", plan, rep), NAMES[rep] + " tree", PALETTE[rep]) for rep in REPS]
    routes += [(prefix+"confidence", "Draft confidence", "#8743a5"),
               (prefix+"random", "Random forwarding", "#008264")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), layout="constrained")
    for (key, label, color), marker, style in zip(routes, "os^DvX", ("-", "--", ":", "-.", "--", ":")):
        for j, ax in enumerate(axes):
            points = []
            for rate in RATES:
                rows = [r[str(rate)] for r in full[key]]
                values = [100*r["precision"] if j == 0 else r["counts"][2] for r in rows]
                single = key.startswith("baseline-suffix-")
                if single and len(set(values)) != 1:
                    raise ValueError("Deterministic suffix control changed")
                points.append((mean(values), stdev(values) if not single else None))
            m, sd = zip(*points)
            ax.errorbar(RATES, m, yerr=None if single else sd, color=color, marker=marker, linestyle=style, label=label)
    for ax in axes:
        ax.set_xticks(RATES)
        ax.set_xlabel("Proposals forwarded (%)")
    axes[0].set_ylabel("Precision (%)")
    axes[1].set_ylabel("Correct drafts lost per 100 prefixes")
    fig.suptitle(f"VAL  ·  {plan['source'].title()} proposals  ·  Mean ± SD over 5 seeds")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.1)
    save(fig, out, STEMS[2])


def render(bundle, dev, full, lock):
    out = bundle / "figures"
    out.mkdir(exist_ok=True)
    screen = {r["id"]: r for r in dev}
    if len(screen) != len(dev):
        raise ValueError("Repeated development records")
    groups = defaultdict(list)
    seeds = sorted({r["seed"] for r in full})
    if len(seeds) != 5:
        raise ValueError("Expected five paired confirmation seeds")
    for row in full:
        groups[row["id"]].append(row)
    for key, rows in groups.items():
        rows.sort(key=lambda r: r["seed"])
        if len(rows) == 1 and (key == "original-suffix" or key.startswith("baseline-suffix-")):
            rows *= 5  # broadcast a constant control for paired subtraction only
        elif [r["seed"] for r in rows] != seeds:
            raise ValueError(f"Missing or repeated confirmation seed for {key}")
    with plt.style.context(str(STYLE)):
        coverage(screen, lock["R"], out)
        reranking(dict(groups), lock, out)
        verifier(dict(groups), lock["V"], out)
