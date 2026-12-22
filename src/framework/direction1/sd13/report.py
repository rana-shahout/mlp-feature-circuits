"""Three locked VAL comparisons. Aggregation unit is one fitted seed."""
from collections import defaultdict

import numpy as np

from ..sd12.report import COLORS, PALETTE, STYLE, plt, save

STEMS = ("reranking", "verifier", "paired")
COLOR = {**PALETTE, "JOINT": COLORS["joint"], "base": "#707070"}


def render(bundle, dev, full, lock):
    out = bundle/"figures"
    out.mkdir(exist_ok=True)
    groups = defaultdict(dict)
    for row in full:
        group = groups[row["id"]]
        if row["seed"] in group:
            raise ValueError("Duplicate seed")
        group[row["seed"]] = row
    seeds = sorted(groups["original"])
    if len(seeds) != 5 or any(sorted(g) != seeds for g in groups.values()):
        raise ValueError("Missing paired seed")

    def shared(rep):
        return f"shared-{rep}-{lock['recipe']}"

    def collect(name, fn):
        return np.array([fn(groups[name][seed]) for seed in seeds])

    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(13, 8), layout="constrained")
        routes = [("original", "Original order", "base")]
        for rep in ("history", "RAW", "RANDOM", "TC", "JOINT"):
            label = {"history": "History", "RANDOM": "Random"}.get(rep, rep)
            routes.append((shared(rep), label+" · shared forest", rep))
        for rep in ("TC", "JOINT"):
            routes.extend([(f"rank-{rep}", rep+" · rank forest", rep),
                           (f"shared-{rep}-affine", rep+" · affine", rep),
                           (f"shared-{rep}-mlp", rep+" · MLP", rep)])
        for i, (name, label, rep) in enumerate(routes):
            a = 100*collect(name, lambda r: r["agreement"])
            ax.errorbar(a.mean(), i, xerr=a.std(ddof=1), color=COLOR[rep], fmt="o")
            ax.text(1.02, i, f"{a.mean():.2f}%", va="center", transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(routes)), [v[1] for v in routes])
        ax.invert_yaxis()
        ax.axvline(100*collect("original", lambda r: r["agreement"]).mean(), ls=":", color=COLOR["base"])
        ax.set_title("Selecting one of ten candidates at layer 13")
        ax.set_xlabel("Agreement with the dense model (%, zoomed)  ·  mean ± 1 SD")
        save(fig, out, STEMS[0])

        fig, axes = plt.subplots(1, 2, figsize=(15, 7.8), sharey=True)
        for ax, rep in zip(axes, ("TC", "JOINT")):
            for name, label, color, fmt in [
                ("confidence", "Draft confidence", COLOR["base"], ":v"),
                (shared("history"), "History", COLOR["history"], "-.s"),
                (f"gate-{rep}", "Dedicated gate", "#047960", "--^"),
                (shared(rep), f"{rep} shared", COLOR[rep], "-o"),
            ]:
                x = [25, 50, 75, 100]
                p = collect(name, lambda r: [100*r[str(i)]["precision"] for i in x])
                lost = collect(name, lambda r: [r[str(i)]["counts"][2] for i in x])
                ax.errorbar(lost.mean(0), p.mean(0), xerr=lost.std(0, ddof=1),
                            yerr=p.std(0, ddof=1), fmt=fmt, label=label, color=color)
            ax.set_title(f"{rep}  ·  100%, 75%, 50%, 25% forwarded →", fontsize=20)
            ax.set_xlabel("Correct drafts lost per 100 prefixes", fontsize=19)
            ax.legend(loc="lower right", fontsize=16)
        axes[0].set_ylabel("Precision among forwarded drafts (%)")
        fig.suptitle("Verifying the original draft at layer 13  ·  mean ± 1 SD")
        fig.tight_layout()
        save(fig, out, STEMS[1])

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), layout="constrained")
        for ax, task, title in zip(axes, ("R", "V"), ("Agreement", "Precision at 50% forwarding")):
            pairs = [(shared("JOINT"), shared("TC"), "JOINT − TC", "base")]
            for rep in ("TC", "JOINT"):
                pairs.append((shared(rep), f"masked-{rep}-{lock['recipe']}", f"{rep} − masked", rep))
            for i, (left, right, _, rep) in enumerate(pairs):
                c, = [v for v in lock["contrasts"] if (v["task"],v["left"],v["right"])==(task,left,right)]
                ax.plot([100*c["low"], 100*c["high"]], [i, i], "-", color=COLOR[rep])
                ax.plot(100*c["delta"], i, "o", color=COLOR[rep])
                ax.scatter(100*np.asarray(c["paired"]), i + np.linspace(.12, .32, 5),
                           color=COLOR[rep], marker="|", s=80)
            ax.axvline(0, ls=":", color=COLOR["base"])
            ax.set_yticks(range(3), [v[2] for v in pairs])
            ax.set_ylim(2.55, -.35)
            ax.set_title(title)
            ax.set_xlabel("Paired change (percentage points)", fontsize=19)
        fig.suptitle("Layer 13  ·  mean, 95% document interval and five seeds")
        save(fig, out, STEMS[2])
