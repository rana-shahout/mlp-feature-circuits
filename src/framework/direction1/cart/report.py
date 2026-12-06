"""SELECT decisions and post-lock reporting for the CART study."""

from collections import defaultdict
import csv
import fcntl
import math
from pathlib import Path
import statistics

from ..artifacts import atomic, read_json, save_json

OBJECTIVES = {"sae": "SAE", "tc": "TC", "oa": "Output-aware SAE", "joint": "Joint"}
COLORS = dict(zip(OBJECTIVES, ("#2777aa", "#bc601d", "#248961", "#a43c80")))
MARKERS = dict(zip(("relu", "topk", "batchtopk", "jump"), ("o", "s", "^", "D")))


def averaged(rows, names, split):
    def moments(values):
        return [statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None]
    return {name: moments([row.get(name, row[split].get(name)) for row in rows]) for name in names}


def cells(entries, rows):
    result = defaultdict(list)
    membership = defaultdict(set)
    for entry in entries:
        settings = entry["settings"]
        seed = settings["seed"] if settings else None
        for row in rows[entry["id"]]:
            key = entry["group"], row["key"]
            if seed in membership[key]:
                raise ValueError("Duplicate seed in aggregation")
            membership[key].add(seed)
            result[key].append(row)
    return result


def select_comparisons(entries, rows):
    groups = cells(entries, rows)
    primary = {e["group"]: e for e in entries if e["primary"]}
    # Compare in common realized node bands, and at fixed permitted depths.
    # Width and target L0 form strata, with realized L0 reported separately.
    ranks = {}
    frontiers = defaultdict(list)
    matched = defaultdict(list)
    for entry in entries:
        if entry["primary"] and entry["metrics"]:
            matched[entry["group"]].append(read_json(entry["metrics"])["select"]["l0"])
    selectable = defaultdict(list)
    for (group, key), trials in groups.items():
        if group not in primary:
            continue
        entry = primary[group]
        p = entry["settings"]
        trial = trials[0]
        values = averaged(trials, ("nodes", "accuracy", "agreement", "nmse"), "select")
        study = trial["study"]
        if study in ("depth","depth_regularized"):
            axis = "depth", trial["budget"]
        else:
            axis = "node_band", math.ceil(math.log2(values["nodes"][0]))
        l0 = matched[group]
        match = "raw" if p is None else ("matched" if l0 and
                all(abs(value-p["k"]) <= .10*p["k"] for value in l0) else "unmatched")
        p = p or {"family":"raw","width":0,"k":0}
        if study in ("constant", "leaf", "refined"):
            frontiers[p["family"], p["width"], p["k"], match].append(
                (values["nodes"][0], -values["accuracy"][0], group, key))
        stratum = (p["family"], p["width"], p["k"], match, *axis)
        rank = (-values["accuracy"][0], values["nmse"][0], values["nodes"][0], group, key)
        if stratum not in ranks or rank < ranks[stratum]:
            ranks[stratum] = rank
            selectable[stratum] = [group, key]
    decisions = [dict(stratum=list(k), group=v[0], key=v[1]) for k, v in selectable.items()]
    for strata, points in sorted(frontiers.items()):
        best = math.inf
        for nodes, neg_accuracy, group, key in sorted(points):
            if neg_accuracy < best:
                decisions.append(dict(stratum=[*strata, "pareto"], group=group, key=key))
                best = neg_accuracy
    return decisions


def index(bundle, manifest, status):
    root = bundle.parents[2]
    path = root / "INDEX.md"
    title = "## Direction 1 — CART Accuracy–Complexity Study"
    with (root / ".index.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        lines = path.read_text().splitlines()
        if title not in lines:
            lines[2:2] = [title, "", "| Dataset / run | Status | Report |", "| --- | --- | --- |", ""]
        lines = [line for line in lines if f"/{bundle.name}/metadata.json)" not in line or not line.startswith("|")]
        rel = bundle.relative_to(root)
        report_link = f"[Summary]({rel}/SUMMARY.md)" if (bundle / "SUMMARY.md").exists() else "Pending"
        lines.insert(lines.index(title) + 4, f'| [{manifest["dataset"]} / {bundle.name}]({rel}/metadata.json) | {status} | {report_link} |')
        atomic(path, lambda tmp: tmp.write_text("\n".join(lines) + "\n"))


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def write(temp):
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    atomic(path, write)


def ordered(trials, mode):
    choices = [r for r in trials if (r["study"] in ("leaf", "refined", "constant")
                                    if mode == "leaf" else r["study"] == "depth")]
    choices.sort(key=lambda r: (r["budget"] is None, r["budget"] or 0))
    if mode != "leaf":
        return choices
    seen, unique = set(), []
    for row in choices:
        signature = tuple(row["seed_nodes"])
        if signature not in seen:
            seen.add(signature)
            unique.append(row)
    return unique


def figures(bundle, groups, teacher, selections):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    folder = bundle / "figures"
    folder.mkdir(exist_ok=True)
    specifications = (
        ("size-accuracy", "leaf", "nodes", "accuracy"),
        ("size-agreement", "leaf", "nodes", "agreement"),
        ("size-nmse", "leaf", "nodes", "nmse"),
        ("size-realized-depth", "leaf", "depth", "accuracy"),
        ("depth-accuracy", "depth", "budget", "accuracy"),
        ("depth-agreement", "depth", "budget", "agreement"),
        ("depth-nmse", "depth", "budget", "nmse"),
        ("depth-nodes", "depth", "budget", "nodes"),
        ("depth-realized-nodes", "depth", "nodes", "accuracy"),
        ("structure-path", "leaf", "path_mean", "accuracy"),
        ("structure-global", "leaf", "features", "accuracy"),
        ("structure-distinct", "leaf", "distinct_mean", "accuracy"),
    )
    labels = {"nodes": "Total nodes", "depth": "Realized maximum depth",
              "budget": "Permitted maximum depth", "accuracy": "TEST task accuracy",
              "agreement": "TEST teacher agreement", "nmse": "TEST output NMSE",
              "path_mean": "Mean executed comparisons", "features": "Globally referenced features",
              "distinct_mean": "Mean distinct features per path"}
    subsets = defaultdict(list)
    for group in groups.values():
        settings = group["settings"]
        if settings is not None and group["stage"] == "anchor":
            subsets[settings["width"], settings["k"]].append(group)
    anchors = list(sorted(subsets))
    depth_max = max(r["budget"] for g in groups.values() for r in g["curves"]
                    if r["study"] == "depth" and r["budget"] is not None)
    def add(ax, group, mode, xkey, ykey):
        p = group["settings"]
        rows = ordered(group["curves"], mode)
        xs = [[r["budget"] if r["budget"] is not None else depth_max + 2, None]
              if xkey == "budget" else r["test"][xkey] for r in rows]
        ys = [r["test"][ykey] for r in rows]
        ax.errorbar([r[0] for r in xs], [r[0] for r in ys],
                    xerr=None if not xs or xs[0][1] is None else [r[1] or 0 for r in xs],
                    yerr=None if not ys or ys[0][1] is None else [r[1] or 0 for r in ys],
                    label=(f'{OBJECTIVES[p["family"]]} · {p["gate"]}' if p else "Raw CART"),
                    color=COLORS[p["family"]] if p else "#333333",
                    marker=MARKERS[p["gate"]] if p else "x",
                    linestyle={"relu": "-", "topk": "--", "batchtopk": "-.", "jump": ":"}.get(p["gate"], "-") if p else "-",
                    linewidth=1, markersize=2.8, capsize=1.5, alpha=.86)

    def finish(ax, xkey, ykey):
        if ykey == "accuracy":
            ax.axhline(teacher["accuracy"], color="#777777", ls=":", label="Teacher")
        if xkey == "nodes":
            ax.set_xscale("log")
        if xkey == "budget":
            marks = [1, 4, 8, 12, 16, depth_max, depth_max + 2]
            ax.set_xticks(marks, [str(x) for x in marks[:-1]] + ["None"])
        ax.set(xlabel=labels[xkey], ylabel=labels[ykey])
        ax.grid(alpha=.2)

    for stem, mode, xkey, ykey in specifications:
        fig, axes = plt.subplots(len(anchors), 4, figsize=(15, 3.7 * len(anchors)), squeeze=False,
                                 layout="constrained")
        for row, key in zip(axes, anchors):
            for ax, family in zip(row, OBJECTIVES):
                add(ax, groups["raw"], mode, xkey, ykey)
                for group in subsets[key]:
                    if group["settings"]["family"] == family:
                        add(ax, group, mode, xkey, ykey)
                finish(ax, xkey, ykey)
                ax.set_title(f"{OBJECTIVES[family]} · width {key[0]} · target {key[1]}")
                ax.legend(fontsize=6)
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"{stem}.{ext}", dpi=300)
        plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    for ax, family in zip(axes, OBJECTIVES):
        subsets = defaultdict(list)
        for row in selections:
            if row["stratum"][0] == family and row["stratum"][-1] == "pareto":
                subsets[tuple(row["stratum"][1:4])].append(row)
        for (width, target, match), curve in subsets.items():
            ax.errorbar([r["test"]["nodes"][0] for r in curve], [r["test"]["accuracy"][0] for r in curve],
                        xerr=[r["test"]["nodes"][1] for r in curve], yerr=[r["test"]["accuracy"][1] for r in curve],
                        label=f"{width}/{target} {match}", marker=".", linewidth=.7, capsize=1.5)
        finish(ax, "nodes", "accuracy")
        ax.set_title(OBJECTIVES[family])
        ax.legend(fontsize=6)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"select-pareto.{ext}", dpi=300)
    plt.close(fig)
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(folder / "all-configurations.pdf") as pdf:
        for key, group in groups.items():
            if key == "raw":
                continue
            fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
            for ax, (_, mode, xkey, ykey) in zip(axes.flat, (specifications[i] for i in (0, 2, 4, 11))):
                add(ax, groups["raw"], mode, xkey, ykey)
                add(ax, group, mode, xkey, ykey)
                finish(ax, xkey, ykey)
            p = group["settings"]
            fig.suptitle(f'{key} · {p["family"]} · {p["gate"]} · {group["stage"]} · '
                         f'width {p["width"]} · target {p["k"]} · n={group["n"]}')
            pdf.savefig(fig)
            plt.close(fig)


def report(raw, manifest, plan, entries):
    from scipy.stats import spearmanr
    from .campaign import fit_rows
    bundle = Path(manifest["bundle"])
    rows, per_seed, quality = {}, [], {}
    for entry in entries:
        ident = entry["id"]
        directory = raw / "trees" / ident
        final = read_json(directory / "test-done.json")
        if ident == "raw":
            teacher = final["teacher"]
        if entry["metrics"]:
            model = read_json(entry["metrics"])
            quality[ident] = {"settings": entry["settings"], "checkpoint": entry["checkpoint"],
                              "encoder": entry["encoder"], "stage": entry["stage"],
                              "converged": model["converged"], "readiness": model["readiness"],
                              "dead": model["training"]["dead"],
                              "dead_fraction": model["training"]["dead"] / entry["settings"]["width"],
                              "l0": model["select"]["l0"], "probe": model["probe"]["select"]["nmse"],
                              **{k: model["select"][k] for k in ("lx", "ly", "oa")},
                              "gaps": {k: None if model["select"][k] is None else model["select"][k] - model["fit"][k]
                                       for k in ("lx", "ly", "oa")}}
        rows[ident] = fit_rows(raw, entry)
        for row in rows[ident]:
            row["test"] = final["trees"][row["key"]]
            per_seed.append(dict(dictionary=ident, group=entry["group"], stage=entry["stage"],
                                 seed=entry["settings"]["seed"] if entry["settings"] else None,
                                 tree=str(directory / f'{row["key"]}.joblib') if row["study"] != "constant" else None,
                                 **{k: v for k, v in row.items() if k not in ("fit", "select", "test")},
                                 **{f"{split}_{k}": v for split in ("fit", "select", "test")
                                    for k, v in row[split].items()}))
    groups = {}
    for entry in entries:
        key = entry["group"]
        groups.setdefault(key, dict(settings=entry["settings"], stage=entry["stage"], n=0, curves=[]))
        groups[key]["n"] += 1
    names = ("nodes", "leaves", "depth", "features", "accuracy", "agreement", "nmse", "path_mean", "distinct_mean")
    for (group, key), trials in cells(entries, rows).items():
        first = trials[0]
        groups[group]["curves"].append(dict(key=key, study=first["study"], budget=first["budget"],
                                            n=len(trials), seed_nodes=[r["nodes"] for r in trials],
                                            select=averaged(trials, names, "select"),
                                            test=averaged(trials, names, "test")))
    coverage, target_rows = [], []
    for key, group in groups.items():
        p = group["settings"] or {}
        for mode in ("leaf", "depth"):
            plotted = ordered(group["curves"], mode)
            original = [r for r in group["curves"] if r["study"] in
                        (("leaf", "refined", "constant") if mode == "leaf" else ("depth",))]
            counts = [len({row["seed_nodes"][i] for row in original}) for i in range(group["n"])]
            coverage.append(dict(group=key, family=p.get("family", "raw"), gate=p.get("gate"),
                                 stage=group["stage"], study=mode, seeds=group["n"],
                                 requested=(len(plan["leaf_budgets"]) + 1 if mode == "leaf" else len(plan["depth_budgets"])),
                                 completed=sum(r["n"] for r in original), feasible_budgets=len(original),
                                 points_plotted=len(plotted), min_distinct=min(counts), max_distinct=max(counts)))
            for metric in ("accuracy", "agreement"):
                targets = sorted(set(plan["targets"] + ([teacher["accuracy"]-.01] if metric == "accuracy" else [])))
                # Teacher-relative target needs the immutable teacher's SELECT
                # accuracy. The TEST-relative value is reported descriptively only.
                for target in targets:
                    passing = [r for r in plotted if r["test"][metric][0] >= target]
                    best = min(passing, key=lambda r: (r["test"]["nodes" if mode == "leaf" else "depth"][0], r["key"])) if passing else None
                    target_rows.append(dict(group=key, study=mode, metric=metric, target=target,
                                            attained=bool(best), budget=best["budget"] if best else None,
                                            nodes=best["test"]["nodes"][0] if best else None,
                                            depth=best["test"]["depth"][0] if best else None))
    associations = []
    for k in (16, 64, 256):
        for family in OBJECTIVES:
            comparable = [row for row in per_seed if row["study"] == "leaf" and row["budget"] == k
                          and row["stage"] == "anchor"
                          and quality[row["dictionary"]]["settings"]["family"] == family]
            for metric in ("lx", "ly", "oa", "probe", "l0", "dead_fraction"):
                pairs = [(quality[r["dictionary"]][metric], r["select_nmse"]) for r in comparable
                         if quality[r["dictionary"]][metric] is not None]
                if len(pairs) > 2:
                    left, right = zip(*pairs)
                    rho = float(spearmanr(left, right).statistic) if len(set(left)) > 1 and len(set(right)) > 1 else None
                    associations.append(dict(family=family, budget=k, quality_metric=metric, n=len(pairs), rho=rho))
    write_csv(bundle / "quality-associations.csv", associations)
    for row in per_seed:
        dictionary=quality.get(row["dictionary"])
        if dictionary:
            row.update(dict_actual_l0=dictionary["l0"],dict_readiness_flags=dictionary["readiness"])
    write_csv(bundle / "metrics.csv", per_seed)
    write_csv(bundle / "coverage.csv", coverage)
    write_csv(bundle / "observed-thresholds.csv", target_rows)
    save_json(bundle / "aggregates.json", groups)
    save_json(bundle / "dictionary-quality.json", quality)
    seal = read_json(raw / "test-lock.json")
    selections = [
        choice | next(r for r in groups[choice["group"]]["curves"] if r["key"] == choice["key"])
        for choice in seal["choices"]]
    save_json(bundle / "select-comparisons.json", selections)
    figures(bundle, groups, teacher, selections)
    primary = [r for r in coverage if r["stage"] == "anchor" and r["study"] == "leaf"]
    text = (f'# CART accuracy–complexity · {manifest["dataset"]}\n\n'
            f'Exploratory evaluation on a previously exposed TEST partition. Teacher accuracy '
            f'{teacher["accuracy"]:.2%}. {len(entries)-1} encoders, {sum(e.get("encoder") is not None and not e.get("encoder_hash") for e in entries)} '
            f'new feature seeds, and {sum(r["study"] != "constant" for r in per_seed)} CART fits. '
            'Error bars are sample standard deviations across dictionary seeds. Raw CART is one fit per budget.\n\n'
            '| Objective | Anchor configurations | Plotted size points (min–max) | Distinct nodes per seed (min–max) |\n'
            '| --- | ---: | ---: | ---: |\n')
    for family, name in OBJECTIVES.items():
        lines = [r for r in primary if r["family"] == family]
        text += (f'| {name} | {len(lines)} | {min(r["points_plotted"] for r in lines)}–{max(r["points_plotted"] for r in lines)} | '
                 f'{min(r["min_distinct"] for r in lines)}–{max(r["max_distinct"] for r in lines)} |\n')
    text += ("\nMain curves are fixed anchors, including dictionaries with readiness failures. The metrics carry actual L0 and readiness flags. SELECT comparisons include Raw CART and any fitted secondary regularizers. Size curves retain one measured budget per distinct vector of seed node counts. "
             "Depth budgets remain separate even when realized sizes coincide. "
             "Refinement uses development-stage sizes. Selective extraction figures report structure and "
             "analytical MACs in the metrics rather than latency.\n\n")
    historical = list(manifest.get("historical_tc", {}).values())
    if historical:
        requested = sorted({r["budgets"] for r in historical})
        realized = sorted({r["distinct_nodes"] for r in historical})
        text += f"The archived v2 TC SELECT fits used {requested} budgets per seed and realized {realized} distinct sizes. These are separate protocols.\n\n"
    for stem, label in (("size-accuracy", "Accuracy versus nodes"), ("depth-accuracy", "Accuracy versus permitted depth"),
                        ("size-nmse", "Output NMSE versus nodes"), ("structure-distinct", "Distinct features per path")):
        text += f"![{label}](figures/{stem}.png)\n\n[PDF](figures/{stem}.pdf)\n\n"
    text += ("[Per-seed metrics and fitted tree paths](metrics.csv) · [Coverage](coverage.csv) · "
             "[Aggregates](aggregates.json) · [Dictionary quality](dictionary-quality.json) · [SELECT associations](quality-associations.csv) · "
             "[SELECT-locked comparisons](select-comparisons.json) · [Exploratory threshold crossings](observed-thresholds.csv) · "
             "[All fixed configurations](figures/all-configurations.pdf) · [Supplementary figures](figures/)\n")
    atomic(bundle / "SUMMARY.md", lambda tmp: tmp.write_text(text))
    metadata = read_json(bundle / "metadata.json")
    metadata.update(status="completed", fit_count=sum(r["study"] != "constant" for r in per_seed))
    save_json(bundle / "metadata.json", metadata)
    index(bundle, manifest, "completed")
