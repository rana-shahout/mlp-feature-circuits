"""Inference-only replay of final-output single-site CART and selected dictionary heads."""

import ast
import csv
import math
import os
import sys
from pathlib import Path
from statistics import mean
from collections import defaultdict

import joblib
import torch
import numpy as np

from ..artifacts import read_json, save_json, digest
from ..dictionary.checkpoints import load_dictionary
from . import batchtopk_study as study, batchtopk_sources as src, vector_sources as vs
from . import joint_study, vector_run
from .site_sources import check_cache, hidden, require, freeze, verify_export
from src.models import OriginalMLP

DIRECT = "native_output_head"
RECON = "reconstruction_plus_teacher_suffix"
PROB = "probabilities"


def choose(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["split"] == "validation" and r["study"] in ("depth", "leaf"):
            groups[(r["study"], r["budget"], r["options"])].append(r)
    ranks = {}
    for key, group in groups.items():
        require(sorted(int(a["replication"]) for a in group) == list(range(5)), "Incomplete validation")
        values = tuple(mean(float(a[k]) for a in group) for k in ("nmse", "nodes", "depth"))
        require(all(map(math.isfinite, values)), "Invalid validation scores")
        ranks[key] = values
    best = min(ranks, key=lambda k: (ranks[k], k))
    (endpoint,) = [k for k in groups if k[:2] == ("leaf", "")]
    return {
        label: dict(
            config=k, validation=ranks[k], replicas=sorted(groups[k], key=lambda r: r["replication"])
        )
        for label, k in [("selected", best), ("unrestricted", endpoint)]
    }


def cells(plan):
    return [(d, s, f) for d, fs in plan["inventory"].items() for s in plan["sites"] for f in fs]


def lock(raw, plan):
    groups = defaultdict(list)
    sources = {}
    pinned = read_json(raw / "manifest.json")["parents"]
    for protocol in plan["sources"]:
        bundle = Path(pinned[protocol]["bundle"])
        src.verified_file(bundle / "source-manifest.json", pinned[protocol]["manifest"])
        src.verified_file(bundle / "metrics.csv", pinned[protocol]["metrics"])
        m = read_json(bundle / "metadata.json")
        require(m["status"] == "completed" and m.get("summary_validated_at_utc"), "Unverified parent")
        origin = Path(m["raw"])
        config = study.plan_for(origin)
        require(
            config["protocol"] == protocol
            and digest(bundle / "config.yaml") == digest(origin / "config.yaml") == m["config_sha256"],
            "Wrong original protocol",
        )
        for d in config["datasets"]:
            sources[d] = dict(
                bundle=str(bundle),
                raw=str(origin),
                protocol=protocol,
                commit=m["git_commit"],
                manifest=digest(bundle / "source-manifest.json"),
                metrics=digest(bundle / "metrics.csv"),
                seal=digest(origin / "seal.json"),
                aggregates=digest(bundle / "aggregates.csv"),
            )
        with (bundle / "metrics.csv").open() as file:
            for row in csv.DictReader(file):
                if row["split"] == "validation" and row["study"] in ("depth", "leaf"):
                    groups[tuple(row[k] for k in ("dataset", "site", "objective"))].append(row)
    require(set(groups) == set(cells(plan)), "Missing dataset/site/method")
    result = [
        dict(dataset=d, site=s, objective=f, source=sources[d], trees=choose(groups[d, s, f]))
        for d, s, f in cells(plan)
    ]
    # The two protocols expose threshold- and budget-specific choices, but no common optimum.
    # Store every replica and all source references before opening TEST banks.
    freeze(raw / "choices.json", result)
    freeze(
        raw / "lock.json", dict(choices=digest(raw / "choices.json"), config=digest(raw / "config.yaml"))
    )
    return result


def predictions(model, z, suffix):
    out = {}
    if model.output_head is not None:
        out[DIRECT] = model.output_head(z)
    if model.input_head is not None:
        out[RECON] = suffix(model.input_head(z))
    return out


def score(pred, y, t, scaler, space):
    require(
        np.isfinite(pred).all() and np.isfinite(y).all() and pred.shape == y.shape, "Invalid prediction"
    )
    require(all(math.isfinite(v) and v > 1e-12 for v in scaler.values()), "Degenerate FIT denominator")
    if space == PROB:
        p = torch.from_numpy(y.copy()).softmax(-1).numpy()
        m = study.quality_metrics(pred, p, t, dict(teacher=scaler[PROB]))
        return dict(accuracy=m["accuracy"], agreement=m["agreement"], probability_nmse=m["nmse"])
    return study.quality_metrics(pred, y, t, scaler)


def site_suffix(net, site):
    # The majority adapter exposes exactly the two affine layers of the verified T2.
    require(
        isinstance(net, OriginalMLP)
        and type(net).forward is OriginalMLP.forward
        and [m for m in net.children()] == [net.W1, net.W2]
        and site in ("x", "h1"),
        "Unsupported teacher graph",
    )
    return net if site == "x" else net.W2


def parity(enc, model, u, cached, audit=None):
    z = enc(u)
    for name, other in (("checkpoint", model.encoder(u)), ("cache", cached)):
        mask = (z != 0) != (other != 0)
        if mask.any():
            margin = (enc.scores(u)[mask] - enc.cutoff).abs().max().item()
            raise ValueError(
                f"Feature support mismatch {name}, {int(mask.sum())} flips at most {margin:g} from cutoff"
            )
        if audit is not None:
            audit["support_differences"] = 0
            k = name + "_max_abs"
            audit[k] = max(audit.get(k, 0.0), (z - other).abs().max().item())
        require(torch.equal(z, other), f"Feature value mismatch {name}")
    return cached


def views(root, info, e, vector):
    site, d = e["site"], e["dataset"]
    if vector:
        test = vs.folder(root, e) / "test.json"
        hashes = read_json(root / "test-banks.json")
        require(digest(test) == hashes[e["teacher_sha256"]], "TEST bank changed")
        banks = info["banks"] | {"test": read_json(test)}
        return {k: (v[site], v["x"]) for k, v in banks.items()}

    def bank(s):
        path = study.dataset_dir(root / s, d) / "test.json"
        require(digest(path) == read_json(root / "test-banks.json")[s][d], "TEST hash mismatch")
        return study.source_for(root / s, d)["banks"] | {"test": read_json(path)}

    xs = bank("x")
    return {k: (v, xs[k]) for k, v in bank(site).items()}


@torch.inference_mode()
def evaluate(choice, i):
    source = choice["source"]
    d, s, f = (choice[k] for k in ("dataset", "site", "objective"))
    root = Path(source["raw"])
    vector = source["protocol"] == "cart-vector-majority-v1"
    manifest = read_json(
        src.verified_file(Path(source["bundle"]) / "source-manifest.json", source["manifest"])
    )
    require(digest(root / "seal.json") == source["seal"], "Changed seal")
    base = root if vector else root / s
    if vector:
        seal = vector_run.check_lock(root)
        require(manifest == read_json(root / "inventory.json"), "Wrong locked inventory")
        entries = manifest
    else:
        seal = joint_study.locked(root, s, d)
        info = manifest[s][d]
        require(info == study.source_for(base, d), "Foreign source")
        entries = info["entries"]
    (e,) = [
        e for e in entries if (e["dataset"], e["site"], e["objective"], e["replication"]) == (d, s, f, i)
    ]
    parent_plan = study.plan_for(root)
    cell = (d, s, f, i)
    expected = vs.label(parent_plan, cell) if vector else joint_study.base(parent_plan, *cell)
    require(expected.items() <= e.items(), "Incorrect replica identity")
    directory = study.model_location(base, e)
    if vector:
        checked = read_json(src.verified_file(directory / "checked.json", seal["checks"][e["id"]]))
        info, identity = vs.source(root, e)
        require(identity.items() <= e.items(), "Bank drift")
        net = vs.model_for(info)
        teacher = info["teacher_sha256"]
    else:
        checked = seal["validation_records"][e["id"]]
        src.verified_file(study.dataset_dir(base, d) / "development.json", e["development_sha256"])
        net = src.frozen_teacher(d, info["teacher"])
        teacher = info["teacher"]["teacher_sha256"]
    net.eval().requires_grad_(False)
    suffix = site_suffix(net, s)
    if s == "h1":
        prefix = torch.load(
            src.verified_file(info["prefix"], info["prefix_sha256"]), weights_only=False, map_location="cpu"
        )
        torch.testing.assert_close(net.W1.state_dict(), prefix.state_dict(), atol=0, rtol=0)
    banks = views(root, info, e, vector)
    fit, y, _ = study.read_bank(banks["fit"][0])
    scaler = dict(info["scaler"])
    require(np.isclose(scaler["teacher"], study.positive_variance(y)), "FIT scale")
    space = "continuous_vector" if d == vs.AV else "logits"
    native = (
        e["output_type"]
        if vector
        else (PROB if e.get("target", {}).get("method") == "joint_probs" else space)
    )
    require(native == (PROB if f == "joint_probs" else space), "Wrong training target")
    model = None
    if f != "raw":
        enc = verify_export(e, fit, info["targets"])
        target = torch.from_numpy(y.copy())
        if native == PROB:
            ref = info["probabilities"]["fit"]
            recorded = torch.load(
                src.verified_file(ref["path"], ref["sha256"]), weights_only=True, map_location="cpu"
            )
            torch.testing.assert_close(recorded, target.softmax(-1))
            target = recorded
            scaler[PROB] = study.positive_variance(target.numpy())
        model = load_dictionary(e["checkpoint"], torch.from_numpy(fit.copy()), target)
        require(
            model.settings["family"]
            == ("joint" if f in ("joint_probs", "joint_logits", "joint_vector") else f),
            "Wrong family",
        )
        require(
            (model.output_head is not None) == (f not in ("oa", "sae"))
            and (model.input_head is not None) == (f != "tc"),
            "Head inventory",
        )
        if model.output_head is not None:
            require(
                np.isclose(float(model.variance[1]), study.positive_variance(target.numpy()), rtol=2e-4),
                "Wrong output target variance",
            )
    trees = {}
    for label, point in choice["trees"].items():
        r = point["replicas"][i]
        require(
            int(r["tree_seed"]) == e["tree_seed"]
            and r["seed"] == ("" if f == "raw" else str(e["seed"]))
            and r.get("entry", r.get("id")) == e["id"]
            and Path(r["artifact"]).parent == base / "trees" / e["id"],
            "Wrong CART pairing",
        )
        opts = ast.literal_eval(r["options"])
        cap = int(r["budget"]) if r["budget"] else None
        name = study.identity([r["study"], cap, opts])[:24] + ".fit.json"
        rec = read_json(src.verified_file(directory / name, checked[name]))
        require(
            all(rec[k] == r[k] for k in ("artifact", "artifact_sha256")) and rec["options"] == opts,
            "Unbound CART",
        )
        trees[label] = joblib.load(src.verified_file(r["artifact"], r["artifact_sha256"]))
        tree = trees[label]
        require(
            tree.random_state == e["tree_seed"]
            and tree.get_depth() == int(r["depth"])
            and tree.tree_.node_count == int(r["nodes"])
            and tree.min_samples_leaf == 1,
            "Tree identity",
        )
    output = []
    proof = {}
    for role, (bank, original) in banks.items():
        u, y, t = study.read_bank(bank)
        x, logits, labels = study.read_bank(original)
        require(np.array_equal(y, logits) and np.array_equal(t, labels), "Row order mismatch")
        h = hidden(net, torch.from_numpy(x.copy()), torch.from_numpy(y.copy()))
        if s == "h1":
            np.testing.assert_allclose(h.numpy(), u, atol=2e-5, rtol=2e-5)
        if t.ndim == 2:
            np.testing.assert_array_equal(t, np.abs(x))
            if role == "fit":
                require(np.isclose(scaler["task"], study.positive_variance(t)), "Wrong regression scale")
        proof[role] = dict(view=bank, original=original)
        cache = None
        if model is not None and role != "select":
            cache_id = check_cache(base, e, role, bank, enc)
            proof[role]["cache"] = cache_id
            if not vector and role != "test":
                require(cache_id == seal["caches"][e["id"]][role], "Wrong locked features")
            cache = np.load(base / "features" / e["id"] / (role + ".npy"), mmap_mode="r")
        paths = defaultdict(list)
        codes = []
        for start in range(0, len(u), 2048):
            sl = slice(start, start + 2048)
            z = torch.from_numpy(u[sl].copy())
            if model is not None:
                z = parity(
                    enc,
                    model,
                    z,
                    torch.from_numpy(cache[sl].copy()) if cache is not None else enc(z),
                    proof[role],
                )
                for route, p in predictions(model, z, suffix).items():
                    paths[route].append(p.numpy())
            codes.append(z.numpy())
        if role == "select" and model is not None:
            proof[role].pop("cache_max_abs")
            proof[role]["note"] = (
                "No CART cache on dictionary SELECT. Shared exported code evaluated once per route."
            )
        codes = np.concatenate(codes)
        require(np.isfinite(codes).all(), "Nonfinite features")
        proof[role]["features"] = src.fingerprint(codes)

        def add(route, pred, budget="", **size):
            target = native if route == DIRECT else space
            metrics = score(pred, y, t, scaler, target)
            output.append(
                dict(
                    dataset=d,
                    site=s,
                    objective=f,
                    replication=i,
                    seed=e["seed"],
                    tree_seed=e["tree_seed"],
                    teacher_sha256=teacher,
                    split=role,
                    n_rows=len(t),
                    route=route,
                    target_space=target,
                    budget=budget,
                    entry=e["id"],
                    source=Path(source["bundle"]).name,
                    bank=study.identity(bank),
                    shared_select=study.identity(banks["select"][0]["x"]["array_sha256"])
                    == study.identity(banks["validation"][0]["x"]["array_sha256"]),
                    **size,
                    **metrics,
                )
            )
            return metrics

        add("teacher", y)
        for key, chunks in paths.items():
            add(key, np.concatenate(chunks))
        for label, tree in trees.items():
            r = choice["trees"][label]["replicas"][i]
            m = add(
                "cart",
                tree.predict(codes),
                label,
                nodes=tree.tree_.node_count,
                depth=tree.get_depth(),
                study=r["study"],
                limit=r["budget"] or "unlimited",
                options=r["options"],
                artifact_sha256=r["artifact_sha256"],
            )
            if role == "validation":
                require(
                    np.isclose(m["nmse"], float(choice["trees"][label]["replicas"][i]["nmse"])),
                    "CART validation drift",
                )
    return dict(
        entry=e,
        rows=output,
        proof=proof,
        choice=study.identity(choice),
        job=os.environ.get("SLURM_JOB_ID"),
        host=os.uname().nodename,
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
    )


def summarize(rows):
    from statistics import stdev

    groups = defaultdict(list)
    for r in rows:
        groups[
            tuple(
                r[k] for k in ("dataset", "site", "objective", "split", "route", "budget", "target_space")
            )
        ].append(r)
    for key, g in groups.items():
        require(sorted(a["replication"] for a in g) == list(range(5)), "Incomplete pairs")
        out = dict(
            zip(("dataset", "site", "objective", "split", "route", "budget", "target_space"), key), n=len(g)
        )
        for k in ("accuracy", "agreement", "nmse", "probability_nmse", "function_nmse", "depth", "nodes"):
            if k in g[0]:
                v = [a[k] for a in g]
                out[k] = mean(v)
                out[k + "_sd"] = stdev(v)
        yield out


def gaps(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["entry"], r["split"]][r["route"], r["budget"]] = r
    for g in groups.values():
        for (route, _), r in g.items():
            if route not in (DIRECT, RECON):
                continue
            for budget in ("selected", "unrestricted"):
                c = g["cart", budget]
                require(
                    all(
                        c[k] == r[k] for k in ("teacher_sha256", "bank", "seed", "tree_seed", "replication")
                    ),
                    "Unpaired",
                )
                row = {
                    k: r[k]
                    for k in (
                        "dataset",
                        "site",
                        "objective",
                        "entry",
                        "split",
                        "route",
                        "target_space",
                        "replication",
                        "teacher_sha256",
                        "seed",
                        "tree_seed",
                    )
                }
                for k in ("accuracy", "agreement", "nmse", "function_nmse"):
                    if k in r:
                        row[k] = (r[k] - c[k]) * (1 if k in ("accuracy", "agreement") else -1)
                yield row | dict(
                    budget=budget,
                    tree_options=c["options"],
                    tree_sha256=c["artifact_sha256"],
                    n_rows=r["n_rows"],
                )


def verify_metrics(choices, rows):
    """After locking, compare archived metrics with actual inference on the same split."""
    original = {}
    for src_info in {c["source"]["bundle"]: c["source"] for c in choices}.values():
        path = src.verified_file(Path(src_info["bundle"]) / "metrics.csv", src_info["metrics"])
        with path.open() as file:
            for a in csv.DictReader(file):
                if a["study"] in ("depth", "leaf"):
                    original[a.get("entry", a.get("id")), a["artifact_sha256"], a["split"]] = a
    teachers = {}
    for row in rows:
        pair = (row["dataset"], row["replication"], row["split"])
        require(
            teachers.setdefault(pair, row["teacher_sha256"]) == row["teacher_sha256"], "Unpaired teacher"
        )
        if row["route"] != "cart" or row["split"] == "select":
            continue
        ref = original[row["entry"], row["artifact_sha256"], row["split"]]
        for k in ("nodes", "depth", "accuracy", "agreement", "function_nmse", "nmse"):
            if k in row:
                require(math.isclose(row[k], float(ref[k]), abs_tol=1e-10), f"Archived CART mismatch {k}")


def report(raw, plan, bundle):
    import matplotlib.pyplot as plt
    from .report import write_csv

    choices = locked(raw)
    rows = []
    coverage = []
    for j, choice in enumerate(choices):
        for i in range(5):
            p = raw / f"{j}-{i}.json"
            coverage.append(
                dict(
                    cell=j,
                    replication=i,
                    available=p.is_file(),
                    source=choice["source"],
                    dataset=choice["dataset"],
                    site=choice["site"],
                    objective=choice["objective"],
                )
            )
            if p.exists():
                result = read_json(p)
                e = result["entry"]
                require(
                    result["choice"] == study.identity(choice) and e["replication"] == i, "Stale evaluation"
                )
                for role in ("fit", "select", "validation", "test"):
                    expected = {("teacher", ""), ("cart", "selected"), ("cart", "unrestricted")}
                    if e["objective"] not in ("raw", "sae", "oa"):
                        expected.add((DIRECT, ""))
                    if e["objective"] not in ("raw", "tc"):
                        expected.add((RECON, ""))
                    require(
                        {(r["route"], r["budget"]) for r in result["rows"] if r["split"] == role}
                        == expected,
                        "Missing route",
                    )
                coverage[-1].update(
                    entry=e,
                    sha256=digest(p),
                    proof=result["proof"],
                    job=result["job"],
                    host=result["host"],
                    cpu=result["cpu"],
                )
                rows.extend(result["rows"])
    save_json(bundle / "coverage.json", coverage)
    require(all(a["available"] for a in coverage), "Missing artifacts, see coverage.json")
    verify_metrics(choices, rows)
    ag = list(summarize(rows))
    delta = list(gaps(rows))
    dg = list(summarize(delta))
    for name, records in [
        ("metrics", rows),
        ("aggregates", ag),
        ("paired-deltas", delta),
        ("paired-aggregates", dg),
    ]:
        write_csv(bundle / (name + ".csv"), records)
    save_json(bundle / "choices.json", choices)
    curves = defaultdict(list)
    for source in {c["source"]["bundle"]: c["source"] for c in choices}.values():
        path = src.verified_file(Path(source["bundle"]) / "aggregates.csv", source["aggregates"])
        with path.open() as stream:
            for a in csv.DictReader(stream):
                if a["split"] == "test" and a["study"] in ("depth", "leaf"):
                    curves[a["dataset"], a["site"], a["objective"]].append(a)
    comparisons = []
    lines = [
        "# Trained decoders versus frozen CART",
        "",
        "Do trained decoders recover the task or teacher outputs from exactly the codes given to CART?",
        "",
        "Exploratory evaluation on previously assessed splits. Five paired replicas per point, mean ± sample SD. "
        + plan["selection"],
        "Native heads are affine. Reconstruction retains the full teacher at x or the verified suffix at h1. Neither route establishes mechanistic faithfulness or runtime savings.",
        "Accuracy and agreement gaps subtract CART. NMSE gaps subtract the decoder. Positive favors the decoder. Probability scores use their own FIT variance and have no logit NMSE.",
        "Raw has no decoder. SAE and OA have no direct head. TC has no reconstruction. Classification JOINT regresses probabilities without a decoder softmax. JOINT_logits regresses logits. Absolute JOINT regresses the continuous vector.",
        "[Coverage](coverage.json) · [Locked choices](choices.json) · [Metrics](metrics.csv) · [Paired results](paired-aggregates.csv)",
        "",
    ]
    names = {
        "raw": "Raw",
        "sae": "SAE",
        "oa": "OA",
        "tc": "TC",
        "joint_probs": "JOINT",
        "joint_vector": "JOINT",
        "joint_logits": "JOINT_logits",
    }
    for d, fs in plan["inventory"].items():
        task = "function_nmse" if d == vs.AV else "accuracy"
        scale = 1 if d == vs.AV else 100
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
        parent = Path(next(c["source"]["bundle"] for c in choices if c["dataset"] == d))
        lines += [
            "## " + d,
            "",
            f"[Complete parent curves](../../{parent.parent.name}/{parent.name}/SUMMARY.md)",
            "",
            f"![{d}](figures/{d}.png)",
            "",
            f"[Vector PDF](figures/{d}.pdf)",
            "",
        ]
        for ax, s in zip(axes, plan["sites"]):

            def table(data):
                return {
                    (a["objective"], a["route"], a["budget"], a["split"]): a
                    for a in data
                    if a["dataset"] == d and a["site"] == s
                }

            t = table(ag)
            dif = table(dg)

            def fmt(a, k, m=1):
                return f"{a[k] * m:.4g} ± {a[k + '_sd'] * m:.2g}" if k in a else "N/A"

            teacher = t["raw", "teacher", "", "test"][task] * scale
            specs = {
                c["objective"]: c["trees"]["selected"]["config"]
                for c in choices
                if c["dataset"] == d and c["site"] == s
            }
            ax.axhline(teacher, ls=":", color="black", label="Teacher")
            lines += [
                "### " + s,
                "",
                f"Teacher task score {teacher:.6g}. Task units are "
                + ("function NMSE." if d == vs.AV else "accuracy (%)."),
                "",
                "| Method | Route | FIT task | TEST task | Gap | Agreement | Output NMSE | Nodes / depth |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for n, (route, budget, label, color, marker) in enumerate(
                [
                    (DIRECT, "", "Native", "#0072b2", "o"),
                    (RECON, "", "Reconstruction + suffix", "#009e73", "s"),
                    ("cart", "selected", "CART", "#d55e00", "^"),
                ]
            ):
                ax.plot([], [], marker, color=color, label=label)
                for j, f in enumerate(fs):
                    x = j + (n - 1) * 0.21
                    a = t.get((f, route, budget, "test"))
                    if not a:
                        ax.text(
                            x,
                            0.04,
                            "N/A",
                            rotation=90,
                            transform=ax.get_xaxis_transform(),
                            ha="center",
                            color=color,
                            fontsize=8,
                        )
                        continue
                    ax.errorbar(
                        x, a[task] * scale, yerr=a[task + "_sd"] * scale, fmt=marker, color=color, capsize=4
                    )
                    gap = dif.get((f, route, "selected", "test"), {})
                    nmse = fmt(a, "nmse") if "nmse" in a else "prob " + fmt(a, "probability_nmse")
                    size = fmt(a, "nodes") + " / " + fmt(a, "depth") if route == "cart" else "—"
                    constraint = f" · {specs[f][0]} {specs[f][1] or '∞'}" if route == "cart" else ""
                    lines.append(
                        f"| {names[f]} | {label}{constraint} | {fmt(t[f, route, budget, 'fit'], task, scale)} | {fmt(a, task, scale)} | {fmt(gap, task, scale)} | {fmt(a, 'agreement')} | {nmse} | {size} |"
                    )
            lines += [
                "",
                "The following comparisons use the same frozen code. Sweep counts are descriptive across overlapping settings. They do not select a tree.",
                "",
            ]
            for f in fs:
                for route in (DIRECT, RECON):
                    row = t.get((f, route, "", "test"))
                    if not row:
                        continue
                    sign = 1 if task == "accuracy" else -1
                    panel = curves[d, s, f]
                    count = sum(sign * (row[task] - float(c[task])) > 0 for c in panel)
                    gap = dif[f, route, "selected", "test"]
                    end = dif[f, route, "unrestricted", "test"]
                    fidelity = "probability target only" if "probability_nmse" in row else fmt(gap, "nmse")
                    direct = route == DIRECT
                    flag = (
                        ("native head ahead" if direct else "retained teacher ahead")
                        if gap[task] > 0
                        else ("CART ahead" if gap[task] < 0 else "tied")
                    )
                    comparisons.append(
                        dict(
                            dataset=d,
                            site=s,
                            objective=f,
                            route=route,
                            availability="verified",
                            interpretation=flag,
                            task=task,
                            fit_task=t[f, route, "", "fit"][task],
                            test_task=row[task],
                            teacher=teacher / scale,
                            agreement=row.get("agreement"),
                            target_space=row["target_space"],
                            nmse=row.get("nmse"),
                            probability_nmse=row.get("probability_nmse"),
                            cart_nodes=t[f, "cart", "selected", "test"]["nodes"],
                            cart_depth=t[f, "cart", "selected", "test"]["depth"],
                            cart_task=t[f, "cart", "selected", "test"][task],
                            cart_nmse=t[f, "cart", "selected", "test"]["nmse"],
                            cart_agreement=t[f, "cart", "selected", "test"].get("agreement"),
                            cart_options=specs[f][2],
                            task_gap=gap[task],
                            task_gap_sd=gap[task + "_sd"],
                            logit_or_vector_nmse_gap=gap.get("nmse"),
                            unrestricted_gap=end[task],
                            unrestricted_gap_sd=end[task + "_sd"],
                            favorable=count,
                            settings=len(panel),
                        )
                    )
                    if direct:
                        lines.append(
                            f"- {names[f]} · {flag}. The task gap was {fmt(gap, task, scale)} at the locked setting and {fmt(end, task, scale)} without limits. The head led at {count}/{len(panel)} settings. Teacher NMSE gap · {fidelity}."
                        )
            rec = t["sae", RECON, "", "test"]
            cap = t["sae", "cart", "selected", "test"]
            tc = t["tc", DIRECT, "", "test"]
            tree = t["tc", "cart", "selected", "test"]
            fit = t["tc", DIRECT, "", "fit"]
            direction = (
                "The TC head leads on average. Compare tree budgets and split objectives."
                if (tc[task] - tree[task]) * sign > 0
                else "The TC tree matches or exceeds the head. Check decoder fit and deployment gating before attributing error to the representation."
            )
            lines += [
                "",
                f"TC scores {fmt(fit, task, scale)} on FIT and {fmt(tc, task, scale)} on TEST, versus {fmt(tree, task, scale)} for TEST CART. {direction} SAE with the retained suffix scores {fmt(rec, task, scale)}, versus {fmt(cap, task, scale)} for its tree. This route still uses teacher computation.",
                "",
            ]
            ax.set(
                title=d + " · " + s,
                xticks=range(len(fs)),
                xticklabels=[names[f] for f in fs],
                ylabel="Function NMSE" if d == vs.AV else "Task accuracy (%)",
                xlim=(-0.55, len(fs) - 0.45),
            )
            ax.grid(axis="y", alpha=0.2)
            ax.legend(loc="lower center", fontsize=9, ncol=4, bbox_to_anchor=(0.5, 1.07))
        folder = bundle / "figures"
        folder.mkdir(exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(folder / (d + "." + ext), dpi=300)
        plt.close(fig)
    lines += [
        "A positive native gap motivates testing tree constraints against the unrestricted endpoint. A negative gap points to decoder fit. When both struggle, check FIT versus held-out behavior and calibration before drawing conclusions about information in the code."
    ]
    write_csv(bundle / "fidelity.csv", comparisons)
    lines += [
        "",
        "[Compact fidelity table](fidelity.csv) · [All routes](aggregates.csv) · [Individual gaps](paired-deltas.csv)",
        "",
        "Dictionary SELECT and tree validation coincide for DNF and absolute value. MNIST reserves separate rows and recursive majority uses tree_val. Full sweeps are referenced above. A weak decoder cannot establish that information is absent. FIT errors that persist on held-out rows warrant a training and calibration audit. A small gap with strong scores gives little reason to change the learner at this setting.",
    ]
    (bundle / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def locked(raw):
    seal = read_json(raw / "lock.json")
    require(seal["config"] == digest(raw / "config.yaml"), "Changed plan")
    return read_json(src.verified_file(raw / "choices.json", seal["choices"]))


if __name__ == "__main__":
    raw = Path(sys.argv[2])
    plan = study.plan_for(raw)
    if sys.argv[1] == "audit":
        choices = lock(raw, plan)
        bundle = Path(read_json(raw / "manifest.json")["bundle"])
        save_json(
            bundle / "expected.json",
            [
                dict(
                    cell=j,
                    dataset=c["dataset"],
                    site=c["site"],
                    objective=c["objective"],
                    source=c["source"],
                    replication=i,
                    seed=r["seed"],
                    tree_seed=r["tree_seed"],
                )
                for j, c in enumerate(choices)
                for i, r in enumerate(c["trees"]["selected"]["replicas"])
            ],
        )
    elif sys.argv[1] == "evaluate":
        j = int(os.environ["SLURM_ARRAY_TASK_ID"])
        choice = locked(raw)[j]
        for i in range(5):
            p = raw / f"{j}-{i}.json"
            if not p.exists():
                try:
                    save_json(p, evaluate(choice, i))
                except Exception as exc:
                    save_json(raw / f"missing-{j}-{i}.json", dict(cell=j, replication=i, error=repr(exc)))
                    import traceback

                    traceback.print_exc()
        require(all((raw / f"{j}-{i}.json").exists() for i in range(5)), "Incomplete shard")
    else:
        report(raw, plan, Path(read_json(raw / "manifest.json")["bundle"]))
