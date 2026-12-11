"""Read-only archive audit and single-site replay for corrected BatchTopK."""

import os
from pathlib import Path

import numpy as np
import torch

from ..artifacts import digest, read_json, save_json
from ..dictionary import batch_quality as quality
from ..dictionary.selection import selection_indices
from ..run import cuda
from ..training import save_torch
from . import batchtopk_sources as sources
from . import batchtopk_study as study
from .batchtopk_report import validation_choices

DATASETS = ("dnf", "mnist")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, record):
    if path.exists():
        require(read_json(path) == record, f"Frozen record differs at {path}")
    else:
        save_json(path, record)


def archive(plan):
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / plan["archive"]
    meta, old = sources.completed_source(bundle)
    require(old == Path(os.environ["MLP_RUNS"]) / plan["archive"], "Unexpected archive location")
    for path in (old, bundle):
        sources.verified_file(path / "config.yaml", plan["archive_sha256"])
    require(
        meta["run_id"] == old.name and meta["git_commit"] == read_json(old / "run.json")["git_commit"],
        "Archive revision differs",
    )
    sources.verified_file(old / "test-lock.json", plan["archive_lock_sha256"])
    sources.verified_file(bundle / "source-manifest.json", plan["source_sha256"])
    return old


@torch.no_grad()
def hidden(net, x, y):
    net.eval().requires_grad_(False)
    seen, chunks = [], []
    handle = net.W2.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    try:
        for inputs, targets in zip(x.split(2048), y.split(2048), strict=True):
            logits = net(inputs)
            h = net.hidden(inputs)[1]
            torch.testing.assert_close(h, seen.pop(), rtol=0, atol=0)
            require(h.dtype == torch.float32 and h.shape == (len(inputs), 256), "Expected post-ReLU h1")
            torch.testing.assert_close(net.W2(h), logits)
            torch.testing.assert_close(logits, targets, atol=2e-4, rtol=2e-4)
            chunks.append(h)
    finally:
        handle.remove()
    return torch.cat(chunks)


def verify_export(entry, inputs, targets):
    enc = sources.checked_encoder(entry)
    require(enc.affine.in_features == inputs.shape[1], "Wrong site dimension")
    sources.verify_invariance(enc, inputs)
    saved = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
    selected = selection_indices(saved["history"], entry["settings"], targets["relative_l0"])
    require(
        saved["identity"]["targets"] == targets and selected["selected"] == saved["best_index"],
        "Schema-4 selection mismatch",
    )
    sources.verified_file(entry["metrics_path"], entry["metrics_sha256"])
    for stage in entry["lineage"]:
        sources.verified_file(stage["checkpoint"], stage["sha256"])
    return enc


def check_cache(root, entry, role, bank, encoder):
    folder = root / "features" / entry["id"]
    manifest = read_json(folder / f"{role}.identity.json")
    ident = manifest["identity"]
    expected = {
        "split": role,
        "split_sha256": bank["x"]["sha256"],
        "rows_sha256": bank["x"]["array_sha256"],
        "encoder_sha256": entry["encoder_sha256"],
        "checkpoint_sha256": entry["checkpoint_sha256"],
    }
    if "site" in entry:
        expected.update(site=entry["site"], entry_sha256=study.identity(entry))
    require(expected.items() <= ident.items(), f"Wrong cache for {entry['id']}")
    features = np.load(sources.verified_file(folder / f"{role}.npy", manifest["sha256"]), mmap_mode="r")
    x = np.load(bank["x"]["path"], mmap_mode="r")
    idx = np.linspace(0, len(x) - 1, 32, dtype=int)
    np.testing.assert_allclose(features[idx], encoder(torch.from_numpy(x[idx])).numpy(), rtol=2e-5, atol=2e-6)
    return study.identity(manifest)


def verify_grid(root, plan, source, entry):
    directory = study.dataset_dir(root, entry["dataset"])
    extras = read_json(directory / "refinement.json")["budgets"]
    grid = study.points(plan, len(np.load(source["banks"]["fit"]["x"]["path"], mmap_mode="r")))
    folder = study.model_location(root, entry)
    hashes = {}
    for sweep, budget, options in grid + study.points(plan, 0, extras):
        name = study.identity([sweep, budget, options])[:24] + ".fit.json"
        row = read_json(folder / name)
        expected = {
            "study": sweep,
            "budget": budget,
            "options": options,
            "entry": entry["id"],
            "min_samples_leaf": options.get("min_samples_leaf", 1),
        }
        for key in ("dataset", "objective", "seed", "tree_seed", "replication", "width", "k", "cohort"):
            expected[key] = entry[key]
        if "site" in entry:
            expected["site"] = entry["site"]
        require(all(row[k] == v for k, v in expected.items()), f"Wrong point {folder / name}")
        key = study.fit_key(options, sweep)
        model = read_json(folder / f"{key}.model.json")
        require(
            model["identity"] == study.model_identity(entry, source, options, sweep)
            and model["sha256"] == row["artifact_sha256"]
            and Path(row["artifact"]) == folder / f"{key}.joblib",
            "Wrong tree identity",
        )
        sources.verified_file(row["artifact"], row["artifact_sha256"])
        hashes[name] = digest(folder / name)
    require(set(hashes) == {p.name for p in folder.glob("*.fit.json")}, "Unexpected validation records")
    return hashes


def audit(raw, dataset, plan):
    old = archive(plan)
    sealed = study.check_lock(old, dataset)
    original = study.plan_for(old)
    require(
        all(plan[k] == v for k, v in original.items() if k not in ("version", "sources")), "CART plan drift"
    )
    spec = original["sources"][dataset]
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    source = study.source_for(old, dataset)
    require(
        source == read_json(bundle / plan["archive"] / "source-manifest.json")[dataset], "Archive source drift"
    )
    meta, q = sources.completed_source(bundle / spec["bundle"])
    require(q == Path(os.environ["MLP_RUNS"]) / spec["bundle"], "Unexpected dictionary path")
    sources.verified_file(q / "manifest.json", plan["quality_manifest_sha256"])
    for path in (q, bundle / spec["bundle"]):
        sources.verified_file(path / "config.yaml", plan["quality_sha256"])
    net, (fx, fy, sx, sy), _, recipe = quality.banks(q, dataset, "cpu")
    bench = sources.benchmark_identity(dataset, meta, q)
    require(
        bench == source["teacher"]
        and recipe["evaluation_seeds"] == plan["dictionary_seeds"]
        and recipe["families"] == plan["families"],
        "Benchmark identity mismatch",
    )
    require((len(fx), len(sx)) == ((100000, 20000) if dataset == "dnf" else (50000, 5000)), "Wrong FIT/SELECT")
    directory = study.dataset_dir(raw, dataset)
    directory.mkdir(parents=True, exist_ok=True)
    banks = {}
    for role, x, y, t in sources.teacher_bank(dataset, bench, "development"):
        for current, recorded in zip((x, y, t), study.read_bank(source["banks"][role]), strict=True):
            np.testing.assert_array_equal(current, recorded)
        if role == "fit" or dataset == "dnf":
            a, b = (fx, fy) if role == "fit" else (sx, sy)
            np.testing.assert_array_equal(a.numpy(), x)
            np.testing.assert_array_equal(b.numpy(), y)
        h = hidden(net, torch.from_numpy(x), torch.from_numpy(y))
        banks[role] = study.write_bank(directory, role, h.numpy(), y, t)
    if dataset == "mnist":
        path = sources.verified_file(Path(bench["root"]) / "mnist-select.npz", bench["splits"]["select"])
        with np.load(path) as data:
            np.testing.assert_array_equal(sx.numpy(), data["x"].astype(np.float32) / 255)
            banks["select"] = study.write_bank(
                directory, "select", hidden(net, sx, sy).numpy(), sy.numpy(), data["y"]
            )
    else:
        banks["select"] = banks["validation"]
    require(source["scaler"]["teacher"] == study.positive_variance(fy.numpy()), "FIT logit variance changed")
    entries, failures = sources.cohort_inventory(
        dataset, meta, q, bench, plan["dictionary_seeds"], spec, fx.numpy()
    )
    require(not failures and not source["failures"], str(failures))
    entries += [
        {
            "id": f"{dataset}-raw-r{i}",
            "dataset": dataset,
            "objective": "raw",
            "replication": i,
            "seed": None,
            "cohort": "main",
            "role": "baseline",
            "width": None,
            "k": None,
        }
        for i in range(5)
    ]
    caches = {}
    for e in entries:
        e["tree_seed"] = plan["cart_seeds"][e["replication"]]
        require(e in source["entries"], f"Source record mismatch {e['id']}")
        if e["objective"] != "raw":
            enc = verify_export(e, fx.numpy(), recipe["targets"])
            caches[e["id"]] = {
                role: check_cache(old, e, role, bank, enc) for role, bank in source["banks"].items()
            }
        require(verify_grid(old, plan, source, e) == sealed["validation_records"][e["id"]], "Changed x records")
    require(len(entries) == len(source["entries"]) == 25, "Incomplete x cohort")
    choices = validation_choices(old, plan, datasets=[dataset])
    require(choices == [s for s in sealed["selections"] if s["dataset"] == dataset], "Changed operating points")
    freeze(directory / "refinement.json", read_json(study.dataset_dir(old, dataset) / "refinement.json"))
    (raw / "choices" / dataset).mkdir(parents=True, exist_ok=True)
    for family in plan["families"]:
        choice = read_json(q / "choices" / dataset / f"{family}.json")
        if dataset == "mnist":
            previous = Path(read_json(q / "manifest.json")["reused_run"]["path"])
            require(
                choice == read_json(previous / "choices" / dataset / f"{family}.json"),
                "Changed imported recipe",
            )
        freeze(raw / "choices" / dataset / f"{family}.json", choice)
    prefix = directory / "prefix.pt"
    if prefix.exists():
        previous = torch.load(prefix, weights_only=False, map_location="cpu")
        torch.testing.assert_close(previous.state_dict(), net.W1.state_dict(), atol=0, rtol=0)
    else:
        save_torch(prefix, net.W1)
    record = {
        "dataset": dataset,
        "teacher": bench,
        "scaler": source["scaler"],
        "fit_mean": source["fit_mean"],
        "banks": banks,
        "site": "h1",
        "activation": plan["activation"],
        "recipe": recipe,
        "x_caches": caches,
        "prefix_sha256": digest(directory / "prefix.pt"),
        "state": {k: sources.fingerprint(v.numpy()) for k, v in net.state_dict().items()},
        "x_choices": choices,
        "chains": {f: digest(raw / "choices" / dataset / f"{f}.json") for f in plan["families"]},
    }
    freeze(directory / "audit.json", record)
    print(dataset, "verified", len(entries), "archived sweeps", flush=True)


def train(raw, dataset, family, seed, plan, pilot=False):
    device = cuda()
    directory = study.dataset_dir(raw, dataset)
    audit_record = read_json(directory / "audit.json")
    net = sources.frozen_teacher(dataset, audit_record["teacher"])
    bank = tuple(
        torch.from_numpy(t.copy()).to(device)
        for role in ("fit", "select")
        for t in study.read_bank(audit_record["banks"][role])[:2]
    )
    chain = read_json(
        sources.verified_file(raw / "choices" / dataset / f"{family}.json", audit_record["chains"][family])
    )["chain"]
    prov = audit_record["teacher"]["provenance"] | {
        "site": "h1",
        "activation": plan["activation"],
        "audit_sha256": digest(directory / "audit.json"),
        "git_commit": read_json(raw / "manifest.json")["git_commit"],
        "chain_sha256": study.identity(chain),
    }
    inputs = net.W2.to(device), bank, prov, audit_record["recipe"]
    parent = None
    for i, settings in enumerate(chain, 1):
        group = "evaluation" if i == len(chain) else "evaluation-lineage"
        if pilot:
            group = "smoke"
            settings = settings | {
                "steps": plan["pilot_steps"],
                "min_steps": plan["pilot_steps"],
                "eval_every": 16,
                "lr_warmup": 2,
                "sparsity_warmup": 4,
            }
        parent = quality.run_fit(
            raw, dataset, group, f"h1-{family}-{seed}-{i}", inputs, settings | {"seed": seed}, parent
        )
        require(parent is not None, f"Numerical failure {dataset} {family} {seed}")
        if pilot:
            break


def inventory(raw, dataset, plan):
    directory = study.dataset_dir(raw, dataset)
    record = read_json(directory / "audit.json")
    fit = study.read_bank(record["banks"]["fit"])[0]
    entries, failures = sources.cohort_inventory(
        dataset,
        read_json(raw / "manifest.json"),
        raw,
        record["teacher"],
        plan["dictionary_seeds"],
        {"primary_k": 64},
        fit,
    )
    freeze(directory / "failures.json", failures)
    require(not failures, str(failures))
    old = study.source_for(archive(plan), dataset)
    entries.extend(e.copy() for e in old["entries"] if e["objective"] == "raw")
    for e in entries:
        if e["objective"] != "raw":
            prov = e["checkpoint_provenance"]
            require(
                prov["site"] == "h1" and prov["audit_sha256"] == digest(directory / "audit.json"),
                "Foreign checkpoint",
            )
            verify_export(e, fit, record["recipe"]["targets"])
        e.update(
            site="h1",
            id="h1-" + e["id"],
            tree_seed=plan["cart_seeds"][e["replication"]],
            audit_sha256=digest(directory / "audit.json"),
        )
    freeze(directory / "source.json", record | {"entries": entries, "failures": failures})
