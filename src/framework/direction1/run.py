"""Run storage, training stages, and SELECT-only model selection."""

import csv
import fcntl
import io
import os
import re
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.config import load_config
from src.framework.direction1.data import digits_splits, generate, labels
from src.framework.direction1.models import FAMILIES, make_teacher
from src.framework.direction1.training import cpu_state, freeze, predictions, save_torch, train_feature, train_teacher
from src.framework.direction1.trees import Replacement, costs, feature_settings, fit_tree, tree_settings


@contextmanager
def lock(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda target: target.write_text(stream.getvalue()))


def lineage(config):
    return {key: config[key] for key in ("data", "teacher")}


def init(config_path, run_id, *, publish=True):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Invalid run ID")
    config = load_config(config_path)
    root = Path(os.environ["MLP_RUNS"]) / "direction1"
    root.mkdir(parents=True, exist_ok=True)
    run = root / run_id
    run.mkdir()
    bundle = None
    if publish:
        directory = Path(os.environ["MLP_POOL_ROOT"]) / "results" / "direction1" / ("digits8x8" if config["data"].get("benchmark") else "two-layer-teacher")
        directory.mkdir(parents=True, exist_ok=True)
        bundle = directory / run_id
        bundle.mkdir()
        (bundle / "logs").mkdir()
        (bundle / "config.yaml").write_bytes(config_path.read_bytes())
    (run / "config.yaml").write_bytes(config_path.read_bytes())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save_json(run / "run.json", dict(run_id=run_id, status="planned", git_commit=commit,
              config_hash=digest(run/"config.yaml"), bundle=str(bundle) if bundle else None))
    if bundle:
        metadata = read_json(run / "run.json")
        metadata.update(seeds={"formula": config["data"].get("formula_seed"), "data": config["data"]["data_seed"],
                               "teacher": config["teacher"]["seed"], "feature": config["search"]["feature_seeds"]},
                        slurm_job_ids=[], checkpoint_paths=[], gpu_type=None)
        save_json(bundle / "metadata.json", metadata)
    return run


def config_for(run):
    metadata = read_json(run / "run.json")
    if digest(run / "config.yaml") != metadata["config_hash"]:
        raise ValueError("Frozen configuration changed")
    return load_config(run / "config.yaml")


def dataset(run, config):
    manifest = run / "data.json"
    if manifest.is_file():
        return read_json(manifest)
    settings = config["data"]
    if settings.get("benchmark") == "digits8x8":
        splits = digits_splits(settings)
        details = {"source": "sklearn.datasets.load_digits", "preprocessing": "pixels / 16",
                   "split_row_ids": {name: ids.tolist() for name, (_, _, ids) in splits.items()}}
    else:
        clauses, inputs = generate(settings)
        splits = {name: (x, labels(x, clauses), None) for name, x in inputs.items()}
        details = {"clauses": clauses, "distribution": "Uniform bits mixed with clause injection"}
    hashes = {}
    for name, (x, y, _) in splits.items():
        path = run / f"{name}.npz"
        atomic(path, lambda target: target.write_bytes(npz(x, y)))
        hashes[name] = digest(path)
    data = details | {"settings": settings, "hashes": hashes,
                      "counts": {name: len(x) for name, (x, _, _) in splits.items()}}
    save_json(manifest, data)
    return data


def npz(x, y):
    stream = io.BytesIO()
    np.savez(stream, x=x, y=y)
    return stream.getvalue()


def split(run, data, name):
    path = run / f"{name}.npz"
    if digest(path) != data["hashes"][name]:
        raise ValueError(f"Data hash mismatch: {name}")
    with np.load(path) as bank:
        return bank["x"].astype(np.float32), bank["y"]


def cuda():
    if "SLURM_JOB_ID" not in os.environ or not torch.cuda.is_available():
        raise RuntimeError("Training requires a visible CUDA GPU inside a Slurm allocation")
    print(f"device=cuda gpu={torch.cuda.get_device_name()} torch={torch.__version__} host={socket.gethostname()}",
          flush=True)
    return torch.device("cuda")


def teacher_stage(run, config, reuse=None):
    with lock(run / ".teacher.lock"):
        if (run / "teacher.json").exists():
            print("Reusing frozen teacher recorded in this run", flush=True)
            return read_json(run / "teacher.json")
        device = cuda()
        data = dataset(run, config)
        fx, fl = split(run, data, "fit")
        sx, sl = split(run, data, "select")
        fit, fit_labels, select, select_labels = [torch.from_numpy(a).to(device) for a in (fx, fl, sx, sl)]
        if reuse is None:
            model, history, score = train_teacher(config, fit, fit_labels, select, select_labels, run)
        else:
            source = read_json(reuse / "teacher.json")
            if source["lineage"] != lineage(config) or source["data_hashes"] != data["hashes"]:
                raise ValueError("Reused teacher lineage or data split differs")
            model = load_teacher(reuse, config, device)
            score = float(balanced_accuracy_score(sl, predictions(model, select).argmax(-1).cpu()))
            history = []
        ready = score >= config["teacher"]["readiness"]
        metadata = dict(status="ready" if ready else "shortfall", select_balanced_accuracy=score,
                        history=history, lineage=lineage(config), data_hashes=data["hashes"],
                        fit_rows=len(fit), select_rows=len(select), device=str(device),
                        gpu=torch.cuda.get_device_name(), job_id=os.environ["SLURM_JOB_ID"],
                        reused_from=str(reuse) if reuse else None)
        if ready:
            fit_logits = predictions(model, fit).cpu()
            select_logits = predictions(model, select).cpu()
            metadata["fit_logit_variance"] = float(fit_logits.var(0, unbiased=False).mean())
            save_torch(run / "targets.pt", {"fit": fit_logits, "select": select_logits})
            metadata["target_hash"] = digest(run / "targets.pt")
        save_torch(run / "teacher.pt", cpu_state(model))
        metadata["checkpoint_hash"] = digest(run / "teacher.pt")
        save_json(run / "teacher.json", metadata)
        print(f"teacher status={metadata['status']} SELECT balanced_accuracy={score:.5%}", flush=True)
        return metadata


def load_teacher(run, config, device):
    checkpoint = run / "teacher.pt"
    metadata = read_json(run / "teacher.json")
    if digest(checkpoint) != metadata["checkpoint_hash"]:
        raise ValueError("Teacher checkpoint hash mismatch")
    model = make_teacher(config["data"]["input_dim"], config["teacher"]["hidden"],
                         10 if config["data"].get("benchmark") == "digits8x8" else 2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return freeze(model.to(device))


def subset(size, limit, seed):
    return slice(None) if limit is None else np.sort(np.random.default_rng(seed).choice(size, limit, replace=False))


def search_group(run, config, family):
    group = run / family
    group.mkdir(exist_ok=True)
    with lock(group / ".lock"):
        if (group / "complete.json").exists():
            return
        _search_group(run, config, family, group)


def _search_group(run, config, family, group):
    teacher_meta = read_json(run / "teacher.json")
    if teacher_meta["status"] != "ready":
        raise RuntimeError("Teacher readiness gate has not passed")
    data = read_json(run / "data.json")
    if teacher_meta["data_hashes"] != data["hashes"]:
        raise ValueError("Teacher data lineage mismatch")
    options = config["search"]
    cpus = len(os.sched_getaffinity(0))
    if options["tree_workers"] > cpus:
        raise ValueError(f"Requested {options['tree_workers']} tree workers, allocation has {cpus} CPUs")
    device = torch.device("cpu") if family == "raw" else cuda()
    teacher = load_teacher(run, config, device)
    x, _ = split(run, data, "fit")
    select, _ = split(run, data, "select")
    tx, ts = [torch.from_numpy(a).to(device) for a in (x, select)]
    if digest(run / "targets.pt") != teacher_meta["target_hash"]:
        raise ValueError("Frozen teacher target hash mismatch")
    targets = torch.load(run / "targets.pt", map_location="cpu", weights_only=True)
    y, sy = targets["fit"].numpy(), targets["select"].numpy()
    ty, tsy = targets["fit"].to(device), targets["select"].to(device)
    variance = teacher_meta["fit_logit_variance"]
    if variance <= 0:
        raise ValueError("Teacher has constant FIT logits")
    center = tx.mean(dim=0)
    xvar = float(tx.var(dim=0, unbiased=False).mean())
    train_rows = subset(len(x), options["feature_fit_rows"], options["seed"])
    tree_rows = subset(len(x), options["tree_fit_rows"], options["seed"])
    n_tree = options["raw_trials"] if family == "raw" else options["tree_trials"]
    tree_candidates = list(tree_settings(options, n_tree))
    total_started = time.monotonic()
    config_elapsed = []

    def candidate(tag, settings, indices=None):
        folder = group / tag
        folder.mkdir(exist_ok=True)
        result_path = folder / "metrics.json"
        if result_path.exists():
            return read_json(result_path)
        started = time.monotonic()
        encoder, history = None, []
        if settings is not None:
            encoder_path = folder / "encoder.pt"
            if encoder_path.exists():
                encoder = torch.load(encoder_path, map_location="cpu", weights_only=False)
                history = read_json(folder / "training.json")
            else:
                encoder, history = train_feature(family, settings, options, teacher,
                    tx[train_rows], ty[train_rows], ts, tsy, center, (max(xvar, 1e-12), variance),
                    folder / "fit-state.pt")
                encoder.cpu()
                save_json(folder / "training.json", history)
                save_torch(encoder_path, encoder)
            with torch.inference_mode():
                fit_codes = predictions(encoder, torch.from_numpy(x[tree_rows])).numpy()
                select_codes = predictions(encoder, torch.from_numpy(select)).numpy()
        else:
            fit_codes, select_codes = x[tree_rows], select

        def one(index):
            tick = time.monotonic()
            path = folder / f"tree-{index}.joblib"
            row = folder / f"tree-{index}.json"
            if row.exists():
                return read_json(row)
            fitted, alpha = fit_tree(tree_candidates[index], fit_codes, y[tree_rows], options["seed"])
            pred = fitted.predict(select_codes)
            mse = float(np.square(pred - sy).mean())
            replacement = Replacement(encoder, fitted)
            inventory = costs(teacher, replacement, select[:2048])
            record = {"family": family, "feature_id": tag, "feature": settings,
                      "tree_index": index, "tree": tree_candidates[index], "ccp_alpha": alpha,
                      "select_mse": mse, "select_nmse": mse / variance, **inventory,
                      "feature_fit_rows": len(tx[train_rows]) if encoder is not None else 0,
                      "feature_examples_seen": sum(epoch["seen_rows"] for epoch in history),
                      "tree_fit_rows": len(fit_codes), "select_rows": len(select),
                      "fit_seconds": time.monotonic() - tick, "artifact": str(path.relative_to(run))}
            atomic(path, lambda target: joblib.dump(replacement, target))
            save_json(row, record)
            return record

        with ThreadPoolExecutor(max_workers=options["tree_workers"]) as pool:
            records = list(pool.map(one, range(n_tree) if indices is None else indices))
        save_json(result_path, records)
        elapsed = time.monotonic() - started
        config_elapsed.append(elapsed)
        print(f"{family} {tag} complete seconds={elapsed:.1f} trees={len(records)} "
              f"best_select_nmse={min(r['select_nmse'] for r in records):.5f}", flush=True)
        return records

    configurations = [None] if family == "raw" else list(feature_settings(options, family))
    exploration = []
    for index, settings in enumerate(configurations):
        exploration.extend(candidate(f"explore-{index:02}", settings))
        if config_elapsed and index < 3:
            estimate = np.mean(config_elapsed) * max(0, len(configurations)-index-1)
            print(f"{family} remaining exploration estimate={estimate/60:.1f} minutes", flush=True)
    selected = shortlist(exploration, options["shortlist_per_family"])
    repeats = []
    if family != "raw":
        best_features = {}
        for row in selected:
            best_features.setdefault(row["feature_id"], []).append(row)
        for feature_id, rows in best_features.items():
            for seed in options["feature_seeds"][1:]:
                settings = rows[0]["feature"] | {"seed": seed}
                repeats.extend(candidate(f"{feature_id}-seed-{seed}", settings,
                                         sorted({r["tree_index"] for r in rows})))
    save_json(group / "complete.json", dict(exploration=exploration, selected=selected, repeated=repeats,
              checkpoint_hash=teacher_meta["checkpoint_hash"], fit_logit_variance=variance, device=str(device),
              seconds_current_attempt=time.monotonic() - total_started, job_id=os.environ.get("SLURM_JOB_ID")))


def shortlist(rows, feature_limit):
    """Retain a SELECT Pareto sample over tree nodes and final-logit NMSE."""
    frontier = []
    for row in sorted(rows, key=lambda r: (r["nodes"], r["select_nmse"], r["macs"])):
        if not frontier or row["select_nmse"] < frontier[-1]["select_nmse"]:
            frontier.append(row)
    # Include the lowest SELECT error, then spread node budgets over that frontier.
    chosen = []
    feature_ids = set()
    for index in np.linspace(len(frontier)-1, 0, min(4, len(frontier)), dtype=int):
        row = frontier[index]
        key = row["feature_id"]
        if key in feature_ids or len(feature_ids) < feature_limit:
            chosen.append(row)
            feature_ids.add(key)
    return sorted(chosen, key=lambda r: r["nodes"])
