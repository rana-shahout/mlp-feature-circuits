"""Controlled Direction 1 sweeps with immutable teacher and global SELECT lock."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.models import Encoder, FAMILIES
from src.framework.direction1.run import config_for, csv_write, cuda, load_teacher, lock, split
from src.framework.direction1.training import fit_epochs, freeze, train_feature
from src.framework.direction1.trees import Replacement, fit_tree
from src.models import SparseTranscoder


def plan(config):
    """Group sweep memberships by full training identity, excluding seed."""
    result = {}
    width, k = config["width_anchor"], config["k_anchor"]

    def add(family, width, k, axis, value, alpha=1., beta=1., l1=None):
        params = dict(family=family, width=width, k=k, alpha=float(alpha), beta=float(beta),
                      l1=None if l1 is None else float(l1), lr=config["lr"])
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
        row = result.setdefault(key, dict(id=key, params=params, curves=[]))
        row["curves"].append(dict(axis=axis, value=value))

    for family in FAMILIES:
        weights = {"alpha": .5, "beta": .5} if family == "joint" else {}
        for value in config["topk"]:
            add(family, width, None if value == width else value, "A", value, **weights)
        for value in config["widths"]:
            add(family, value, k, "B", value, **weights)
    for value in config["output_beta"]:
        add("output_aware_sae", width, k, "C", value, beta=value)
    for value in config["joint_beta"]:
        add("joint", width, k, "C", value, alpha=1-value, beta=value)
    for value in config["tc_lambda"]:
        add("l1_tc", width, None, "D", value, l1=value)
    return list(result.values())


def source_run(settings):
    return Path(os.environ["MLP_RUNS"]) / "direction1" / settings["source"]


def verify_source(source):
    info = read_json(source / "teacher.json")
    data = read_json(source / "data.json")
    if (info["status"] != "ready" or info["data_hashes"] != data["hashes"]
            or digest(source / "teacher.pt") != info["checkpoint_hash"]
            or digest(source / "targets.pt") != info["target_hash"]):
        raise ValueError("Frozen source provenance mismatch")
    for name, expected in data["hashes"].items():
        if digest(source / f"{name}.npz") != expected:
            raise ValueError(f"Frozen {name} split changed")
    return info, data


def initialize(config_path, dataset, run_id):
    config = yaml.safe_load(config_path.read_text())
    settings = config["datasets"][dataset]
    source = source_run(settings)
    info, data = verify_source(source)
    raw = Path(os.environ["MLP_RUNS"]) / "direction1" / "sensitivity" / dataset / run_id
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / "direction1" / f"sensitivity-{dataset}" / run_id
    for target in (raw, bundle):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.mkdir()
        (target / "config.yaml").write_bytes(config_path.read_bytes())
    (bundle / "logs").mkdir()
    combinations = plan(config)
    tasks = [dict(id="raw", params=None, seed=None)]
    tasks += [row | {"seed": seed} for row in combinations for seed in config["seeds"]]
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = dict(run_id=run_id, source=str(source), bundle=str(bundle), dataset=dataset,
                    git_commit=git, seeds=config["seeds"], slurm_job_ids=[], gpu_type=None,
                    checkpoint_paths=[str(source / "teacher.pt")], teacher_hash=info["checkpoint_hash"],
                    data_hashes=data["hashes"], status="planned", config_hash=digest(raw / "config.yaml"))
    save_json(raw / "run.json", metadata)
    save_json(raw / "plan.json", tasks)
    save_json(bundle / "metadata.json", metadata)
    save_json(bundle / "plan.json", tasks)
    print(f"{raw}|{len(tasks)}")


def context(raw):
    meta = read_json(raw / "run.json")
    if digest(raw / "config.yaml") != meta["config_hash"]:
        raise ValueError("Frozen sweep config changed")
    config = yaml.safe_load((raw / "config.yaml").read_text())
    source = Path(meta["source"])
    info, data = verify_source(source)
    if info["checkpoint_hash"] != meta["teacher_hash"] or data["hashes"] != meta["data_hashes"]:
        raise ValueError("Source differs from registered provenance")
    return meta, config, config["datasets"][meta["dataset"]], source, info, data


def l1_encoder(params, settings, fit, fy, select, sy, variance, checkpoint):
    torch.manual_seed(params["seed"])
    model = SparseTranscoder(fit.shape[1], params["width"], fy.shape[1]).to(fit.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    def loss(x, y):
        z = model.latents(x)
        return (model.decoder(z) - y).square().mean() / variance + params["l1"] * z.sum(1).mean()

    fit_epochs(model, optimizer, fit, settings["feature_batch"], params["seed"],
               settings["feature_epochs"], settings["feature_patience"],
               lambda ids: loss(fit[ids], fy[ids]), lambda: -loss(select, sy),
               checkpoint, post_step=model.normalize_decoder)
    encoder = Encoder(fit.shape[1], params["width"], None, torch.zeros(fit.shape[1])).to(fit.device)
    encoder.affine.load_state_dict(model.encoder.state_dict())
    return freeze(encoder)


def fit_task(raw, index, *, smoke=False, extra=False):
    meta, config, settings, source, info, data = context(raw)
    tasks = read_json(raw / ("extra-plan.json" if extra else "plan.json"))
    task = tasks[index]
    name = "raw" if task["seed"] is None else f'{task["id"]}-{task["seed"]}'
    folder = raw / ("smoke" if smoke else "trials") / name
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder / ".lock"):
        result_path = folder / "selected.json"
        if result_path.exists():
            return
        fit, _ = split(source, data, "fit")
        select, select_labels = split(source, data, "select")
        targets = torch.load(source / "targets.pt", map_location="cpu", weights_only=True)
        if smoke:
            fit, select, select_labels = fit[:128], select[:64], select_labels[:64]
            settings = settings | {"feature_epochs": 1}
        fit_logits = targets["fit"][:len(fit)]
        select_logits = targets["select"][:len(select)]
        variance = info["fit_logit_variance"]
        encoder = None
        gpu = None
        if task["params"]:
            device = cuda()
            gpu = torch.cuda.get_device_name()
            params = task["params"] | {"seed": task["seed"]}
            fx, fy, sx, sy = (torch.as_tensor(x).to(device) for x in
                              (fit, fit_logits, select, select_logits))
            teacher = load_teacher(source, config_for(source), device)
            checkpoint = folder / "fit-state.pt"
            if params["family"] == "l1_tc":
                encoder = l1_encoder(params, settings, fx, fy, sx, sy, variance, checkpoint)
            else:
                encoder, _ = train_feature(params["family"], params, settings, teacher, fx, fy, sx, sy,
                                            fx.mean(0), (float(fx.var(0, unbiased=False).mean()), variance),
                                            checkpoint)
            encoder.cpu()
            with torch.inference_mode():
                fit_codes = encoder(torch.from_numpy(fit)).numpy()
                select_codes = encoder(torch.from_numpy(select)).numpy()
        else:
            fit_codes, select_codes = fit, select
        minimums = settings["min_samples_leaf"]
        budgets = [2, 4] if smoke else config["leaf_budgets"]
        # Beyond this bound both min-leaf settings already saturate.
        eligible = [n for n in budgets if n is None or n < len(fit) // min(minimums)]
        skipped = [n for n in budgets if n not in eligible]
        activity = dict(select_active=float(np.count_nonzero(select_codes, axis=1).mean()),
                        fit_dead=float((~np.any(fit_codes != 0, axis=0)).mean()),
                        select_dead=float((~np.any(select_codes != 0, axis=0)).mean()))

        def one(budget):
            label = str(budget) if budget is not None else "unrestricted"
            record_path = folder / f"{label}.json"
            if record_path.exists():
                return read_json(record_path)
            best = None
            candidates = []
            for leaf in minimums:
                tree, _ = fit_tree(dict(max_depth=None, max_leaf_nodes=budget,
                                        min_samples_leaf=leaf, pruning_quantile=None),
                                   fit_codes, fit_logits.numpy(), 4043)
                pred = tree.predict(select_codes)
                score = float(np.square(pred - select_logits.numpy()).mean() / variance)
                stats = dict(select_nmse=score, min_samples_leaf=leaf, nodes=int(tree.tree_.node_count),
                             select_accuracy=float((pred.argmax(1) == select_labels).mean()))
                candidates.append(stats)
                key = (score, stats["nodes"], leaf)
                if best is None or key < best[0]:
                    best = key, tree, stats
            artifact = folder / f"{label}.joblib"
            atomic(artifact, lambda target: joblib.dump(Replacement(encoder, best[1]), target))
            record = task | best[2] | activity | dict(budget=label, artifact=str(artifact),
                        artifact_sha256=digest(artifact), validation_trials=candidates, gpu=gpu,
                        job=os.environ.get("SLURM_JOB_ID"), fit_rows=len(fit), select_rows=len(select))
            save_json(record_path, record)
            print(f"{name}: saved budget {label}", flush=True)
            return record

        workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), len(os.sched_getaffinity(0)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, eligible))
        save_json(result_path, dict(rows=rows, skipped=skipped, teacher_hash=info["checkpoint_hash"]))


def calibrate(raw):
    """Use only SELECT activity to decide whether to extend the L1 range."""
    _, config, _, _, _, _ = context(raw)
    primary = [task for task in read_json(raw / "plan.json")
               if task["params"] and task["params"]["family"] == "l1_tc"]
    means = {}
    for task in primary:
        name = f'{task["id"]}-{task["seed"]}'
        row = read_json(raw / "trials" / name / "selected.json")["rows"][0]
        means.setdefault(str(task["params"]["l1"]), []).append(row["select_active"])
    means = {key: float(np.mean(values)) for key, values in means.items()}
    span = max(means.values()) - min(means.values())
    extend = span < config["tc_min_select_activity_span"]
    extra = []
    if extend:
        additional = [row for row in plan(config | {"tc_lambda": config["tc_lambda_fallback"]})
                      if row["params"]["family"] == "l1_tc"]
        extra = [row | {"seed": seed} for row in additional for seed in config["seeds"]]
    save_json(raw / "calibration.json", dict(select_activity=means, span=span, extended=extend,
                                            extra_lambda=config["tc_lambda_fallback"] if extend else []))
    save_json(raw / "extra-plan.json", extra)
    for index in range(len(extra)):
        fit_task(raw, index, extra=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("init", "fit", "smoke", "calibrate", "finish", "compare"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--other-run", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "init":
        initialize(args.config, args.dataset, args.run_dir.name)
    elif args.stage == "fit":
        for index in range(args.index, len(read_json(args.run_dir / "plan.json")), args.shards):
            fit_task(args.run_dir, index)
    elif args.stage == "smoke":
        tasks = read_json(args.run_dir / "plan.json")
        fit_task(args.run_dir, 0, smoke=True)
        for family in (*FAMILIES, "l1_tc"):
            index = next(i for i, task in enumerate(tasks) if task["params"] and task["params"]["family"] == family)
            fit_task(args.run_dir, index, smoke=True)
    elif args.stage == "calibrate":
        calibrate(args.run_dir)
    elif args.stage == "finish":
        from src.framework.direction1.sensitivity_report import finish
        finish(args.run_dir)
    else:
        from src.framework.direction1.sensitivity_report import compare
        compare(args.run_dir, args.other_run)


if __name__ == "__main__":
    main()
