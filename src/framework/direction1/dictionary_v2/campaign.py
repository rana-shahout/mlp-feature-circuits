"""Frozen-teacher dictionary validation and independent CART stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess

import joblib
import numpy as np
import torch
import yaml

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.run import config_for, csv_write, cuda, load_teacher, lock, split
from src.framework.direction1.sensitivity import verify_source
from src.framework.direction1.trees import Replacement, fit_tree
from src.framework.direction1.training import save_torch

from .training import evaluate, fit

FAMILIES = ("sae", "tc", "oa", "joint")
GATES = ("relu", "topk", "batchtopk", "jump")


def register(config, dataset, run_id):
    plan = yaml.safe_load(config.read_text())
    if plan["schema"] != 2:
        raise ValueError("Invalid dictionary campaign schema")
    source = Path(os.environ["MLP_RUNS"]) / "direction1" / plan["datasets"][dataset]
    info, data = verify_source(source)
    root = Path(os.environ["MLP_RUNS"]) / "direction1" / "dictionary-v2" / dataset / run_id
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / "direction1" / f"dictionary-v2-{dataset}" / run_id
    for directory in (root, bundle):
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir()
        (directory/"config.yaml").write_bytes(config.read_bytes())
    (bundle/"logs").mkdir()
    metadata = dict(status="planned", dataset=dataset, source=str(source), bundle=str(bundle),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    config_hash=digest(root/"config.yaml"), teacher_hash=info["checkpoint_hash"],
                    data_hashes=data["hashes"], seeds=plan["seeds"], slurm_job_ids=[], gpu_type=None,
                    checkpoint_paths=[str(source/"teacher.pt")], run_id=run_id)
    metadata["git_commit"] = metadata["commit"]
    save_json(root/"run.json", metadata)
    save_json(bundle/"metadata.json", metadata)
    return root


def context(root):
    meta = read_json(root/"run.json")
    config = root/"config.yaml"
    if digest(config) != meta["config_hash"]:
        raise ValueError("Frozen configuration changed")
    plan = yaml.safe_load(config.read_text())
    source = Path(meta["source"])
    info, data = verify_source(source)
    if info["checkpoint_hash"] != meta["teacher_hash"] or data["hashes"] != meta["data_hashes"]:
        raise ValueError("Source lineage changed")
    return meta, plan, source, info, data


def settings(plan, family, gate, seed, *, coefficient=0, **overrides):
    return plan["training"] | dict(family=family, gate=gate, seed=seed, width=plan["width"],
                  k=plan["target_l0"], alpha=plan["alpha"], beta=plan["beta"],
                  **{"lambda": coefficient}) | {"aux": plan["training"]["aux"] if gate in ("topk", "batchtopk") else 0} | overrides


def train(root, family, smoke=False):
    meta, plan, source, info, data = context(root)
    device = cuda()
    teacher = load_teacher(source, config_for(source), device)
    cache = torch.load(source/"targets.pt", map_location="cpu", weights_only=True)
    fx, sx = [torch.from_numpy(split(source, data, name)[0]).to(device) for name in ("fit","select")]
    fy, sy = [cache[name].to(device) for name in ("fit","select")]
    provenance = {key: meta[key] for key in ("teacher_hash", "data_hashes", "config_hash")}
    provenance["targets_hash"] = info["target_hash"]
    folder = root/("smoke" if smoke else "dictionaries")/family
    folder.mkdir(parents=True, exist_ok=True)

    def train_one(name, parameters):
        target = folder/name
        target.mkdir(exist_ok=True)
        state = target/"state.pt"
        result = target/"metrics.json"
        with lock(target/".lock"):
            if result.exists():
                return read_json(result)
            model, history = fit(parameters, provenance, teacher, fx, fy, sx, sy, state)
            select = evaluate(model, teacher, sx, sy, parameters["batch"])
            # Checkpoint history records progress for the last candidate and the
            # complete deployment state (including the FIT calibration of best).
            stats = dict(settings=parameters, select=select, history=history,
                         matched=abs(select["l0"]-parameters["k"]) <= plan["match_tolerance"],
                         converged=len([item for item in history if item["eligible"]]) > 1
                         and (history[-1]["step"] < parameters["steps"] or
                              max(abs(b["objective"]-a["objective"]) for a,b in
                                  zip(history[-4:-1], history[-3:])) < parameters["min_delta"]),
                         checkpoint=str(state), gpu=torch.cuda.get_device_name(),
                         job_id=os.environ["SLURM_JOB_ID"])
            save_torch(target/"encoder.pt", model.encoder.export())
            save_json(result, stats)
            return stats

    if smoke:
        plan = plan | {"width": 16, "target_l0": 4}
        fx, fy, sx, sy = fx[:128], fy[:128], sx[:64], sy[:64]
        for gate in GATES:
            params = settings(plan, family, gate, plan["seeds"][0], coefficient=.01 if gate in ("relu","jump") else 0,
                              steps=4, min_steps=0, eval_every=2, batch=16, dead_after=32,
                              lr_warmup=0, sparsity_warmup=0)
            train_one(gate, params)
            encoder = torch.load(folder/gate/"encoder.pt", weights_only=False)
            a, b = fx[:32].cpu(), sx[:16].cpu()
            tree, _ = fit_tree(dict(max_depth=None, max_leaf_nodes=4, min_samples_leaf=2, pruning_quantile=None),
                               encoder(a).detach().numpy(), fy[:32].cpu().numpy(), 4043)
            assert Replacement(encoder, tree).predict(b.numpy()).shape == tuple(sy[:16].shape)
        return
    with lock(folder/".family.lock"):
        for gate in GATES:
            coefficient = 0.
            if gate in plan["calibration"]:
                trials = []
                for value in plan["calibration"][gate]:
                    params = settings(plan, family, gate, plan["seeds"][0], coefficient=value,
                                      steps=plan["calibration"]["steps"], min_steps=400, eval_every=200)
                    result = train_one(f"calibrate-{gate}-{value}", params)
                    trials.append(dict(value=value, l0=result["select"]["l0"], main=result["select"]["main"]))
                chosen = min(trials, key=lambda r:(abs(r["l0"]-plan["target_l0"]), r["main"]))
                coefficient = chosen["value"]
                save_json(folder/f"calibration-{gate}.json", dict(trials=trials, chosen=chosen))
            for seed in plan["seeds"]:
                train_one(f"{gate}-{seed}", settings(plan, family, gate, seed, coefficient=coefficient))
        if family == "oa":
            for seed in plan["seeds"]:
                for label, params in (
                    ("legacy-recipe", {"legacy": True, "normalization":"none", "initialization":"random","aux":0}),
                    ("random-unit", {"initialization":"random","aux":0}),
                    ("aligned-unit", {"aux":0}),
                    *((f"topk-k{k}", {"k":k}) for k in (8, 32))):
                    train_one(f"{label}-{seed}", settings(plan, family, "topk", seed, **params))
        save_json(folder/"complete.json", {"family":family})


def fit_trees(root):
    meta, plan, source, _, data = context(root)
    folder = root/"trees"
    folder.mkdir(exist_ok=True)
    with lock(folder/".lock"):
        if (folder/"selection.json").is_file():
            return
        fx, sx = [split(source, data, name)[0] for name in ("fit","select")]
        cache = torch.load(source/"targets.pt", weights_only=True)
        y, sy = cache["fit"].numpy(), cache["select"].numpy()
        candidates = [("raw", None, None)]
        for family in FAMILIES:
            directory = root/"dictionaries"/family
            if not (directory/"complete.json").is_file():
                raise ValueError(f"Incomplete dictionaries for {family}")
            for stats in sorted(directory.glob("*/metrics.json")):
                if not stats.parent.name.startswith("calibrate-"):
                    candidates.append((family+"-"+stats.parent.name,
                                       stats.parent/"encoder.pt", read_json(stats)["settings"]))
        rows = []
        for identifier, path, settings_ in candidates:
            encoder = torch.load(path, weights_only=False) if path else None
            with torch.inference_mode():
                fit_codes = encoder(torch.from_numpy(fx)).numpy() if encoder else fx
                select_codes = encoder(torch.from_numpy(sx)).numpy() if encoder else sx

            def fit_budget(budget):
                export = folder/f"{identifier}-{budget}.joblib"
                record = export.with_suffix(".json")
                if record.is_file():
                    return read_json(record)
                trials = []
                for minimum in plan["trees"]["leaf_minima"]:
                    tree, _ = fit_tree(dict(max_depth=None,max_leaf_nodes=budget,
                                            min_samples_leaf=minimum,pruning_quantile=None),fit_codes,y,4043)
                    error = float(np.square(tree.predict(select_codes)-sy).mean())
                    trials.append((error, int(tree.tree_.node_count), minimum, tree))
                error, nodes, minimum, tree = min(trials, key=lambda row:row[:3])
                atomic(export, lambda target:joblib.dump(Replacement(encoder,tree),target))
                row = dict(id=identifier, settings=settings_, budget=budget, nodes=nodes,
                           select_mse=error, min_leaf=minimum, path=str(export), sha256=digest(export))
                save_json(record, row)
                return row

            budgets = [b for b in plan["trees"]["budgets"] if b is None or b < len(fx)//min(plan["trees"]["leaf_minima"])]
            with ThreadPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK","1"))) as pool:
                rows.extend(pool.map(fit_budget,budgets))
        save_json(folder/"selection.json", rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("init","smoke","fit","trees","report","audit"))
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--family",choices=FAMILIES)
    args=parser.parse_args()
    if args.stage == "init":
        print(register(args.config,args.dataset,args.run_dir.name))
    elif args.stage == "smoke":
        for family in FAMILIES:
            train(args.run_dir,family,smoke=True)
    elif args.stage == "fit":
        index = int(os.environ.get("SLURM_ARRAY_TASK_ID","0"))
        train(args.run_dir,args.family or FAMILIES[index])
    elif args.stage == "trees":
        fit_trees(args.run_dir)
    else:
        from .reporting import audit, report
        (audit if args.stage == "audit" else report)(args.run_dir)


if __name__ == "__main__":
    main()
