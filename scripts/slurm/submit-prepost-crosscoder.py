"""Register the campaign and submit the pilot or quality campaign."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.repair_report import index


DATASETS = ("dnf", "mnist", "absolute_value")


def register():
    config = Path("configs/framework/prepost-crosscoder-v1.yaml")
    plan = yaml.safe_load(config.read_text())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    prefix = Path("direction1/prepost-crosscoder-v1") / run_id
    raw = Path(os.environ["MLP_RUNS"]) / prefix
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / prefix
    for folder in (raw, bundle):
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir()
        (folder / "config.yaml").write_bytes(config.read_bytes())
    (bundle / "logs").mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (raw / "code").mkdir()
    with subprocess.Popen(["git", "archive", commit, "src"], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "xf", "-", "-C", str(raw / "code")], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Could not snapshot committed code")
    manifest = dict(run_id=run_id, raw=str(raw), bundle=str(bundle), git_commit=commit,
                    config_sha256=digest(config))
    save_json(raw / "manifest.json", manifest)
    save_json(bundle / "metadata.json", manifest | dict(status="planned", seeds=[
        plan["development_seed"], *plan["confirmation_seeds"]], slurm_job_ids=[], jobs=[],
        gpu_type="l40s", checkpoint_paths=[]))
    index(bundle, "planned", heading="## Pre/post MLP crosscoder quality")
    return raw


def launch(raw, phase):
    manifest = read_json(raw / "manifest.json")
    bundle = Path(manifest["bundle"])
    record = bundle / "metadata.json"
    meta = read_json(record)
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    if phase == "campaign":
        estimates = {}
        for dataset in DATASETS:
            pilot, = (raw / dataset / "pilot").glob("*/metrics.json")
            measured = read_json(pilot)
            if "failure" in measured or measured["final_step"] != plan["pilot_steps"]:
                raise ValueError(f"Incomplete CUDA pilot for {dataset}")
            estimates[dataset] = dict(pilot_seconds=measured["last_invocation_seconds"],
                                      last_interval_seconds=measured["history"][-1]["seconds"]
                                      - measured["history"][-2]["seconds"])
        for values in estimates.values():
            values["estimated_training_seconds_per_fit"] = (
                values["last_interval_seconds"] * plan["max_steps"] / (plan["pilot_steps"] / 2))
        meta["runtime_estimates"] = estimates
        meta["dataset_identities"] = {d: read_json(raw / f"{d}-identity.json") for d in DATASETS}
        save_json(record, meta)
    for dataset in DATASETS:
        if any(j["dataset"] == dataset and j["phase"] == phase for j in meta["jobs"]):
            continue
        partition = "mit_preemptable" if phase == "pilot" else "mit_normal_gpu"
        args = ["sbatch", f"--partition={partition}", "--gpus=l40s:1",
                f"--job-name=prepost-{dataset}-{phase}", f"--output={bundle}/logs/%x-%j.log"]
        if phase == "pilot":
            args.append("--time=00:10:00")
        invocation = ["scripts/slurm/prepost-crosscoder.sbatch", str(raw), dataset, phase]
        subprocess.run([*args, "--test-only", *invocation], check=True)
        command = [*args, "--parsable", *invocation]
        job = int(subprocess.check_output(command, text=True).split(";")[0])
        meta["jobs"].append(dict(id=job, dataset=dataset, phase=phase, partition=partition,
                                 gpu_type="l40s", command=shlex.join(command)))
        meta["slurm_job_ids"].append(job)
        meta["status"] = "running"
        save_json(record, meta)
        index(bundle, "running", heading="## Pre/post MLP crosscoder quality")
        print(f"{dataset} {phase} {job}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["register", "pilot", "campaign"])
    parser.add_argument("raw", type=Path, nargs="?")
    args = parser.parse_args()
    if args.phase == "register":
        print(register())
    else:
        launch(args.raw, args.phase)
