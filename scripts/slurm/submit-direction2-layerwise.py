"""Register and run the committed layer-wise experiment through Slurm."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.run import lock
from src.framework.direction2.campaign import layerwise_source
from src.framework.direction2.layerwise import cells, choose, context, folder, pilot_worker, seal, training_worker
from src.framework.direction2.layerwise_report import evaluate_dataset, finish
from src.framework.direction2.report import index
import yaml


SCRIPT = "scripts/slurm/direction2-layerwise.sbatch"
CONFIG = "configs/framework/direction2-layerwise-v1.yaml"


def command(args):
    return subprocess.check_output(args, text=True).strip()


def register(previous=None):
    repo = Path(os.environ["MLP_REPO_ROOT"])
    rev = command(["git", "-C", str(repo), "rev-parse", "HEAD"])
    frozen = subprocess.check_output(["git", "show", f"{rev}:{CONFIG}"])
    plan = yaml.safe_load(frozen)
    results = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    raw_root = Path(os.environ["MLP_RUNS"]) / "direction2" / "layerwise-v1"
    raw_root.mkdir(parents=True, exist_ok=True)
    for existing in sorted(raw_root.glob("*/manifest.json")):
        prior = read_json(existing)
        if prior["git_commit"] == rev and prior["sources"] == plan["sources"]:
            raise ValueError(f"Campaign already registered. Use resume {existing.parent}")
    identity = {dataset: layerwise_source(dataset, results / location)
                for dataset, location in plan["sources"].items()}
    name = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    raw = raw_root / name
    bundle = results / "direction2" / "layerwise-v1" / name
    for directory in (raw, bundle):
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir()
        (directory / "config.yaml").write_bytes(frozen)
    (bundle / "logs").mkdir()
    snapshot = raw / "code"
    snapshot.mkdir()
    with subprocess.Popen(["git", "archive", rev], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "xf", "-", "-C", str(snapshot)], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Source snapshot failed")
    manifest = dict(run_id=name, raw=str(raw), bundle=str(bundle), repo=str(repo),
                    sources=plan["sources"], identity=identity, git_commit=rev,
                    config_hash=digest(raw / "config.yaml"), invocation=shlex.join(sys.argv))
    if previous is not None:
        old_plan, old = context(previous)
        if old_plan != plan or old["identity"] != identity:
            raise ValueError("Pilot reuse requires identical configuration and frozen sources")
        manifest["resumed_from"] = dict(run=str(previous), git_commit=old["git_commit"])
        for source in (previous / "pilot").glob("*/*/*/*/*"):
            rows = [read_json(p) for p in source.glob("*.json") if p.name != "done.json"]
            valid = [r for r in rows if r["status"] == "completed"]
            if not valid:
                continue
            destination = raw / source.relative_to(previous)
            destination.mkdir(parents=True, exist_ok=True)
            for row in valid:
                if digest(Path(row["checkpoint"])) != row["sha256"]:
                    raise ValueError("Pilot checkpoint checksum changed")
                filename = f"{row['arm']}-{row['zero_percent']:02d}.json"
                save_json(destination / filename, row)
            if len(valid) == len(rows) == 3 and (source / "done.json").exists():
                save_json(destination / "done.json", read_json(source / "done.json"))
    save_json(raw / "manifest.json", manifest)
    save_json(bundle / "metadata.json", manifest | dict(status="planned", seeds=plan["seeds"],
              jobs=[], slurm_job_ids=[], gpu_type="l40s", checkpoint_paths=[]))
    index(bundle, "planned")
    print(raw, flush=True)
    return raw


def submit(raw, stage, resources, *, after=None, condition="afterok", arg=None, key=None):
    _, manifest = context(raw)
    bundle = Path(manifest["bundle"])
    path = bundle / "metadata.json"
    key = key or stage
    with lock(raw / ".submission.lock"):
        meta = read_json(path)
        prior = next((job for job in meta["jobs"] if job["key"] == key), None)
        if prior:
            return prior["id"]
        options = ["sbatch", f"--chdir={manifest['repo']}", f"--job-name=layerwise-{stage}",
                   f"--output={bundle}/logs/%x-%A_%a.log", *resources]
        invocation = [str(raw / "code" / SCRIPT), stage, str(raw)]
        if arg is not None:
            invocation.append(str(arg))
        subprocess.run([*options, "--test-only", *invocation], check=True)
        if after is not None:
            options.extend([f"--dependency={condition}:{after}", "--kill-on-invalid-dep=yes"])
        actual = [*options, "--parsable", *invocation]
        job_id = int(command(actual).split(";")[0])
        meta["jobs"].append(dict(id=job_id, key=key, stage=stage, command=shlex.join(actual),
                                 dependency=after, resources=resources))
        meta["slurm_job_ids"].append(job_id)
        meta["status"] = "running"
        save_json(path, meta)
        index(bundle, "running")
        print(stage, job_id, flush=True)
    return job_id


def initial(raw, suffix=""):
    short_gpu = ["--partition=mit_preemptable", "--gpus=l40s:1"]
    smoke = submit(raw, "smoke", [*short_gpu, "--time=00:20:00"], key="smoke" + suffix)
    pilot = submit(raw, "pilot", [*short_gpu, "--time=01:00:00", "--array=0-2%2"],
                   after=smoke, key="pilot" + suffix)
    return submit(raw, "advance", [*short_gpu, "--time=01:00:00"], after=pilot,
                  key="advance" + suffix)


def advance(raw):
    if not (raw / "pilot-validated.json").exists():
        choose(raw)
        seal(raw, pilot=True)
        for dataset in context(raw)[0]["sources"]:
            evaluate_part(raw, dataset, pilot=True)
        finish(raw, pilot=True)
    launch_full(raw)


def launch_full(raw, suffix=""):
    if not (raw / "pilot-validated.json").exists():
        raise ValueError("Full campaign requires completed pilot evaluation and figures")
    plan, manifest = context(raw)
    observations = read_json(raw / "pilot-observations.json")
    projected = []
    for observation in observations:
        steps = plan["training"]
        warm_factor = steps["warm_steps"] / plan["pilot"]["warm_steps"]
        refit_factor = steps["refit_steps"] / plan["pilot"]["refit_steps"]
        warm, sparse, control = (r.get("seconds", 0) for r in observation["points"])
        # Scale repeated train steps and calibration passes, with a margin
        # for the full FIT bank, later support ranks, I/O and restarts.
        projected.append(warm * warm_factor + 9 * (sparse + control) * refit_factor)
    seconds = max(projected, default=0)
    per_shard = max(2, min(4, int(18000 / max(1, 2 * seconds))))
    shards = math.ceil(len(cells(plan)) / per_shard)
    minutes = max(45, min(360, math.ceil(2 * seconds * per_shard / 60 + 20)))
    resources = ["--partition=mit_normal_gpu", "--gpus=l40s:1", f"--time={minutes}",
                 "--mem=24G", f"--array=0-{shards - 1}%2"]
    save_json(raw / "resources.json", dict(shards=shards, minutes=minutes, requested=resources,
                                          per_cell_proxy_seconds=seconds,
                                          pilot_peak_gpu_bytes=max(r["peak_gpu_bytes"] for r in observations)))
    fit = submit(raw, "fit", resources, arg=shards, key="fit" + suffix)
    submit(raw, "audit", ["--partition=mit_normal", "--time=00:15:00"], after=fit,
           condition="afterany", key="audit" + suffix, arg=0)


def audit(raw, attempt):
    plan, _ = context(raw)
    spec = read_json(raw / "resources.json")
    shards = spec["shards"]
    missing = {i % shards for i, cell in enumerate(cells(plan))
               if not (folder(raw, "main", *cell) / "done.json").exists()}
    if missing and attempt < 2:
        resources = [r for r in spec["requested"] if not r.startswith(("--array=", "--time="))]
        resources.extend(["--time=06:00:00", "--array=" + ",".join(map(str, sorted(missing))) + "%2"])
        job = submit(raw, "fit", resources, arg=shards, key=f"retry-{attempt}")
        submit(raw, "audit", ["--partition=mit_normal", "--time=00:15:00"], after=job,
               condition="afterany", key=f"audit-retry-{attempt}", arg=attempt + 1)
        return
    seal(raw)
    job = submit(raw, "evaluate", ["--partition=mit_normal_gpu", "--gpus=l40s:1",
                 "--time=06:00:00", "--mem=32G", "--array=0-2%2"])
    submit(raw, "publish", ["--partition=mit_normal", "--time=01:00:00", "--mem=16G"], after=job)


def evaluate_part(raw, dataset, pilot=False):
    path = raw / ("pilot-evaluation" if pilot else "evaluation") / f"{dataset}.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        save_json(path, evaluate_dataset(raw, dataset, pilot))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("start", "repair-pilot", "resume", "pilot", "advance", "fit", "audit", "evaluate", "publish"))
    parser.add_argument("raw", nargs="?", type=Path)
    parser.add_argument("arg", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage in ("start", "repair-pilot"):
        raw_root = Path(os.environ["MLP_RUNS"]) / "direction2" / "layerwise-v1"
        raw_root.mkdir(parents=True, exist_ok=True)
        with lock(raw_root / ".register.lock"):
            initial(register(args.raw.resolve() if args.stage == "repair-pilot" else None))
        return
    raw = args.raw.resolve()
    if args.stage == "resume":
        _, manifest = context(raw)
        snapshot = raw / "code"
        if Path(__file__).resolve() != snapshot / Path(__file__).relative_to(Path(__file__).parents[2]):
            os.chdir(snapshot)
            os.environ["PYTHONPATH"] = str(snapshot)
            os.execv(sys.executable, [sys.executable, str(snapshot / "scripts/slurm/submit-direction2-layerwise.py"),
                                      "resume", str(raw)])
        meta = read_json(Path(manifest["bundle"]) / "metadata.json")
        if (Path(manifest["bundle"]) / "SUMMARY.md").exists():
            raise ValueError("Campaign report is already published")
        pending = command(["squeue", "-h", "-j", ",".join(map(str, meta["slurm_job_ids"])), "-o", "%T"])
        if pending:
            raise ValueError(f"Campaign still has active jobs: {pending}")
        suffix = f"-resume-{len(meta['jobs'])}"
        if (raw / "pilot-validated.json").exists():
            launch_full(raw, suffix)
        else:
            initial(raw, suffix)
        return
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if args.stage == "pilot":
        pilot_worker(raw, list(context(raw)[0]["sources"])[task])
    elif args.stage == "advance":
        advance(raw)
    elif args.stage == "fit":
        training_worker(raw, task, args.arg)
    elif args.stage == "audit":
        audit(raw, args.arg)
    elif args.stage == "evaluate":
        evaluate_part(raw, list(context(raw)[0]["sources"])[task])
    else:
        finish(raw)


if __name__ == "__main__":
    main()
