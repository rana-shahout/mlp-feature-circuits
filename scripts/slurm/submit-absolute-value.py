"""Register, submit and collect the bounded absolute-value benchmark."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.repair_report import index


HEADING = "## Absolute Value — Controlled Continuous Benchmark"


def register(config):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    relative = Path("framework/absolute-value") / run_id
    raw = Path(os.environ["MLP_RUNS"]) / relative
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / relative
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    committed = subprocess.check_output(["git", "show", f"{commit}:{config}"])
    if config.read_bytes() != committed:
        raise ValueError("Commit the benchmark configuration before registration")
    for path in (raw, bundle):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        (path / "config.yaml").write_bytes(committed)
    (bundle / "logs").mkdir()
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise RuntimeError("Could not snapshot benchmark commit")
    (code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]), target_is_directory=True)
    cfg = yaml.safe_load(committed)
    meta = dict(run_id=run_id, raw=str(raw), bundle=str(bundle), git_commit=commit,
                config_sha256=digest(bundle / "config.yaml"), status="planned", gpu_type="l40s",
                seeds=dict(data={k: v["seed"] for k, v in cfg["splits"].items()},
                           rotation=cfg["rotation_seed"], teacher=cfg["teacher"]["initialization_seed"],
                           teacher_sampler=cfg["teacher"]["sampler_seed"],
                           development=cfg["pilot"]["development_seed"], repeated=cfg["pilot"]["evaluation_seeds"]),
                jobs=[], slurm_job_ids=[], checkpoint_paths=[])
    save_json(bundle / "metadata.json", meta)
    index(bundle, "planned", HEADING)
    return bundle


def submit(bundle):
    record = bundle / "metadata.json"
    meta = read_json(record)
    raw = Path(meta["raw"])
    code = raw / "code"
    script = code / "scripts/slurm/absolute-value.sbatch"

    def job(phase, partition, time, dependencies=()):
        for entry in meta["jobs"]:
            if entry["phase"] == phase:
                return str(entry["id"])
        command = ["sbatch", "--parsable", f"--chdir={code}", f"--partition={partition}",
                   f"--time={time}", f"--job-name=abs-{phase}", f"--output={bundle}/logs/%x-%j.log"]
        if phase == "collect":
            program = shlex.join(["python", "scripts/slurm/submit-absolute-value.py", "collect", str(bundle)])
            invocation = ["--ntasks=1", "--cpus-per-task=2", "--mem=4G", "--wrap",
                          f"bash -c {shlex.quote('source ./scripts/slurm/common.sh && ' + program)}"]
        else:
            resources = ["--mem=2G", "--cpus-per-task=1"] if phase == "smoke" else []
            invocation = [*resources, str(script), phase, str(bundle / "config.yaml"), str(raw)]
        subprocess.run([*command, "--test-only", *invocation], check=True)
        if dependencies:
            mode = "afterany" if phase == "collect" else "afterok"
            command += [f"--dependency={mode}:" + ":".join(dependencies)]
            if mode == "afterok":
                command.append("--kill-on-invalid-dep=yes")
        command += invocation
        identifier = subprocess.check_output(command, text=True).strip().split(";")[0]
        meta["jobs"].append(dict(id=int(identifier), phase=phase, partition=partition,
                                 command=shlex.join(command), dependencies=list(dependencies)))
        meta["slurm_job_ids"].append(int(identifier))
        meta["status"] = "running"
        save_json(record, meta)
        index(bundle, "running", HEADING)
        print(f"{phase} {identifier}", flush=True)
        return identifier

    smoke = job("smoke", "mit_preemptable", "00:05:00")
    teacher = job("teachers", "mit_normal_gpu", "00:15:00", [smoke])
    pilots = [job(variant, "mit_normal_gpu", "00:25:00", [teacher]) for variant in ("standard", "mixed")]
    job("collect", "mit_normal", "00:10:00", [smoke, teacher, *pilots])


def slurm_outcome(identifier):
    columns = ("State", "ExitCode", "End")
    response = subprocess.check_output(
        ["sacct", "-X", "-nP", "-j", str(identifier), "-o", ",".join(columns)], text=True).strip()
    if response:
        return dict(zip(columns, response.splitlines()[0].split("|")))
    # A new terminal state can precede its accounting record.
    fallback = subprocess.run(["scontrol", "show", "job", "-o", str(identifier)],
                              text=True, capture_output=True).stdout
    return {key: match[1] for key in columns if (match := re.search(
        rf"\b{key if key != 'State' else 'JobState'}(?:Time)?=(\S+)", fallback))}


def collect(bundle):
    from src.framework.absolute_value.report import publish

    record = bundle / "metadata.json"
    meta = read_json(record)
    raw = Path(meta["raw"])
    relevant = [job for job in meta["jobs"] if job["phase"] != "collect"]
    for job in relevant:
        job["outcome"] = slurm_outcome(job["id"])
        runtime = raw / f"runtime-{job['phase']}.json"
        if runtime.exists():
            job["runtime"] = read_json(runtime)
    meta["checkpoint_paths"] = [str(path) for path in sorted(raw.glob("s-*/*.pt"))
                                if path.stem.endswith(("trained", "exact", "-32", "-64"))]
    meta["checkpoint_paths"] += [str(path) for path in sorted(raw.glob("dictionary/*/*/*/state.pt"))]
    successful = len(relevant) == 4 and all(
        job["outcome"].get("State") == "COMPLETED" and job["outcome"].get("ExitCode") == "0:0"
        for job in relevant)
    if successful or (raw / "teachers.json").exists():
        publish(raw, bundle)
    meta["status"] = "incomplete" if successful or (raw / "teachers.json").exists() else "failed"
    meta["review_pending"] = successful
    meta["collection_time_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(record, meta)
    index(bundle, meta["status"], HEADING)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "submit", "collect"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        print(register(args.path))
    elif args.action == "submit":
        submit(args.path)
    else:
        collect(args.path)
