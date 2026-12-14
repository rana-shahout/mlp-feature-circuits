"""Register, submit and reconcile the x versus h1 experiment."""

import argparse
import os
import shlex
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.cart.report import write_csv
from src.framework.direction1.cart.site_study import trials
from src.framework.direction1.dictionary.repair_report import index

NAME = "cart-batchtopk-x-vs-h1-v1"
HEADING = "## Direction 1 — BatchTopK CART at x and h1"
CONFIG = Path(f"configs/framework/{NAME}.yaml")


JOINT = "cart-joint-pre-vs-three"
JOINT_HEADING = "## Direction 1 — JOINT_pre versus JOINT_three CART"


FINAL = "cart-joint-final-v1"
VECTOR = "cart-vector-majority-v1"


def heading(name):
    return {
        VECTOR: "## Direction 1 — Absolute value and recursive majority",
        FINAL: "## Direction 1 — JOINT versus JOINT_logits CART",
        JOINT: JOINT_HEADING,
        NAME: HEADING,
    }[name]


def register(name=FINAL):
    config = Path(f"configs/framework/{name}.yaml")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    frozen = subprocess.check_output(["git", "show", f"{commit}:{config}"])
    if config.read_bytes() != frozen:
        raise ValueError("Uncommitted plan")
    plan = yaml.safe_load(frozen)
    rid = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    relative = Path("direction1") / name / rid
    raw = Path(os.environ["MLP_RUNS"]) / relative
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / relative
    for path in (raw, bundle):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        (path / "config.yaml").write_bytes(frozen)
    if name in (JOINT, FINAL):
        for site in plan["inventory"]:
            (raw / site).mkdir()
            (raw / site / "config.yaml").write_bytes(frozen)
    (bundle / "logs").mkdir()
    (raw / "matplotlib").mkdir()
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "xf", "-", "-C", str(code)], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Snapshot failed")
    (code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]))
    meta = {
        "raw": str(raw),
        "bundle": str(bundle),
        "git_commit": commit,
        "config_sha256": digest(config),
        "run_id": rid,
        "source_branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
    }
    save_json(raw / "manifest.json", meta)
    save_json(
        bundle / "metadata.json",
        meta
        | {
            "status": "planned",
            "checkpoint_paths": [],
            "gpu_type": None,
            "seeds": {
                "cart": plan["cart_seeds"],
                "dictionary": plan["dictionary_seeds"],
            },
            "slurm_job_ids": [],
            "jobs": [],
        },
    )
    index(bundle, "planned", heading(name))
    print(raw, flush=True)
    return raw


def stages(plan):
    if plan["protocol"] in (JOINT + "-v1", FINAL):
        from math import ceil

        from src.framework.direction1.cart.joint_sources import cells

        groups = ceil(len(cells(plan)) / plan["cpu_workers"])
        return {
            "audit": (1, 25),
            "pilot": (1, 15),
            "train": (2, 20 if plan["protocol"] == FINAL else 60),
            "inventory": (1, 25),
            "fit": (groups, 60 if plan["protocol"] == FINAL else 150),
            "seal": (1, 90),
            "prepare": (1, 15),
            "test": (ceil(groups / plan.get("test_batches", 1)), 15 if plan["protocol"] == FINAL else 30),
            "report": (1, 90),
            "collect": (1, 45 if plan["protocol"] == FINAL else 10),
        }
    n = len(plan["datasets"])
    count = len(trials(plan))
    sweeps = count + n * len(plan["cart_seeds"])
    return {
        "audit": (n, 40),
        "pilot": (n, 10),
        "profile": (n, 30),
        "train": (count, 30),
        "inventory": (n, 30),
        "fit": (sweeps, 360),
        "seal": (1, 60),
        "prepare": (n, 20),
        "test": (sweeps, 45),
        "report": (1, 100),
        "collect": (1, 10),
    }


def launch(raw, start):
    info = read_json(raw / "manifest.json")
    bundle = Path(info["bundle"])
    meta = read_json(bundle / "metadata.json")
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    joint = plan["protocol"] in (JOINT + "-v1", FINAL)
    config = Path(f"configs/framework/{raw.parent.name}.yaml") if joint else CONFIG
    if any(
        digest(p) != info["config_sha256"]
        for p in (raw / "config.yaml", bundle / "config.yaml", raw / "code" / config)
    ):
        raise ValueError("Configuration changed")
    if meta["jobs"]:
        ids = ",".join(map(str, meta["slurm_job_ids"]))
        if (
            set(ids.split(","))
            & set(subprocess.check_output(["squeue", "-h", "--me", "-o", "%F"], text=True).split())
            or meta["status"] == "completed"
        ):
            raise ValueError("Active or completed campaign")
    dependency = None
    schedule = stages(plan)
    for stage in list(schedule)[list(schedule).index(start) :]:
        count, minutes = schedule[stage]
        gpu = stage in ("pilot", "train")
        partition = "mit_normal_gpu" if gpu else "mit_normal"
        args = [
            "--parsable",
            f"--chdir={raw / 'code'}",
            f"--job-name={'jcart' if joint else 'sites'}-{stage}",
            f"--partition={partition}",
            f"--time={minutes}",
            f"--output={bundle}/logs/%x-%A_%a.log",
        ]
        if stage == "collect" and raw.parent.name == FINAL:
            args.append("--mem=10G")
        if joint and stage in ("fit", "test"):
            workers = plan["cpu_workers"]
            args += [f"--cpus-per-task={workers}", f"--mem={4 * workers}G"]
        if gpu:
            args.append("--gpus=l40s:1")
        if count > 1:
            cap = min(count, 2 if gpu else plan["per_array_concurrency"])
            args.append(f"--array=0-{count - 1}%{cap}")
        if dependency:
            mode = "afterany" if stage == "collect" else "afterok"
            args.extend([f"--dependency={mode}:{dependency}", "--kill-on-invalid-dep=yes"])
        args.extend([str(raw / "code/scripts/slurm/cart-sites.sbatch"), stage, str(raw)])
        if joint:
            args.append("joint")
        subprocess.run(["sbatch", "--test-only", *args], check=True)
        cmd = ["sbatch", *args]
        dependency = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        job = {
            "stage": stage,
            "id": int(dependency),
            "partition": partition,
            "command": shlex.join(cmd),
            "count": count,
        }
        meta["jobs"].append(job)
        meta["slurm_job_ids"].append(job["id"])
        meta["status"] = "running"
        save_json(bundle / "metadata.json", meta)
        index(bundle, "running", heading(raw.parent.name))
        print(stage, dependency, flush=True)


def status(raw):
    bundle = Path(read_json(raw / "manifest.json")["bundle"])
    meta = read_json(bundle / "metadata.json")
    if meta["status"] == "completed":
        return
    joint = raw.parent.name in (JOINT, FINAL)
    ids = ",".join(map(str, meta["slurm_job_ids"]))
    states = subprocess.check_output(
        [
            "sacct",
            "-X",
            "-nP",
            "-j",
            ids,
            "-o",
            "JobID,Partition,State,ExitCode,Elapsed,NodeList,AllocTRES,End",
        ],
        env=dict(os.environ, TZ="UTC"),
        text=True,
    )
    (bundle / "slurm.txt").write_text(states)
    meta["slurm_records"] = states.splitlines()
    records = [read_json(p) for p in sorted(raw.glob("fits/*/evaluation*/**/metrics.json"))]
    meta["checkpoint_paths"] = [r["checkpoint"] for r in records]
    meta["gpu_type"] = sorted({r["gpu"] for r in records})
    meta["trials"] = [
        {k: r[k] for k in ("dataset", "settings", "job", "gpu", "checkpoint", "encoder")} for r in records
    ]
    failures = [read_json(p) for p in raw.glob("fits/**/failure.json")]
    save_json(bundle / "failures.json", failures)
    pilots = [row for p in raw.glob("banks/*/pilot.json") for row in read_json(p)]
    if pilots:
        write_csv(bundle / "pilot.csv", pilots)
    if meta["status"] != "completed":
        complete = (bundle / "SUMMARY.md").exists()
        failed = any(s in states for s in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "PREEMPTED"))
        if complete or failed:
            meta["status"] = "incomplete"
            meta["review"] = "Awaiting report verification" if complete else "Check Slurm failures"
        if not complete:
            coverage = []
            for src in raw.glob("*/banks/*/source.json" if joint else "banks/*/source.json"):
                for entry in read_json(src)["entries"]:
                    folder = (raw / entry["site"] if joint else raw) / "trees" / entry["id"]
                    coverage.append(
                        {
                            "entry": entry["id"],
                            "site": entry.get("site", "h1"),
                            "validation": len(list(folder.glob("*.fit.json"))),
                            "test": len(list(folder.glob("*.test.json"))),
                        }
                    )
            write_csv(bundle / "partial-coverage.csv", coverage)
        save_json(bundle / "metadata.json", meta)
        index(bundle, meta["status"], heading(raw.parent.name))
    print(meta["status"], len(records), "dictionary stages", flush=True)


def vector(raw, start):
    from src.framework.direction1.cart.vector_run import cells, forest_jobs, profiles

    manifest = read_json(raw / "manifest.json")
    bundle = Path(manifest["bundle"])
    meta = read_json(bundle / "metadata.json")
    if meta["status"] == "completed" or any(
        digest(p) != manifest["config_sha256"]
        for p in (
            raw / "config.yaml",
            bundle / "config.yaml",
            raw / "code/configs/framework" / f"{VECTOR}.yaml",
        )
    ):
        raise ValueError("Completed run or changed plan")
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    jobs = cells(plan)
    active = set(subprocess.check_output(["squeue", "--me", "-h", "-o", "%F"], text=True).split())
    if active.intersection(map(str, meta["slurm_job_ids"])):
        raise ValueError("Already active")
    n = plan["shards"]
    first = {
        "audit": (1, 30, []),
        "pilot": (1, 15, ["audit"]),
        "train": (2, 50, ["pilot"]),
        "inventory": (1, 30, ["train"]),
        "cache": (n, 20, ["inventory"]),
        "profile": (len(profiles(plan, jobs)), 25, ["cache"]),
    }
    if start in first:
        stages = first
    else:
        if len(list(raw.glob("profile-*.json"))) != len(profiles(plan, jobs)):
            raise ValueError("Incomplete full-row profile")
        import math

        estimate = max(read_json(p)["estimated_128_seconds"] for p in raw.glob("profile-*.json"))
        minutes = min(720, max(60, math.ceil(estimate / 60 * 3)))
        stages = {
            "base": (len(jobs), max(120, minutes), []),
            "forest": (len(forest_jobs(plan, jobs)), minutes, []),
            "refine": (1, 20, ["base"]),
            "extra": (n, 90, ["refine"]),
            "verify": (n, 60, ["extra", "forest"]),
            "seal": (1, 45, ["verify"]),
            "prepare": (1, 20, ["seal"]),
            "test": (n, 90, ["prepare"]),
            "report": (1, 60, ["test"]),
            "collect": (1, 45, ["report"]),
        }
    submitted = {}
    for stage in list(stages)[list(stages).index(start) :]:
        count, minutes, parents = stages[stage]
        gpu = stage in ("pilot", "train")
        part = "mit_normal_gpu" if gpu else "mit_normal"
        mem = "3800M" if stage in ("base", "forest") else "10G"
        args = [
            "--parsable",
            f"--chdir={raw / 'code'}",
            f"--job-name=vec-{stage}",
            f"--partition={part}",
            f"--time={minutes}",
            f"--mem={mem}",
            f"--output={bundle}/logs/%x-%A_%a.log",
        ]
        if gpu:
            args.append("--gpus=l40s:1")
        if count > 1:
            args.append(f"--array=0-{count - 1}%{min(count, 48)}")
        deps = [submitted[k] for k in parents if k in submitted]
        if deps:
            mode = "afterany" if stage == "collect" else "afterok"
            args += [f"--dependency={mode}:" + ":".join(deps), "--kill-on-invalid-dep=yes"]
        args += [str(raw / "code/scripts/slurm/cart-sites.sbatch"), stage, str(raw), "vector"]
        subprocess.run(["sbatch", "--test-only", *args], check=True)
        cmd = ["sbatch", *args]
        jid = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        submitted[stage] = jid
        meta["jobs"].append(
            {"stage": stage, "id": int(jid), "partition": part, "command": shlex.join(cmd), "count": count}
        )
        meta["slurm_job_ids"].append(int(jid))
        meta["status"] = "running"
        save_json(bundle / "metadata.json", meta)
        index(bundle, "running", heading(VECTOR))
        print(stage, jid, flush=True)


def collect(raw):
    if raw.parent.name == VECTOR:
        from src.framework.direction1.cart.vector_report import status as vector_status

        vector_status(raw)
    else:
        status(raw)
    keys = {FINAL: "direction1/cart-final", VECTOR: "direction1/cart-vector-majority"}
    if raw.parent.name in keys:
        bundle = read_json(raw / "manifest.json")["bundle"]
        publisher = Path.home() / "mlp-feature-circuits/scripts/publish_figures.py"
        subprocess.run(["python", str(publisher), keys[raw.parent.name], bundle, "--finalize"], check=True)
        # The gallery update is isolated from the research checkout. Use its committed
        # runner to pair the newly verified parent with the other latest protocol.
        repo = publisher.parents[1]
        subprocess.run(["python", "scripts/slurm/submit-decoder.py"], cwd=repo,
                       env=dict(os.environ, PYTHONPATH=str(repo)), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["submit", "resume", "status", "collect"])
    parser.add_argument("raw", nargs="?", type=Path)
    parser.add_argument("--joint", action="store_true", help="Run the default final-output comparison")
    parser.add_argument(
        "--legacy-sites",
        action="store_true",
        help="Register the original x versus h1 study",
    )
    parser.add_argument(
        "--vector", action="store_true", help="Register absolute value and recursive majority"
    )
    parser.add_argument("--start", default="audit")
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.raw)
    elif args.vector or (args.raw and args.raw.parent.name == VECTOR):
        if args.action == "status":
            from src.framework.direction1.cart.vector_report import status

            status(args.raw)
        else:
            vector(register(VECTOR) if args.action == "submit" else args.raw, args.start)
    elif args.action == "status":
        status(args.raw)
    else:
        launch(
            register(NAME if args.legacy_sites else FINAL) if args.action == "submit" else args.raw,
            args.start,
        )
