"""Register pilot, then submit bounded, dependency-ordered resumable arrays."""

import argparse, fcntl, os, shlex, subprocess, uuid, shutil
from datetime import datetime, timezone
from pathlib import Path
from src.framework.direction1.feature_distillation.run import (
    TITLE,
    accounting,
    plan_for,
    index,
    read_json,
    save_json,
    digest,
    require,
)

PROTO = "feature-mlp-distillation-v1"
STAGES = dict(
    audit=1,
    pilot=1,
    pilot_cpu=1,
    dev_dict=12,
    dev_cache=6,
    screen=36,
    shortlist=1,
    eval_dict=30,
    eval_cache=30,
    fit=70,
    lock=1,
    test_banks=1,
    test=30,
    report=1,
    collect=1,
)


def out(*args):
    return subprocess.check_output(args, text=True).strip()


def register():
    sha = out("git", "rev-parse", "HEAD")
    require(out("git", "ls-remote", "origin", "refs/heads/main").split()[0] == sha, "push first")
    run = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    rel = Path("direction1") / PROTO / run
    raw = Path(os.environ["MLP_RUNS"]) / rel
    b = Path(os.environ["MLP_POOL_ROOT"]) / "results" / rel
    for folder in (b, raw):
        folder.mkdir(parents=True)
    print(raw, flush=True)
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", sha], stdout=subprocess.PIPE) as proc:
        subprocess.run(["tar", "xf", "-", "-C", code], stdin=proc.stdout, check=True)
        require(proc.wait() == 0, "git archive")
    (code / ".venv").symlink_to(os.environ["VIRTUAL_ENV"])
    for folder in (raw, b):
        shutil.copyfile(code / "configs/framework" / f"{PROTO}.yaml", folder / "config.yaml")
    (raw / "mpl").mkdir()
    (b / "logs").mkdir()
    cfg = plan_for(raw)
    m = dict(
        run_id=run,
        repair_of=cfg.get("repair_of"),
        raw=str(raw),
        bundle=str(b),
        git_commit=sha,
        source_branch="main",
        config_sha256=digest(raw / "config.yaml"),
        seeds={
            k: cfg[k] for k in ("students", "dictionaries", "majority_teachers", "majority_dictionaries")
        },
    )
    save_json(raw / "manifest.json", m)
    m.update(status="planned", jobs=[], slurm_job_ids=[], gpu_type=None, checkpoint_paths=[])
    save_json(b / "metadata.json", m)
    index(b, "planned", TITLE)
    return raw


def launch(raw, args):
    b = Path(read_json(raw / "manifest.json")["bundle"])
    cfg = plan_for(raw)
    m = read_json(b / "metadata.json")
    require(m["status"] != "completed", "completed")
    history = {j["stage"]: j for j in m["jobs"]}
    previous = None
    if history:
        states = accounting(b, m)
        save_json(b / "metadata.json", m)
        if args.status:
            print(m["slurm_records"][-8:])
            return
        require(
            not any(x[0] in ("PENDING", "RUNNING", "COMPLETING", "REQUEUED") for x in states.values()),
            "active jobs",
        )
    for stage, count in STAGES.items():
        if stage in history:
            jid = str(history[stage]["id"])
            if all(
                states.get(jid + (f"_{j}" if count > 1 else "")) == ["COMPLETED", "0:0"]
                for j in range(count)
            ):
                continue
        if stage == "dev_dict":
            if not args.full:
                break
            require((raw / "pilot-profile.json").exists(), "pilot review required")
        gpu = stage in ("pilot", "dev_dict", "eval_dict")
        part = (
            "mit_normal_gpu" if gpu and stage != "pilot" and not args.preemptable_gpu else "mit_preemptable"
        )
        cmd = [
            "--parsable",
            "--partition=" + part,
            "--mem=12G",
            "--time=30",
            "--requeue",
            "--job-name=fm-" + stage,
            "--chdir=" + str(raw / "code"),
            "--output=" + str(b / "logs/%x-%A_%a.log"),
        ]
        if gpu:
            cmd += ["--gres=gpu:1"]
        if stage in ("eval_cache", "test", "dev_cache", "pilot_cpu", "audit", "test_banks"):
            cmd += ["--constraint=" + "|".join(cfg["replay_nodes"])]
        if count > 1:
            cap = (4 if args.preemptable_gpu else 2) if gpu else 48
            cmd += [f"--array=0-{count - 1}%{cap}"]
        if previous:
            cmd += [
                "--dependency=" + ("afterany:" if stage == "collect" else "afterok:") + previous,
                "--kill-on-invalid-dep=yes",
            ]
        cmd += list(map(str, [raw / "code/scripts/slurm/feature-mlp.sbatch", stage, raw]))
        out("sbatch", "--test-only", *cmd)
        previous = out("sbatch", *cmd).split(";")[0]
        m["jobs"].append(
            dict(
                stage=stage,
                id=int(previous),
                count=count,
                partition=part,
                command=shlex.join(["sbatch", *cmd]),
            )
        )
        m["slurm_job_ids"].append(int(previous))
        m["status"] = "running"
        save_json(b / "metadata.json", m)
        index(b, "running", TITLE)
        print(stage, previous, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--preemptable-gpu", action="store_true", help="Only after authorization for the full campaign"
    )
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    raw = args.raw or register()
    with (raw / ".launch").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        launch(raw, args)
