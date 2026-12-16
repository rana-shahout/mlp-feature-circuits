"""Submit from the repo root. One immutable snapshot per run."""

import os, sys, uuid, shutil, subprocess, fcntl, time
from pathlib import Path
from datetime import datetime, timezone
import yaml
from src.framework.direction1.artifacts import read_json, save_json, digest
from src.framework.direction1.dictionary.repair_report import index

BASE = Path(os.environ["MLP_RUNS"]) / "direction1/minimal-teachers-v1"
ROOT = Path(os.environ["MLP_REPO_ROOT"])
PLAN = ROOT / "configs/framework/minimal-teachers-v1.yaml"
HEADING = "## Direction 1 — Minimal teachers"
STAGES = ["pilot", "train", "audit", "report", "publish"]


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def register(parent=None):
    from src.framework.direction1.minimal_teachers.worker import main

    sha = run("git", "rev-parse", "HEAD")
    check(
        sha == run("git", "rev-parse", "origin/main") and run("git", "branch", "--show-current") == "main",
        "Push main first",
    )
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "src", "scripts", "configs"], check=True)
    cfg = yaml.safe_load(PLAN.read_text())
    now = datetime.now(timezone.utc)
    rid = now.strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    raw = BASE / rid
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results/direction1/minimal-teachers-v1" / rid
    raw.mkdir()
    bundle.mkdir(parents=True)
    (bundle / "logs").mkdir()
    print(raw, flush=True)
    for dest in [raw, bundle]:
        shutil.copyfile(PLAN, dest / "config.yaml")
    (raw / "code").mkdir()
    with (raw / "code.tar").open("wb") as out:
        subprocess.run(
            [
                "git",
                "archive",
                sha,
                "src",
                "configs",
                "scripts",
                ".agents/skills/research-figures/assets/research.mplstyle",
            ],
            stdout=out,
            check=True,
        )
    subprocess.run(["tar", "xf", raw / "code.tar", "-C", raw / "code"], check=True)
    meta = dict(
        run_id=rid,
        created_at_utc=now.isoformat(),
        raw=str(raw),
        bundle=str(bundle),
        source_branch="main",
        git_commit=sha,
        config_sha256=digest(PLAN),
        snapshot=digest(raw / "code.tar"),
        protocol=cfg["protocol"],
        seeds=cfg["seeds"],
        commands=[sys.argv],
        status="running",
        partition=["mit_normal_gpu", "mit_normal"],
        gpu_type=[],
        slurm_job_ids=[],
        preparation_job=os.getenv("SLURM_JOB_ID"),
        smoke_job="33164764",
        acceleration_test="33270421",
        failed_test_jobs=["33165952", "33269801"],
        checkpoint_paths=[],
        jobs=[],
    )
    if parent is not None:
        src = read_json(parent / "manifest.json")
        prior = read_json(Path(src["bundle"]) / "metadata.json")
        ptr = read_json(BASE / "selected.json")
        check(
            parent == BASE / ptr["run_id"]
            and prior["status"] == "completed"
            and src["config_sha256"] == digest(PLAN)
            and digest(parent / "teacher_manifest.json")
            == ptr["sha256"]
            == digest(Path(src["bundle"]) / "teacher_manifest.json"),
            "Not the verified training source",
        )
        check("source_run" not in src, "Require original training run")
        meta.update(
            source_run=parent.name,
            source_sha256=ptr["sha256"],
            training_commit=src["git_commit"],
            jobs=prior["jobs"],
            slurm_job_ids=prior["slurm_job_ids"],
            gpu_type=prior["gpu_type"],
            checkpoint_paths=prior["checkpoint_paths"],
            report_allocation=os.environ["SLURM_JOB_ID"],
            report_partition=run("squeue", "-h", "-j", os.environ["SLURM_JOB_ID"], "-o", "%P"),
        )
    for path in [raw / "manifest.json", bundle / "metadata.json"]:
        save_json(path, meta)
    index(bundle, "running", HEADING)
    if parent is None:
        main(raw, "prepare", 0)
    return raw


def accounting(m):
    if not m["jobs"]:
        return {}
    rows = run(
        "sacct",
        "-X",
        "-nP",
        "-j",
        ",".join(m["slurm_job_ids"]),
        "-o",
        "JobID%45,Partition,State,ExitCode,Elapsed,NodeList,Start,End",
    ).splitlines()
    m["slurm_records"] = rows
    return {r.split("|")[0]: r.split("|")[2:4] for r in rows}


def done(j, states):
    return all(
        states.get(j["id"] + (f"_{i}" if j["count"] > 1 else "")) == ["COMPLETED", "0:0"]
        for i in range(j["count"])
    )


def submit(raw, m, stage, dep):
    gpu = stage in STAGES[:3]
    count = 8 if stage in ["train", "audit"] else 1
    minutes = {"pilot": 7, "train": 110, "audit": 35, "report": 30, "publish": 35}[stage]
    cmd = [
        "sbatch",
        "--parsable",
        "--job-name=min-" + stage,
        "--time=" + str(minutes),
        "--mem=12G",
        "-c",
        "2",
        "-p",
        "mit_normal_gpu" if gpu else "mit_normal",
        "--output=" + m["bundle"] + "/logs/%x-%A-%a.log",
        "--chdir=" + str(ROOT),
    ]
    if gpu:
        cmd += ["--gpus=1"]
    if count > 1:
        cmd += ["--array=0-7%2"]
    if stage == "pilot":
        test = m["acceleration_test"]
        result = run("sacct", "-X", "-nP", "-j", test, "-o", "State,ExitCode")
        if result != "COMPLETED|0:0":
            check(result.startswith(("PENDING", "RUNNING", "COMPLETING")), result)
            dep = test
    if dep:
        cmd += ["--dependency=afterok:" + dep, "--kill-on-invalid-dep=yes"]
    cmd += [str(raw / "code/scripts/slurm/minimal-teachers.sbatch"), str(raw), stage]
    subprocess.run(["sbatch", "--test-only", *cmd[1:]], check=True)
    job = run(*cmd).split(";")[0]
    m["jobs"].append(dict(stage=stage, id=job, count=count))
    m["slurm_job_ids"].append(job)
    m["commands"].append(cmd)
    save_json(Path(m["bundle"]) / "metadata.json", m)
    print(stage, job, flush=True)
    return job


def advance(raw, action):
    reg = read_json(raw / "manifest.json")
    bundle = Path(reg["bundle"])
    file = bundle / "metadata.json"
    m = read_json(file)
    check(
        m["git_commit"] == reg["git_commit"]
        and digest(raw / "config.yaml") == reg["config_sha256"]
        and digest(raw / "code.tar") == reg["snapshot"],
        "snapshot",
    )
    states = accounting(m)
    stages = {j["stage"]: j for j in m["jobs"]}
    if action == "status":
        print(raw, states, m["status"])
        return
    if "source_run" in reg:
        check(action in ("report", "publish"), "Report-only bundle")
        check(run("git", "rev-parse", "HEAD") == reg["git_commit"], "Incorrect reporting revision")
    if action in ["launch", "resume", "expand"]:
        if m["status"] == "completed" and (raw / "published.json").exists():
            return
        if action == "expand":
            check(stages["pilot"]["id"] == os.environ["SLURM_JOB_ID"] == m["jobs"][-1]["id"], "Pilot owner")
        elif stages:
            active = run("squeue", "-h", "-u", os.environ["USER"], "-o", "%F")
            check(not set(active.split()) & set(m["slurm_job_ids"]), "Already active")
        check((raw / "seal.json").exists(), "Unfinished data generation")
        dep = stages["pilot"]["id"] if action == "expand" else None
        for stage in STAGES:
            if stage == "pilot" and action == "expand":
                continue
            if stage in stages and done(stages[stage], states):
                continue
            if stage == "train":
                profile = read_json(raw / "pilot-0.json")
                check(
                    profile["seconds"] < 240
                    and profile["peak"] < 16 * 2**30
                    and profile["rss_kib"] < 8 * 2**20
                    and profile["bytes"] < 100 * 2**20,
                    "Inspect pilot",
                )
                print(profile)
            dep = submit(raw, m, stage, dep)
            if stage == "pilot":
                break
        return
    for j in STAGES[: STAGES.index(action)]:
        check(done(stages[j], states), "Missing upstream " + j)
    if action == "report":
        from src.framework.direction1.minimal_teachers.report import report, review

        report(raw, bundle)
        review(bundle, raw)
        if "source_run" in reg:
            src = Path(read_json(BASE / reg["source_run"] / "manifest.json")["bundle"])
            for name in ["metrics.csv", "decoders.csv", "curves.csv"]:
                check(digest(src / name) == digest(bundle / name), "Numerical drift")
            (bundle / "logs/recount.log").write_text(
                f"Replayed unchanged measurements from {src.name} in allocation {reg['report_allocation']}\n"
            )
            m.update(status="incomplete", rendered_at_utc=datetime.now(timezone.utc).isoformat())
        else:
            m.update(
                status="incomplete",
                gpu_type=sorted({read_json(p)["gpu"] for p in raw.glob("train-*.json")}),
                checkpoint_paths=[str(p) for p in sorted(raw.glob("*/*.pt"))],
            )
        save_json(file, m)
        index(bundle, "incomplete", HEADING)
    if action == "publish":
        from src.framework.direction1.minimal_teachers.learn import load_manifest, restore

        save_json(file, m)
        cmd = [
            sys.executable,
            str(ROOT / "scripts/publish_figures.py"),
            "direction1/minimal-teachers",
            str(bundle),
            "--finalize",
        ]
        subprocess.run(cmd, check=True, cwd=ROOT)
        path = raw / "teacher_manifest.json"
        src = bundle / path.name
        if not path.exists():
            save_json(path, read_json(src))
            path.chmod(0o444)
        check(digest(path) == digest(src), "Existing manifest mismatch")
        sha = digest(path)
        hand = load_manifest(path, sha)
        for decision in hand["cohorts"].values():
            for model in [decision["development"], *decision["selected"]["models"]]:
                restore(model)
        pointer = dict(run_id=raw.name, manifest_path=str(path), sha256=sha)
        check(read_json(file)["status"] == "completed", "Not finalized")
        save_json(BASE / "selected.json", pointer)
        save_json(raw / "published.json", pointer)
        print(BASE / "selected.json", pointer)


if __name__ == "__main__":
    action = sys.argv[1]
    check(
        action in ["launch", "status", "resume", "report", "publish", "expand", "recount"], "unknown command"
    )
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / ".lock").open("a") as stream:
        if action != "status":
            fcntl.flock(stream, fcntl.LOCK_EX)
        if action == "recount":
            root = register(Path(sys.argv[2]))
            action = "report"
        elif action == "launch":
            check(not any(BASE.glob("*/manifest.json")), "Existing run, resume by path")
            root = register()
        else:
            root = Path(sys.argv[2])
        advance(root, action)
