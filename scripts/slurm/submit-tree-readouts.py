"""Register a frozen Slurm campaign. Submit in waves under the account submit limit."""

import os, sys, shlex, subprocess, uuid
from datetime import datetime, timezone
from pathlib import Path
from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.cart.site_sources import require
from src.framework.direction1.cart.batchtopk_study import plan_for
from src.framework.direction1.dictionary.repair_report import index
from src.framework.direction1.feature_distillation.run import accounting
from src.framework.direction1.run import lock

NAME = "tree-readouts-v1"
TITLE = "## Direction 1 — Tree readouts"
KEY = "direction1/tree-readouts"
PUBLISH = Path.home() / "mlp-feature-circuits/scripts/publish_figures.py"


def out(*args):
    return subprocess.check_output(args, text=True).strip()


def register(partition):
    sha = out("git", "rev-parse", "HEAD")
    require(
        out("git", "branch", "--show-current") == NAME
        and out("git", "ls-remote", "origin", "refs/heads/" + NAME).split()[0] == sha,
        "unpublished code",
    )
    require(KEY in PUBLISH.read_text(), "missing shared publisher registration")
    rid = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    rel = Path("direction1") / NAME / rid
    raw = Path(os.environ["MLP_RUNS"]) / rel
    b = Path(os.environ["MLP_POOL_ROOT"]) / "results" / rel
    code = raw / "code"
    for p in (raw, b, code, b / "logs", raw / "mpl", code / "logs"):
        p.mkdir(parents=True)
    with subprocess.Popen(
        ["git", "archive", sha, "src", "scripts", "configs", "setup.sh"], stdout=subprocess.PIPE
    ) as proc:
        subprocess.run(["tar", "xf", "-", "-C", code], stdin=proc.stdout, check=True)
        require(proc.wait() == 0, "archive")
    (code / ".venv").symlink_to(os.environ["VIRTUAL_ENV"])
    for p in (raw, b):
        (p / "config.yaml").write_bytes((code / "configs/framework" / f"{NAME}.yaml").read_bytes())
    cfg = plan_for(raw)
    require(partition in ("mit_normal", "mit_preemptable"), "partition")
    m = dict(
        run_id=rid,
        raw=str(raw),
        bundle=str(b),
        source_branch=NAME,
        git_commit=sha,
        config_sha256=digest(raw / "config.yaml"),
        seeds=cfg["seeds"],
        gpu_type=None,
        training_partition=partition,
        registered_at_utc=datetime.now(timezone.utc).isoformat(),
        registration_command=shlex.join(sys.argv),
        source_jobs=cfg["source_jobs"],
    )
    save_json(raw / "manifest.json", m)
    save_json(b / "metadata.json", m | dict(status="planned", jobs=[], slurm_job_ids=[], checkpoint_paths=[]))
    index(b, "planned", TITLE)
    print(raw, flush=True)
    return raw


def submit(raw, b, m, stage, prior):
    n = 58 if stage in ("audit", "screen", "fit", "test") else 1
    part = m["training_partition"] if stage in ("screen", "fit") else "mit_preemptable"
    code = raw / "code"
    minutes = dict(
        index=15, audit=90, pilot=20, screen=90, fit=240, test=120, report=60, collect=90, advance=15
    )[stage]
    mem = 16 if stage in ("report", "collect") else 8
    args = [
        "--parsable",
        "--requeue",
        f"--partition={part}",
        f"--mem={mem}G",
        f"--time={minutes}",
        f"--job-name=tr-{stage}",
        f"--chdir={code}",
        f"--output={b}/logs/%x-%A_%a.log",
    ]
    if stage in ("audit", "test"):
        args.append("--constraint=" + "|".join(plan_for(raw)["replay_nodes"]))
    if n > 1:
        args.append("--array=0-57%" + ("20" if stage in ("audit", "test") else "40"))
    if prior:
        kind = "afterany" if stage in ("collect", "advance") else "afterok"
        args.extend([f"--dependency={kind}:{prior}", "--kill-on-invalid-dep=yes"])
    args.extend([str(code / "scripts/slurm/tree-readouts.sbatch"), stage, str(raw)])
    out("sbatch", "--test-only", *args)
    job = int(out("sbatch", *args).split(";")[0])
    m["jobs"].append(
        dict(stage=stage, id=job, count=n, partition=part, command=shlex.join(["sbatch", *args]))
    )
    m["slurm_job_ids"].append(job)
    m["status"] = "running"
    save_json(b / "metadata.json", m)
    print(stage, job, flush=True)
    return job


def run(raw, action):
    b = Path(read_json(raw / "manifest.json")["bundle"])
    m = read_json(b / "metadata.json")
    if m["status"] == "completed":
        return
    accounting(b, m) if m["jobs"] else None
    failures = [read_json(p) for p in sorted(raw.glob("failure-*.json"))]
    save_json(b / "failures.json", failures)
    m["checkpoint_paths"] = [str(p) for p in sorted(raw.glob("cell-*/*/*.joblib"))]
    m["status"] = "incomplete"
    save_json(b / "metadata.json", m)
    if action == "collect" or failures:
        index(b, "incomplete", TITLE)
        require(not failures and (b / "SUMMARY.md").exists(), "incomplete campaign")
        from src.framework.direction1.tree_readouts.review import preview

        preview(raw, plan_for(raw), b)
        subprocess.run([sys.executable, PUBLISH, KEY, b, "--finalize"], check=True)
        return
    if action == "advance":
        require((raw / "pilot.json").exists(), "missing pilot")
    stages = (
        ["index", "audit", "pilot", "advance"]
        if action == "launch"
        else ["screen", "fit", "test", "report", "collect"]
    )
    prior = None
    for stage in stages:
        registered = [a for a in m["jobs"] if a["stage"] == stage]
        prior = registered[-1]["id"] if registered else submit(raw, b, m, stage, prior)
    index(b, "running", TITLE)


if __name__ == "__main__":
    action, arg = sys.argv[1:]
    require(action in ("launch", "advance", "collect"), "unknown action")
    raw = register(arg) if action == "launch" else Path(arg)
    with lock(raw / "submit.lock"):
        run(raw, action)
