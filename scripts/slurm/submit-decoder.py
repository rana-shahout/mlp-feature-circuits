"""Launch immutable CPU-only diagnostic or reconcile its upstream jobs."""

import yaml
import os, sys, subprocess, uuid, shlex, fcntl
from pathlib import Path
from datetime import datetime, timezone
from src.framework.direction1.artifacts import save_json, read_json, digest
from src.framework.direction1.dictionary.repair_report import index
from src.framework.direction1.cart.decoder_check import cells, study


def out(*args):
    return subprocess.check_output(args, text=True).strip()


if len(sys.argv) > 1:
    raw = Path(sys.argv[1])
    b = Path(read_json(raw / "manifest.json")["bundle"])
    m = read_json(b / "metadata.json")
    os.environ["TZ"] = "UTC"
    records = out(
        "sacct",
        "-X",
        "-nP",
        "-j",
        ",".join(map(str, m["slurm_job_ids"])),
        "-o",
        "JobID,Partition,State,ExitCode,Elapsed,NodeList,AllocTRES,End",
    )
    if m["status"] == "completed":
        sys.exit(0)
    failures = [read_json(p) for p in raw.glob("missing-*.json")]
    save_json(b / "failures.json", failures)
    m.update(slurm_records=records.splitlines(), status="incomplete")
    (b / "slurm.txt").write_text(records + "\n")
    if (b / "coverage.json").exists():
        coverage = read_json(b / "coverage.json")
        m["checkpoint_paths"] = [
            a["entry"]["checkpoint"] for a in coverage if "checkpoint" in a.get("entry", {})
        ]
        m["seeds"] = [
            {k: a["entry"].get(k) for k in ("id", "seed", "tree_seed", "teacher_seed")} | {"job": a["job"]}
            for a in coverage
            if a["available"]
        ]
    save_json(b / "metadata.json", m)
    index(b, "incomplete", "## Direction 1 — Decoder check")
    if failures or not (b / "SUMMARY.md").exists():
        raise RuntimeError(f"Unverified diagnostic. See {b}/failures.json and logs")
    subprocess.run(
        [
            sys.executable,
            Path.home() / "mlp-feature-circuits/scripts/publish_figures.py",
            "direction1/decoder-check",
            b,
            "--finalize",
        ],
        check=True,
    )
else:
    commit = out("git", "rev-parse", "HEAD")
    subprocess.run(["git", "fetch", "origin", "main"], check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], check=True)
    folder = Path(os.environ["MLP_POOL_ROOT"]) / "results/direction1"
    guard = (folder / ".decoder.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX)
    parents = {}
    for protocol in yaml.safe_load(out("git", "show", commit + ":configs/framework/decoder-check-v1.yaml"))[
        "sources"
    ]:
        candidates = [
            p.parent
            for p in (folder / protocol).glob("*/metadata.json")
            if read_json(p)["status"] == "completed" and read_json(p).get("summary_validated_at_utc")
        ]
        if not candidates:
            raise ValueError(f"No verified {protocol} parent")
        parent = max(candidates)
        parents[protocol] = dict(
            bundle=str(parent),
            manifest=digest(parent / "source-manifest.json"),
            metrics=digest(parent / "metrics.csv"),
        )
    supersedes = []
    for prior in (folder / "decoder-check-v1").glob("*/metadata.json"):
        old = read_json(prior)
        if old.get("parents") != parents:
            continue
        if old["status"] in ("incomplete", "failed"):
            supersedes.append(old["run_id"])
        if old["status"] in ("running", "planned", "completed"):
            print("Already registered", prior)
            sys.exit(0)
    rid = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    rel = Path("direction1/decoder-check-v1") / rid
    raw = Path(os.environ["MLP_RUNS"]) / rel
    b = Path(os.environ["MLP_POOL_ROOT"]) / "results" / rel
    for p in (raw, b):
        p.mkdir(parents=True)
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as proc:
        subprocess.run(["tar", "xf", "-", "-C", code], stdin=proc.stdout, check=True)
        if proc.wait():
            raise RuntimeError("archive")
    (code / ".venv").symlink_to(os.environ["VIRTUAL_ENV"])
    for p in (raw, b):
        (p / "config.yaml").write_bytes((code / "configs/framework/decoder-check-v1.yaml").read_bytes())
    (b / "logs").mkdir()
    (raw / "mpl").mkdir()
    m = dict(
        parents=parents,
        supersedes=supersedes,
        git_commit=commit,
        raw=str(raw),
        bundle=str(b),
        run_id=rid,
        source_branch="main",
        config_sha256=digest(raw / "config.yaml"),
    )
    save_json(raw / "manifest.json", m)
    m.update(
        status="planned",
        jobs=[],
        slurm_job_ids=[],
        seeds="paired source seeds in choices.json",
        gpu_type=None,
        checkpoint_paths=[],
    )
    save_json(b / "metadata.json", m)
    index(b, "planned", "## Direction 1 — Decoder check")
    print(raw, flush=True)
    plan = study.plan_for(raw)
    prior = None
    partition = "mit_preemptable"
    for stage, n in [
        ("audit", 1),
        ("evaluate", len(cells(study.plan_for(raw)))),
        ("report", 1),
        ("collect", 1),
    ]:
        args = [
            "--parsable",
            f"--partition={partition}",
            "--mem=6G",
            "--time=20",
            f"--job-name=dec-{stage}",
            f"--chdir={code}",
            f"--output={b}/logs/%x-%A_%a.log",
        ]
        if n > 1:
            args.append(f"--array=0-{n - 1}%16")
            # Only the inference stage executes the archived GEMM and strict threshold.
            args.append("--constraint=" + "|".join(plan["replay_nodes"]))
        if prior:
            args += [
                "--dependency="
                + ("afterany" if stage in ("report", "collect") else "afterok")
                + ":"
                + prior,
                "--kill-on-invalid-dep=yes",
            ]
        args += list(map(str, [code / "scripts/slurm/decoder-check.sbatch", stage, raw]))
        out("sbatch", "--test-only", *args)
        prior = out("sbatch", *args).split(";")[0]
        m["jobs"].append(
            dict(
                stage=stage,
                id=int(prior),
                count=n,
                partition=partition,
                command=shlex.join(["sbatch", *args]),
            )
        )
        m["slurm_job_ids"].append(int(prior))
        m["status"] = "running"
        save_json(b / "metadata.json", m)
        index(b, "running", "## Direction 1 — Decoder check")
        print(stage, prior, flush=True)
