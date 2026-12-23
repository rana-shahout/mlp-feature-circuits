"""Manager CLI. Invoke via python scripts/workspace_views.py --after python scripts/minimal_cart_run.py ..."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
from datetime import datetime, timezone

import yaml

PROTOCOL = "minimal-teachers-cart-v1"
PLAN = Path("configs/framework") / (PROTOCOL + ".yaml")
ROOT = (Path(os.environ["MLP_POOL_ROOT"]) / "results").resolve()
RUNS = Path(os.environ["MLP_RUNS"])
SEEDS = [86029, 86037, 86041, 86057, 86069]


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def now():
    return datetime.now(timezone.utc)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replace(path, data):
    tmp = path.with_name("." + uuid.uuid4().hex)
    tmp.write_text(data)
    tmp.replace(path)


def save(meta):
    bundle = Path(meta["bundle"])
    with (ROOT / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = ROOT / "INDEX.md"
        text = index.read_text()
        rel = bundle.relative_to(ROOT)
        label = f'| [{bundle.name}]({rel}/metadata.json)'
        row = f'{label} | {meta["status"]} | Summary and figures pending |'
        if label in text:
            text = "\n".join(row if line.startswith(label) else line for line in text.splitlines()) + "\n"
        else:
            title = ("## Direction 1 — SDV1 direct verifiers" if meta["protocol"]=="sdv1-transformer-raw" else "## Direction 1 — VR1 verification and reuse" if meta["protocol"]=="vr1-verification-reuse"
                     else "## Direction 1 — SD1.1 temporal history" if meta["protocol"]=="sd11-layer13-temporal-history"
                     else "## Direction 1 — SD1 layer 13 token trees" if meta["protocol"]=="sd1-layer13-token-trees"
                     else "## Direction 1 — Layer 13 local replacement" if meta["protocol"]=="transformer-local-mlp-l13"
                     else "## Direction 1 — Transformer feature scaling" if meta["protocol"]=="transformer-feature-scaling"
                     else "## Direction 1 — Transformer data scaling" if meta["protocol"]=="transformer-data-scaling"
                     else "## Direction 1 — Transformer exits" if meta["protocol"]=="transformer-mlp-trees-v1"
                     else "## Direction 1 — Paired readouts" if meta["protocol"]=="paired-readouts"
                     else "## Direction 1 — Budgeted encoders" if meta["protocol"] == "budgeted-encoders"
                     else "## Direction 1 — Training validation" if meta["protocol"] == "majority-training-validation"
                     else "## Direction 1 — Majority controls" if meta["protocol"] == "majority-controls"
                     else "## Direction 1 — Ensembles on minimal teachers"
                     if meta["protocol"] == "minimal-teachers-ensembles-v1"
                     else "## Direction 1 — CART on minimal teachers")
            if title not in text:
                text += f"\n{title}\n\n| Run | Status | Report |\n| --- | --- | --- |\n"
            start = text.index("\n", text.index("| ---", text.index(title)))
            text = text[:start] + "\n" + row + text[start:]
        replace(bundle / "metadata.json", json.dumps(meta, indent=2) + "\n")
        replace(index, text)


def register():
    code = command("git", "rev-parse", "HEAD")
    if command("git", "branch", "--show-current") != "main" or command(
        "git", "ls-remote", "origin", "refs/heads/main").split()[0] != code:
        raise ValueError("Require published main")
    config = subprocess.check_output(["git", "show", code + ":" + str(PLAN)])
    plan = yaml.safe_load(config)
    source = RUNS / "direction1/minimal-teachers-v1" / plan["handoff"] / "teacher_manifest.json"
    if digest(source.read_bytes()) != plan["manifest_sha256"]:
        raise ValueError("Handoff changed")
    teachers = json.loads(source.read_text())
    archive = subprocess.check_output(["git", "archive", code, "src", "configs", "scripts",
                                       ".agents/skills/research-figures"])
    run = now().strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    rel = Path("direction1") / PROTOCOL / run
    raw, bundle = RUNS / rel, ROOT / rel
    for p in (bundle, raw):
        p.mkdir(parents=True)
        (p / "config.yaml").write_bytes(config)
    (bundle / "logs").mkdir()
    (raw / "code.tar").write_bytes(archive)
    record = dict(protocol=PROTOCOL, run_id=run, raw=str(raw), bundle=str(bundle),
                  git_commit=code, source_branch="main", snapshot=digest(archive),
                  tree=command("git", "rev-parse", "HEAD^{tree}"), config_sha256=digest(config),
                  spec_sha256=digest(subprocess.check_output(["git","show",code+":docs/minimal-teachers-cart-v1.md"])),
                  seeds=SEEDS, dictionary_seeds=plan["dictionary_seeds"], registered_at_utc=now().isoformat(),
                  teacher_manifest=str(source), checkpoint_paths=[
                      a["path"] for t in plan["tasks"] for a in teachers["cohorts"][t]["selected"]["models"]])
    (raw / "manifest.json").write_text(json.dumps(record, indent=2))
    save(dict(record, status="planned", jobs=[], slurm_job_ids=[], gpu_type=[], slurm_records=[]))
    print(bundle)


def submit(meta, stage, indices, hours, dependency):
    bundle = Path(meta["bundle"])
    gpu = stage == "train"
    partition = "mit_normal_gpu" if gpu else "mit_normal"
    args = ["sbatch", "--parsable", "-p", partition, "-c", "2", "--mem=24G",
            f"--time={hours}:00:00", "--job-name=mc-" + stage,
            "--output=" + str(bundle / "logs/%x-%A_%a.log")]
    if gpu:
        args += ["--gres=gpu:1"]
    if stage in ("cart", "train"):
        if not indices or len(set(indices)) != len(indices) or not set(indices) <= set(range(40)):
            raise ValueError("Invalid indices")
        args += ["--array=" + ",".join(map(str, indices)) + ("%4" if gpu else "%20")]
    elif indices != [0]:
        raise ValueError("Expected singleton")
    if dependency:
        args += ["--dependency=afterok:" + dependency, "--kill-on-invalid-dep=yes"]
    script = "scripts/slurm/minimal-cart.sbatch"
    if Path(script).read_bytes() != subprocess.check_output(["git", "show", meta["git_commit"] + ":" + script]):
        raise ValueError("Changed wrapper")
    args += [script, meta["raw"], stage, meta["snapshot"]]
    subprocess.run(args[:1] + ["--test-only"] + args[1:], check=True)
    job = command(*args).split(";")[0]
    meta["jobs"].append(dict(id=job, stage=stage, indices=indices, command=args, partition=partition))
    meta["slurm_job_ids"].append(job)
    meta["status"] = "running"
    save(meta)
    print(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "status", "publish", "verify", "train", "cart", "report"])
    parser.add_argument("bundle", nargs="?", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, default=[0])
    parser.add_argument("--hours", type=int, default=1)
    parser.add_argument("--dependency")
    args = parser.parse_args()
    if args.action == "register":
        return register()
    bundle = args.bundle.resolve()
    with (bundle / "logs/manager.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = json.loads((bundle / "metadata.json").read_text())
        if meta["protocol"] != PROTOCOL or meta["status"] == "completed":
            raise ValueError("Wrong or sealed registration")
        if args.action not in ("status", "publish"):
            return submit(meta, args.action, args.indices, args.hours, args.dependency)
        records = command("sacct", "-nXP", "-j", ",".join(meta["slurm_job_ids"]), "-o",
                          "JobID,Partition,State,ExitCode,Elapsed,AllocTRES,NodeList,End").splitlines()
        meta["slurm_records"] = records
        rows = [r.split("|") for r in records]
        meta["gpu_type"] = sorted({x for row in rows for x in row[5].split(",") if "gpu:" in x})
        states = {r[2] for r in rows}
        if states & {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING"}:
            meta["status"] = "running"
        else:
            meta["status"] = "incomplete" if states == {"COMPLETED"} else "failed"
        if args.action == "publish":
            if meta["status"] == "running" or not (bundle / "SUMMARY.md").is_file():
                raise ValueError("Await final report and accounting")
            meta["rendered_at_utc"] = datetime.fromtimestamp((bundle/"SUMMARY.md").stat().st_mtime,
                                                             timezone.utc).isoformat()
            meta["status"] = "incomplete"
        save(meta)
        print(*records, sep="\n")
        if args.action == "publish":
            subprocess.run(["python", "scripts/publish_figures.py", "direction1/minimal-teachers-cart",
                            bundle, "--finalize"], check=True)


if __name__ == "__main__":
    main()
