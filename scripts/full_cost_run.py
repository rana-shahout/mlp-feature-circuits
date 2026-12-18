"""Phase 5 manager. Use through workspace_views.py --after."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
import subprocess
import uuid
from pathlib import Path

import yaml

from minimal_cart_run import RUNS, ROOT, command, digest, now, save

PROTOCOL = "full-cost"
PLAN = Path("configs/framework") / (PROTOCOL + ".yaml")
SCRIPT = "scripts/slurm/full-cost.sbatch"


def register():
    code = command("git", "rev-parse", "HEAD")
    if command("git", "branch", "--show-current") != "main" or command(
            "git", "ls-remote", "origin", "refs/heads/main").split()[0] != code:
        raise ValueError("Require published main")
    config = subprocess.check_output(["git", "show", code + ":" + str(PLAN)])
    plan = yaml.safe_load(config)
    parent = RUNS / "direction1/budgeted-encoders" / plan["parent"]
    for name,field in (("exports","exports"),("matched-exports","matched")):
        path = parent / (name+".json")
        if digest(path.read_bytes())!=plan[field]:
            raise ValueError("Phase 3 source mismatch")
    paired = RUNS / "direction1/paired-readouts" / plan["paired"]
    for key in ("records","ledger"):
        if digest((paired/(key+".json")).read_bytes()) != plan[key]:
            raise ValueError("Changed Phase 4 evidence")
    archive = subprocess.check_output(["git", "archive", code, "src", "configs", "scripts",
                                       ".agents/skills/research-figures"])
    run = now().strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    folder = Path("direction1") / PROTOCOL
    if any((ROOT / folder).glob("*/metadata.json")):
        raise ValueError("Reconcile existing registration")
    raw, bundle = RUNS / folder / run, ROOT / folder / run
    for path in (bundle, raw):
        path.mkdir(parents=True)
        (path / "config.yaml").write_bytes(config)
    (bundle / "logs").mkdir()
    (raw / "code.tar").write_bytes(archive)
    record = dict(protocol=PROTOCOL, run_id=run, raw=str(raw), bundle=str(bundle), parent=str(parent),
                  git_commit=code, source_branch="main", snapshot=digest(archive),
                  tree=command("git", "rev-parse", "HEAD^{tree}"), config_sha256=digest(config),
                  spec_sha256=digest(subprocess.check_output(["git","show",code+":docs/"+PROTOCOL+".md"])),
                  seeds=plan["seeds"], registered_at_utc=now().isoformat(), encoder_manifests=[str(parent/name) for name in ("exports.json","matched-exports.json")],
                  checkpoint_paths=[str(raw / f"train-{i}.json") for i in range(5)], trial_ledger=str(raw / "ledger.json"),
                  readout_seeds=plan["readout"], development=plan["pilot"], paired=str(paired))
    (raw / "manifest.json").write_text(json.dumps(record, indent=2))
    save(dict(record, status="planned", jobs=[], slurm_job_ids=[], gpu_type=[], slurm_records=[]))
    print(bundle)


def submit(meta, args):
    stage, indices = args.action, args.indices
    raw, bundle = Path(meta["raw"]), Path(meta["bundle"])
    if Path(SCRIPT).read_bytes() != subprocess.check_output(["git","show",meta["git_commit"]+":"+SCRIPT]):
        raise ValueError("Wrapper drift")
    if stage not in ("pilot",):
        gate = meta.get("full_gate", {})
        if gate.get("sha") != meta["git_commit"] or gate.get("tree") != meta["tree"] or not all(
                gate.get(k) == "PASS" for k in ("science","testing","pilots")):
            raise ValueError("Missing launch verdicts")
    if stage in ("train",):
        if len(set(indices)) != len(indices) or not set(indices) <= set(range(5)):
            raise ValueError("Invalid shard")
    elif indices != [0]:
        raise ValueError("Expected singleton")
    for job in meta["jobs"]:
        if job["stage"] == stage and set(indices).intersection(job["indices"]):
            live = command("squeue","-rh","-u",os.environ["USER"],"-o","%i").splitlines()
            if any(job["id"] + (f"_{i}" if stage in ("train",) else "") in live for i in indices):
                raise ValueError("Active writer")
    cmd = ["sbatch","--parsable","-p",args.partition,"-c","1","--mem=7G",f"--time={args.minutes}",
           "--job-name=fc5-"+stage, "--output="+str(bundle/"logs/%x-%A_%a.log")]
    if stage in ("train",):
        cmd += ["--array="+",".join(map(str,indices))+"%2"]
    if stage in ("pilot","train","gpu"):
        if args.partition != "mit_normal_gpu":
            raise ValueError("Expected GPU partition")
        cmd += ["--gres=gpu:1"]
    if args.dependency:
        cmd += ["--dependency=afterok:"+args.dependency, "--kill-on-invalid-dep=yes"]
    cmd += [SCRIPT,str(raw),stage,meta["snapshot"]]
    subprocess.run(["sbatch","--test-only",*cmd[1:]],check=True)
    job = command(*cmd).split(";")[0]
    meta["jobs"].append(dict(id=job,stage=stage,indices=indices,command=cmd,partition=args.partition))
    meta["slurm_job_ids"].append(job)
    meta["status"] = "running"
    save(meta)
    print(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register","cpu","pilot","train","gpu","report","status","publish"])
    parser.add_argument("bundle", nargs="?", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, default=[0])
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--dependency")
    parser.add_argument("--partition", choices=["mit_normal","mit_normal_gpu","mit_preemptable"], default="mit_normal")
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
            return submit(meta, args)
        records = command("sacct", "-nXP", "-j", ",".join(meta["slurm_job_ids"]), "-o",
                          "JobID,Partition,State,ExitCode,Elapsed,AllocTRES,NodeList,End").splitlines()
        meta["slurm_records"] = records
        rows = [r.split("|") for r in records]
        meta["gpu_type"] = sorted({x for row in rows for x in row[5].split(",") if "gpu:" in x})
        if (Path(meta["raw"]) / "pilot.json").exists():
            records_file = [json.loads(f.read_text()) for f in Path(meta["raw"]).glob("*.device.json")]
            meta["gpu_type"] = sorted({r["gpu"] for r in records_file})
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
            subprocess.run(["python", "scripts/publish_figures.py", "direction1/full-cost",
                            bundle, "--finalize"], check=True)


if __name__ == "__main__":
    main()
