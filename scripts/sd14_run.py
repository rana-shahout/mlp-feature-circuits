"""SD1.4 manager. Use through workspace_views.py --after."""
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

PROTOCOL = "sd14-layer-width-scoring"
PLAN = Path("configs/framework") / (PROTOCOL + ".yaml")
SCRIPT = "scripts/slurm/sd14.sbatch"


def register():
    code = command("git", "rev-parse", "HEAD")
    if command("git", "branch", "--show-current") != "main" or command(
            "git", "ls-remote", "origin", "refs/heads/main").split()[0] != code:
        raise ValueError("Require published main")
    config = subprocess.check_output(["git", "show", code + ":" + str(PLAN)])
    plan = yaml.safe_load(config)
    archive = subprocess.check_output(["git", "archive", code, "src", "configs", "scripts",
                                       ".agents/skills/research-figures"])
    run = now().strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    folder = Path("direction1") / PROTOCOL
    prior = [json.loads(p.read_text()) for p in (ROOT/folder).glob("*/metadata.json")]
    if any(m["status"]!="failed" or m["run_id"]!=plan.get("recovery_of") for m in prior):
        raise ValueError("Reconcile existing registration")
    raw, bundle = RUNS / folder / run, ROOT / folder / run
    for path in (bundle, raw):
        path.mkdir(parents=True)
        (path / "config.yaml").write_bytes(config)
    (bundle / "logs").mkdir()
    (raw / "code.tar").write_bytes(archive)
    record = dict(recovery_of=plan.get("recovery_of"),recovery_checkpoint=None,protocol=PROTOCOL, run_id=run, raw=str(raw), bundle=str(bundle),
                  git_commit=code, source_branch="main", snapshot=digest(archive),
                  tree=command("git", "rev-parse", "HEAD^{tree}"), config_sha256=digest(config),
                  spec_sha256=digest(subprocess.check_output(["git","show",code+":docs/"+PROTOCOL+".md"])),
                  seeds=plan["seeds"], registered_at_utc=now().isoformat(),
                  checkpoint_paths=[str(raw/"neural"),str(raw/"models")], trial_ledger=str(raw / "ledger.json"),
                  development=plan["dev"],pilot_seed=plan["pilot"])
    (raw / "manifest.json").write_text(json.dumps(record, indent=2))
    save(dict(record, status="planned", jobs=[], slurm_job_ids=[], gpu_type=[], slurm_records=[]))
    print(bundle)


def freeze(meta):
    """Archive the completed pilot and pin the reviewed full-campaign revision."""
    code = command("git","rev-parse","HEAD")
    if command("git","ls-remote","origin","refs/heads/main").split()[0] != code:
        raise ValueError("Unpublished source")
    raw, bundle = Path(meta["raw"]), Path(meta["bundle"])
    config = subprocess.check_output(["git","show",code+":"+str(PLAN)])
    plan = yaml.safe_load(config)
    if (plan["pilot_commit"] != meta["git_commit"] or [j["stage"] for j in meta["jobs"]]!=["pilot"] or
            len(meta["slurm_records"])!=1 or not all(row.split("|")[2:4]==["COMPLETED","0:0"] for row in meta["slurm_records"]) or
            not meta["slurm_records"][0].split("|")[2:4]==["COMPLETED","0:0"]):
        raise ValueError("Require successful pilot")
    gate = json.loads((raw/"gate.json").read_text())
    for name in ("samples","pilot"):
        if digest((raw/(name+".json")).read_bytes()) != (plan if name=="samples" else gate)[name+"_hash"]:
            raise ValueError("Missing pilot evidence")
    archive = subprocess.check_output(["git","archive",code,"src","configs","scripts",
                                       ".agents/skills/research-figures"])
    if gate["sha"]!=code or gate["tree"]!=command("git","rev-parse","HEAD^{tree}"):
        raise ValueError("Gate mismatch")
    for base,name in ((raw,"code.tar"),(raw,"config.yaml"),(raw,"manifest.json"),
                      (bundle,"config.yaml"),(bundle,"metadata.json")):
        if (base/("pilot-"+name)).exists():
            raise ValueError("Already frozen")
        (base/("pilot-"+name)).write_bytes((base/name).read_bytes())
    (raw/"code.tar").write_bytes(archive)
    for base in (raw,bundle):
        (base/"config.yaml").write_bytes(config)
    reg = json.loads((raw/"pilot-manifest.json").read_text())
    reg.update(pilot_commit=meta["git_commit"],pilot_snapshot=meta["snapshot"],
               snapshot=digest(archive),tree=gate["tree"],git_commit=code,
               full_gate=gate,config_sha256=digest(config),
               spec_sha256=digest(subprocess.check_output(["git","show",code+":docs/"+PROTOCOL+".md"])))
    (raw/"manifest.json").write_text(json.dumps(reg,indent=2))
    meta.update(reg)
    save(meta)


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
    arrays = dict(heads=5, lists=5)
    if stage == "train":
        arrays["train"] = 5 * len(json.loads((raw/"lock.json").read_text())["sites"])
    if stage in arrays:
        if not indices or len(set(indices))!=len(indices) or not set(indices)<=set(range(arrays[stage])):
            raise ValueError("Invalid shard")
    elif indices!=[0]:
        raise ValueError("Expected singleton")
    for job in meta["jobs"]:
        if job["stage"]==stage and set(indices).intersection(job["indices"]):
            live=command("squeue","-rh","-u",os.environ["USER"],"-o","%i").splitlines()
            done=command("sacct","-nXP","-j",job["id"],"-o","JobID,State").splitlines()
            completed={x.split("|")[0] for x in done if x.endswith("|COMPLETED")}
            if any(job["id"]+(f"_{i}" if stage in arrays else "") in completed for i in set(indices).intersection(job["indices"])):
                raise ValueError("Completed writer")
            if any(job["id"]+(f"_{i}" if stage in arrays else "") in live for i in indices):
                raise ValueError("Active writer")
    mem=8 if stage in ("lock",) else 32 if stage in ("validate","capture","lists","pilot","heads") else 64
    cmd=["sbatch","--parsable","-p",args.partition,"-c",("8" if stage in ("pilot","heads","train","lists","capture") else "2"),f"--mem={mem}G",f"--time={args.minutes}",
         "--job-name=sd14-"+stage,"--output="+str(bundle/"logs/%x-%A_%a.log")]
    if stage in arrays:
        cmd += ["--array="+",".join(map(str,indices))+("%5" if stage=="lists" else "%2")]
    if stage in ("pilot","capture","heads","validate","train"):
        if args.partition not in ("mit_normal_gpu","mit_preemptable"):
            raise ValueError("GPU required")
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
    parser.add_argument("action", choices=["register","freeze","pilot","capture","heads","lists","lock","validate","train","report","status","publish"])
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
        if args.action=="freeze":
            return freeze(meta)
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
        for job in meta["jobs"]:
            matches = [r for r in rows if r[0]==job["id"] and r[2]=="COMPLETED"]
            if matches:
                job["partition"]=matches[0][1]
                job["actual_resources"]=matches[0][5]
                updates=Path(meta["raw"])/(job["id"]+".updates")
                if updates.exists():
                    job["pending_updates"]=updates.read_text().splitlines()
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
            subprocess.run(["python", "scripts/publish_figures.py", "direction1/sd14-layer-width-scoring",
                            bundle, "--finalize"], check=True)


if __name__ == "__main__":
    main()
