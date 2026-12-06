"""Submit versioned digits development stages with durable dependencies."""

import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest,read_json,save_json
from src.framework.direction1.dictionary.campaign import verified
from src.framework.direction1.dictionary.repair_report import index


def register():
    config=Path("configs/framework/dictionary-repair-v4.yaml")
    plan=yaml.safe_load(config.read_text())
    version=datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
    root=Path(os.environ["MLP_RUNS"])/"direction1"
    raw=root/"dictionary-repair-v4"/version
    bundle=Path(os.environ["MLP_POOL_ROOT"])/"results/direction1/dictionary-repair-v4"/version
    source=root/plan["digits_source"]
    history=root/"dictionary-v3/digits8x8"/plan["historical_run"]
    teacher,data=verified(source)
    if read_json(history/"run.json")["source"]!=str(source):
        raise ValueError("Historical replay must use the identical frozen teacher")
    for folder in (raw,bundle):
        folder.parent.mkdir(parents=True,exist_ok=True)
        folder.mkdir()
        (folder/"config.yaml").write_bytes(config.read_bytes())
    (bundle/"logs").mkdir()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    code=raw/"code"
    code.mkdir()
    with subprocess.Popen(["git","archive",commit,"src"],stdout=subprocess.PIPE) as git:
        subprocess.run(["tar","xf","-","-C",str(code)],stdin=git.stdout,check=True)
        if git.wait(): raise RuntimeError("Snapshot failed")
    manifest=dict(run_id=version,raw=str(raw),bundle=str(bundle),git_commit=commit,
                  config_sha256=digest(config),digits_source=str(source),historical_run=str(history),
                  digits_identity=dict(teacher=teacher["checkpoint_hash"],targets=teacher["target_hash"],splits=data["hashes"]))
    save_json(raw/"manifest.json",manifest)
    save_json(bundle/"metadata.json",manifest|dict(status="planned",seeds=plan["evaluation_seeds"],
              gpu_type="l40s",slurm_job_ids=[],jobs=[],checkpoint_paths=[]))
    index(bundle,"planned")
    return raw


def schedule(raw, launch):
    manifest=read_json(raw/"manifest.json")
    bundle=Path(manifest["bundle"])
    record=bundle/"metadata.json"
    meta=read_json(record)

    def submit(stage, resources, dataset=None, dependencies=(), dependency_mode="afterok"):
        name=f"dict-v4-{dataset+'-' if dataset else ''}{stage}"
        command=["sbatch",*resources,f"--job-name={name}",f"--output={bundle}/logs/%x-%A_%a.log"]
        invocation=["scripts/slurm/dictionary-repair-v4.sbatch",stage,str(raw)]
        if dataset: invocation.extend(["--dataset",dataset])
        subprocess.run([*command,"--test-only",*invocation],check=True)
        if dependencies:
            command += [f"--dependency={dependency_mode}:"+":".join(dependencies),"--kill-on-invalid-dep=yes"]
        command += ["--parsable",*invocation]
        job=subprocess.check_output(command,text=True).strip().split(";")[0]
        if not job.isdigit(): raise ValueError(f"Unexpected job ID {job}")
        meta["slurm_job_ids"].append(int(job))
        meta["jobs"].append(dict(id=int(job),stage=stage,dataset=dataset,command=shlex.join(command),
                                 resources=resources,dependencies=list(dependencies)))
        meta["status"]="running"
        save_json(record,meta)
        index(bundle,"running")
        print(stage,dataset,job,flush=True)
        return job

    cpu=["--partition=mit_normal"]
    gpu=["--partition=mit_normal_gpu","--gpus=l40s:1"]
    if not launch:
        submit("prepare",cpu+["--time=00:12:00"])
        submit("smoke",["--partition=mit_preemptable","--gpus=l40s:1","--time=00:08:00"])
        return
    smoke=next(j for j in meta["jobs"] if j["stage"]=="smoke")
    if subprocess.check_output(["sacct","-X","-nP","-j",str(smoke["id"]),"-o","State,ExitCode"],text=True).strip()!="COMPLETED|0:0":
        raise RuntimeError("CUDA learnability smoke must pass before research")
    prep=str(next(j["id"] for j in meta["jobs"] if j["stage"]=="prepare"))
    teacher=submit("teacher",gpu+["--time=00:12:00"],dependencies=[prep])
    finals=[]
    for data in ("digits8x8","mnist"):
        controls=submit("controls",gpu+["--time=00:30:00"],data,[teacher] if data=="mnist" else [])
        cal=submit("calibrate",gpu+["--array=0-7%2","--time=00:30:00"],data,[controls])
        finals.append(submit("evaluation",gpu+["--array=0-7%2","--time=01:20:00"],data,[cal]))
    submit("report",cpu+["--time=00:30:00"],dependencies=finals,dependency_mode="afterany")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--launch",type=Path)
    args=cli.parse_args()
    if subprocess.check_output(["git","status","--porcelain"],text=True):
        raise SystemExit("Submit from a clean committed checkout")
    raw=args.launch or register()
    print(raw,flush=True)
    schedule(raw,args.launch is not None)


if __name__=="__main__":
    main()
