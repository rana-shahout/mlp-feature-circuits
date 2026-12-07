"""Register immutable inputs and submit the BatchTopK quality campaign."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.campaign import verified
from src.framework.direction1.dictionary.batch_quality_report import index


def register(reuse_audit=None, previous=None):
    config=Path("configs/framework/batchtopk-quality-v1.yaml")
    plan=yaml.safe_load(config.read_text())
    name=datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
    root=Path(os.environ["MLP_RUNS"])/"direction1"
    raw=root/"batchtopk-quality"/name
    bundle=Path(os.environ["MLP_POOL_ROOT"])/"results/direction1/batchtopk-quality"/name
    prior=root/"dictionary-repair-v4"/plan["prior"]
    sources=dict(mnist=prior,digits8x8=prior,dnf=root/plan["dnf_source"])
    identities={}
    for dataset in ("dnf","digits8x8"):
        source=root/plan[f"{'digits' if dataset=='digits8x8' else dataset}_source"]
        teacher,data=verified(source)
        identities[dataset]=dict(teacher=teacher["checkpoint_hash"],targets=teacher["target_hash"],splits=data["hashes"])
    if identities["digits8x8"]!=read_json(prior/"manifest.json")["digits_identity"]:
        raise ValueError("V4 Digits8x8 identity differs")
    teacher=read_json(prior/"mnist-teacher.json")
    identities["mnist"]=dict(teacher=teacher["teacher_hash"],targets=teacher["target_hash"],splits=teacher["identity"]["data"])
    for folder in (raw,bundle):
        folder.parent.mkdir(parents=True,exist_ok=True)
        folder.mkdir()
        (folder/"config.yaml").write_bytes(config.read_bytes())
    (bundle/"logs").mkdir()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    (raw/"code").mkdir()
    with subprocess.Popen(["git","archive",commit,"src"],stdout=subprocess.PIPE) as git:
        subprocess.run(["tar","xf","-","-C",str(raw/"code")],stdin=git.stdout,check=True)
        if git.wait():
            raise RuntimeError("Snapshot failed")
    manifest=dict(run_id=name,raw=str(raw),bundle=str(bundle),git_commit=commit,config_sha256=digest(config),
                  sources={k:str(v) for k,v in sources.items()},identities=identities)
    if reuse_audit is not None:
        audited=read_json(reuse_audit/"manifest.json")
        audit=reuse_audit/"historical-audit.json"
        if audited["identities"]!=identities or audited["config_sha256"]!=manifest["config_sha256"]:
            raise ValueError("Cannot reuse an audit of different inputs")
        if len(read_json(audit))!=40:
            raise ValueError("Cannot reuse incomplete checkpoint audit")
        (raw/"historical-audit.json").write_bytes(audit.read_bytes())
        manifest["reused_audit"]=dict(source=str(reuse_audit),git_commit=audited["git_commit"],sha256=digest(audit))
    if previous is not None:
        old=read_json(previous/"manifest.json")
        if old["identities"]!=identities or old["config_sha256"]!=manifest["config_sha256"]:
            raise ValueError("Continuation requires identical frozen inputs and configuration")
        completed=len(list((previous/"fits/mnist/evaluation").glob("*/metrics.json")))
        smoke=len(list((previous/"fits/fixture/smoke").glob("*/metrics.json")))
        if completed!=20 or smoke!=4:
            raise ValueError("Continuation requires the complete MNIST and CUDA smoke cohorts")
        original=read_json(Path(old["bundle"])/"metadata.json")
        manifest["reused_run"]=dict(path=str(previous),bundle=old["bundle"],git_commit=old["git_commit"],
                                    slurm_job_ids=original["slurm_job_ids"])
        for path in (previous/"fits").glob("*/*/*/metrics.json"):
            dst=raw/path.relative_to(previous)
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(path.read_bytes())
        for path in previous.glob("*-pca.json"):
            (raw/path.name).write_bytes(path.read_bytes())
        for path in (previous/"choices/mnist").glob("*.json"):
            dst=raw/path.relative_to(previous)
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(path.read_bytes())
    save_json(raw/"manifest.json",manifest)
    save_json(bundle/"metadata.json",manifest|dict(status="planned",seeds=plan["evaluation_seeds"],
              gpu_type="l40s",slurm_job_ids=[],jobs=[],checkpoint_paths=[]))
    index(bundle,"planned")
    return raw


def schedule(raw, launch, queue_after_smoke=False):
    manifest=read_json(raw/"manifest.json")
    bundle=Path(manifest["bundle"])
    record=bundle/"metadata.json"
    meta=read_json(record)

    def submit(stage, resources, dataset=None, dependencies=(), mode="afterok"):
        name=f"btk-{dataset+'-' if dataset else ''}{stage}"
        command=["sbatch",*resources,f"--job-name={name}",f"--output={bundle}/logs/%x-%A_%a.log"]
        invocation=["scripts/slurm/batchtopk-quality.sbatch",stage,str(raw)]
        if dataset:
            invocation.extend(["--dataset",dataset])
        subprocess.run([*command,"--test-only",*invocation],check=True)
        if dependencies:
            command += [f"--dependency={mode}:"+":".join(dependencies),"--kill-on-invalid-dep=yes"]
        command += ["--parsable",*invocation]
        job=subprocess.check_output(command,text=True).strip().split(";")[0]
        if not job.isdigit():
            raise ValueError(f"Unexpected job ID {job}")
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
        dependency=[] if manifest.get("reused_audit") else [submit("audit",cpu+["--time=00:12:00"])]
        submit("smoke",["--partition=mit_preemptable","--gpus=l40s:1","--time=00:05:00"],dependencies=dependency)
        return
    predecessor=[]
    if not manifest.get("reused_run"):
        smoke=next(j for j in meta["jobs"] if j["stage"]=="smoke")
        smoke_id=str(smoke["id"])
        accounting=subprocess.check_output(["sacct","-X","-nP","-j",smoke_id,"-o","State,ExitCode"],text=True).strip()
        if accounting!="COMPLETED|0:0":
            state=subprocess.run(["scontrol","show","job","-o",smoke_id],text=True,capture_output=True).stdout
            if "JobState=COMPLETED " in state and "ExitCode=0:0 " in state:
                pass
            elif queue_after_smoke and any(f"JobState={phase} " in state for phase in ("PENDING","RUNNING","COMPLETING")):
                predecessor=[smoke_id]
            else:
                raise RuntimeError("CUDA learnability smoke must pass before research")
    terminals=[]
    for dataset in (("dnf","digits8x8") if manifest.get("reused_run") else ("mnist","dnf","digits8x8")):
        resources=gpu+["--array=0-3%2"]
        if len(list((raw/"fits"/dataset/"controls").glob("*/metrics.json")))!=4:
            predecessor=[submit("controls",resources+["--time=00:45:00"],dataset,predecessor)]
        dev=submit("development",resources+["--time=03:00:00"],dataset,predecessor)
        terminals.append(submit("evaluation",resources+["--time=03:00:00"],dataset,[dev]))
        predecessor=[dev]
    submit("report",cpu+["--time=00:30:00"],dependencies=terminals,mode="afterany")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--launch",type=Path)
    cli.add_argument("--queue-after-smoke",action="store_true")
    cli.add_argument("--reuse-audit",type=Path)
    cli.add_argument("--continue-from",type=Path)
    args=cli.parse_args()
    if subprocess.check_output(["git","status","--porcelain"],text=True):
        raise SystemExit("Submit from a clean committed checkout")
    raw=args.launch or register(args.reuse_audit or args.continue_from, args.continue_from)
    print(raw,flush=True)
    schedule(raw,bool(args.launch or args.continue_from),args.queue_after_smoke)
