"""Register and smoke-test the Direction 2 pilot, then launch after validation."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.campaign import verified
from src.framework.direction2.campaign import tasks
from src.framework.direction2.report import index


def register():
    config = Path("configs/framework/direction2-sparse-c.yaml")
    plan = yaml.safe_load(config.read_text())
    name = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
    root = Path(os.environ["MLP_RUNS"])
    raw = root/"direction2"/"sparse-c"/name
    bundle = Path(os.environ["MLP_POOL_ROOT"])/"results"/"direction2"/"sparse-c"/name
    sources, identity = {}, {}
    for dataset, run in plan["datasets"].items():
        source = root/"direction1"/run
        teacher, _ = verified(source)
        sources[dataset] = str(source)
        identity[dataset] = dict(teacher=teacher["checkpoint_hash"],targets=teacher["target_hash"],
                                 splits=teacher["data_hashes"])
    for folder in (raw,bundle):
        folder.parent.mkdir(parents=True,exist_ok=True)
        folder.mkdir()
        (folder/"config.yaml").write_bytes(config.read_bytes())
    (bundle/"logs").mkdir()
    snapshot = raw/"code"
    snapshot.mkdir()
    rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    with subprocess.Popen(["git","archive",rev,"src"],stdout=subprocess.PIPE) as git:
        subprocess.run(["tar","xf","-","-C",str(snapshot)],stdin=git.stdout,check=True)
        if git.wait():
            raise RuntimeError("Source snapshot failed")
    manifest = dict(run_id=name,raw=str(raw),bundle=str(bundle),sources=sources,identity=identity,
                    config_hash=digest(raw/"config.yaml"),git_commit=rev,
                    reference_sha256=digest(Path("references/nir/dnf_fi_astra_colab.py")))
    save_json(raw/"manifest.json",manifest)
    save_json(bundle/"metadata.json",manifest|dict(status="planned",seeds=plan["seeds"],
              slurm_job_ids=[],gpu_type="l40s",jobs=[],checkpoint_paths=[]))
    index(bundle,"planned")
    return raw


def schedule(raw, launch):
    manifest = read_json(raw/"manifest.json")
    bundle=Path(manifest["bundle"])
    meta=read_json(bundle/"metadata.json")
    plan=yaml.safe_load((raw/"config.yaml").read_text())

    def submit(stage, resource, dependency=None):
        command=["sbatch",*resource,f"--job-name=sparse-c-{stage}",
                 f"--output={bundle}/logs/%x-%A_%a.log"]
        invocation=["scripts/slurm/direction2-sparse-c.sbatch",stage,str(raw)]
        subprocess.run([*command,"--test-only",*invocation],check=True)
        if dependency:
            command.extend([f"--dependency=afterok:{dependency}","--kill-on-invalid-dep=yes"])
        command.extend(["--parsable",*invocation])
        id_=subprocess.check_output(command,text=True).strip().split(";")[0]
        if not re.fullmatch(r"\d+",id_):
            raise ValueError(f"Unexpected job ID {id_}")
        meta["slurm_job_ids"].append(int(id_))
        meta["jobs"].append(dict(id=int(id_),stage=stage,command=shlex.join(command),
                                 dependency=dependency,resources=resource))
        meta["status"]="running"
        save_json(bundle/"metadata.json",meta)
        index(bundle,"running")
        print(stage,id_,raw,flush=True)
        return id_

    if not launch:
        return submit("smoke",["--partition=mit_preemptable","--gpus=l40s:1","--time=00:20:00"])
    smoke = next(j for j in meta["jobs"] if j["stage"]=="smoke")
    account=subprocess.check_output(["sacct","-X","-nP","-j",str(smoke["id"]),"-o","State,ExitCode"],text=True)
    if account.strip()!="COMPLETED|0:0":
        raise ValueError(f"CUDA smoke has not passed: {account.strip()}")
    remaining=[i for i, (d,f,s) in enumerate(tasks(plan)) if not (raw/"runs"/d/f/str(s)/"done.json").exists()]
    fit_job=submit("fit",["--partition=mit_normal_gpu","--gpus=l40s:1","--time=00:40:00",
                          "--array="+",".join(map(str,remaining))+"%2"]) if remaining else None
    lock_job=submit("seal",["--partition=mit_normal","--time=00:10:00"],fit_job)
    submit("report",["--partition=mit_normal","--time=06:00:00","--mem=24G"],lock_job)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch",type=Path)
    args=parser.parse_args()
    if subprocess.check_output(["git","status","--porcelain"],text=True):
        raise SystemExit("Use a clean committed checkout")
    raw=args.launch or register()
    print(raw,flush=True)
    schedule(raw,args.launch is not None)


if __name__=="__main__":
    main()
