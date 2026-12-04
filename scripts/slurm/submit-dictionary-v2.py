"""Register and submit independent dictionary validation jobs."""

from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import uuid

from src.framework.direction1.artifacts import read_json, save_json
from src.framework.direction1.dictionary_v2.campaign import register
from src.framework.direction1.dictionary_v2.reporting import index_row


def main():
    if subprocess.check_output(["git","status","--porcelain"],text=True):
        raise SystemExit("Submit only from a clean committed checkout")
    config = Path("configs/framework/dictionary-v2/validation.yaml")
    roots = {}
    for dataset in ("dnf","digits8x8"):
        id_ = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
        root = register(config,dataset,id_)
        meta = read_json(root/"run.json")
        bundle = Path(meta["bundle"])
        index_row(bundle,meta)
        snapshot = root/"source"
        snapshot.mkdir()
        with subprocess.Popen(["git","archive",meta["git_commit"],"src"],stdout=subprocess.PIPE) as stream:
            subprocess.run(["tar","-xf","-","-C",str(snapshot)],stdin=stream.stdout,check=True)
            if stream.wait():
                raise ValueError("Source snapshot failed")
        roots[dataset] = (root,bundle)

    def submit(dataset,stage,flags,dependency=None):
        root,bundle = roots[dataset]
        options = [*flags, f"--job-name=dict2-{stage}",f"--output={bundle}/logs/%x-%A_%a.log"]
        invocation = ["scripts/slurm/dictionary-v2.sbatch",stage,"--run-dir",str(root)]
        subprocess.run(["sbatch","--test-only",*options,*invocation],check=True)
        if dependency:
            options.extend(("--dependency="+dependency,"--kill-on-invalid-dep=yes"))
        command = ["sbatch","--parsable",*options,*invocation]
        job = subprocess.check_output(command,text=True).strip().split(";")[0]
        if not job.isdigit():
            raise ValueError(f"Unexpected job ID {job}")
        metadata = read_json(bundle/"metadata.json")
        metadata.setdefault("jobs",{})[stage] = dict(id=int(job),command=shlex.join(command),
                                                    dependency=dependency,partition=flags[0].split("=")[1])
        metadata["slurm_job_ids"].append(int(job))
        save_json(bundle/"metadata.json",metadata)
        index_row(bundle,metadata)
        print(dataset,stage,job,root,bundle,flush=True)
        return job

    smoke = submit("dnf","smoke",["--partition=mit_preemptable","--gpus=l40s:1","--time=00:08:00"])
    previous = smoke
    for dataset in roots:
        audit = submit(dataset,"audit",["--partition=mit_normal","--time=00:12:00"])
        fitting = submit(dataset,"fit",["--partition=mit_normal_gpu","--gpus=l40s:1",
                                       "--array=0-3%2"],"afterok:"+previous)
        trees = submit(dataset,"trees",["--partition=mit_normal","--time=02:00:00"],"afterok:"+fitting)
        previous = submit(dataset,"report",["--partition=mit_normal","--time=00:40:00"],f"afterok:{trees}:{audit}")


if __name__ == "__main__":
    main()
