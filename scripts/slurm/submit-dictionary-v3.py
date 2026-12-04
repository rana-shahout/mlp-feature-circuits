"""Register and submit FIT/SELECT dictionary-only runs."""

from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import uuid

from src.framework.direction1.artifacts import read_json, save_json
from src.framework.direction1.dictionary_v3.campaign import register
from src.framework.direction1.dictionary_v3.reporting import index_row


def main():
    if subprocess.check_output(["git","status","--porcelain"],text=True):
        raise SystemExit("Submit only from a clean committed checkout")
    config=Path("configs/framework/dictionary-v3/development.yaml")
    for dataset in ("dnf","digits8x8"):
        name=datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
        raw,bundle,meta=register(config,dataset,name)
        index_row(bundle,meta)
        snapshot=raw/"source"
        snapshot.mkdir()
        with subprocess.Popen(["git","archive",meta["git_commit"],"src"],stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar","-xf","-","-C",str(snapshot)],stdin=archive.stdout,check=True)
            if archive.wait():
                raise RuntimeError("Source snapshot failed")

        def submit(stage,flags,dependency=None):
            args=[*flags,f"--job-name=dv3-{stage}",f"--output={bundle}/logs/%x-%A_%a.log"]
            invocation=["scripts/slurm/dictionary-v3.sbatch",stage,"--run-dir",str(raw)]
            subprocess.run(["sbatch","--test-only",*args,*invocation],check=True)
            if dependency:
                args.extend(("--dependency="+dependency,"--kill-on-invalid-dep=yes"))
            call=["sbatch","--parsable",*args,*invocation]
            job=subprocess.check_output(call,text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Unexpected job ID {job}")
            updated=read_json(bundle/"metadata.json")
            updated.setdefault("jobs",{})[stage]=dict(id=int(job),command=shlex.join(call),
                                              dependency=dependency,partition=flags[0].split("=")[1])
            updated["slurm_job_ids"].append(int(job))
            save_json(bundle/"metadata.json",updated)
            print(dataset,stage,job,raw,bundle,flush=True)
            return job

        smoke=submit("smoke",["--partition=mit_preemptable","--gpus=l40s:1","--time=00:08:00"])
        audited=submit("audit",["--partition=mit_normal","--time=00:10:00"])
        fit=submit("fit",["--partition=mit_normal_gpu","--gpus=l40s:1","--array=0-3%1"],"afterok:"+smoke)
        submit("report",["--partition=mit_normal","--time=00:40:00"],f"afterok:{fit}:{audited}")


if __name__=="__main__":
    main()
