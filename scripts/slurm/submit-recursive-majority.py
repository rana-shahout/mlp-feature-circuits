"""Register or submit the frozen Recursive Majority-3 study."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.repair_report import index
from src.framework.direction1.recursive_majority.data import register as register_data
from src.framework.direction1.recursive_majority.plan import entries, read
from src.framework.direction1.run import lock


HEADING = "## Direction 1 Recursive Majority-3 on 27 bits"


def register():
    plan_file = Path("configs/framework/recursive-majority-27-v1.yaml")
    plan = yaml.safe_load(plan_file.read_text())
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(["git","show",f"{commit}:{plan_file}"])!=plan_file.read_bytes():
        raise ValueError("Commit the exact campaign configuration before registration")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
    suffix = Path("direction1/recursive-majority-27-v1")/run_id
    raw = Path(os.environ["MLP_RUNS"])/suffix
    bundle = Path(os.environ["MLP_POOL_ROOT"])/"results"/suffix
    for path in (raw,bundle):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.mkdir()
        (path/"config.yaml").write_bytes(plan_file.read_bytes())
    (bundle/"logs").mkdir()
    (raw/"code").mkdir()
    with subprocess.Popen(["git","archive",commit,"src","scripts",str(plan_file)],stdout=subprocess.PIPE) as child:
        subprocess.run(["tar","xf","-","-C",str(raw/"code")],stdin=child.stdout,check=True)
        if child.wait():
            raise RuntimeError("Frozen archive creation failed")
    register_data(raw/"data",plan)
    manifest = dict(run_id=run_id,git_commit=commit,config_sha256=digest(plan_file),raw=str(raw),bundle=str(bundle),
                    split_manifest_sha256=digest(raw/"data/manifest.json"))
    save_json(raw/"manifest.json",manifest)
    save_json(bundle/"metadata.json",manifest|dict(status="planned",jobs=[],slurm_job_ids=[],gpu_type="l40s",
              seeds={k:plan[k] for k in ("data_seed","dev_teacher","teachers","dev_dictionary","dictionaries","dev_cart","carts")},
              checkpoint_paths=[]))
    index(bundle,"planned",heading=HEADING)
    print(raw)


def schedule(raw, phase):
    plan,manifest = read(raw)
    bundle = Path(manifest["bundle"])
    metadata = bundle/"metadata.json"
    meta = read_json(metadata)
    code = Path(os.environ.get("RM27_CODE",str(raw/"code")))

    def submit(name,stage,depth=4,*,deps=(),resources=(),array=None,afterany=False):
        existing = next((j["id"] for j in meta["jobs"] if j["name"]==name),None)
        if existing:
            return existing
        cmd = ["sbatch",f"--chdir={os.environ['MLP_REPO_ROOT']}",f"--job-name=rm27-{name}",
               f"--output={bundle}/logs/%x-%A_%a.log",f"--export=ALL,RM27_CODE={code}",*resources]
        args = [str(code/"scripts/slurm/recursive-majority.sbatch"),str(raw),stage,str(depth)]
        subprocess.run([*cmd,"--test-only",*args],check=True)
        if deps:
            cmd += ["--dependency="+("afterany" if afterany else "afterok")+":"+":".join(map(str,deps)),
                    "--kill-on-invalid-dep=yes"]
        if array:
            cmd += [f"--array=0-{array[0]-1}%{array[1]}"]
        cmd += ["--parsable",*args]
        job = int(subprocess.check_output(cmd,text=True).split(";")[0])
        meta["jobs"].append(dict(name=name,id=job,stage=stage,depth=depth,command=shlex.join(cmd),
                                 dependencies=list(deps),tasks=array[0] if array else 1,resources=list(resources)))
        meta["slurm_job_ids"].append(job)
        meta["status"]="running"
        save_json(metadata,meta)
        index(bundle,"running",heading=HEADING)
        print(name,job,flush=True)
        return job

    cpu = ("--partition=mit_normal",)
    gpu = ("--partition=mit_normal_gpu","--gpus=l40s:1","--cpus-per-task=2")
    if phase=="pilot":
        audit = submit("audit","audit",resources=cpu+("--time=00:05:00",))
        smoke = submit("gpu-pilot","gpu-pilot",deps=[audit],resources=("--partition=mit_preemptable,mit_normal_gpu",
                       "--gpus=l40s:1","--cpus-per-task=2","--time=00:05:00"))
        teachers = [submit(f"t{d}-teachers","teacher",d,deps=[smoke],resources=gpu+("--time=01:00:00",),
                           array=(len(entries(plan,d,"teacher")),2)) for d in plan["architectures"]]
        # Index zero is the development teacher. The other tasks can continue independently.
        pilot = submit("cpu-pilot","cpu-pilot",deps=[f"{teachers[-1]}_0"],resources=cpu+("--time=00:15:00",))
        submit("pilot-launch","launch",deps=[pilot],resources=cpu+("--time=00:20:00",))
        return
    cpu_pilot = read_json(raw/"cpu-pilot/done.json")
    gpu_pilot = read_json(raw/"gpu-pilot/done.json")
    tree_minutes = min(720,max(45,math.ceil(2.5*31*max(r["seconds"] for r in cpu_pilot["points"])/60)))
    meta["pilots"] = dict(cpu=cpu_pilot,gpu=gpu_pilot,cart_wall_minutes=tree_minutes,
                          storage_estimate_gib=60,cart_concurrency_per_depth=24)
    save_json(metadata,meta)
    tests = []
    for depth in plan["architectures"]:
        tag = f"t{depth}"
        train = next(j["id"] for j in meta["jobs"] if j["name"]==f"{tag}-teachers")
        dev_count = len(entries(plan,depth,"development"))
        dev = submit(f"{tag}-development","development-group",depth,deps=[f"{train}_0"],resources=gpu+("--time=00:45:00",),
                     array=(dev_count//len(plan["lambdas"]),2))
        probe = submit(f"{tag}-probes","probes",depth,deps=[dev],resources=cpu+("--time=00:20:00",),array=(dev_count,16))
        recipe = submit(f"{tag}-recipes","recipes",depth,deps=[probe],resources=cpu+("--time=00:05:00",))
        confirm = submit(f"{tag}-confirmation","confirmation-group",depth,deps=[train,recipe],
                         resources=gpu+("--time=00:45:00",),array=(len(plan["teachers"]),2))
        count = len(entries(plan,depth,"cart"))
        cart = submit(f"{tag}-validation","cart",depth,deps=[confirm],resources=cpu+(f"--time={tree_minutes}",),
                      array=(count,24))
        seal = submit(f"{tag}-seal","seal",depth,deps=[cart],resources=cpu+("--time=01:00:00",))
        tests.append(submit(f"{tag}-test","test",depth,deps=[seal],resources=cpu+("--time=00:25:00",),array=(count,24)))
    submit("report","report",deps=tests,resources=cpu+("--time=00:30:00",),afterany=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["register","pilot","launch"])
    parser.add_argument("raw",type=Path,nargs="?")
    args = parser.parse_args()
    if args.phase=="register":
        register()
    else:
        with lock(args.raw/".submit.lock"):
            schedule(args.raw,args.phase)
