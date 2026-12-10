"""Register an immutable two-encoder study and submit its verified Slurm stages."""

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
from src.framework.direction1.cart.two_encoder_tree import entries, points
from src.framework.direction1.dictionary.repair_report import index
from src.framework.direction1.run import lock


HEADING = "## Direction 1 two-encoder CART"


def register():
    config = Path("configs/framework/two-encoder-cart-v1.yaml")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")+"-"+str(uuid.uuid4())
    name = Path("direction1/two-encoder-cart-v1") / run_id
    raw = Path(os.environ["MLP_RUNS"])/name
    bundle = Path(os.environ["MLP_POOL_ROOT"])/"results"/name
    for folder in (raw,bundle):
        folder.parent.mkdir(exist_ok=True,parents=True)
        folder.mkdir()
        (folder/"config.yaml").write_bytes(config.read_bytes())
    (bundle/"logs").mkdir()
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    code = raw/"code"
    code.mkdir()
    with subprocess.Popen(["git","archive",commit,"src","scripts","configs/framework/two-encoder-cart-v1.yaml"],
                          stdout=subprocess.PIPE) as git:
        subprocess.run(["tar","xf","-","-C",str(code)],stdin=git.stdout,check=True)
        if git.wait():
            raise RuntimeError("Snapshot failed")
    plan = yaml.safe_load(config.read_text())
    manifest = dict(git_commit=commit,config_sha256=digest(config),raw=str(raw),bundle=str(bundle),run_id=run_id)
    save_json(raw/"manifest.json",manifest)
    save_json(bundle/"metadata.json",manifest | dict(status="planned",jobs=[],slurm_job_ids=[],
              gpu_type="l40s",checkpoint_paths=[],seeds=plan["confirmation_seeds"],cart_seeds=plan["cart_seeds"]))
    index(bundle,"planned",heading=HEADING)
    return raw


def launch(raw, phase):
    manifest = read_json(raw/"manifest.json")
    plan = yaml.safe_load((raw/"config.yaml").read_text())
    bundle = Path(manifest["bundle"])
    record = bundle/"metadata.json"
    meta = read_json(record)
    repo = os.environ["MLP_REPO_ROOT"]

    def submit(name,module,args=(),depends=(),resources=(),any_state=False):
        old = next((j["id"] for j in meta["jobs"] if j["name"]==name),None)
        if old:
            return old
        cmd = ["sbatch",f"--chdir={repo}",f"--job-name=twenc-{name}",
               f"--output={bundle}/logs/%x-%A_%a.log",*resources]
        invocation = [str(raw/"code/scripts/slurm/two-encoder-cart.sbatch"),str(raw),module,*map(str,args)]
        subprocess.run([*(arg for arg in cmd if not arg.startswith("--array=")),
                        "--test-only",*invocation],check=True)
        if depends:
            condition = "afterany" if any_state else "afterok"
            cmd += ["--dependency="+condition+":"+":".join(map(str,depends)), "--kill-on-invalid-dep=yes"]
        cmd += ["--parsable",*invocation]
        job = int(subprocess.check_output(cmd,text=True).split(";")[0])
        meta["jobs"].append(dict(name=name,id=job,command=shlex.join(cmd),dependencies=list(depends), resources=list(resources)))
        meta["slurm_job_ids"].append(job)
        meta["status"]="running"
        save_json(record,meta)
        index(bundle,"running",heading=HEADING)
        print(name,job,flush=True)
        return job

    cpu = ("--partition=mit_normal",)
    gpu = ("--partition=mit_normal_gpu","--gpus=l40s:1","--cpus-per-task=2")
    pilot_gpu = ("--partition=mit_preemptable","--gpus=l40s:1","--cpus-per-task=2","--time=00:10:00")
    if phase=="pilot":
        pilots = []
        for dataset in plan["sources"]:
            checked = submit(f"{dataset}-audit","run",(dataset,"audit"),resources=cpu+("--time=00:05:00",))
            device = submit(f"{dataset}-pilot","run",(dataset,"pilot"),(checked,),pilot_gpu)
            i = entries(plan).index((dataset,"raw_input",0))
            pilots.append(submit(f"{dataset}-tree-pilot","tree",("pilot",i),(device,),cpu+("--time=00:15:00",)))
        submit("after-pilot","launch",depends=pilots,resources=cpu+("--time=00:30:00",))
        return
    limits = {}
    for dataset in plan["sources"]:
        root = raw/dataset
        rows = read_json(root/"pilot-done.json")
        if len(rows)!=1 or "failure" in rows[0] or rows[0]["history"][-1]["step"]!=plan["pilot_steps"]:
            raise ValueError(f"{dataset} GPU pilot incomplete")
        if read_json(root/"tree-pilot/done.json")["points"]!=3:
            raise ValueError(f"{dataset} tree pilot incomplete")
        probes = [read_json(root/"tree-pilot"/f"{name}.json") for name in ("shallow","limited","full")]
        fit_seconds = max(r["seconds"] for r in probes)
        limits[dataset] = dict(gpu_pilot_seconds=rows[0]["seconds"],peak_gpu_bytes=rows[0]["peak_memory"],
                               tree_pilots={r["sweep"]+str(r["budget"]):r["seconds"] for r in probes},
                               cpu_minutes=min(720,max(25,math.ceil(2.5*len(points(plan))*fit_seconds/60))))
    meta["pilot_resources"] = limits
    meta["dataset_identities"] = {d:read_json(raw/d/"audit.json") for d in plan["sources"]}
    save_json(record,meta)
    fits = []
    work = entries(plan)
    for dataset in plan["sources"]:
        development = submit(f"{dataset}-development","run",(dataset,"development"),resources=gpu)
        choice = submit(f"{dataset}-probes","run",(dataset,"probes"),(development,),cpu+("--time=02:00:00",))
        confirm = submit(f"{dataset}-confirmation","run",(dataset,"confirmation"),(choice,),gpu)
        indices = [i for i,r in enumerate(work) if r[0]==dataset]
        array = f"--array={min(indices)}-{max(indices)}%15"
        fits.append(submit(f"{dataset}-cart","tree",("fit",),(confirm,),
                           cpu+(array,f"--time={limits[dataset]['cpu_minutes']}")))
    seal = submit("seal","tree",("seal",),fits,cpu+("--time=02:00:00",))
    test = submit("test","tree",("test",),(seal,),cpu+(f"--array=0-{len(work)-1}%24","--time=00:35:00"))
    submit("report","report",depends=[test],resources=cpu+("--time=00:30:00",),any_state=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["register","pilot","launch"])
    parser.add_argument("raw",type=Path,nargs="?")
    args = parser.parse_args()
    if args.phase=="register":
        print(register())
    else:
        with lock(args.raw/".submit.lock"):
            launch(args.raw,args.phase)
