"""Manager supplement. Run via workspace_views.py --after in a CPU allocation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from minimal_cart_run import command,digest,save,now

SCRIPT = "scripts/slurm/budgeted-matched.sbatch"
PLAN = "configs/framework/budgeted-matched.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["submit","append"])
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--indices",type=int,nargs="+",default=list(range(5)))
    args = parser.parse_args()
    b = args.bundle.resolve()
    with (b/"logs/manager.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        m = json.loads((b/"metadata.json").read_text())
        raw = Path(m["raw"])
        gate = m["matched_gate"]
        sha = gate["sha"]
        if (m["protocol"]!="budgeted-encoders" or m["status"]=="completed" or
            gate["tree"]!=command("git","rev-parse",sha+"^{tree}") or
            any(gate[k]!="PASS" for k in ("science","testing","pilot"))):
            raise ValueError("Missing supplement gate")
        if args.action=="append":
            if command("git","rev-parse","HEAD")!=sha:
                raise ValueError("Revision")
            sys.path.insert(0,str(Path.cwd()))
            from src.framework.direction1.budgeted.matched import finalize
            finalize(raw,raw,b)
            m["matched_at_utc"]=now().isoformat()
            save(m)
            return
        if command("git","ls-remote","origin","refs/heads/main").split()[0]!=sha:
            raise ValueError("Require published main")
        if subprocess.check_output(["git","show",sha+":"+SCRIPT])!=Path(SCRIPT).read_bytes():
            raise ValueError("Wrapper drift")
        archive = subprocess.check_output(["git","archive",sha,"src","configs","scripts",
                                           ".agents/skills/research-figures"])
        cfg = subprocess.check_output(["git","show",sha+":"+PLAN])
        info = dict(sha=sha,config=digest(cfg),snapshot=digest(archive),gate=gate)
        for path,data in [(raw/"matched-code.tar",archive),(raw/"matched-config.yaml",cfg),
                          (b/"matched-config.yaml",cfg),(raw/"matched-plan.json",json.dumps(info).encode())]:
            if path.exists():
                if path.read_bytes()!=data:
                    raise ValueError("Supplement changed")
            else:
                path.write_bytes(data)
        indices = args.indices
        if not set(indices)<=set(range(5)) or len(indices)!=len(set(indices)):
            raise ValueError("Shards")
        jobs = [j["id"] for j in m["jobs"] if j["stage"]=="matched"]
        live = command("squeue","-rh","-u",os.environ["USER"],"-o","%i").splitlines()
        if any(f"{j}_{i}" in live for j in jobs for i in indices):
            raise ValueError("Active writer")
        cmd = ["sbatch","--parsable","-p","mit_preemptable","-c","1","--mem=7G","--time=15",
               "--job-name=be3-matched","--output="+str(b/"logs/%x-%A_%a.log"),
               "--array="+",".join(map(str,indices)),SCRIPT,str(raw),"matched",info["snapshot"]]
        subprocess.run(["sbatch","--test-only",*cmd[1:]],check=True)
        job = command(*cmd).split(";")[0]
        m["jobs"].append(dict(id=job,stage="matched",indices=indices,command=cmd,partition="mit_preemptable"))
        m["slurm_job_ids"].append(job)
        m["status"]="running"
        save(m)
        print(job)


if __name__=="__main__":
    main()
