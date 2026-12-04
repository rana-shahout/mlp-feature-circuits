"""Register and submit the detached two-dataset experiment from the checkout."""

from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from src.framework.direction1.artifacts import read_json, save_json
from src.framework.direction1.sensitivity_report import update_index


def main():
    if subprocess.check_output(["git", "status", "--porcelain"], text=True):
        raise SystemExit("Submit from a clean committed checkout")
    config = Path("configs/framework/sensitivity/v1.yaml")
    script = "scripts/slurm/direction1-sensitivity.sbatch"
    runs = []
    for dataset in ("dnf", "digits8x8"):
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
        result = subprocess.check_output([sys.executable, "-m", "src.framework.direction1.sensitivity",
                  "init", "--config", str(config), "--dataset", dataset, "--run-dir", run_id], text=True)
        raw_name, count = result.strip().split("|")
        raw = Path(raw_name)
        data = read_json(raw/"run.json")
        bundle = Path(data["bundle"])
        snapshot = raw / "source"
        snapshot.mkdir()
        with subprocess.Popen(["git", "archive", data["git_commit"], "src"], stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "-xf", "-", "-C", str(snapshot)], stdin=archive.stdout, check=True)
            if archive.wait():
                raise RuntimeError("Source snapshot failed")
        data["jobs"] = {}
        save_json(bundle/"metadata.json", data)
        update_index(bundle, data, "Registered")
        runs.append((raw, bundle, int(count)))

    def submit(run, stage, flags, dependency=None, other=None):
        raw, bundle, _ = run
        options = ["--output=" + str(bundle/"logs"/"%x-%A_%a.log"), f"--job-name=d1-{stage}", *flags]
        if dependency:
            options.append("--dependency="+dependency)
        args = [*options, script, stage, "--run-dir", str(raw)]
        if other:
            args += ["--other-run", str(other)]
        subprocess.run(["sbatch", "--test-only", *args], check=True)
        command = ["sbatch", "--parsable", *args]
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        if not job.isdigit():
            raise ValueError(f"Unexpected job ID: {job}")
        data = read_json(bundle/"metadata.json")
        data["jobs"][stage] = {"id": int(job), "command": shlex.join(command),
                              "dependency": dependency, "partition": flags[0].split("=")[-1]}
        data["slurm_job_ids"].append(int(job))
        save_json(bundle/"metadata.json", data)
        update_index(bundle, data, f"{stage} job {job} submitted")
        print(f"{data['dataset']} {stage} {job} {bundle}", flush=True)
        return job

    finishes = []
    for run in runs:
        smoke = submit(run, "smoke", ["--partition=mit_preemptable", "--gpus=l40s:1",
                                       "--time=00:06:00", "--mem=6G"])
        gpu = ["--partition=mit_normal_gpu", "--gpus=l40s:1", "--kill-on-invalid-dep=yes"]
        fits = submit(run, "fit", gpu + [f"--array=0-{run[2]-1}%1"], "afterok:"+smoke)
        calibration = submit(run, "calibrate", gpu + ["--time=01:00:00"], "afterok:"+fits)
        finishes.append(submit(run, "finish", ["--partition=mit_normal", "--time=02:00:00"],
                               "afterany:"+calibration))
    submit(runs[0], "compare", ["--partition=mit_normal", "--time=00:10:00",
                               "--kill-on-invalid-dep=yes"], "afterok:"+":".join(finishes), runs[1][0])


if __name__ == "__main__":
    main()
