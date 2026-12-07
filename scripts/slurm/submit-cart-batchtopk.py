"""Register and schedule the frozen corrected-BatchTopK CART study."""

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

HEADING = "## Direction 1 — CART with Corrected BatchTopK"
DATASETS = ("dnf", "mnist", "absolute-value")


def register(config):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    frozen = subprocess.check_output(["git", "show", f"{commit}:{config}"])
    if frozen != config.read_bytes():
        raise ValueError("Commit the frozen CART configuration before registration")
    options = yaml.safe_load(frozen)
    results = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    relative = Path("direction1/cart-batchtopk") / run_id
    raw, bundle = Path(os.environ["MLP_RUNS"]) / relative, results / relative
    for folder in (raw, bundle):
        folder.parent.mkdir(exist_ok=True, parents=True)
        folder.mkdir()
        (folder / "config.yaml").write_bytes(frozen)
    (bundle / "logs").mkdir()
    (raw / "matplotlib").mkdir()
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Could not snapshot committed source")
    (code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]), target_is_directory=True)
    details = dict(raw=str(raw), bundle=str(bundle), results_root=str(results), git_commit=commit,
                   config_sha256=digest(bundle / "config.yaml"), run_id=run_id)
    save_json(raw / "run.json", details)
    save_json(bundle / "metadata.json", details | dict(status="planned", checkpoint_paths=[], gpu_type=None,
              seeds=dict(cart=options["cart_seeds"]), slurm_job_ids=[], jobs=[]))
    (bundle / "RESUME.md").write_text(
        "# Resume the CART study\n\nOnce the active stages have ended, run the launcher from the original checkout "
        f"with `source setup.sh` and `python scripts/slurm/submit-cart-batchtopk.py launch {bundle} --resume`. "
        "Keep the original bundle, frozen code and Slurm logs. Completed fitted models and feature banks are reused "
        "when their recorded identities agree. The combined TEST lock applies to every resumed TEST job.\n"
    )
    index(bundle, "planned", HEADING)
    return bundle


def pilot_dependencies(options, details):
    """Require a known producer job for any configured running source."""
    jobs = set()
    root = Path(details["results_root"])
    for entry in options["sources"].values():
        source = read_json(root / entry["bundle"] / "metadata.json")
        if source["status"] == "completed":
            continue
        stages = [j for j in source["jobs"] if j.get("phase", j.get("stage")) in ("collect", "report")]
        if len(stages) != 1 or source["status"] != "running":
            raise ValueError(f"No completed or running registered dictionary source: {entry['bundle']}")
        jobs.add(str(stages[0]["id"]))
    return sorted(jobs)


def submit(bundle, action, resume=False):
    record = bundle / "metadata.json"
    meta = read_json(record)
    if meta["status"] == "completed":
        raise ValueError("This study is already published")
    raw = Path(meta["raw"])
    if digest(raw / "config.yaml") != meta["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    code = raw / "code"
    if resume:
        ids = ",".join(map(str, meta["slurm_job_ids"]))
        if ids and subprocess.check_output(["squeue", "-h", "-j", ids], text=True).strip():
            raise ValueError("Wait for active campaign jobs before resuming")

    def queue(stage, *, count=None, cap=None, dependency=(), afterany=False, time="06:00:00", mem="8G"):
        command = ["sbatch", "--parsable", f"--chdir={code}", f"--job-name=cbtk-{stage}", f"--time={time}",
                   f"--mem={mem}", f"--output={bundle}/logs/%x-%A_%a.log"]
        simple = [*command, "--test-only", str(code / "scripts/slurm/cart-batchtopk.sbatch"), stage, str(raw)]
        subprocess.run(simple, check=True)
        if count is not None:
            command.append(f"--array=0-{count-1}%{cap}")
        if dependency:
            condition = "afterany" if afterany else "afterok"
            command.append(f"--dependency={condition}:" + ":".join(dependency))
            if not afterany:
                command.append("--kill-on-invalid-dep=yes")
        command += [str(code / "scripts/slurm/cart-batchtopk.sbatch"), stage, str(raw)]
        token = subprocess.check_output(command, text=True).strip().split(";")[0]
        meta["jobs"].append(dict(stage=stage, id=int(token), command=shlex.join(command),
                                 dependencies=list(dependency), array_size=count))
        meta["slurm_job_ids"].append(int(token))
        meta["status"] = "running"
        save_json(record, meta)
        index(bundle, "running", HEADING)
        print(f"{stage} {token}", flush=True)
        return token

    if action == "pilot":
        if any(j["stage"] == "pilot" for j in meta["jobs"]) and not resume:
            raise ValueError("Pilot has already been submitted")
        queue("pilot", count=3, cap=3, dependency=pilot_dependencies(plan, meta), time="01:00:00")
        return
    if any(j["stage"] == "base" for j in meta["jobs"]) and not resume:
        raise ValueError("Main campaign already submitted. Use --resume after it stops.")
    from src.framework.direction1.cart.batchtopk_report import quality_table, write_csv
    from src.framework.direction1.cart.batchtopk_study import dataset_dir, entries_for, source_for
    sources = {dataset: source_for(raw, dataset) for dataset in DATASETS}
    save_json(bundle / "source-manifest.json", sources)
    write_csv(bundle / "dictionary-quality.csv", quality_table(sources))
    entries = entries_for(raw)
    estimates = []
    cap = min(plan["per_array_concurrency"], 48)
    base_points = 1 + len(plan["depth_budgets"]) + len(plan["leaf_budgets"]) + len(plan["secondary"])*(
        len(plan["secondary_budgets"]) + len(plan["secondary_depth_budgets"]))
    largest = 0.
    for dataset in DATASETS:
        path = dataset_dir(raw, dataset) / "pilot.json"
        data = read_json(path)
        peak = max(p["seconds"] for p in data)
        largest = max(largest, peak)
        count = sum(e["dataset"] == dataset for e in entries)
        estimates.append(dict(dataset=dataset, pilot=data, validation_representations=count,
                              base_operating_points=count*base_points,
                              max_refinement_points=count*plan["refinement_cap"],
                              upper_cpu_hours_observed_pilot_max=count*(base_points+plan["refinement_cap"])*peak/3600))
    # Independent endpoint timing is a planning observation, not a guarantee.
    hours = min(12, max(2, math.ceil(largest * (base_points + plan["refinement_cap"]) * 1.7 / 3600)))
    save_json(bundle / "resource-plan.json", dict(estimates=estimates, arrays_cap=cap, wall_hours=hours,
                                                threads_per_fit=1, cpus_per_task=1, memory_per_task_gib=8))
    base = queue("base", count=len(entries), cap=cap, time=f"{hours:02d}:00:00")
    refine = queue("refinement", dependency=[base], time="00:40:00")
    extra = queue("extra", count=len(entries), cap=cap, dependency=[refine], time="02:00:00")
    seal = queue("seal", dependency=[extra], time="01:00:00", mem="16G")
    prepare = queue("prepare-test", count=3, cap=3, dependency=[seal], time="00:40:00")
    test = queue("test", count=len(entries), cap=cap, dependency=[prepare], time="02:00:00")
    queue("report", dependency=[base, refine, extra, seal, prepare, test], afterany=True, time="01:00:00", mem="20G")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "pilot", "launch"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "register":
        print(register(args.path))
    else:
        submit(args.path, args.action, args.resume)
