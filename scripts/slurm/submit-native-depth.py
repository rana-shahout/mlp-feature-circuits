"""Register and submit an isolated downstream native-C depth campaign."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
from uuid import uuid4

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.repair_report import index
from src.framework.direction2.native_depth import DATASETS, HEADING, evaluation_parents, group_key, plan, previous_stage


def checkout(command):
    return subprocess.check_output(["git", *command])


def register(protocol):
    revision = checkout(["rev-parse", "HEAD"]).decode().strip()
    spec = checkout(["show", f"{revision}:{protocol}"])
    root = Path(os.environ["MLP_POOL_ROOT"])
    override = yaml.safe_load(spec)
    prior = read_json(root / "results" / override["prior_bundle"] / "metadata.json")
    prior_raw = Path(prior["raw"])
    prior_config = prior_raw / "config.yaml"
    if digest(prior_config) != prior["config_sha256"]:
        raise ValueError("Prior configuration checksum differs")
    settings = yaml.safe_load(prior_config.read_text()) | override | {
        "prior_raw": str(prior_raw), "prior_config_sha256": digest(prior_config),
        "leaf_budgets": [], "accuracy_targets": [.8, .9, .95],
        "reuse_cart_runs": [str(prior_raw)],
    }
    direction1 = root / "results" / "direction1" / "cart-batchtopk" / "20261207t192846z-29f1c632-3844-4c5e-b2ac-3787bef82415"
    if (direction1 / "metadata.json").is_file():
        settings["reuse_cart_runs"].append(read_json(direction1 / "metadata.json")["raw"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid4())
    suffix = Path("direction2/native-c-cart-depth") / stamp
    bundle, raw = root / "results" / suffix, Path(os.environ["MLP_RUNS"]) / suffix
    for path in (bundle, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        (path / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    (bundle / "logs").mkdir()
    (raw / "matplotlib").mkdir()
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", revision], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Could not snapshot committed revision")
    (code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]), target_is_directory=True)
    record = dict(raw=str(raw), bundle=str(bundle), git_commit=revision, config_sha256=digest(raw / "config.yaml"),
                  run_id=stamp, prior_bundle=override["prior_bundle"], seeds=prior["seeds"], checkpoint_paths=[],
                  slurm_job_ids=[], jobs=[], status="planned")
    save_json(raw / "run.json", record)
    save_json(bundle / "metadata.json", record)
    (bundle / "SUMMARY.md").write_text("# Native C sparsity and CART depth\n\nDepth sweeps are pending.\n")
    (bundle / "RESUME.md").write_text(f"# Resume the experiment\n\n"
                                     f"Run from the checkout after sourcing setup.sh.\n\n"
                                     f"    python scripts/slurm/submit-native-depth.py launch {bundle} --resume\n")
    index(bundle, "planned", HEADING)
    print(bundle, flush=True)
    return bundle


def launch(bundle, resume):
    path = bundle / "metadata.json"
    meta = read_json(path)
    raw = Path(meta["raw"])
    if digest(raw / "config.yaml") != meta["config_sha256"]:
        raise ValueError("Frozen depth configuration changed")
    if meta["jobs"] and not resume:
        raise ValueError("Existing jobs. Use --resume to finish queuing or retry failed stages.")
    options = yaml.safe_load((raw / "config.yaml").read_text())
    plan(raw, options)
    choices = read_json(raw / "recipe-lock.json")["choices"]
    save_json(bundle / "recipe-lock.json", read_json(raw / "recipe-lock.json"))
    code = raw / "code"

    def queue(stage, dataset=None, ids=None, deps=(), minutes=60, cap=6, gpu=False, offset=0, pack=1):
        key = (stage, dataset, offset)
        for previous in reversed(meta["jobs"]):
            if (previous["stage"], previous["dataset"], previous.get("offset", 0)) != key:
                continue
            existing = str(previous["id"])
            active = subprocess.check_output(["squeue", "-h", "-j", existing], text=True).strip()
            if active:
                return existing
            states = subprocess.check_output(["sacct", "-nXP", "-j", existing, "-o", "State,ExitCode"], text=True)
            if states.splitlines() and set(states.splitlines()) == {"COMPLETED|0:0"}:
                return None
            break
        partition = "mit_normal_gpu" if gpu else "mit_normal"
        cmd = ["sbatch", "--parsable", f"--chdir={code}", f"--partition={partition}", f"--time={minutes}",
               "--cpus-per-task=2", "--mem=16G", f"--job-name=ncdepth-{stage}",
               f"--output={bundle}/logs/%x-%A_%a.log"]
        if gpu:
            cmd.append("--gpus=l40s:1")
        if ids is not None:
            workers = (len(ids) + pack - 1) // pack
            cmd.append(f"--array=0-{workers-1}%{cap}")
        args = [str(code / "scripts/slurm/native-depth.sbatch"), stage, str(raw)]
        if dataset:
            args += ["--dataset", dataset]
        if ids is not None:
            selection = " ".join(str(i + offset) for i in ids)
            shell = (f"ids=({selection}); start=$((SLURM_ARRAY_TASK_ID * {pack})); "
                     f"for ((i=start; i<start+{pack} && i<${{#ids[@]}}; i++)); do "
                     f"SLURM_ARRAY_TASK_ID=\"${{ids[i]}}\" bash {shlex.join(args)} || exit; done")
            argv = ["--wrap=exec bash -c " + shlex.quote(shell)]
        else:
            argv = args
        subprocess.run(cmd + ["--test-only"] + argv, check=True)
        dependencies = [job for job in deps if job]
        if dependencies:
            cmd += ["--dependency=afterok:" + ":".join(dependencies), "--kill-on-invalid-dep=yes"]
        cmd += argv
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        meta["jobs"].append(dict(stage=stage, dataset=dataset, partition=partition, id=int(job), command=shlex.join(cmd),
                                 gpu="l40s" if gpu else None, array_ids=ids, offset=offset, pack=pack, dependency=dependencies))
        meta["slurm_job_ids"].append(int(job))
        meta["status"] = "running"
        meta["gpu_type"] = "l40s" if any(j["gpu"] for j in meta["jobs"]) else None
        save_json(path, meta)
        index(bundle, "running", HEADING)
        print(stage, dataset or "", job, flush=True)
        return job

    registers, previous_gpu = [], None
    maximum = 0
    for dataset in DATASETS:
        ids = []
        entries = evaluation_parents(raw, dataset)
        maximum += len(entries)
        for i, entry in enumerate(entries):
            choice = choices[group_key(entry)]
            if not choice:
                continue
            maximum += 2 * len(choice["stages"])
            if any(previous_stage(Path(options["prior_raw"]), entry, stage, options["densities"][stage]) is None
                   for stage in choice["stages"]):
                ids.append(i)
        gpu_job = None
        if ids:
            gpu_job = queue("dictionary", dataset, ids, [previous_gpu] if previous_gpu else [],
                            minutes=60, cap=2, gpu=True, pack=3)
            previous_gpu = gpu_job
        registers.append(queue("register", dataset, deps=[gpu_job] if gpu_job else []))
    chunks = [(n, list(range(min(300, maximum - n)))) for n in range(0, maximum, 300)]
    fits, parents = [], registers
    for offset, ids in chunks:
        job = queue("fit", ids=ids, deps=parents, offset=offset, minutes=250, pack=6)
        fits.append(job)
        parents = [job]
    lock = queue("seal", deps=[fits[-1]])
    banks = [queue("prepare", dataset=d, deps=[lock]) for d in DATASETS]
    parents = banks
    for offset, ids in chunks:
        parents = [queue("test", ids=ids, deps=parents, offset=offset, minutes=60, pack=12)]
    queue("report", deps=parents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "launch"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "register":
        register(args.path)
    else:
        launch(args.path.resolve(), args.resume)


if __name__ == "__main__":
    main()
