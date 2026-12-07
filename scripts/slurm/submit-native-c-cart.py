"""Register and schedule isolated native decoder C experiments."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.cart.batchtopk_sources import DATASETS, FAMILIES
from src.framework.direction1.dictionary.repair_report import index

HEADING = "## Direction 2 — Native C Constraints and CART"


def git_bytes(command):
    return subprocess.check_output(["git", *command])


def register(protocol):
    commit = git_bytes(["rev-parse", "HEAD"]).decode().strip()
    frozen = git_bytes(["show", f"{commit}:{protocol}"])
    if frozen != protocol.read_bytes():
        raise ValueError("Commit the experiment protocol before registration")
    plan = yaml.safe_load(frozen)
    cart_config = git_bytes(["show", f"{commit}:{plan['cart_config']}"])
    options = yaml.safe_load(cart_config) | plan | {"cart_config_sha256": hashlib.sha256(cart_config).hexdigest()}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    relative = Path("direction2/native-c-cart") / run_id
    results = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    raw, bundle = Path(os.environ["MLP_RUNS"]) / relative, results / relative
    for folder in (raw, bundle):
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir()
        (folder / "config.yaml").write_text(yaml.safe_dump(options, sort_keys=False))
    (bundle / "logs").mkdir()
    (raw / "matplotlib").mkdir()
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Git source snapshot failed")
    (code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]), target_is_directory=True)
    info = dict(raw=str(raw), bundle=str(bundle), results_root=str(results), git_commit=commit,
                config_sha256=digest(raw / "config.yaml"), run_id=run_id)
    save_json(raw / "run.json", info)
    save_json(bundle / "metadata.json", info | dict(status="planned", checkpoint_paths=[], gpu_type=None,
              seeds=dict(development=plan["development_seeds"], cart=options["cart_seeds"],
                         dictionary={"dnf": [7143, 7144, 7145, 7146, 7147], "mnist": [7143, 7144, 7145, 7146, 7147],
                                     "absolute-value": [75011, 75013, 75017, 75029, 75037]}),
              slurm_job_ids=[], jobs=[]))
    (bundle / "RESUME.md").write_text(
        "# Resume the native C CART campaign\n\n"
        f"From the checkout, activate setup.sh and run "
        f"python scripts/slurm/submit-native-c-cart.py development {bundle} --resume "
        "to resume source validation and pilots. Use the evaluation command once the recipe lock exists. "
        "The launcher reuses complete artifacts after checking their identities. Keep the original bundle, "
        "checkpoint paths, frozen code and logs.\n")
    (bundle / "SUMMARY.md").write_text(
        "# Native decoder-induced C constraints and CART\n\n"
        "Development pilots will assess source-parent quality, decoder feasibility, and matched continuation. "
        "A quality lock is required before the five-seed evaluation and CART. Results are pending.\n\n"
        "[Frozen protocol](config.yaml) · [Run metadata](metadata.json) · [Logs](logs/) · [Resume](RESUME.md)\n")
    index(bundle, "planned", HEADING)
    print(bundle, flush=True)


def submit(bundle, action, resume, smoke_job):
    record = bundle / "metadata.json"
    meta = read_json(record)
    raw = Path(meta["raw"])
    if meta["status"] == "completed" or digest(raw / "config.yaml") != meta["config_sha256"]:
        raise ValueError("Campaign completed or frozen configuration changed")
    options = yaml.safe_load((raw / "config.yaml").read_text())
    code = raw / "code"
    active = set()
    if resume and meta["slurm_job_ids"]:
        ids = ",".join(map(str, meta["slurm_job_ids"]))
        response = subprocess.check_output(["squeue", "-h", "-r", "-j", ids, "-o", "%A"], text=True)
        active = set(response.split())
    if not resume and any(j["action"] == action for j in meta["jobs"]):
        raise ValueError("This phase already has submissions. Use --resume after those jobs end.")

    def queue(stage, *, dataset=None, count=None, indices=None, cap=2, deps=(), gpu=False, minutes=60,
              memory=12, afterany=False, stage_code=code):
        if resume:
            known = [j for j in meta["jobs"] if j["action"] == action and j["stage"] == stage
                     and j["dataset"] == dataset]
            for row in reversed(known):
                job = str(row["id"])
                if job in active:
                    return job
        partition = "mit_normal_gpu" if gpu else "mit_normal"
        command = ["sbatch", "--parsable", f"--chdir={stage_code}", f"--partition={partition}",
                   f"--time={minutes // 60:02}:{minutes % 60:02}:00", f"--mem={memory}G", f"--job-name=ncart-{stage}",
                   f"--output={bundle}/logs/%x-%A_%a.log"]
        if gpu:
            command += ["--gpus=l40s:1"]
        if indices is not None:
            command += [f"--array={','.join(map(str, indices))}%{cap}"]
        elif count is not None:
            command += [f"--array=0-{count-1}%{cap}"]
        argv = [str(stage_code / "scripts/slurm/native-c-cart.sbatch"), stage, str(raw)]
        if dataset:
            argv += ["--dataset", dataset]
        subprocess.run(command + ["--test-only"] + argv, check=True)
        if deps:
            condition = "afterany" if afterany else "afterok"
            command += [f"--dependency={condition}:" + ":".join(deps)]
            if not afterany:
                command += ["--kill-on-invalid-dep=yes"]
        command += argv
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        meta["jobs"].append(dict(id=int(job), stage=stage, action=action, partition=partition,
                                 gpu="l40s" if gpu else None, dataset=dataset, dependency=list(deps),
                                 command=shlex.join(command),
                                 array_size=len(indices) if indices is not None else count,
                                 array_indices=indices))
        meta["slurm_job_ids"].append(int(job))
        meta.update(status="running", gpu_type="l40s" if gpu else meta["gpu_type"])
        save_json(record, meta)
        index(bundle, "running", HEADING)
        print(stage, dataset or "", job, flush=True)
        return job

    if action == "development":
        if smoke_job:
            response = subprocess.check_output(["sacct", "-nPX", "-j", str(smoke_job),
                                                "-o", "JobID,State,ExitCode"], text=True)
            if f"{smoke_job}|COMPLETED|0:0" not in response.splitlines():
                raise ValueError("The CUDA smoke must complete successfully before submitting development")
            meta["cuda_smoke_job_id"] = smoke_job
            save_json(record, meta)
        previous = None
        for dataset in DATASETS:
            source = queue("source", dataset=dataset)
            spec = options["sources"][dataset]
            count = len(FAMILIES) * (1 + len(spec.get("supplementary_k", [])))
            dependencies = [source] + ([previous] if previous else [])
            previous = queue("development", dataset=dataset, count=count, cap=2, deps=dependencies,
                             gpu=True, minutes=30)
        queue("lock", deps=[previous])
    else:
        recipe = read_json(raw / "recipe-lock.json")
        if recipe["config_sha256"] != meta["config_sha256"]:
            raise ValueError("Recipe lock belongs to another frozen configuration")
        from src.framework.direction2.native_campaign import evaluation_parents, group_key

        previous = None
        maximum_entries = 5 * len(DATASETS)
        for dataset in DATASETS:
            indices = []
            for idx, entry in enumerate(evaluation_parents(raw, dataset)):
                choice = recipe["choices"][group_key(entry)]
                if choice:
                    indices.append(idx)
                    maximum_entries += 3 + 2 * len(choice["supplementary_stages"])
                else:
                    path = raw / "evaluation" / entry["id"] / "pair.json"
                    path.parent.mkdir(exist_ok=True, parents=True)
                    if not path.exists():
                        save_json(path, dict(parent=entry, stages=[], failure="No qualifying development density"))
            if indices:
                previous = queue("evaluation", dataset=dataset, indices=indices, cap=2,
                                 deps=[previous] if previous else [], gpu=True, minutes=20)
        qualified = queue("quality", deps=[previous] if previous else [])
        base = queue("base", count=maximum_entries, cap=6, deps=[qualified], minutes=75, memory=12)
        refinement = queue("refinement", deps=[base])
        extra = queue("extra", count=maximum_entries, cap=6, deps=[refinement], minutes=30)
        sealed = queue("seal", deps=[extra])
        banks = [queue("prepare-test", dataset=d, deps=[sealed]) for d in DATASETS]
        tested = queue("test", count=maximum_entries, cap=6, deps=banks, minutes=30)
        report_revision = git_bytes(["rev-parse", "HEAD"]).decode().strip()
        report_code = code
        if report_revision != meta["git_commit"]:
            report_code = raw / f"report-code-{report_revision[:12]}"
            if not report_code.exists():
                report_code.mkdir()
                with subprocess.Popen(["git", "archive", report_revision], stdout=subprocess.PIPE) as git:
                    subprocess.run(["tar", "-xf", "-", "-C", str(report_code)], stdin=git.stdout, check=True)
                    if git.wait():
                        raise RuntimeError("Git reporting snapshot failed")
                (report_code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]), target_is_directory=True)
        meta["report_git_commit"] = report_revision
        queue("report", deps=[tested], afterany=True, stage_code=report_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "development", "evaluation", "finalize"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-job", type=int, help="Require a successful CUDA smoke before development")
    args = parser.parse_args()
    if args.action == "register":
        register(args.path)
    elif args.action == "finalize":
        from src.framework.direction2.native_report import finalize

        finalize(args.path.resolve())
    else:
        submit(args.path.resolve(), args.action, args.resume, args.smoke_job)


if __name__ == "__main__":
    main()
