"""Register the complete CART campaign or resume a registered dataset."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.cart.campaign import PROVENANCE, inventory
from src.framework.direction1.cart.report import index


def historical_tc(run_root, dataset):
    groups = defaultdict(list)
    for path in (run_root / "dictionary-v2" / dataset).glob("*/trees/selection.json"):
        for row in read_json(path):
            if row["id"].startswith("tc-") and row["id"].endswith(("-3043", "-3044", "-3045")):
                groups[row["id"]].append(row)
    return {key: dict(budgets=len(rows), distinct_nodes=len({row["nodes"] for row in rows}))
            for key, rows in groups.items()}



def register(dataset):
    config = Path("configs/framework/cart-v1.yaml")
    name = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    run_root = Path(os.environ["MLP_RUNS"]) / "direction1"
    candidates = list((run_root / "dictionary-v3" / dataset).glob("*/run.json"))
    if len(candidates) != 1:
        raise ValueError("Expected one registered v3 source")
    source_run = candidates[0].parent
    raw = run_root / "cart-study" / dataset / name
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results/direction1/cart-study" / name
    for directory in (raw, bundle):
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir()
        (directory / "config.yaml").write_bytes(config.read_bytes())
    (bundle / "logs").mkdir()
    plan = yaml.safe_load(config.read_text())
    entries, dictionary, dictionary_plan = inventory(source_run, raw, plan)
    source = Path(dictionary["source"])
    data = read_json(source / "data.json")
    teacher = read_json(source / "teacher.json")
    if data["hashes"] != teacher["data_hashes"]:
        raise ValueError("Frozen teacher data identity differs")
    save_json(raw / "inventory.json", entries)
    (bundle / "inventory.json").symlink_to(raw / "inventory.json")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(dataset=dataset, run_id=name, raw=str(raw), bundle=str(bundle),
                    source=str(source), dictionary_run=str(source_run),
                    dictionary_identity={k: dictionary[k] for k in PROVENANCE},
                    dictionary_targets=dictionary_plan["targets"], git_commit=revision,
                    split_hashes=data["hashes"], historical_tc=historical_tc(run_root, dataset),
                    hashes={k: digest(raw / k) for k in ("config.yaml", "inventory.json")})
    save_json(raw / "manifest.json", manifest)
    save_json(bundle / "metadata.json", manifest | dict(status="planned", seeds=plan["dictionary_seeds"],
              slurm_job_ids=[], jobs=[], gpu_type="l40s",
              checkpoint_paths=[entry["checkpoint"] for entry in entries if entry["checkpoint"]]))
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", revision, "src"], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise RuntimeError("Pinned source archive failed")
    index(bundle, manifest, "planned")
    return raw


def shards(raw, stage, indices, size, limit):
    directory = raw / "slurm-shards"
    directory.mkdir(exist_ok=True)
    path = directory / f"{stage}-{uuid.uuid4()}.json"
    groups = [indices[i:i + size] for i in range(0, len(indices), size)]
    save_json(path, groups)
    return f"--array=0-{len(groups)-1}%{limit}", ["--indices-file", str(path)]


def schedule(raw, *, development=False, barriers=()):
    manifest = read_json(raw / "manifest.json")
    bundle = Path(manifest["bundle"])
    metadata = read_json(bundle / "metadata.json")
    entries = read_json(raw / "inventory.json")
    missing = [e for e in entries if e.get("encoder") and not e["encoder_hash"]]
    dataset = manifest["dataset"]

    def submit(stage, flags=(), dependencies=(), *, indices=None):
        dependencies = [job for job in dependencies if job]
        gpu = stage == "seed"
        request = [f"--partition={'mit_normal_gpu' if gpu else 'mit_normal'}",
                   f"--job-name=cart-{dataset}-{stage}", f"--output={bundle}/logs/%x-%A_%a.log",
                   *(["--gpus=l40s:1", "--time=03:00:00", "--mem=12G"] if gpu else []), *flags]
        invocation = ["scripts/slurm/cart-study.sbatch", stage, str(raw)]
        if indices is not None:
            size = 8 if gpu or dataset == "dnf" else 12
            array, arguments = shards(raw, stage, indices, size, 1 if gpu else 10)
            request.append(array)
            invocation.extend(arguments)
        subprocess.run(["sbatch", "--test-only", *request, *invocation], check=True)
        if dependencies:
            request += ["--dependency=afterok:" + ":".join(dependencies), "--kill-on-invalid-dep=yes"]
        command = ["sbatch", "--parsable", *request, *invocation]
        job = subprocess.check_output(command, text=True).strip().split(";")[0]
        if not re.fullmatch(r"[0-9]+", job):
            raise ValueError(f"Unexpected Slurm job ID {job}")
        metadata["slurm_job_ids"].append(int(job))
        metadata["jobs"].append(dict(stage=stage, id=int(job), command=shlex.join(command),
                                     partition="mit_normal_gpu" if gpu else "mit_normal"))
        metadata["status"] = "running"
        save_json(bundle / "metadata.json", metadata)
        index(bundle, manifest, "running")
        print(dataset, stage, job, flush=True)
        return job

    if development:
        return schedule_development(raw, entries, missing, submit)
    seal = barriers
    tests = [i for i, e in enumerate(entries) if not (raw / "trees" / e["id"] / "test-done.json").exists()]
    evaluation = submit("test", ["--time=02:00:00"], seal, indices=tests) if tests else None
    if not (bundle / "SUMMARY.md").exists():
        submit("report", ["--time=02:00:00", "--mem=24G"], [*seal, evaluation])


def schedule_development(raw, entries, missing, submit):
    if (raw / "test-lock.json").exists():
        return None
    smoke = None if (raw / "smoke-done.json").exists() else submit("smoke", ["--time=02:00:00"])
    need_seed = [i for i, e in enumerate(missing)
                 if not Path(e["encoder"]).with_name("certificate.json").exists()]
    seeds = submit("seed", dependencies=[smoke], indices=need_seed) if need_seed else None
    primary = []
    for new in (False, True):
        need = [i for i, e in enumerate(entries) if (e in missing) == new and
                not (raw / "trees" / e["id"] / "primary-done.json").exists()]
        if need:
            primary.append(submit("primary", dependencies=[smoke, seeds if new else None], indices=need))
    refine = (None if (raw / "refinement.json").exists()
              else submit("refine", ["--time=00:30:00"], primary))
    need_extra = [i for i, e in enumerate(entries)
                  if not (raw / "trees" / e["id"] / "extra-done.json").exists()]
    extra = submit("extra", dependencies=[refine], indices=need_extra) if need_extra else None
    seal = submit("lock", ["--time=01:00:00"], [refine, extra])
    return seal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("dnf", "digits8x8"))
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True):
        raise SystemExit("Use a clean committed checkout")
    datasets = [args.dataset] if args.dataset else ["dnf", "digits8x8"]
    runs = [args.resume] if args.resume else [register(dataset) for dataset in datasets]
    for run in runs:
        print(run, flush=True)
    if not args.prepare_only:
        barriers = [schedule(run, development=True) for run in runs]
        for run in runs:
            schedule(run, barriers=barriers)


if __name__ == "__main__":
    main()
