"""Register and submit the frozen JumpReLU campaign."""

from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.campaign import verified
from src.framework.direction1.dictionary.jump_report import index


def register():
    config = Path("configs/framework/jump-smooth-v1.yaml")
    overrides = yaml.safe_load(config.read_text())
    plan = yaml.safe_load(Path(overrides["benchmark_config"]).read_text()) | overrides
    repair = yaml.safe_load(Path(overrides["schedule_config"]).read_text())
    for dataset in plan["activity"]:
        spec = plan[dataset]
        epochs = repair[dataset]["epochs"] if dataset in ("mnist", "digits8x8") else dict(
            maximum=spec["passes"], minimum=spec["passes"], lr_warmup=.5, sparsity_warmup=1,
            evaluate=spec["evaluate"], patience=spec["passes"], dead_window=spec["dead_window"],
            recycle_every=0,
        )
        spec["epochs"] = epochs
    root = Path(os.environ["MLP_RUNS"]) / "direction1"
    prior = root / "dictionary-repair-v4" / plan["prior"]
    dnf = root / plan["dnf_source"]
    sources = dict(mnist=str(prior), digits8x8=str(prior), dnf=str(dnf))
    teacher, data = verified(dnf)
    mnist = read_json(prior / "mnist-teacher.json")
    if any(digest(prior / file) != mnist[key] for file, key in
           (("mnist-teacher.pt", "teacher_hash"), ("mnist-targets.pt", "target_hash"))):
        raise ValueError("MNIST provenance mismatch")
    identities = dict(
        mnist=dict(teacher=mnist["teacher_hash"], targets=mnist["target_hash"], splits=mnist["identity"]["data"]),
        digits8x8=read_json(prior / "manifest.json")["digits_identity"],
        dnf=dict(teacher=teacher["checkpoint_hash"], targets=teacher["target_hash"], splits=data["hashes"]),
    )
    verified(root / plan["digits_source"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    raw = root / "jump-smooth" / run_id
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results/direction1/jump-smooth" / run_id
    for folder in (raw, bundle):
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir()
        (folder / "config.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    (bundle / "logs").mkdir()
    (raw / "code").mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with subprocess.Popen(["git", "archive", commit, "src", "tests", "pyproject.toml"], stdout=subprocess.PIPE) as git:
        subprocess.run(["tar", "xf", "-", "-C", str(raw / "code")], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError("Git snapshot failed")
    manifest = dict(raw=str(raw), bundle=str(bundle), run_id=run_id, git_commit=commit,
                    config_sha256=digest(raw / "config.yaml"), sources=sources, identities=identities)
    save_json(raw / "manifest.json", manifest)
    meta = manifest | dict(seeds=plan["evaluation_seeds"], status="planned", jobs=[],
                           slurm_job_ids=[], checkpoint_paths=[], gpu_type="l40s")
    save_json(bundle / "metadata.json", meta)
    index(bundle, "planned")
    return raw, bundle, meta


def schedule(raw, bundle, meta):
    def submit(stage, partition, time, *, dataset=None, array=None, after=(), terminal=False):
        cmd = ["sbatch", f"--partition={partition}", f"--time={time}",
               f"--job-name=jump-{dataset or 'campaign'}-{stage}",
               f"--output={bundle}/logs/%x-%A_%a.log"]
        if partition != "mit_normal":
            cmd.append("--gpus=l40s:1")
        if array:
            cmd.append(f"--array={array}")
        arguments = ["scripts/slurm/jump-smooth.sbatch", stage, str(raw)]
        if dataset:
            arguments += ["--dataset", dataset]
        subprocess.run([*cmd, "--test-only", *arguments], check=True)
        if after:
            cmd += ["--dependency=" + ("afterany" if terminal else "afterok") + ":" + ":".join(after),
                    "--kill-on-invalid-dep=yes"]
        cmd += ["--parsable", *arguments]
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        meta["slurm_job_ids"].append(int(job))
        meta["jobs"].append(dict(id=int(job), stage=stage, dataset=dataset, partition=partition,
                                 command=shlex.join(cmd), dependencies=list(after)))
        meta["status"] = "running"
        save_json(bundle / "metadata.json", meta)
        index(bundle, "running")
        print(stage, dataset, job, flush=True)
        return job

    gpu = "mit_normal_gpu"
    smoke = submit("smoke", "mit_preemptable", "00:10:00")
    diagnose = submit("diagnose", gpu, "06:00:00", dataset="mnist", array="0-1%2", after=[smoke])
    other = submit("mnist-other", gpu, "06:00:00", dataset="mnist", array="0-1%2", after=[diagnose])
    jobs = [submit("final", gpu, "06:00:00", dataset="mnist", array="0-3%3", after=[other])]
    for dataset in ("digits8x8", "dnf"):
        dev = submit("calibrate", gpu, "06:00:00", dataset=dataset, array="0-3%2", after=[diagnose])
        jobs.append(submit("final", gpu, "06:00:00", dataset=dataset, array="0-3%3", after=[dev]))
    submit("report", "mit_normal", "00:40:00", after=jobs, terminal=True)


if __name__ == "__main__":
    inputs = ["configs/framework/jump-smooth-v1.yaml", "configs/framework/batchtopk-quality-v1.yaml",
              "configs/framework/dictionary-repair-v4.yaml", "scripts/slurm/jump-smooth.sbatch",
              "scripts/slurm/submit-jump-smooth.py", "tests/framework/test_jump_smooth.py"]
    inputs += [f"src/framework/direction1/dictionary/{name}.py" for name in (
        "batch_quality", "evaluation", "gates", "jump_campaign", "jump_report",
        "objectives", "optimization", "selection",
    )]
    if subprocess.check_output(["git", "status", "--porcelain", "--", *inputs], text=True):
        raise SystemExit("Commit the JumpReLU campaign inputs before submission")
    run = register()
    print(run[0], flush=True)
    schedule(*run)
