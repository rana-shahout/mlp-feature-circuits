"""Register, submit and collect the bounded absolute-value benchmark."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import subprocess
import uuid

import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.repair_report import index


HEADING = "## Absolute Value — Controlled Continuous Benchmark"


def register(config, source=None, teacher_source=None):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz") + "-" + str(uuid.uuid4())
    requested = yaml.safe_load(config.read_text())
    quality = requested.get("direction1_quality", False)
    experiment = "direction1/absolute-value-dictionary-quality" if quality else "framework/absolute-value"
    relative = Path(experiment) / run_id
    raw = Path(os.environ["MLP_RUNS"]) / relative
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / relative
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    committed = subprocess.check_output(["git", "show", f"{commit}:{config}"])
    if config.read_bytes() != committed:
        raise ValueError("Commit the benchmark configuration before registration")
    plan = yaml.safe_load(committed)
    source_identity = None
    if source is not None:
        previous = read_json(source / "metadata.json")
        base_raw = Path(previous["raw"])
        base_text = (source / "config.yaml").read_bytes()
        if digest(source / "config.yaml") != previous["config_sha256"]:
            raise ValueError("Source config hash mismatch")
        base = yaml.safe_load(base_text)
        for variant in ("standard", "mixed"):
            rows = read_json(base_raw / "dictionary" / variant / "trials.json")
            choices = read_json(base_raw / "dictionary" / variant / "selection.json")
            if len(rows) != 56 or not all(
                any(row["family"] == family and row["k"] == plan["pilot"]["budgets"][0]
                    and row["width"] == plan["pilot"]["widths"][0] for row in choices)
                for family in base["pilot"]["families"]
            ):
                raise ValueError("Source pilot selection or trial count differs")
        for stage in ("teachers", "standard", "mixed"):
            job = next(j for j in previous["jobs"] if j["phase"] == stage)
            outcome = slurm_outcome(job["id"])
            if outcome.get("State") != "COMPLETED" or outcome.get("ExitCode") != "0:0":
                raise ValueError(f"Source stage {stage} did not complete successfully")
        plan = base | {"pilot": base["pilot"] | plan["pilot"]}
        source_identity = dict(bundle=str(source), raw=str(base_raw), git_commit=previous["git_commit"],
                               config_sha256=previous["config_sha256"],
                               teachers_sha256=digest(base_raw / "teachers.json"))
        plan["source"] = source_identity
        committed = yaml.safe_dump(plan, sort_keys=False).encode()
    reused_teacher = None
    if teacher_source is not None:
        if not quality or source is not None:
            raise ValueError("Teacher reuse requires the Direction 1 configuration")
        previous = read_json(teacher_source / "metadata.json")
        previous_config = yaml.safe_load((teacher_source / "config.yaml").read_text())
        if digest(teacher_source / "config.yaml") != previous["config_sha256"] or any(
            plan[key] != previous_config[key] for key in ("dimension", "sparsity", "splits", "teacher")
        ):
            raise ValueError("Reused teacher configuration differs")
        old_raw = Path(previous["raw"])
        trained = read_json(old_raw / "teacher-256.json")
        job = next(job for job in previous["jobs"] if job["phase"] == "teacher-256")
        outcome = slurm_outcome(job["id"])
        if (outcome.get("State"), outcome.get("ExitCode")) != ("COMPLETED", "0:0") or (
            trained["nmse"] >= plan["teacher"]["select_nmse_target"]
            or digest(trained["checkpoint"]) != trained["sha256"]
        ):
            raise ValueError("Source teacher did not complete with required fidelity")
        reused_teacher = dict(bundle=str(teacher_source), git_commit=previous["git_commit"],
                              config_sha256=previous["config_sha256"], job=job["id"], outcome=outcome,
                              teacher_sha256=trained["sha256"])
    for path in (raw, bundle):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        (path / "config.yaml").write_bytes(committed)
    (bundle / "logs").mkdir()
    if reused_teacher is not None:
        from src.framework.absolute_value.run import data_path
        data = data_path(old_raw, plan["sparsity"])
        (raw / data.name).symlink_to(data, target_is_directory=True)
        save_json(raw / "teacher-256.json", trained)
    if source_identity is not None:
        for item in [base_raw / "teachers.json", *sorted(base_raw.glob("s-*"))]:
            (raw / item.name).symlink_to(item, target_is_directory=item.is_dir())
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(code)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise RuntimeError("Could not snapshot benchmark commit")
    (code / ".venv").symlink_to(Path(os.environ["VIRTUAL_ENV"]), target_is_directory=True)
    cfg = plan
    meta = dict(run_id=run_id, raw=str(raw), bundle=str(bundle), git_commit=commit,
                config_sha256=digest(bundle / "config.yaml"), status="planned", gpu_type="l40s",
                seeds=dict(data={k: v["seed"] for k, v in cfg["splits"].items()},
                           rotation=cfg["rotation_seed"], teacher=cfg["teacher"]["initialization_seed"],
                           teacher_sampler=cfg["teacher"]["sampler_seed"],
                           development=cfg["pilot"]["development_seed"], repeated=cfg["pilot"]["evaluation_seeds"]),
                jobs=[], slurm_job_ids=[], checkpoint_paths=[], source=source_identity, direction1_quality=quality,
                reused_teacher=reused_teacher)
    save_json(bundle / "metadata.json", meta)
    if quality:
        from src.framework.absolute_value.quality_report import archive_primary, update_latest
        archive_primary(bundle.parents[2])
        update_latest(bundle.parents[2])
    index(bundle, "planned", heading(meta))
    return bundle


def heading(meta):
    return "## Direction 1 — Absolute Value — Dictionary Quality" if meta.get("direction1_quality") else HEADING


def submit(bundle):
    record = bundle / "metadata.json"
    meta = read_json(record)
    raw = Path(meta["raw"])
    code = raw / "code"
    script = code / "scripts/slurm/absolute-value.sbatch"

    def job(phase, partition, time, dependencies=()):
        for entry in meta["jobs"]:
            if entry["phase"] == phase:
                return str(entry["id"])
        command = ["sbatch", "--parsable", f"--chdir={code}", f"--partition={partition}",
                   f"--time={time}", f"--job-name=abs-{phase}", f"--output={bundle}/logs/%x-%j.log"]
        if phase == "collect":
            program = shlex.join(["python", "scripts/slurm/submit-absolute-value.py", "collect", str(bundle)])
            invocation = ["--ntasks=1", "--cpus-per-task=2", "--mem=4G", "--wrap",
                          f"bash -c {shlex.quote('source ./scripts/slurm/common.sh && ' + program)}"]
        else:
            resources = ["--mem=2G", "--cpus-per-task=1"] if phase == "smoke" else []
            invocation = [*resources, str(script), phase, str(bundle / "config.yaml"), str(raw)]
        subprocess.run([*command, "--test-only", *invocation], check=True)
        if dependencies:
            mode = "afterany" if phase == "collect" else "afterok"
            command += [f"--dependency={mode}:" + ":".join(dependencies)]
            if mode == "afterok":
                command.append("--kill-on-invalid-dep=yes")
        command += invocation
        identifier = subprocess.check_output(command, text=True).strip().split(";")[0]
        meta["jobs"].append(dict(id=int(identifier), phase=phase, partition=partition,
                                 command=shlex.join(command), dependencies=list(dependencies)))
        meta["slurm_job_ids"].append(int(identifier))
        meta["status"] = "running"
        save_json(record, meta)
        index(bundle, "running", heading(meta))
        print(f"{phase} {identifier}", flush=True)
        return identifier

    if meta.get("direction1_quality"):
        smoke = job("smoke", "mit_preemptable", "00:05:00")
        reused = meta.get("reused_teacher") is not None
        teacher = smoke if reused else job("teacher-256", "mit_normal_gpu,mit_preemptable", "00:10:00", [smoke])
        then = [] if reused else [teacher]
        for family in ("sae", "tc", "oa", "joint"):
            then.append(job(f"quality-{family}", "mit_normal_gpu,mit_preemptable", "00:12:00", [teacher]))
        job("collect", "mit_quicktest", "00:10:00", [smoke, *then])
        return
    if meta.get("source"):
        variants = ("compressed-64", "compressed-32")
        pilots = [job(variant, "mit_normal_gpu,mit_preemptable", "00:15:00") for variant in variants]
        job("collect", "mit_quicktest", "00:10:00", pilots)
        return
    smoke = job("smoke", "mit_preemptable", "00:05:00")
    teacher = job("teachers", "mit_normal_gpu", "00:15:00", [smoke])
    pilots = [job(variant, "mit_normal_gpu", "00:25:00", [teacher]) for variant in ("standard", "mixed")]
    job("collect", "mit_normal", "00:10:00", [smoke, teacher, *pilots])


def slurm_outcome(identifier):
    columns = ("State", "ExitCode", "End")
    response = subprocess.check_output(
        ["sacct", "-X", "-nP", "-j", str(identifier), "-o", ",".join(columns)], text=True).strip()
    if response:
        return dict(zip(columns, response.splitlines()[0].split("|")))
    # A new terminal state can precede its accounting record.
    fallback = subprocess.run(["scontrol", "show", "job", "-o", str(identifier)],
                              text=True, capture_output=True).stdout
    return {key: match[1] for key in columns if (match := re.search(
        rf"\b{key if key != 'State' else 'JobState'}(?:Time)?=(\S+)", fallback))}


def collect(bundle):
    from src.framework.absolute_value.report import publish

    record = bundle / "metadata.json"
    meta = read_json(record)
    raw = Path(meta["raw"])
    relevant = [job for job in meta["jobs"] if job["phase"] != "collect"]
    for job in relevant:
        job["outcome"] = slurm_outcome(job["id"])
        runtime = raw / f"runtime-{job['phase']}.json"
        if runtime.exists():
            job["runtime"] = read_json(runtime)
    meta["checkpoint_paths"] = [str(path) for path in sorted(raw.glob("s-*/*.pt"))
                                if path.stem.endswith(("trained", "exact", "-32", "-64"))]
    meta["checkpoint_paths"] += [str(path) for path in sorted(raw.glob("dictionary/*/*/*/state.pt"))]
    meta["checkpoint_paths"] += [str(path) for path in sorted(raw.glob("quality/*/*/state.pt"))]
    if meta.get("direction1_quality"):
        expected = 5 if meta.get("reused_teacher") else 6
    else:
        expected = 2 if meta.get("source") else 4
    successful = len(relevant) == expected and all(
        job["outcome"].get("State") == "COMPLETED" and job["outcome"].get("ExitCode") == "0:0"
        for job in relevant)
    evidence = (raw / "teachers.json").exists()
    if meta.get("direction1_quality"):
        from src.framework.absolute_value.quality_report import publish as publish_quality
        evidence = (raw / "teacher-256.json").exists()
        if evidence:
            teacher = read_json(raw / "teacher-256.json")
            meta["checkpoint_paths"].append(teacher["checkpoint"])
            configuration = yaml.safe_load((bundle / "config.yaml").read_text())
            groups = publish_quality(raw, bundle, configuration)
            successful &= groups == 12
    elif evidence:
        publish(raw, bundle)
    meta["status"] = "incomplete" if successful or evidence else "failed"
    meta["review_pending"] = successful
    meta["collection_time_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(record, meta)
    index(bundle, meta["status"], heading(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "submit", "collect", "finalize"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--teacher-source", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        print(register(args.path, args.source, args.teacher_source))
    elif args.action == "submit":
        submit(args.path)
    elif args.action == "collect":
        collect(args.path)
    else:
        from src.framework.absolute_value.quality_report import finalize
        finalize(args.path, slurm_outcome)
