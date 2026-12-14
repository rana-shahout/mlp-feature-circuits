"""Register the independent Slurm campaign and reconcile completed artifacts."""

import csv
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from uuid import uuid4

from PIL import Image
import yaml

from ...direction1.artifacts import atomic, digest, read_json, save_json
from .protocol import VARIANTS, protocol_identity, require_identity, tasks
from .report import metric_records

SUBTREE = Path("direction2") / VARIANTS
CONFIG = Path("configs/framework") / f"{VARIANTS}.yaml"
HISTORICAL = ("direction2/dnf-joint-layer1/"
              "20261210t221842z-52e180a1-e8e0-47c5-b6bc-db168efbb076")
WRAPPER = "scripts/slurm/dnf-joint-layer1.sbatch"
FIGURES = ("01-interpretability", "02-accuracy", "03-faithfulness")


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def now():
    return datetime.now(timezone.utc)


def update(bundle, meta, finding="Pending", validated=False):
    root = bundle.parents[2]
    relative = bundle.relative_to(root)
    index = root / "INDEX.md"
    link = root / "latest"
    with (root / ".index.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        save_json(bundle / "metadata.json", meta)
        path = f"{relative}/metadata.json"
        lines = index.read_text().splitlines()
        row = f"| [{bundle.name}]({path}) | {meta['status']} | {finding} |"
        for i, line in enumerate(lines):
            if f"]({path})" in line:
                lines[i] = row
                break
        else:
            lines[1:1] = ["", "## Signed DNF layer-one dictionary replacements", "",
                          "| Run | Status | Report and findings |", "| --- | --- | --- |", row]
        atomic(index, lambda temp: temp.write_text("\n".join(lines) + "\n"))
        if validated and meta["status"] == "completed":
            if not link.is_symlink() and link.exists():
                raise ValueError("results/latest must be a symlink or absent")
            prior = link / "metadata.json"
            if prior.exists():
                old = read_json(prior)
                key = "completed_at_utc"
                if (old.get(key) or "", link.resolve().name) >= (meta[key], bundle.name):
                    return
            temporary = root / f".latest-{uuid4()}"
            temporary.symlink_to(relative)
            os.replace(temporary, link)
            if not (link / "SUMMARY.md").is_file():
                raise ValueError("Invalid results/latest target")


def submit():
    branch = "dnf-local-replacement"
    if output("git", "branch", "--show-current") != branch or output("git", "status", "--porcelain"):
        raise ValueError("Launch requires the clean experiment branch")
    commit = output("git", "rev-parse", "HEAD")
    remote = output("git", "ls-remote", "origin", f"refs/heads/{branch}").split()
    if not remote or remote[0] != commit:
        raise ValueError("Push and verify the frozen experiment commit before submitting")
    plan = yaml.safe_load(CONFIG.read_text())
    identity = protocol_identity(plan)
    run_id = now().strftime("%Y%m%dt%H%M%Sz") + f"-{uuid4()}"
    raw = Path(os.environ["MLP_RUNS"]) / SUBTREE / run_id
    bundle = Path("results").resolve() / SUBTREE / run_id
    logs = Path(os.environ["MLP_LOGS"]) / SUBTREE / run_id
    for folder in (raw, bundle, logs):
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir()
    (bundle / "logs").symlink_to(logs, target_is_directory=True)
    code = raw / "code"
    code.mkdir()
    with subprocess.Popen(["git", "archive", commit], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-x", "-C", str(code)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise RuntimeError("Git source snapshot failed")
    for folder in (raw, bundle):
        (folder / "config.yaml").write_bytes((code / CONFIG).read_bytes())
    save_json(raw / "registration.json", identity | dict(bundle=str(bundle)))
    meta = identity | dict(historical_comparison=dict(label="JOINT_logits", bundle=HISTORICAL,
                                                       prediction_target="teacher_logits"),
                           status="planned", git_commit=commit, source_branch=branch, seeds=plan["seeds"], slurm_job_ids={},
                           gpu_type="l40s", training_partition="mit_normal_gpu", evaluation_partition="mit_normal",
                           checkpoint_paths=[], config_sha256=digest(raw / "config.yaml"), raw=str(raw), commands={})
    update(bundle, meta)
    print(f"Registered {bundle}", flush=True)
    cpu = ["--partition=mit_normal", "--time=00:25:00"]
    gpu = ["--partition=mit_normal_gpu", "--gres=gpu:l40s:1", "--time=00:25:00",
           f"--array=0-{len(tasks(plan)) - 1}%2"]
    specs = {"fit": gpu, "evaluate": cpu, "report": cpu, "reconcile": cpu}
    persistent_log = f"--output={logs}/%x-%j.log"

    def command(stage):
        return [*specs[stage], persistent_log, f"--chdir={Path.cwd()}", str(code / WRAPPER), stage, str(raw)]

    try:
        for stage in specs:
            print(output("sbatch", "--test-only", *command(stage)), flush=True)
        for stage in specs:
            ids = meta["slurm_job_ids"]
            depend = {"evaluate": f"afterok:{ids.get('fit')}", "report": f"afterok:{ids.get('evaluate')}",
                      "reconcile": f"afterany:{ids.get('fit')}:{ids.get('evaluate')}:{ids.get('report')}"}.get(stage)
            options = []
            if depend:
                options = [f"--dependency={depend}", "--kill-on-invalid-dep=yes"]
            cmd = ["sbatch", "--parsable", *options, *command(stage)]
            ids[stage] = output(*cmd).split(";", 1)[0]
            meta["commands"][stage] = shlex.join(cmd)
            meta["status"] = "running"
            update(bundle, meta)
            print(f"{stage} {ids[stage]}", flush=True)
    except (OSError, subprocess.CalledProcessError):
        meta["status"] = "incomplete" if meta["slurm_job_ids"] else "failed"
        update(bundle, meta)
        raise


def reconcile(raw, *, reviewed=False):
    bundle = Path(read_json(raw / "registration.json")["bundle"])
    meta = read_json(bundle / "metadata.json")
    if meta["status"] == "completed" and meta.get("summary_validated_at_utc"):
        return
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    identity = protocol_identity(plan)
    training_tasks = tasks(plan)
    require_identity(meta, identity, "Registration")
    jobs = meta["slurm_job_ids"]
    monitored = [jobs[stage] for stage in ("fit", "evaluate", "report") if stage in jobs]
    accounting = output("sacct", "-X", "-nP", "-j", ",".join(monitored),
                        "-o", "JobID,Partition,State,ExitCode,End,AllocTRES")
    meta["accounting"] = accounting.splitlines()
    jobs_by_id = {row.split("|")[0]: row.split("|") for row in meta["accounting"]}
    expected = [f"{jobs['fit']}_{i}" for i in range(len(training_tasks))] + monitored[1:]
    completed = all(j in jobs_by_id and jobs_by_id[j][2:4] == ["COMPLETED", "0:0"] for j in expected)
    if not completed or not (raw / "report-ready.json").exists():
        meta["status"] = "incomplete"
        update(bundle, meta, "See Slurm accounting and persistent logs")
        return
    scores = read_json(raw / "scores.json")
    require_identity(scores, identity, "Evaluation")
    if meta["config_sha256"] != digest(bundle / "config.yaml") or meta["config_sha256"] != digest(raw / "config.yaml"):
        raise ValueError("Frozen report configuration differs from registration")
    meta["checkpoint_paths"] = [r["checkpoint"] for r in scores["records"] if "checkpoint" in r]
    fields = ("family", "label", "prediction_target", "readout", "seed", "percent",
              "checkpoint", "path", "status", "auxiliary_path")
    meta["trials"] = [{k: r.get(k) for k in fields}
                      | {"job": f"{jobs['fit']}_{training_tasks.index((r['family'], r['seed']))}",
                         "config": str(bundle / "config.yaml")} for r in scores["records"]]
    with (bundle / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    records = metric_records(scores, plan)
    if len(rows) != len(records) + 1:
        raise ValueError("CSV inventory differs from evaluation")
    for row, record in zip(rows[:-1], records):
        for key in ("family", "label", "prediction_target", "readout", "protocol", "seed", "percent",
                    "interpretability", "accuracy", "faithfulness", "certified"):
            want = record.get(key)
            if row[key] != ("" if want is None else str(want)):
                raise ValueError(f"CSV differs for {key}")
    summary = (bundle / "SUMMARY.md").read_text()
    if any(not (bundle / link).is_file() for link in re.findall(r"\]\((figures/[^)]+)\)", summary)):
        raise ValueError("Broken summary figure link")
    for name in FIGURES:
        png, pdf = (bundle / "figures" / f"{name}.{ext}" for ext in ("png", "pdf"))
        if not png.exists() or not pdf.exists():
            meta["status"] = "incomplete"
            update(bundle, meta, "A metric had no plottable scores")
            return
        with Image.open(png) as im:
            if im.size != (2190, 1350) or abs(im.info["dpi"][0] - 300) > .01:
                raise ValueError("Invalid figure dimensions or resolution")
            im.verify()
        content = pdf.read_bytes()
        if not content.startswith(b"%PDF-") or b"/Subtype /Image" in content:
            raise ValueError("Expected a vector PDF")
    complete_time = datetime.fromisoformat(jobs_by_id[jobs["report"]][4]).astimezone(timezone.utc)
    meta.update(status="incomplete", completed_at_utc=complete_time.isoformat(),
                artifact_checks_at_utc=now().isoformat(), scored_models=sum("accuracy" in r for r in scores["records"]))
    relative = bundle.relative_to(bundle.parents[2])
    links = " · ".join(f"[{label}]({relative}/figures/{name}.pdf)"
                       for label, name in zip(("Clause recovery", "Accuracy", "Faithfulness"), FIGURES))
    update(bundle, meta, f"{meta['scored_models']}/{len(scores['records'])} primary models · [Summary]({relative}/SUMMARY.md) · {links}",
           validated=False)
    publisher = Path.home() / "mlp-feature-circuits/scripts/publish_figures.py"
    subprocess.run([sys.executable, str(publisher), "direction2/local-replacement",
                    str(bundle), "--finalize"], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "submit":
        submit()
    else:
        reconcile(Path(sys.argv[2]), reviewed="--reviewed" in sys.argv[3:])
