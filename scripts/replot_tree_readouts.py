"""Register a fresh report on an existing Slurm CPU allocation. No model execution."""

import argparse
from datetime import datetime, timezone
import yaml
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.framework.direction1.tree_readouts.presentation import report, digest as sha
from src.framework.direction1.tree_readouts.review import review_heatmaps
from src.framework.direction1.dictionary.repair_report import index

PROTOCOL = "tree-readouts-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    meta = json.loads((source / "metadata.json").read_text())
    root = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    parent = Path("direction1") / PROTOCOL
    if (
        source.parent != (root / parent).resolve()
        or meta["status"] != "completed"
        or not meta["summary_validated_at_utc"]
    ):
        raise ValueError("expected verified training bundle")
    job = os.environ["SLURM_JOB_ID"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "src/framework/direction1/tree_readouts/presentation.py",
            "scripts/replot_tree_readouts.py",
            "scripts/publish_figures.py",
            "src/framework/direction1/tree_readouts/review.py",
            ".agents/skills/research-figures/assets/research.mplstyle",
        ],
        check=True,
    )
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/tree-readouts-v1"], check=True)
    now = datetime.now(timezone.utc)
    run = now.strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    rel = parent / run
    bundle, raw = root / rel, Path(os.environ["MLP_RUNS"]) / rel
    bundle.mkdir()
    raw.mkdir()
    print(bundle, flush=True)
    (bundle / "logs").mkdir()
    for folder in (bundle, raw):
        shutil.copyfile(source / "config.yaml", folder / "config.yaml")
    with (raw / "code.tar").open("wb") as archive:
        subprocess.run(
            [
                "git",
                "archive",
                commit,
                "src",
                "scripts",
                "configs",
                ".agents/skills/research-figures/assets/research.mplstyle",
            ],
            stdout=archive,
            check=True,
        )
    record = dict(
        run_id=run,
        protocol=PROTOCOL,
        raw=str(raw),
        bundle=str(bundle),
        source_run=source.name,
        training_commit=meta["git_commit"],
        source_branch=PROTOCOL,
        git_commit=commit,
        created_at_utc=now.isoformat(),
        status="running",
        seeds=meta["seeds"],
        config_sha256=sha(bundle / "config.yaml"),
        slurm_job_ids=[job],
        partition=subprocess.check_output(["squeue", "-h", "-j", job, "-o", "%P"], text=True).strip(),
        commands=[sys.argv],
        gpu_type=None,
        checkpoint_paths=[],
        snapshot=sha(raw / "code.tar"),
    )
    for path in (bundle / "metadata.json", raw / "manifest.json"):
        path.write_text(json.dumps(record, indent=2))
    heading = "## Direction 1 — Tree readouts"
    index(bundle, "running", heading)
    log = bundle / "logs" / "render.log"
    try:
        report(source, bundle)
        review_heatmaps(raw, yaml.safe_load((bundle / "config.yaml").read_text()), bundle)
        log.write_text(
            f"Rendered {len(list((bundle/'figures').glob('*.png')))} figure pairs from {source.name}\n"
        )
        record.update(
            status="incomplete", render_exit=0, rendered_at_utc=datetime.now(timezone.utc).isoformat()
        )
    except Exception:
        import traceback

        log.write_text(traceback.format_exc())
        record.update(status="failed", render_exit=1)
        raise
    finally:
        index(bundle, record["status"], heading)
        (bundle / "metadata.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
