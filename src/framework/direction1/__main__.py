"""Direction 1 whole-teacher final-logits experiment."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    init = sub.add_parser("init")
    init.add_argument("--config", type=Path, required=True)
    init.add_argument("--run-id", required=True)
    init.add_argument("--no-publish", action="store_true")
    for stage in ("teacher", "search", "evaluate", "report", "resume"):
        command = sub.add_parser(stage)
        command.add_argument("--run-dir", type=Path, required=True)
        if stage in ("teacher", "resume"):
            command.add_argument("--reuse-teacher", type=Path)
        if stage == "search":
            command.add_argument("--family", choices=("raw", "sae", "tc", "output_aware_sae", "joint"))
    args = parser.parse_args()

    from src.framework.direction1 import run as stages
    from src.framework.direction1.models import FAMILIES
    if args.stage == "init":
        print(stages.init(args.config, args.run_id, publish=not args.no_publish))
        return
    run = args.run_dir.resolve()
    config = stages.config_for(run)
    if args.stage in ("teacher", "resume"):
        teacher = stages.teacher_stage(run, config, args.reuse_teacher)
        if teacher["status"] != "ready":
            raise SystemExit(3)
    if args.stage in ("search", "resume"):
        family = getattr(args, "family", None)
        for name in (family,) if family else ("raw", *FAMILIES):
            stages.search_group(run, config, name)
    if args.stage in ("evaluate", "resume"):
        from src.framework.direction1.evaluation import evaluate
        evaluate(run, config)
    if args.stage in ("report", "resume"):
        if config["data"].get("benchmark") == "digits8x8":
            from src.framework.direction1.analysis import analyze
            bundle = stages.read_json(run / "run.json")["bundle"]
            output = Path(bundle) if bundle else run / "report"
            output.mkdir(exist_ok=True)
            with stages.lock(output / ".report.lock"):
                if not (output / "SUMMARY.md").exists():
                    analyze(run, output)
        else:
            from src.framework.direction1.reporting import report
            report(run, config)


if __name__ == "__main__":
    main()
