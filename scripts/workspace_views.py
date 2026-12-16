"""Refresh the pool navigation pages without modifying any run or audit."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

START = "<!-- live studies -->"
END = "<!-- end live studies -->"
FIRST = "20261216"  # Earlier registrations are covered by the immutable audit.
SHA = re.compile("[0-9a-f]{40}")


def digest(bundle):
    result = hashlib.sha256()
    required = {bundle / name for name in (
        "metadata.json", "config.yaml", "metrics.csv", "SUMMARY.md"
    )}
    evidence = {p for p in bundle.iterdir() if p.is_file()}
    for path in sorted(required | evidence | set((bundle / "figures").glob("*"))):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file at {path}")
        result.update(path.relative_to(bundle).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            result.update(hashlib.file_digest(stream, "sha256").digest())
    return result.hexdigest()


def approved(bundle, meta, record, relative):
    stems = record.get("figures")
    return (
        meta.get("status") == "completed" and meta.get("summary_validated_at_utc")
        and record.get("run") == relative
        and meta.get("run_id", bundle.name) == bundle.name
        and SHA.fullmatch(record.get("sha", ""))
        and record["sha"] == meta.get("git_commit")
        and SHA.fullmatch(record.get("gallery_commit", ""))
        and record.get("reviewer", "").strip()
        and isinstance(stems, list)
        and all(re.fullmatch(r"[\w.-]+", stem)
                and all((bundle / "figures" / f"{stem}.{ext}").is_file()
                        for ext in ("png", "pdf")) for stem in stems)
        and record.get("digest") == digest(bundle)
    )


def update(path, rows):
    if path.is_symlink():
        raise ValueError(f"Refusing linked index {path}")
    old = path.read_text()
    if old.count(START) != old.count(END) or old.count(START) > 1:
        raise ValueError(f"Invalid section in {path}")
    block = "\n".join([START, "## Submission runs", "", *(rows or ["None yet."]), END])
    if START in old:
        before, rest = old.split(START)
        new = before + block + rest.split(END)[1]
    else:
        new = old + "\n" + block + "\n"
    if new != old:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
            out.write(new)
        os.chmod(out.name, path.stat().st_mode & 0o777)
        os.replace(out.name, path)


def refresh(workspace: Path, results: Path):
    results = results.resolve(strict=True)
    active = workspace / "ACTIVE"
    pages = {name: [] for name in ("Running", "Validated", "Paper-Figures")}
    with (workspace / ".views.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in sorted(results.glob("*/*/*/metadata.json"), reverse=True):
            bundle = path.parent
            if bundle.name < FIRST or path.resolve() != path:
                continue
            relative = bundle.relative_to(results).as_posix()
            if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+/[a-z0-9-]+", relative):
                continue
            target = Path(os.path.relpath(bundle, active.resolve() / "Running"))
            label = f"{bundle.parent.name} · {bundle.name}"
            approval = workspace / "approvals" / (bundle.name + ".json")
            status = "unreadable registration"
            try:
                meta = json.loads(path.read_text())
                status = meta["status"]
                if status == "completed" and approval.exists():
                    record = json.loads(approval.read_text())
                    if approved(bundle, meta, record, relative):
                        pages["Validated"].append(f"- [{label}]({target}/SUMMARY.md)")
                        for stem in record["figures"]:
                            fig = target / "figures" / stem
                            pages["Paper-Figures"].append(
                                f"- {label} · {stem} [PNG]({fig}.png) · [PDF]({fig}.pdf)")
                        continue
                    status = "approval mismatch"
                elif status == "completed":
                    status = "completed, awaiting review"
            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                status = "check registration or approval"
            pages["Running"].append(f"- [{label}]({target}/metadata.json) · {status}")
        for name, rows in pages.items():
            update(active / name / "INDEX.md", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh every 60 seconds")
    parser.add_argument("--digest", type=Path, help="Print the reviewed bundle fingerprint")
    parser.add_argument("--after", nargs=argparse.REMAINDER, help="Run a stage and refresh even on failure")
    args = parser.parse_args()
    if args.digest:
        print(digest(args.digest))
    else:
        pool = Path(os.environ["MLP_POOL_ROOT"])
        stage = subprocess.run(args.after, check=False) if args.after else None
        while True:
            refresh(pool / "research-workspace", pool / "results")
            if not args.watch:
                raise SystemExit(stage.returncode if stage else 0)
            time.sleep(60)
