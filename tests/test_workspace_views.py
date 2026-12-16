"""Exercise view refreshes against disposable bundles and handwritten indexes."""

import json

import pytest

from scripts.workspace_views import digest, refresh


RUN_ID = "20261216t151403z-e5843f80-91cc-4b47-a236-a38057d68673"
RUN = f"direction1/example-study/{RUN_ID}"
SHA = "acbd" * 10
NOTE = "# Lab notes\n\nKeep this handwritten paragraph.\n"


@pytest.fixture
def workspace_case(tmp_path):
    workspace = tmp_path / "workspace"
    results = tmp_path / "results"
    indexes = {}
    for name in ("Running", "Validated", "Paper-Figures"):
        index = workspace / "ACTIVE" / name / "INDEX.md"
        index.parent.mkdir(parents=True)
        index.write_text(NOTE)
        indexes[name] = index

    bundle = results / RUN
    figures = bundle / "figures"
    figures.mkdir(parents=True)
    (bundle / "SUMMARY.md").write_text("# Findings\n")
    for extension in ("png", "pdf"):
        (figures / f"trend.{extension}").write_bytes(b"fixture")
    (bundle / "config.yaml").write_text("seed: 42\n")
    (bundle / "metrics.csv").write_text("seed,score\n42,0.5\n")
    (bundle / "decisions.json").write_text("{}")
    metadata = bundle / "metadata.json"
    metadata.write_text(json.dumps(dict(
        status="completed", git_commit=SHA, summary_validated_at_utc="2026-12-16T16:00:00Z"
    )))
    approval = workspace / "approvals" / f"{RUN_ID}.json"
    approval.parent.mkdir()
    approval.write_text(json.dumps(dict(
        run=RUN, sha=SHA, digest=digest(bundle), reviewer="independent", gallery_commit="f" * 40, figures=["trend"]
    )))

    def read_views():
        refresh(workspace, results)
        pages = {name: index.read_text() for name, index in indexes.items()}
        assert all(text.count(NOTE) == 1 for text in pages.values())
        return pages

    return read_views, metadata, approval


def test_approved_views_are_stable_and_revocable(workspace_case):
    read_views, _, approval = workspace_case
    pages = read_views()
    assert RUN_ID not in pages["Running"]
    assert "SUMMARY.md" in pages["Validated"]
    assert "trend.png" in pages["Paper-Figures"]
    assert "trend.pdf" in pages["Paper-Figures"]
    assert read_views() == pages

    approval.unlink()
    pages = read_views()
    assert "SUMMARY.md" not in pages["Validated"]
    assert "trend.png" not in pages["Paper-Figures"]


@pytest.mark.parametrize("change", [
    {"sha": "b" * 40},
    {"run": "direction2/example-study/" + RUN_ID},
    {"reviewer": ""},
    {"gallery_commit": "g" * 40},
    {"figures": ["missing"]},
])
def test_reject_invalid_approval(workspace_case, change):
    read_views, _, approval = workspace_case
    approval.write_text(json.dumps(json.loads(approval.read_text()) | change))
    pages = read_views()
    assert "SUMMARY.md" not in pages["Validated"]
    assert "trend.png" not in pages["Paper-Figures"]


@pytest.mark.parametrize("missing", [
    "SUMMARY.md", "figures/trend.png", "figures/trend.pdf", "summary_validated_at_utc"
])
def test_require_complete_bundle(workspace_case, missing):
    read_views, metadata, approval = workspace_case
    if missing == "summary_validated_at_utc":
        record = json.loads(metadata.read_text())
        del record[missing]
        metadata.write_text(json.dumps(record))
    else:
        (metadata.parent / missing).unlink()
    pages = read_views()
    assert "SUMMARY.md" not in pages["Validated"]
    assert "trend.png" not in pages["Paper-Figures"]


@pytest.mark.parametrize("status", ["running", "planned", "failed"])
def test_approval_cannot_override_status(workspace_case, status):
    read_views, metadata, approval = workspace_case
    metadata.write_text(json.dumps(json.loads(metadata.read_text()) | {"status": status}))
    approval.write_text(json.dumps(json.loads(approval.read_text()) | {"digest": digest(metadata.parent)}))
    pages = read_views()
    if status == "running":
        assert RUN_ID in pages["Running"]
    assert "SUMMARY.md" not in pages["Validated"]
    assert "trend.png" not in pages["Paper-Figures"]


@pytest.mark.parametrize("filename", [
    "decisions.json", "metadata.json", "SUMMARY.md", "config.yaml", "metrics.csv", "figures/trend.png", "figures/trend.pdf"
])
def test_approval_bound_to_artifact_bytes(workspace_case, filename):
    read_views, metadata, _ = workspace_case
    with (metadata.parent / filename).open("ab") as stream:
        stream.write(b"\n")
    pages = read_views()
    assert "SUMMARY.md" not in pages["Validated"]
    assert "trend.png" not in pages["Paper-Figures"]


def test_stage_refresh_and_exit_code(workspace_case, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    _, metadata, approval = workspace_case
    workspace = approval.parents[1]
    workspace.rename(workspace.parent / "research-workspace")
    workspace = workspace.parent / "research-workspace"
    monkeypatch.setenv("MLP_POOL_ROOT", str(workspace.parent))
    command = [sys.executable, str(Path(__file__).parents[1] / "scripts/workspace_views.py"),
               "--after", sys.executable, "-c",
               f"import pathlib; pathlib.Path({str(metadata)!r}).write_text('{{\"status\":\"running\"}}'); exit(7)"]
    assert subprocess.run(command).returncode == 7
    assert RUN_ID in (workspace / "ACTIVE/Running/INDEX.md").read_text()
