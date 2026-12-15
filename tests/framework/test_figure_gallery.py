"""End-to-end gallery operations on a disposable bare origin."""
from dataclasses import replace
from io import BytesIO
import json
import re
import runpy
import subprocess

import pytest
from PIL import Image

from scripts import publish_figures as pub


RUN = "20261214t010000z-11111111-1111-4111-8111-111111111111"
NEW = RUN.replace("14t", "15t")
DATE = "2026-12-15T01:00:00+00:00"
CODE = "a" * 40


def images(key, color):
    buf = BytesIO()
    Image.new("RGB", (16, 12), color).save(buf, "PNG")
    return {name + ".png": buf.getvalue() for name in pub.STUDIES[key].captions}


@pytest.fixture
def repo(tmp_path):
    git = pub.git
    git(tmp_path, "init", "--bare", "-b", "main", "origin")
    git(tmp_path, "init", "-b", "main", "repo")
    repo = tmp_path / "repo"
    git(repo, "config", "user.name", "Gallery Test")
    git(repo, "config", "user.email", "test@example.org")
    git(repo, "remote", "add", "origin", str(tmp_path / "origin"))
    manual = repo / "figures" / pub.LOCAL / "custom.png"
    manual.parent.mkdir(parents=True)
    manual.write_bytes(b"manual")
    git(repo, "add", "figures")
    git(repo, "commit", "-m", "manual file")
    git(repo, "push", "origin", "main")
    (repo / "private.ckpt").write_bytes(b"private")
    git(repo, "add", "private.ckpt")
    return repo


def test_gallery_replace_noop_and_invalid_updates(repo, monkeypatch):
    a, b = pub.LOCAL, pub.FINAL
    original = pub.STUDIES[a]
    monkeypatch.setitem(pub.STUDIES, a, replace(original, captions=original.captions | {"retired": "Old"}))
    first = pub.push(repo, a, RUN, CODE, DATE, images(a, "red"))
    assert pub.push(repo, a, RUN, CODE, DATE, images(a, "red")) == first
    second = pub.push(repo, b, RUN, CODE, DATE, images(b, "green"))
    monkeypatch.setitem(pub.STUDIES, a, original)
    good = images(a, "blue")
    for bad in (good | {"checkpoint.pt": b"secret"}, {}, dict(list(good.items())[1:])):
        with pytest.raises(ValueError, match="allowlist"):
            pub.push(repo, a, NEW, CODE, DATE, bad)
        assert pub.fetch(repo) == second
    third = pub.push(repo, a, NEW, CODE, DATE, good)
    assert pub.file_at(repo, third, f"figures/{a}/retired.png") is None
    assert pub.file_at(repo, third, f"figures/{a}/custom.png") == b"manual"
    assert pub.file_at(repo, third, "private.ckpt") is None
    assert pub.git_text(repo, "diff", "--cached", "--name-only") == "private.ckpt"
    assert not pub.git(repo, "diff", second, third, "--", f"figures/{b}")
    with pytest.raises(ValueError, match="Stale"):
        pub.push(repo, a, RUN, CODE, "2027-01-01", good)
    assert pub.fetch(repo) == third
    updated = pub.push(repo, a, NEW, CODE, DATE, images(a, "purple"))
    assert updated != third
    for key in (a, b):
        folder = f"figures/{key}/"
        text = pub.file_at(repo, updated, folder + "README.md").decode()
        paths = re.findall(r"!\[.*?\]\((.*?)\)", text)
        assert set(paths) == set(images(key, "blue"))
        for path in paths:
            Image.open(BytesIO(pub.file_at(repo, updated, folder + path))).verify()


def test_remote_race(repo, monkeypatch):
    run = subprocess.run
    raced = []

    def race(cmd, **kwargs):
        if cmd[:2] == ["git", "push"] and not raced:
            raced.append(1)
            pub.push(other, pub.FINAL, RUN, CODE, DATE, images(pub.FINAL, "red"))
        return run(cmd, **kwargs)

    other = repo.parent / "other"
    pub.git(repo, "clone", str(repo.parent / "origin"), str(other))
    pub.git(other, "config", "user.name", "Concurrent Writer")
    pub.git(other, "config", "user.email", "other@example.org")
    monkeypatch.setattr(subprocess, "run", race)
    rev = pub.push(repo, pub.LOCAL, RUN, CODE, DATE, images(pub.LOCAL, "green"))
    assert raced and pub.file_at(repo, rev, "figures/direction1/cart-final/depth-nmse.png")


def test_replay_mismatch_and_incomplete(tmp_path):
    b, replay = tmp_path / "bundle", tmp_path / "replay"
    for folder in (b, replay):
        (folder / "figures").mkdir(parents=True)
    study = replace(pub.STUDIES[pub.LOCAL], captions={"panel": "Panel"})
    (b / "SUMMARY.md").write_text("![Panel](figures/panel.png) [PDF](figures/panel.pdf)")
    (b / "figures/panel.pdf").write_bytes(b"%PDF-1.4")
    for folder, color in ((b, "black"), (replay, "white")):
        Image.new("RGB", (900, 900), color).save(folder / "figures/panel.png", dpi=(300, 300))
    with pytest.raises(ValueError, match="disagrees"):
        pub.check_images(b, replay, study)
    with pytest.raises(ValueError, match="Slurm"):
        pub.jobs(dict(slurm_job_ids=dict(fit="1", evaluate="2", report="3"),
                      accounting=["3|cpu|FAILED|1:0"]), True)


def test_finalize_and_collect(tmp_path, monkeypatch):
    bundle = tmp_path / "direction1/cart-joint-final-v1" / RUN
    bundle.mkdir(parents=True)
    meta = dict(status="incomplete")
    (bundle / "metadata.json").write_text(json.dumps(meta))
    (bundle / "SUMMARY.md").write_text("# Report")
    (tmp_path / "INDEX.md").write_text(f"| [{RUN}]({bundle.relative_to(tmp_path)}/metadata.json) | incomplete |")
    pub.finish(bundle, meta, DATE)
    current = pub.read(bundle / "metadata.json")
    assert current["summary_validated_at_utc"] and current["status"] == "completed"
    assert (tmp_path / "latest").resolve() == bundle
    pub.finish(bundle, current, DATE)
    assert pub.read(bundle / "metadata.json") == current
    collect = runpy.run_path(str(pub.ROOT / "scripts/slurm/submit-cart-sites.py"))["collect"]
    from src.framework.direction1.cart import vector_report

    calls = []
    monkeypatch.setitem(collect.__globals__, "status", lambda raw: None)
    monkeypatch.setattr(vector_report, "status", lambda raw: None)
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append(args))
    for key in [pub.FINAL, pub.VECTOR]:
        raw = tmp_path / pub.STUDIES[key].protocol / RUN
        raw.mkdir(parents=True)
        (raw / "manifest.json").write_text(json.dumps(dict(bundle=str(bundle))))
        collect(raw)
        assert calls[-2][-3:] == [key, str(bundle), "--finalize"]
        assert calls[-1][-1] == "scripts/slurm/submit-decoder.py"


def test_verified_accounting_requires_every_array_member():
    stages = ["audit", "pilot", "train", "inventory", "fit", "seal", "prepare", "test", "report"]
    jobs = [dict(stage=name, id=i, count=2 if name == "train" else 1) for i, name in enumerate(stages)]
    states = [f"{i}|cpu|COMPLETED|0:0|1|node|cpu=1|2026-12-15T01:00:00" for i in range(9)]
    states[2] = states[2].replace("2|", "2_0|")
    meta = dict(jobs=jobs, slurm_job_ids=list(range(9)), slurm_records=states)
    with pytest.raises(ValueError, match="2_1"):
        pub.jobs(meta, False)
    states.append(states[2].replace("2_0", "2_1"))
    assert pub.jobs(meta, False) == DATE
    with pytest.raises(ValueError, match="stage"):
        pub.jobs(meta, False, True)


def test_tree_gallery_keeps_distillation(repo):
    before = pub.push(repo, pub.MLP, RUN, CODE, DATE, images(pub.MLP, "blue"))
    after = pub.push(repo, pub.TREES, NEW, CODE, DATE, images(pub.TREES, "red"))
    assert not pub.git(repo, "diff", before, after, "--", f"figures/{pub.MLP}")
    assert pub.STUDIES[pub.TREES].branch == "tree-readouts-v1"
    assert len(pub.STUDIES[pub.TREES].captions) == 50


def test_tree_accounting():
    counts = dict(index=1, audit=58, pilot=1, screen=58, fit=58, test=58, report=1)
    jobs = [dict(stage=k, count=n, id=i) for i, (k, n) in enumerate(counts.items(), 1)]
    records = [str(j["id"]) + (f"_{i}" if j["count"] > 1 else "") +
               "|cpu|COMPLETED|0:0||||2026-12-15T01:00:00"
               for j in jobs for i in range(j["count"])]
    meta = dict(jobs=jobs, slurm_job_ids=list(range(1, 8)), slurm_records=records)
    assert pub.jobs(meta, False, trees=True) == DATE
    records.pop(2)
    with pytest.raises(ValueError, match="Unverified"):
        pub.jobs(meta, False, trees=True)


def test_tree_presentation_replaces_legacy_panels(repo, monkeypatch):
    updated = pub.STUDIES[pub.TREES]
    with monkeypatch.context() as patch:
        patch.setitem(pub.STUDIES, pub.TREES, replace(updated, captions=dict.fromkeys(pub.TREE_DATA)))
        pub.push(repo, pub.TREES, RUN, CODE, DATE, images(pub.TREES, "blue"))
    plots = images(pub.TREES, "green")
    body = "\n".join(f"![cell]({name})" for name in plots)
    revision = pub.push(repo, pub.TREES, NEW, "b"*40, DATE, plots, (RUN, CODE, body))
    directory = "figures/" + pub.TREES + "/"
    assert pub.file_at(repo, revision, directory + "dnf.png") is None
    page = pub.file_at(repo, revision, directory + "README.md").decode()
    assert f"Training run `{RUN}` on tree-readouts-v1" in page
    assert set(re.findall(r"!\[cell\]\(([^)]+)\)", page)) == set(plots)
