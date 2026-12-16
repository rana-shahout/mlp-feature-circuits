import numpy as np
import pytest, torch, yaml
from src.framework.direction1.minimal_teachers import data as d, learn as l, search as s
from src.framework.direction1.minimal_teachers.audit import ridge, audit


def test_control():
    cfg = yaml.safe_load(d.PLAN.read_text())
    cs, _ = d.formulas(cfg)
    assert len(d.pairs(cs["signed"])[0]) == 7
    assert len(d.pairs(cs["overlap"])[0]) >= 20
    for f in cs.values():
        x, _ = d.quartets(np.random.default_rng(2), f, 2)
        assert d.controls(x, f)["zero_one_multiple"] == [len(x) // 4, len(x) // 2, len(x) // 4]
    for bad in ["TEST", "CHALLENGE_TEST", "../TEST"]:
        with pytest.raises(ValueError):
            d.split({}, "or", bad)


def test_search():
    seen = set()

    def succeeds(n):
        seen.add(n)
        return 6 <= n <= 8 or n >= 29

    assert s.refine([0, 1, 4, 8, 16, 32, 64], succeeds) == 6
    assert set(range(3, 10)) <= seen


@pytest.mark.parametrize("shape", [[4, 2], [4, 1, 2], [4, 4, 4, 4, 2], [4, 8, 4]])
def test_roundtrip(tmp_path, shape):
    net = l.Teacher(shape)
    x = torch.randn(10, 4)
    path = tmp_path / "weights.pt"
    l.save_torch(
        path, dict(weights=net.state_dict(), probe=x, output=net(x).detach(), dimensions=shape, identity={})
    )
    rec = dict(path=str(path), architecture=shape, identity={}, sha256=d.digest(path))
    torch.testing.assert_close(l.restore(rec)(x), net(x))
    for layer in range(len(shape) - 2):
        slim = l.remove(net, layer, 0)
        with torch.no_grad():
            ref = l.restore(rec)
            ref.layers[layer + 1].weight[:, 0] = 0
            torch.testing.assert_close(slim(x), ref(x))
    with pytest.raises(ValueError):
        l.restore(dict(rec, sha256="changed"))


def test_paired(tmp_path, monkeypatch):
    cfg = yaml.safe_load(d.PLAN.read_text())
    cfg.update(
        formula_candidates=5,
        quartets_per_pair=1,
        minimum_epochs=1,
        wide=[3, 4],
        widths=[0, 1, 2, 3, 4],
        max_boundary_moves=1,
        max_compression_steps=1,
    )
    cfg["sizes"].update(signed=[512] * 7, majority=[64] * 7, absolute=[64] * 7)
    cfg["training"]["signed"] = [[0.003, 0.006], 128, 1, 1, 0.0]
    cfg["audit"]["boolean"] = [16, 4, 128, 2]
    d.prepare(tmp_path, cfg)
    meta = dict(data=d.read_json(tmp_path / "data.json"), tasks=cfg["tasks"])
    a = d.split(meta, "or", "TRAIN")
    b = d.split(meta, "exactly-one", "TRAIN")
    assert np.array_equal(a[-1], b[-1]) and torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    cfg["tasks"] = {"or": cfg["tasks"]["or"]}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    study = l.Study(tmp_path, cfg, "or", "cpu")
    info = s.search(study)
    assert s.search(study) == info
    audit(study, info)
    assert len(d.read_json(study.root / "audit.json")["rows"]) == 13
    from src.framework.direction1.minimal_teachers import report

    plan = tmp_path / "config.yaml"
    monkeypatch.setattr(report, "PLAN", plan)
    d.save_json(
        tmp_path / "manifest.json", dict(config_sha256=d.digest(plan), snapshot="test", git_commit="test")
    )
    d.save_json(tmp_path / "seal.json", dict(data=d.digest(tmp_path / "data.json")))
    for stage, record in [("train", "lock"), ("audit", "audit")]:
        d.save_json(
            tmp_path / (stage + "-0.json"), dict(result_hash=d.digest(study.root / (record + ".json")))
        )
    report.report(tmp_path, tmp_path)
    hand = tmp_path / "teacher_manifest.json"
    assert (
        l.load_manifest(hand, d.digest(hand))["cohorts"]["or"]["selected"]["passes"]
        == info["selected"]["passes"]
    )
    with pytest.raises(ValueError):
        meta["data"]["splits"]["signed"]["TRAIN"]["id_sha256"] = "bad"
        d.split(meta, "or", "TRAIN")


@pytest.mark.cuda
@pytest.mark.parametrize("task,shape", [("or", [64, 2]), ("majority-t4", [27, 2]), ("absolute", [64, 64])])
def test_graph_training(tmp_path, task, shape):
    cfg = yaml.safe_load(d.PLAN.read_text())
    cfg.update(minimum_epochs=3)
    obj = l.Study.__new__(l.Study)
    obj.root = obj.raw = tmp_path
    cfg["tasks"] = {"or": cfg["tasks"]["or"]}
    (tmp_path / "config.yaml").write_text("test")
    obj.task = task
    obj.device = "cuda"
    obj.dim, obj.outputs = shape
    obj.depth = cfg["tasks"][task][3]
    obj.cfg = cfg
    obj.data_hash = "fixture"
    obj.reg = task == "absolute"
    obj.epochs = 4
    obj.decay = 0.0
    obj.batch = 64
    obj.patience = 5
    obj.scale = 1.0
    obj.floor = 0.001
    x = torch.rand(520, obj.dim, device="cuda")
    obj.train = obj.width = obj.tune = (x, x.abs() if obj.reg else (x[:, 0] > 0.5).long())
    obj.challenge = None
    r = obj.fit(16, 42, 0.003, "confirm")
    assert r["epochs"] >= 3 and r["measurements"]["tune"]["loss"] < r["initial"]["loss"]


def test_launcher(tmp_path, monkeypatch):
    import runpy
    from scripts import publish_figures as pub

    scope = runpy.run_path(str(d.ROOT / "scripts/slurm/submit-minimal-teachers.py"))
    assert len(pub.STUDIES[pub.MINIMAL].captions) == 16
    scope["check"](
        scope["done"](dict(id="5", count=2), {"5_0": ["COMPLETED", "0:0"], "5_1": ["COMPLETED", "0:0"]}),
        "accounting",
    )
    assert not scope["done"](dict(id="5", count=2), {"5_0": ["COMPLETED", "0:0"]})
    m = dict(
        bundle=str(tmp_path),
        status="running",
        jobs=[dict(stage="pilot", id="11", count=1)],
        slurm_job_ids=["11"],
        commands=[],
        git_commit="a",
    )
    (tmp_path / "code.tar").write_bytes(b"test")
    (tmp_path / "config.yaml").write_bytes(b"test")
    m["snapshot"] = m["config_sha256"] = d.digest(tmp_path / "code.tar")
    for name in ["manifest", "metadata", "seal"]:
        d.save_json(tmp_path / (name + ".json"), m)
    d.save_json(tmp_path / "pilot-0.json", dict(peak=128, seconds=1, bytes=20, rss_kib=5))
    monkeypatch.setenv("SLURM_JOB_ID", "11")
    mod = scope["advance"].__globals__
    commands = []

    def fake(*args):
        if args[0] == "sacct":
            return "11|mit_normal_gpu|RUNNING|0:0"
        commands.append(args)
        return str(11 + len(commands))

    monkeypatch.setitem(mod, "run", fake)
    monkeypatch.setattr(mod["subprocess"], "run", lambda *a, **k: None)
    scope["advance"](tmp_path, "expand")
    assert len(commands) == 4
    for i, cmd in enumerate(commands):
        assert "--dependency=afterok:" + str(11 + i) in cmd
    with pytest.raises(ValueError):
        scope["advance"](tmp_path, "expand")
