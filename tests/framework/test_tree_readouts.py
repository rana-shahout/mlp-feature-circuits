from pathlib import Path
import numpy as np
import pytest
import yaml
from src.framework.direction1.tree_readouts import models as m
from src.framework.direction1.tree_readouts.controls import controls
from src.framework.direction1.tree_readouts.sources import scales

GRID = yaml.safe_load(Path("configs/framework/tree-readouts-v1.yaml").read_text())["grid"]


@pytest.mark.parametrize("q", [1, 4])
@pytest.mark.parametrize("family", [*GRID, "centered", "classifier"])
def test_contract(family, q, tmp_path):
    rng = np.random.default_rng(21)
    x = rng.normal(size=(120, 5)).astype("f")
    y = x[:, :q] ** 2
    t = y.argmax(1)
    binding = dict(family=family, options=GRID.get(family, GRID["cart"])[0], seed=10, source="a")
    path = tmp_path / "checkpoint.joblib"
    model, _ = m.checkpoint(path, binding, x, y)
    restored, _ = m.checkpoint(path, binding, x, y)
    p = m.predict(model, x)
    assert p.shape == (len(x), 1 if family == "classifier" else q)
    np.testing.assert_array_equal(p, m.predict(restored, x))
    with pytest.raises(ValueError, match="stale"):
        m.checkpoint(path, binding | dict(source="b"), x, y)
    mode = family if family in ("centered", "classifier") else "full"
    scale = scales(y, t) if q > 1 else dict(teacher=1, centered=1)
    metrics = m.measure(model, (x, y, t), scale, mode)
    if mode == "full":
        np.testing.assert_allclose(metrics["mse"], np.mean((p - y) ** 2))
    c = m.cost(model)
    if family == "coordinate":
        assert c["leaf_parameters"] == c["leaves"] <= 128
    if family in ("forest", "extra"):
        assert c["leaf_parameters"] == q * c["leaves"] and c["nodes"] == 2 * c["leaves"] - 4
    val = [
        dict(
            split="validation",
            replica=0,
            config=k,
            nmse=i,
            accuracy=i,
            agreement=0.5,
            array_bytes=10 - i,
            nodes=1,
        )
        for i, k in enumerate("ab")
    ]
    assert m.choose(val + [dict(split="test")], 1) == dict(nmse="a", accuracy="b", agreement="b")
    assert m.finalists(val + [dict(split="test")]) == ["b", "a"]


def test_controls():
    controls()


def test_pipeline(tmp_path, monkeypatch):
    import torch
    from src.framework.direction1.tree_readouts import run as r, report
    from src.framework.direction1.artifacts import save_json, digest
    from src.framework.direction1.cart.batchtopk_study import write_bank

    monkeypatch.setenv("SLURM_JOB_ID", "42")
    cfg = yaml.safe_load(Path("configs/framework/tree-readouts-v1.yaml").read_text())
    cfg["grid"] = {k: v[:1] for k, v in cfg["grid"].items()}
    raw = tmp_path
    (raw / "config.yaml").write_text(yaml.safe_dump(cfg))
    rng = np.random.default_rng(13)
    x = rng.normal(size=(512, 8)).astype("f")
    y = x[:, :2].copy()
    net = torch.nn.Linear(8, 2)
    monkeypatch.setattr(r.S, "deployment", lambda src, cfg: (net, torch.nn.Identity(), torch.nn.Identity()))
    monkeypatch.setattr(r, "timing", lambda fn, b: dict(us=float(len(fn(b)))))
    checks = {}
    for i in range(5):
        root = r.folder(raw, 0, i)
        root.mkdir(parents=True)
        banks = {}
        for role in r.S.ROLES:
            view = write_bank(root, role, x, y, y.argmax(1))
            banks[role] = dict(view=view, original=view, features=r.S.fingerprint(x))
        save_json(root / "history.json", [])
        src = dict(
            banks=banks,
            entry=dict(seed=None, tree_seed=cfg["seeds"]["trees"][i]),
            scale=scales(y, y.argmax(1)),
            teacher_sha256="teacher",
            teacher_val=None,
            qualified=True,
            reference=[],
            teacher_path="teacher",
            history=digest(root / "history.json"),
        )
        save_json(root / "source.json", src)
        checks[str(i)] = digest(root / "source.json")
    save_json(raw / "audit-0.json", checks)
    r.fit(raw, cfg, 0, 0, True)
    for i in range(5):
        r.fit(raw, cfg, 0, i)
    r.worker(raw, cfg, "test", 0)
    rows, *_ = report.retrieve(raw, cfg, 0, ("dnf", "x", "raw"))
    assert len(report.aggregate(rows)) == 21
    save_json(raw / "choices-0.json", {})
    with pytest.raises(ValueError, match="modified selection"):
        report.retrieve(raw, cfg, 0, ("dnf", "x", "raw"))
