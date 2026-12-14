from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
import yaml
from sklearn.ensemble import RandomForestRegressor

from src.framework.absolute_value.core import generate
from src.framework.direction1.cart import core
from src.framework.direction1.cart import vector_report as report
from src.framework.direction1.cart import vector_run as run
from src.framework.direction1.cart import vector_sources as v
from src.framework.direction1.cart import vector_tree as tree
from src.framework.direction1.cart.final_joint import targets
from src.framework.direction1.cart.joint_sources import cells as prior
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.recursive_majority import data, teacher

plan = yaml.safe_load(Path("configs/framework/cart-vector-majority-v1.yaml").read_text())


def test_registry():
    jobs = v.cells(plan)
    assert len(jobs) == 110 and sum(c[0] == v.AV for c in jobs) == 50
    assert len(run.forest_jobs(plan, jobs)) == 150 and len(run.profiles(plan, jobs)) == 8
    assert len(prior(yaml.safe_load(Path("configs/framework/cart-joint-final-v1.yaml").read_text()))) == 120
    assert {f for d, s, f, i in jobs if d == v.AV} == {"raw", "sae", "tc", "oa", "joint_vector"}
    assert {v.label(plan, c)["output_type"] for c in jobs if c[0] == v.AV} == {"continuous_vector"}
    assert all(v.label(plan, c)["teacher_seed"] == plan["teachers"][c[-1]] for c in jobs if c[0] == v.RM)
    with pytest.raises(ValueError):
        v.cells(plan | {"inventory": {}})


def test_recursive_boundary(tmp_path):
    cfg = {"data_seed": 27031, "splits": {"fit": 200, "test": 80}}
    p = tmp_path / "data"
    data.register(p, cfg)
    data.audit(p, cfg)
    ids, x, y = data.examples(p, "fit")
    assert not set(ids) & set(data.checked_ids(p, "test"))
    assert np.any((x.sum(1) >= 14) != y)
    np.testing.assert_array_equal(y, data.oracle(x)[2])
    with pytest.raises(ValueError):
        data.examples(p, "test")
    with pytest.raises(FileNotFoundError):
        data.examples(p, "test", vector_run=tmp_path)


@pytest.mark.parametrize(
    "d,q,method", [(27, 2, "joint_probs"), (27, 2, "joint_logits"), (64, 64, "joint_vector")]
)
@pytest.mark.parametrize("site", ["x", "h1"])
def test_frozen_targets_and_heads(d, q, method, site, tmp_path):
    torch.manual_seed(15)
    model = teacher.Teacher([d, 256, q])
    torch.save(model.state_dict(), tmp_path / "teacher")
    restored = teacher.Teacher([d, 256, q])
    restored.load_state_dict(torch.load(tmp_path / "teacher", weights_only=True))
    net = v.adapter(restored)
    x = generate(96, d, 0.9, 30512).signed if q == 64 else torch.randint(0, 2, (96, d)).float()
    y = model(x).detach()
    h = v.hidden(net, x, y)
    torch.testing.assert_close(h, model.sites(x, 1)["h1"])
    torch.testing.assert_close(net.W2(h), y)
    u = h if site == "h1" else x
    t = targets(method, y) if q == 2 else y
    suffix = v.preservation(net, site, "joint_probs" if method == "joint_probs" else "joint_logits")
    torch.testing.assert_close(suffix(u), t)
    if q == 64:
        assert not torch.allclose(t.sum(1), torch.ones(len(t)))
        quality = tree.scores(y.numpy(), y.numpy(), x.abs().numpy(), {"teacher": 1, "task": 1})
        assert "accuracy" not in quality and quality["active_function_mse"] >= 0
    cfg = yaml.safe_load(Path("configs/framework/absolute-value-direction1-v2.yaml").read_text())
    s = v.batch_quality.settings(cfg["pilot"], "absolute_value", "joint", 1, 96, 16, 8, width=32)
    m = Dictionary(u, t, s)
    torch.testing.assert_close(m.variance, torch.stack([a.var(0, unbiased=False).mean() for a in (u, t)]))
    z = m.encoder.activate(m.encoder.scores(u), train_gate=True)
    losses, rec, _ = m.terms(suffix, u, t, z, diagnostics=True)
    for k in ("lx", "ly"):
        assert torch.autograd.grad(losses[k], m.encoder.affine.weight, retain_graph=True)[0].norm() > 0
    torch.testing.assert_close(losses["oa"], (suffix(rec) - t).square().mean() / m.variance[1])
    assert not any(p.requires_grad for p in net.parameters())


def test_prefixes_and_complexity(tmp_path):
    x = generate(140, 64, 0.9, 30511).signed.numpy()
    y = np.abs(x)
    opts = tree.forest_options(plan, 16)
    path = tmp_path / "model.joblib"
    rf = tree.fit_forest(path, opts, x, y, 4043, {"data": 1})
    with pytest.raises(ValueError):
        tree.fit_forest(path, opts, x, y, 4043, {"data": 2})
    model = joblib.load(path)
    info = {"scaler": {"teacher": 1, "task": 1}}
    for n, val in tree.measured(model, (x, y, y), info, [8, 32, 128]):
        subset = tree.prefix_model(rf, n)
        independent = RandomForestRegressor(**(opts | {"n_estimators": n}), random_state=4043).fit(x, y)
        pred = independent.predict(x)
        np.testing.assert_array_equal(pred, subset.predict(x))
        assert pred.shape == y.shape
        assert val["mse"] == pytest.approx(np.mean((pred - y) ** 2))
        assert val["nodes"] == sum(t.tree_.node_count for t in independent.estimators_)
        assert val["leaf_parameters"] == 64 * val["leaves"]
        np.testing.assert_allclose(
            val["comparisons_mean"], np.mean(independent.decision_path(x)[0].getnnz(axis=1) - n)
        )
    cart = core.fit(x, y, {"max_depth": 3}, 4043, 1)
    joblib.dump(cart, path)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(cart.predict(x), loaded.predict(x))
    assert next(tree.measured(loaded, (x, y, y), info))[1]["depth"] == 3


def test_cache_and_teacher_pairing(tmp_path):
    from src.framework.direction1.cart.cache import cached_features

    u = torch.randn(40, 16)
    cfg = yaml.safe_load(Path("configs/framework/absolute-value-direction1-v2.yaml").read_text())
    s = v.batch_quality.settings(cfg["pilot"], "absolute_value", "joint", 1, 40, 4, 8, width=12)
    enc = Dictionary(u, u, s).encoder.export()
    directory = tmp_path / "features" / "example"
    directory.mkdir(parents=True)
    bank = v.study.write_bank(tmp_path, "fit", u.numpy(), u.numpy(), u.numpy())
    e = {
        "id": "example",
        "encoder_sha256": "a",
        "checkpoint_sha256": "b",
        "teacher_sha256": "teacher",
        "site": "x",
        "output_type": "continuous_vector",
        "settings": s,
    }
    ident = {k: e[k] for k in ("site", "encoder_sha256", "checkpoint_sha256")} | {
        "entry_sha256": v.study.identity(e),
        "split": "fit",
        "split_sha256": bank["x"]["sha256"],
    }
    cached_features(directory / "fit.npy", enc, u.numpy(), ident)
    tree.check_cache(tmp_path, e, "fit", bank, enc)
    for field in ("site", "teacher_sha256", "output_type", "settings"):
        with pytest.raises(ValueError):
            tree.check_cache(tmp_path, e | {field: "foreign"}, "fit", bank, enc)
    rows = []
    for c in v.cells(plan):
        r = v.label(plan, c)
        rows.append(
            r
            | {
                "learner": "cart",
                "study": "depth",
                "budget": 4,
                "options": {"max_depth": 4},
                "split": "validation",
                "trees": 1,
                "nodes": 31,
                "depth": 4,
                "nmse": 0.2 if r["site"] == "x" else 0.1,
                "teacher_sha256": str(r["teacher_seed"]),
            }
        )
    _, ag = report.paired(rows)
    assert all(r["nmse"] == pytest.approx(-0.1) for r in ag if r["contrast"] == "h1-minus-x")
    with pytest.raises(ValueError):
        report.paired([rows[0] | {"teacher_sha256": "other"}, *rows[1:]])
    with pytest.raises(ValueError):
        report.select(plan, [{"split": "test"}])


def test_deployed_regression_pipeline(tmp_path, monkeypatch):
    from src.framework.direction1.artifacts import digest, read_json, save_json
    from src.models import OriginalMLP

    monkeypatch.setattr(v, "cuda", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    raw = tmp_path
    cfg = yaml.safe_load(Path("configs/framework/absolute-value-direction1-v2.yaml").read_text())
    s = v.batch_quality.settings(cfg["pilot"], "absolute_value", "joint", 1, 96, 4, 8, width=16)
    s.update(batch=16, steps=6, min_steps=6, eval_every=2, lr_warmup=1, sparsity_warmup=2)
    model = OriginalMLP(64, 256, 64).eval().requires_grad_(False)
    monkeypatch.setattr(v, "model_for", lambda _: model)
    cell = (v.AV, "h1", "joint_vector", 0)
    label = v.label(plan, cell)
    p = v.folder(raw, label)
    p.mkdir(parents=True)
    save_json(raw / "manifest.json", {"git_commit": "fixture"})
    sub = plan | {
        "depth_budgets": [8, None],
        "leaf_budgets": [16, None],
        "secondary_budgets": [],
        "secondary_depth_budgets": [],
        "forest": plan["forest"] | {"n_estimators": [2, 4, 8], "max_leaf_nodes": [16]},
    }
    (raw / "config.yaml").write_text(yaml.safe_dump(sub))
    torch.save(model.W1, p / "prefix.pt")
    banks = {}
    for i, role in enumerate(("fit", "select", "validation", "test")):
        x = generate(96, 64, 0.9, 300 + i).signed
        banks[role] = v.write_views(
            p, role, x.numpy(), model.hidden(x)[1].numpy(), model(x).numpy(), x.abs().numpy()
        )
    save_json(p / "test.json", banks.pop("test"))
    save_json(
        p / "development.json",
        {
            "dataset": v.AV,
            "config": digest(raw / "config.yaml"),
            "teacher_seed": 50953,
            "teacher_sha256": "fixed",
            "reuse": {},
            "prefix": str(p / "prefix.pt"),
            "prefix_sha256": digest(p / "prefix.pt"),
            "recipes": {"joint_vector": s},
            "targets": cfg["pilot"]["targets"],
            "banks": banks,
            "scaler": {"task": 0.1, "teacher": 0.02},
            "fit_mean": [0] * 64,
        },
    )
    v.train(raw, sub, cell)
    monkeypatch.setattr(v, "cells", lambda _: [cell])
    v.inventory(raw, sub)
    (e,) = read_json(raw / "inventory.json")
    assert report.diagnostics(raw, e)["select_l0"] > 0
    for role in ("fit", "validation"):
        tree.bank(raw, e, role, True)
    save_json(raw / "refinement.json", {v.AV: [24]})
    for stage in ("base", "extra", "forest"):
        tree.fit(raw, sub, e, stage)
    tree.validate(raw, sub, e)
    tree.test(raw, e, read_json(v.study.model_location(raw, e) / "checked.json"))
    rows = list(run.read_rows(raw, [e], True))
    assert len(rows) == 27 and all("function_nmse" in r and "accuracy" not in r for r in rows)


def test_vector_lock_and_selection(tmp_path, monkeypatch):
    from src.framework.direction1.artifacts import digest, save_json

    monkeypatch.setenv("MLP_RUNS", str(tmp_path))
    directory = tmp_path / plan["majority"] / "data"
    directory.parent.mkdir(parents=True)
    data.register(directory, {"data_seed": 27031, "splits": {"fit": 30, "test": 12}})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(plan))
    for name in ("manifest", "inventory", "refinement"):
        save_json(tmp_path / (name + ".json"), {})
    records = []
    for cell in v.cells(plan):
        e = v.label(plan, cell)
        for study in ("leaf", "depth", "secondary", "forest"):
            if study == "forest" and cell[0] != v.AV:
                continue
            for role in ("test", "validation"):
                row = e | {
                    "split": role,
                    "study": study,
                    "learner": "forest" if study == "forest" else "cart",
                    "budget": 16,
                    "options": {},
                    "trees": 128 if study == "forest" else 1,
                    "nodes": 3968 if study == "forest" else 31,
                    "depth": None if study == "forest" else 6,
                    "nmse": 0.04,
                    "teacher_sha256": str(e["teacher_seed"]),
                }
                row.update(
                    {"accuracy": 0.8, "agreement": 0.95} if cell[0] == v.RM else {"function_nmse": 0.045}
                )
                records.append(row)
    ag = report.aggregate(records)
    choices = report.select(plan, [a for a in ag if a["split"] == "validation"])
    assert all(c["criterion"] != "agreement" for c in choices if c["dataset"] == v.AV)
    assert all(not c["reached"] for c in choices if c["learner"] == "forest" and c["target"] == 256)
    _, summaries = report.operating(choices, ag, records)
    assert any(a["contrast"] == "forest-minus-cart" for a in summaries)
    sealed = {
        "protocol": v.NAME,
        "files": run.receipt(tmp_path),
        "checks": {v.label(plan, c)["id"]: "hash" for c in v.cells(plan)},
        "majority_data": str(directory),
        "manifest": digest(directory / "manifest.json"),
        "selections": choices,
    }
    save_json(tmp_path / "validation-lock.json", sealed)
    save_json(tmp_path / "seal.json", {"lock": digest(tmp_path / "validation-lock.json")})
    assert len(data.examples(directory, "test", vector_run=tmp_path)[0]) == 12
    save_json(tmp_path / "inventory.json", {"changed": True})
    with pytest.raises(ValueError):
        data.examples(directory, "test", vector_run=tmp_path)
