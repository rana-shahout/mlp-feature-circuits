from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.artifacts import digest, save_json
from src.framework.direction1.cart import batchtopk_study as study
from src.framework.direction1.cart import core
from src.framework.direction1.cart import site_report as report
from src.framework.direction1.cart.cache import cached_features
from src.framework.direction1.cart.site_sources import freeze, hidden
from src.framework.direction1.cart.site_study import locked, predict, trials
from src.framework.direction1.dictionary.batch_quality import settings
from src.framework.direction1.dictionary.calibration import calibrate_deployment
from src.framework.direction1.dictionary.checkpoints import load_encoder
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.optimization import fit
from src.models import OriginalMLP

PLAN = yaml.safe_load(Path("configs/framework/batchtopk-quality-v1.yaml").read_text())
CART = yaml.safe_load(Path("configs/framework/cart-batchtopk-x-vs-h1-v1.yaml").read_text())


def recipe(family):
    return settings(PLAN, "dnf", family, 42, 64, 4, 4, width=16) | {
        "batch": 16,
        "steps": 8,
        "min_steps": 8,
        "eval_every": 2,
        "lr_warmup": 1,
        "sparsity_warmup": 2,
        "calibration_rows": 32,
        "aux_k": 4,
    }


@pytest.mark.parametrize("d,q", [(64, 2), (784, 10)])
@pytest.mark.parametrize("site", ["x", "h1"])
@pytest.mark.parametrize("family", PLAN["families"])
def test_site_contract(tmp_path, d, q, site, family):
    torch.manual_seed(42)
    teacher = OriginalMLP(d, 256, q).requires_grad_(False).eval()
    x = torch.randn(64, d)
    y = teacher(x)
    h = hidden(teacher, x, y)
    assert not h.requires_grad
    u, suffix = (h, teacher.W2) if site == "h1" else (x, teacher)
    model = Dictionary(u, y, recipe(family))
    assert (model.input_head is None) == (family == "tc")
    assert (model.output_head is None) == (family in ("sae", "oa"))
    enc = model.encoder
    result = calibrate_deployment(enc, u[:32], 16, "fit_global_quantile_v1")
    assert result["rows"] == 32 and not enc.activate(enc.cutoff.expand(2, 16)).any()
    terms, r, p = model.terms(suffix, u, y, enc(u), diagnostics=True)
    if r is not None:
        assert r.shape == u.shape
    if p is not None:
        assert p.shape == y.shape
    if family == "oa" and site == "h1":
        torch.testing.assert_close(
            terms["oa"], ((r - h) @ teacher.W2.weight.T).square().mean() / model.variance[1]
        )
        assert torch.autograd.grad(terms["oa"], r)[0].abs().sum() > 0
        assert all(v.grad is None for v in teacher.parameters())
    path = tmp_path / "encoder.pt"
    torch.save(enc.export(), path)
    restored = load_encoder(path)
    z = restored(u)
    torch.testing.assert_close(z, torch.where(enc.scores(u) > enc.cutoff, enc.scores(u), 0))
    # Test independence on held-out rows. The calibration boundary itself can
    # round in opposite directions in float32 GEMM and GEMV.
    assert not restored.activate(restored.cutoff.expand(2, 16)).any()
    torch.testing.assert_close(restored.features(u[32:], [1, 3]), z[32:, [1, 3]])
    torch.testing.assert_close(torch.cat([restored(a) for a in u[32:].split(1)]), z[32:])
    tree = core.fit(z.numpy(), y.numpy(), {"max_depth": 3}, 123, 1)
    path = tmp_path / "tree"
    joblib.dump(tree, path)
    row = {"site": site, "objective": family, "artifact": str(path), "artifact_sha256": digest(path)}
    teacher.W2 = model.input_head = model.output_head = None
    np.testing.assert_equal(
        predict(x, row, None, teacher.W1 if site == "h1" else None, restored), tree.predict(z.numpy())
    )


def test_resume_and_lock(tmp_path):
    x = torch.randn(64, 256)
    suffix = torch.nn.Linear(256, 2).requires_grad_(False)
    y = suffix(x)
    args = recipe("oa"), {"site": "h1"}, PLAN["targets"], suffix, x, y, x[:16], y[:16]

    def run(path, stop=None):
        return fit(*args, tmp_path / path, stop=stop)[0]

    full = run("full")
    run("resume", 4)
    resumed = run("resume")
    for a, b in zip(full.state_dict().values(), resumed.state_dict().values()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    path = tmp_path / "codes.npy"
    cached_features(path, full.encoder.export(), x.numpy(), {"site": "x"})
    cached_features(path, full.encoder.export(), x.numpy(), {"site": "h1"})
    assert study.read_json(path.with_suffix(".identity.json"))["identity"]["site"] == "h1"
    assert study.model_identity(
        {"tree_seed": 1, "site": "h1"}, {"banks": {"fit": {}}}, {}, "depth"
    ) != study.model_identity({"tree_seed": 1, "site": "x"}, {"banks": {"fit": {}}}, {}, "depth")
    path = tmp_path / "test-lock.json"
    freeze(path, {})
    freeze(tmp_path / "selection_lock.json", {"sha256": digest(path)})
    save_json(path, {"changed": True})
    with pytest.raises(ValueError):
        locked(tmp_path, "dnf")


def test_paired_curves(tmp_path):
    assert len(trials(CART)) == 40
    rng = np.random.default_rng(7)
    x = rng.normal(size=(50, 4)).astype("f")
    y = x[:, :2]
    rows = []
    plan = CART | {
        "depth_budgets": [1, None],
        "leaf_budgets": [2, None],
        "secondary": [],
        "secondary_budgets": [],
    }
    for site in report.SITES:
        for f in report.legacy.NAMES:
            for i, seed in enumerate(plan["cart_seeds"]):
                for study_name, budget, opts in study.points(plan, 50):
                    tree = None if study_name == "constant" else core.fit(x, y, opts, seed, 1)
                    scores = study.measurements(tree, x, y, y.argmax(1), {"teacher": 1}, y.mean(0))
                    rows.append(
                        dict(
                            dataset="dnf",
                            objective=f,
                            site=site,
                            replication=i,
                            tree_seed=seed,
                            seed=i if f != "raw" else None,
                            study=study_name,
                            budget=budget,
                            options=opts,
                            min_samples_leaf=1,
                            width=None if f == "raw" else 4,
                            k=None,
                            model_bytes=100,
                            cohort="main",
                            split="test",
                            **scores,
                        )
                    )
    ag = report.aggregate(rows)
    assert len(ag) == 50
    assert all(
        r["accuracy_sd"]
        == pytest.approx(
            np.std(
                [
                    v["accuracy"]
                    for v in rows
                    if v["site"] == r["site"]
                    and v["objective"] == r["objective"]
                    and v["study"] == r["study"]
                    and v["budget"] == r["budget"]
                ],
                ddof=1,
            )
        )
        for r in ag
    )
    assert all(v["nmse"] == 0 for v in report.paired(rows)[0])
    assert len(report.paired(rows, True)[0]) == 200
    for sweep, metric in (("depth", "accuracy"), ("leaf", "nmse")):
        fig, ax = plt.subplots()
        report.draw(
            ax, ag, "dnf", sweep, "budget" if sweep == "depth" else "nodes", metric, 0.9, plan["depth_budgets"]
        )
        assert len(ax.lines) == 10 + (metric == "accuracy")
        assert all(len(line.get_xdata()) == 3 for line in ax.lines[:10])
        plt.close(fig)
    report.write_csv(
        tmp_path / "aggregates.csv",
        [{k: v for k, v in r.items() if k != "site"} for r in ag if r["site"] == "x"],
    )
    report.parity(tmp_path, ag)
    raw = next(r for r in rows if r["site"] == "h1" and r["objective"] == "raw" and r["nodes"] > 1)
    assert report.cost(raw, [64, 256, 2])["eager_macs"] == 64 * 256
