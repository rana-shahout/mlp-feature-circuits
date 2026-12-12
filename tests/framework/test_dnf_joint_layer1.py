from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.artifacts import read_json, save_json
from src.framework.direction2.dnf_joint import fit, geometry, metrics, report, run
from src.framework.direction2.native_constraints import damage_exact
from src.models import OriginalMLP


def plan():
    settings = yaml.safe_load(Path("configs/framework/dnf-joint-layer1-post-v2.yaml").read_text())
    settings["dictionary"].update(width=8, k=2, dead_after=8, aux_k=2)
    return settings | dict(seeds=[3043], percentages=[0, 20], warm_steps=3, refit_steps=2,
                           lr_warmup=1, batch=8, checkpoint_every=2, calibration_rows=32)


def fixture():
    rng = torch.Generator().manual_seed(412)
    x = torch.randint(2, (64, 4), generator=rng).float()
    torch.manual_seed(64)
    teacher = OriginalMLP(4, 8, 2).eval().requires_grad_(False)
    return x, teacher


def test_signed_matches_lock_and_interventions():
    x = np.array(list(np.ndindex((2,) * 6)))
    formula = [[(0, 1), (1, 0)], [(2, 0), (3, 0)]]
    y = metrics.clauses(x, formula)
    np.testing.assert_array_equal(y[0], [False, True])
    z = np.column_stack([1 - y[:, 1], np.ones(len(y)), y[:, 0]])
    matches = metrics.match(z, y)
    assert matches == [(0, 2, 1), (1, 0, -1)]
    np.testing.assert_allclose(metrics.clause_scores(z, y, matches), [1, 1])
    z[:, 0] = y[:, 1]
    z[:, 2] = 1
    np.testing.assert_allclose(metrics.clause_scores(z, y, matches), [0, -1])
    excluded = set(metrics.packed(x[:4]))
    bank, coverage = metrics.pairs(x[4:], formula, excluded, 42, 16)
    assert len(bank) == len(set(bank[:, 0])) == sum(coverage["selected"].values()) == 16
    bank_pairs = set()
    for row, bit, control, clause, gain in bank:
        base = x[4 + row].copy()
        before = metrics.clauses(base[None], formula)
        for selected in (bit, control):
            changed = base.copy()
            changed[selected] ^= 1
            key, other = metrics.packed(np.stack([changed, base]))
            assert key not in excluded
            pair = tuple(sorted((key, other)))
            assert pair not in bank_pairs
            bank_pairs.add(pair)
            after = metrics.clauses(changed[None], formula)
            if selected == bit:
                assert np.flatnonzero(before ^ after).tolist() == [clause]
                assert before.any() != after.any()
                assert after[0, clause] == gain
            else:
                assert np.array_equal(before, after)
    assert len(bank_pairs) == 32


@pytest.mark.parametrize("scale,expected", [(1, 1), (0, 0), (-1, -3)])
def test_faithfulness(scale, expected):
    delta = np.array([[0., 0.], [1., -2.], [3., 4.]])
    assert metrics.faithfulness(delta, scale * delta)[0] == expected
    assert metrics.faithfulness(delta * 0, delta)[0] is None
    np.testing.assert_allclose(report.stats([1, 3, 5]), [3, 2])


def test_quadratic_and_support():
    torch.manual_seed(12)
    z, w1, w2, delta = (torch.randn(shape, dtype=torch.double)
                        for shape in [(11, 3), (5, 3), (2, 5), (4, 3)])
    gates = torch.randn(11, 5) > 0
    q = geometry.quadratic(z, w1, w2, gates, .3, .2, .1)
    for j in range(z.shape[1]):
        torch.testing.assert_close(((delta @ q[j]) * delta).sum(-1),
                                   damage_exact(delta, z[:, j].square(), w1, w2, gates, .3, .2, .1))
    supports = list(geometry.masks(w1, torch.eye(3).double(), q, [0, 40, 100], 1e-10, 1e-8))
    _, target, keep, basis, nullity = supports[1]
    assert target == int((~keep).sum()) == 6
    assert int(nullity.min()) == 1
    projected = fit.project_decoder(torch.eye(3).double(), basis)
    torch.testing.assert_close((w1 @ projected)[~keep], torch.zeros(6).double(), atol=1e-12, rtol=0)
    assert not (supports[2][2] & ~keep).any()
    assert int((~supports[2][2]).sum()) < supports[2][1]


def test_resume_replays_exact_minibatches(tmp_path):
    x, teacher = fixture()
    config = plan()
    y = teacher.hidden(x)[1]
    model = fit.dictionary("joint", 44, config, x, y)
    partial = tmp_path / "partial.pt"
    fit.fit_stage(model, x, y, partial, "identity", 7, config, 5, stop=2)
    model = fit.dictionary("joint", 44, config, x, y)
    fit.fit_stage(model, x, y, partial, "identity", 7, config, 5)
    direct = tmp_path / "direct.pt"
    model = fit.dictionary("joint", 44, config, x, y)
    fit.fit_stage(model, x, y, direct, "identity", 7, config, 5)
    for key, value in fit.load(direct)["model"].items():
        torch.testing.assert_close(fit.load(partial)["model"][key], value, atol=0, rtol=0)
    with pytest.raises(ValueError, match="identity"):
        fit.fit_stage(model, x, y, partial, "different", 7, config, 5)


def test_tiny_all_family_smoke_and_deployment(tmp_path, monkeypatch):
    x, teacher = fixture()
    config = plan()
    teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
    a, t = teacher.hidden(x)
    assert (a < 0).any() and (a > 0).any()
    stages = []
    actual_fit_stage = run.fit_stage
    actual_supports = run.projected_supports

    def check_fit(model, inputs, target, path, identity, *args):
        family = model.settings["family"]
        torch.testing.assert_close(target, teacher(x) if family == "sae" else t, rtol=0, atol=0)
        assert not target.requires_grad
        if family == "sae":
            assert model.output_head is None
        else:
            torch.testing.assert_close(model.variance[1], t.var(0, unbiased=False).mean())
            if identity["stage"] == "warm":
                torch.testing.assert_close(model.output_head.bias, t.mean(0))
        stages.append((family, identity["stage"]))
        return actual_fit_stage(model, inputs, target, path, identity, *args)

    def check_supports(model, frozen, inputs, preactivation, logits, *args):
        torch.testing.assert_close(preactivation, a)
        torch.testing.assert_close(logits, teacher.W2(t))
        return actual_supports(model, frozen, inputs, preactivation, logits, *args)

    monkeypatch.setattr(run, "fit_stage", check_fit)
    monkeypatch.setattr(run, "projected_supports", check_supports)
    for family in run.FAMILIES:
        run.train_family(tmp_path, family, 3043, teacher, x, x.flip(0), config, "fixture")
    assert stages == [(family, stage) for family in run.FAMILIES
                      for stage in (["warm", "refit"] if family == "tc" else ["warm", "refit", "refit"])]
    assert len(list(tmp_path.glob("*/c-*.json"))) == 4
    assert len(list(tmp_path.glob("*/tc.json"))) == 1
    dest = run.endpoint(tmp_path, "joint", 3043, 20)
    state = fit.load(dest)
    assert state["label"] == "JOINT_post" and state["prediction_target"] == "teacher_layer1_post_relu"
    enc = run.encoder(state, "cpu")
    z = enc(x)
    torch.testing.assert_close(z, torch.cat([enc(v) for v in x.split(7)]))
    assert (state["weight"][~state["certificate"]["support"]] == 0).all()
    model = fit.dictionary("joint", 3043, config, x, teacher.hidden(x)[1])
    model.load_state_dict(fit.load(dest.with_name("c-20-optimizer.pt"))["model"])
    model.encoder.calibrate(x[:32], config["batch"])
    mask = state["certificate"]["support"]
    before = fit.logits(state, teacher, z)
    for family, seed, percent in run.inventory(config):
        exported = fit.load(run.endpoint(tmp_path, family, seed, percent))
        codes = run.encoder(exported, "cpu")(x)
        if family == "tc":
            assert not exported["relu"]
            direct = codes @ exported["weight"].T + exported["bias"]
        else:
            reconstruction = codes @ exported["input_weight"].T + exported["input_bias"]
            direct = teacher.hidden(reconstruction)[1].double()
        torch.testing.assert_close(fit.hidden(exported, codes), direct, atol=2e-5, rtol=2e-5)
    with torch.no_grad():
        model.output_head.weight.fill_(200)
        model.output_head.bias.fill_(-200)
    changed = tmp_path / "changed.pt"
    fit.save(changed, fit.deploy(model, teacher, x, mask, config))
    after = fit.logits(fit.load(changed), teacher, z)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    torch.testing.assert_close(fit.logits(state, teacher, z), teacher.W2(fit.hidden(state, z).float()))
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, teacher_before[key], rtol=0, atol=0)


def test_plot_exports_and_paired_stats(tmp_path):
    config = plan()
    records = []
    for family, seed, percent in run.inventory(config):
        records.append(dict(family=family, seed=seed, percent=percent,
                            certified=percent, total=100, interpretability=.45,
                            accuracy=80., faithfulness=-.13))
    scores = dict(records=records, teacher_accuracy=98.)
    for key, name, label in report.METRICS:
        report.draw(scores, config, tmp_path, key, name, label)
    assert len(list(tmp_path.iterdir())) == 6
    assert "-0.1" in report.comparison({1: dict(faithfulness=-.1)}, {1: dict(faithfulness=0)})


def test_joint_loss_auxk_and_shared_encoder():
    x, teacher = fixture()
    t = teacher.hidden(x)[1]
    model = fit.dictionary("joint", 44, plan(), x, t)
    scores = model.encoder.scores(x)
    z = model.encoder.activate(scores, train_gate=True)
    terms, reconstructed, predicted = model.terms(None, x, t, z)
    vx, vt = (target.var(dim=0, unbiased=False).mean() for target in (x, t))
    squared = (reconstructed - x).square().mean() / vx + (predicted - t).square().mean() / vt
    torch.testing.assert_close(terms["main"], squared)
    norms = model.input_head.weight.square().sum(0) / (x.shape[1] * vx)
    norms += model.output_head.weight.square().sum(0) / (t.shape[1] * vt)
    torch.testing.assert_close(norms, torch.ones_like(norms))
    for key in ("lx", "ly"):
        grad, = torch.autograd.grad(terms[key], model.encoder.affine.weight, retain_graph=True)
        assert grad.abs().sum() > 0
    dead = torch.ones(scores.shape[1], dtype=torch.bool)
    values, indices = scores.relu().topk(2, dim=1)
    code = torch.zeros_like(scores).scatter_(1, indices, values)
    expected_aux = ((code @ model.input_head.weight.T - (x - reconstructed)).square().mean() / vx
                    + (code @ model.output_head.weight.T - (t - predicted)).square().mean() / vt)
    torch.testing.assert_close(model.residual_loss(x, t, reconstructed, predicted, scores, dead), expected_aux)


@pytest.mark.parametrize(("name", "error"), [
    ("warm.pt", "Checkpoint"), ("supports.pt", "Support"),
    ("c-0-optimizer.pt", "Checkpoint"), ("c-0.json", "Endpoint audit"),
    ("c-0.pt", "Changed deployment"),
])
def test_reject_artifacts_from_wrong_target(tmp_path, name, error):
    x, teacher = fixture()
    config = plan() | {"percentages": [0]}
    args = (tmp_path, "joint", 3043, teacher, x, x.flip(0), config, "fixture")
    run.train_family(*args)
    folder = tmp_path / "joint-3043"
    path = folder / name
    if path.suffix == ".json":
        save_json(path, read_json(path) | {"prediction_target": "teacher_logits"})
    else:
        artifact = fit.load(path)
        artifact["identity"]["prediction_target"] = "teacher_logits"
        fit.save(path, artifact)
        if "optimizer" in name:
            (folder / "c-0.json").unlink()
    with pytest.raises(ValueError, match=error):
        run.train_family(*args)


def test_reject_historical_test_lock_before_split_access(tmp_path, monkeypatch):
    config = plan()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    lock = run.lock_identity(tmp_path, config)
    lock["targets"] = lock["targets"] | {"joint": {"label": "JOINT_logits", "prediction_target": "teacher_logits"}}
    save_json(tmp_path / "test-lock.json", lock)
    monkeypatch.setattr(run, "checked_split", lambda *args: pytest.fail("Opened TEST"))
    with pytest.raises(ValueError, match="TEST lock identity"):
        run.evaluate(tmp_path, config, None, None, None, None, None)
