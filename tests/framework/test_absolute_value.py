from pathlib import Path

import pytest
import torch
import yaml

from src.framework.absolute_value.core import exact_teacher, generate, observe, oracle, orthogonal, rotated_teacher, teacher
from src.framework.absolute_value.metrics import feature_quality, interference, regression, support_counts, variance
from src.framework.absolute_value.run import dataset, dictionary_metrics, dictionary_trial, load_data
from src.framework.direction2.local import Deployment, compose
from src.framework.fitting import capture, fit_tree, train_teacher
from src.framework.methods import Affine, Dictionary, compile_native


def test_deterministic_signed_sparse_data_and_repetitions():
    truth = generate(12000, 64, .95, 31)
    torch.testing.assert_close(truth.signed, generate(12000, 64, .95, 31).signed, atol=0, rtol=0)
    assert not torch.equal(truth.signed, generate(12000, 64, .95, 32).signed)
    assert truth.signed.min() > -1 and truth.signed.max() < 1
    assert truth.positive.any() and truth.negative.any()
    assert float(truth.signed.eq(0).float().mean()) == pytest.approx(.95, abs=.002)
    assert truth.signed.ne(0).float().mean(0).min() > .035
    assert (~truth.signed.ne(0).any(1)).sum() > 1
    torch.testing.assert_close(observe(truth).y, truth.positive + truth.negative)


def test_exact_and_oracle_controls():
    q = orthogonal(64, 19)
    truth = generate(100, 64, .9, 15)
    standard, mixed = observe(truth), observe(truth, q)
    exact = exact_teacher(64)
    torch.testing.assert_close(q.T @ q, torch.eye(64), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(exact(standard.x), standard.y, atol=0, rtol=0)
    torch.testing.assert_close(rotated_teacher(exact, q)(mixed.x), standard.y, atol=1e-6, rtol=1e-6)
    for data, rotation in ((standard, None), (mixed, q)):
        control = oracle(data.x, rotation)
        torch.testing.assert_close(control["reconstruction"], data.x, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(control["output"], standard.y, atol=1e-6, rtol=1e-6)
    assert interference(exact)["pair_interaction_mse"] == 0


def test_trained_model_is_frozen_and_rotation_equivalent():
    fit = observe(generate(160, 6, .7, 4))
    select = observe(generate(45, 6, .7, 5))
    model = teacher(6, 12, 123)
    initial = model.W1.weight.detach().clone()
    train_teacher(model, (fit.x, fit.y), (select.x, select.y), 65, 32, .01, 321, regression=True)
    assert not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not torch.equal(model.W1.weight, initial)
    q = orthogonal(6, 22)
    torch.testing.assert_close(rotated_teacher(model, q)(select.x @ q.T), model(select.x))
    x = select.x.clone().requires_grad_(True)
    model(x).sum().backward()
    assert x.grad is not None and all(p.grad is None for p in model.parameters())


def test_vector_metrics_use_within_coordinate_fit_variance():
    fit = torch.tensor([[0., 40.], [2., 44.]])
    truth = torch.tensor([[0., 2.], [3., 0.]])
    scores = regression(truth + 1, truth, variance(fit), truth, support_counts(fit))
    assert scores["mse"] == scores["mae"] == scores["active_mse"] == 1
    assert scores["inactive_output_magnitude"] == 1
    assert scores["nmse"] == pytest.approx(.4)
    assert scores["per_coordinate_mse"] == [1, 1]
    assert scores["by_coactivation"][1]["rows"] == scores["rare_support_rows"] == 2


def test_fit_matching_and_held_out_quality():
    fit = generate(512, 4, .5, 21)
    select = generate(256, 4, .5, 22)
    scores = feature_quality(oracle(fit.signed)["computational"], oracle(select.signed)["computational"],
                             fit, select, [.9])
    assert scores["computational"]["one_to_one_recovered"]["0.9"] == 1
    assert scores["signed"]["probe"]["nmse"] < .001
    assert scores["polysemanticity"]["0.9"] == [1] * 8


def test_regression_direction_operators():
    model = exact_teacher(4)
    x = generate(256, 4, .5, 1).signed
    bank, readout = model.operators()
    pairs = capture(model, x, len(x))
    tree = fit_tree(pairs, None, 3, 1)
    assert tree(x).shape == x.shape
    identity = Affine(torch.eye(4), torch.zeros(4))
    hidden_identity = Affine(torch.eye(8), torch.zeros(8))
    source = Dictionary(identity, torch.zeros(4), identity, None, rectify=False)
    target = Dictionary(hidden_identity, torch.zeros(8), hidden_identity, None)
    torch.testing.assert_close(compile_native(source, target, bank, readout)(x), x.abs())
    signed_decoder = torch.cat((torch.eye(4), -torch.eye(4)), dim=1)
    local = Deployment(dict(encoder=lambda data: oracle(data)["computational"],
                            C=bank.up.weight @ signed_decoder, bias=bank.up.bias), sparse=True)
    torch.testing.assert_close(compose(model, x, first=local), x.abs())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_regression_dictionary_and_deployment(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = yaml.safe_load(Path("configs/framework/absolute-value-v1.yaml").read_text())
    config.update(dimension=4, splits=dict(fit=dict(rows=96, seed=1), select=dict(rows=48, seed=2),
                                        test=dict(rows=32, seed=3)))
    folder = tmp_path / "data"
    dataset(folder, config, .75, orthogonal(4, 13))
    # Remove access before training. The learner receives only observed tensors
    # and frozen teacher outputs, and does not need any evaluation files.
    for path in folder.glob("*evaluation-only*"):
        path.rename(path.with_suffix(".hidden"))
    fx, _ = load_data(folder, "fit", "mixed", device)
    sx, sy = load_data(folder, "select", "mixed", device)
    model = rotated_teacher(exact_teacher(4), orthogonal(4, 13)).to(device)
    bank = fx, model(fx), sx, model(sx)
    plan = config["pilot"]
    plan["passes"] = 2
    plan["absolute_value"].update(batch=32, evaluate=1)
    plan["training"].update(calibration_rows=96, diagnostic_rows=48)
    for family in plan["families"]:
        result, selected, dead = dictionary_trial(tmp_path / family, plan, model, bank, {}, family, 8, 2, 1)
        assert result.encoder(sx).shape == (48, 8)
        assert selected["select"]["main"] >= 0 and 0 <= dead <= 8
        fit_truth, select_truth = generate(96, 4, .75, 1), generate(48, 4, .75, 2)
        scores = dictionary_metrics(result, model, bank, sy, fit_truth.signed.abs(), (fit_truth, select_truth),
                                    support_counts(fit_truth.signed), [.9])
        assert scores["function_error"]["nmse"] >= 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_direction1_quality_only_uses_fit_and_select(tmp_path, device):
    from src.framework.absolute_value.quality import quality, train_standard
    from src.framework.absolute_value.quality_report import publish
    from src.framework.direction1.artifacts import read_json

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    config = yaml.safe_load(Path("configs/framework/absolute-value-direction1-v1.yaml").read_text())
    config.update(dimension=4, splits=dict(fit=dict(rows=96, seed=11), select=dict(rows=48, seed=12),
                                          test=dict(rows=32, seed=13)))
    config["teacher"].update(width=16, steps=6, batch_size=32, select_nmse_target=100)
    plan = config["pilot"]
    plan.update(widths=[8], budgets=[2], passes=2)
    plan["absolute_value"].update(batch=32, evaluate=1)
    plan["training"].update(calibration_rows=96, diagnostic_rows=48)
    train_standard(tmp_path, config, device)
    dataset_folder = tmp_path / "s-0.9"
    assert read_json(dataset_folder / "manifest.json")["splits"]["test"]["status"] == "reserved"
    assert not list(dataset_folder.glob("test-*"))
    for family in ("sae", "tc", "oa", "joint"):
        quality(tmp_path, config, device, family)
        trials = read_json(tmp_path / "quality" / family / "trials.json")
        assert len(trials) == 6
        row = trials[-1]
        assert (row["reconstruction"] is None) == (family == "tc")
        assert (row["direct_teacher"] is not None) == (family in {"tc", "joint"})
        assert (row["preserved_teacher"] is None) == (family == "tc")
        assert read_json(Path(row["artifact"]))["parity"]["rows"] == 7
    assert publish(tmp_path, tmp_path, config) == 4
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 2
