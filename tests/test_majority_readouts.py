"""Independent synthetic checks for the T2 readouts. No research data."""
import json
import pickle

import numpy as np
import pytest
import torch

from src.framework.direction1.majority_controls import controls, models


def sample():
    x = np.repeat([[0], [1]], 128, axis=0).astype("f")
    # Teacher reverses the true decision and varies a common-mode logit shift.
    y = np.eye(2)[x[:, 0].astype(int)]
    t = np.where(x == 0, [-5., -3.], [12., 8.])
    return x, y, t


@pytest.mark.parametrize("family,budget,count", [("depth", 1, 1), ("leaves", 2, 1),
                                                ("leaves", 0, 1), ("rf", 8, 4)])
@pytest.mark.parametrize("experiment", ["A", "B"])
def test_tree_joint_targets_and_path_reuse(family, budget, count, experiment):
    x, y, t = sample()
    expected = y if experiment == "A" else t
    pred, info = models.fit(family, budget, x, expected, x, expected, 11, experiment)
    np.testing.assert_array_equal(pred(x), expected)
    assert info["nodes"] == count * 3
    assert info["leaves"] == count * 2
    assert info["depth"] == 1
    assert info["decisions"] == count
    assert info["distinct"] == 1
    if count == 4:
        assert pred.model.bootstrap and pred.model.max_features == "sqrt"


@pytest.mark.parametrize("experiment", ["A", "B"])
@pytest.mark.parametrize("family", ["ridge", "logistic"])
def test_affine_tuning_and_intercept(family, experiment):
    x, y, t = sample()
    target = y if experiment == "A" else t
    pred, info = models.fit(family, 0, x, target, x, target, 11, experiment)
    np.testing.assert_array_equal(pred(x).argmax(1), target.argmax(1))
    assert info["converged"]
    assert [a["strength"] for a in json.loads(info["trace"])] == [1e-4, .01, 1, 100, 1e4]
    assert info["regularization"] == (1e-4 if family == "ridge" else 1e4)
    if family == "ridge":
        np.testing.assert_allclose(pred(x), target, atol=2e-5)
    assert info["params"] == (4 if family == "ridge" else 2)
    assert info["relu"] == 0


@pytest.mark.parametrize("d", [3, 9, 27])
def test_deep_both_constraints(d):
    for w in range(1, 65):
        allowed = [h for h in range(1, 65)
                   if d*h+h*h+2*h <= d*w+2*w
                   and (d+1)*h+(h+1)*h+(h+1)*2 <= (d+1)*w+(w+1)*2]
        assert models.deep_width(d, w) == max(allowed, default=0)


@pytest.mark.parametrize("family,w", [("mlp", 1), ("deep", 6), ("rescue", 6)])
@pytest.mark.parametrize("experiment", ["A", "B"])
def test_loss_inputs(monkeypatch, family, w, experiment):
    x, y, t = sample()
    x = np.tile(x, (1, 9))
    target = y if experiment == "A" else t
    if family == "rescue" and experiment == "B":
        with pytest.raises(ValueError):
            models.fit(family, w, x, target, x, target, 11, experiment)
        return

    class Captured(Exception):
        pass

    def check(self, pred, actual):
        assert pred.shape == (512, 2)
        if experiment == "A":
            assert actual.dtype == torch.long
            assert set(actual.tolist()) == {0, 1}
        else:
            assert set(map(tuple, actual.tolist())) == {(-5., -3.), (12., 8.)}
        raise Captured

    monkeypatch.setattr(torch.nn.CrossEntropyLoss if experiment == "A" else torch.nn.MSELoss,
                        "forward", check)
    with pytest.raises(Captured):
        models.fit(family, w, x, target, x, target, 11, experiment)


@pytest.mark.parametrize("family,w", [("mlp", 1), ("deep", 6)])
def test_mlp_actual_size_and_selection(family, w):
    x, y, _ = sample()
    pred, info = models.fit(family, w, x, y, x, y, 11, "A")
    layers = [m for m in pred.model if isinstance(m, torch.nn.Linear)]
    assert len(layers) == (2 if family == "mlp" else 3)
    assert info["params"] == sum(m.weight.numel()+m.bias.numel() for m in layers)
    assert info["macs"] == sum(m.weight.numel() for m in layers)
    assert info["relu"] == sum(m.out_features for m in layers[:-1])
    history = json.loads(info["trace"])
    assert len(history) == 2
    acc = (pred(x).argmax(1) == y.argmax(1)).mean()
    assert acc == max(c["accuracy"] for r in history for c in r["history"])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(pred))(x), pred(x))


def test_collisions_distinguish_teacher_from_truth():
    x = np.array([[1], [1], [0], [0]])
    truth = np.array([0, 0, 1, 1])
    t = np.array([[1, 0], [0, 1], [0, 2], [0, 4]])
    fit = np.array([[0, 2], [2, 2]])
    result = controls.collisions(x, truth, t, fit)
    assert result["accuracy_ceiling"] == 1
    assert result["agreement_ceiling"] == .75
    assert result["decision_conflicts"] == 1
    assert result["logit_conflicts"] == 2
    assert result["nmse_floor"] == .75
