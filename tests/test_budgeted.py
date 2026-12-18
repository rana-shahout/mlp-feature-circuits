"""Independent CPU checks for the ground-truth encoder study."""
import itertools
import json

import numpy as np
import pytest
import torch

from src.framework.direction1.budgeted import train, diagnostics


def fixture():
    l1 = np.array(list(itertools.product(range(2), repeat=9)), dtype=np.float32)
    l2 = np.median(l1.reshape(-1, 3, 3), axis=-1)
    return np.repeat(l1, 3, axis=1), np.median(l2, axis=1).astype(np.int64), np.c_[l1, l2]


def test_unequal_class_scores_and_joint_normalization():
    x = torch.zeros((2, 27))
    y = torch.tensor([0, 1])
    scores = torch.tensor([[2., -1.], [3., 1.]])
    total, ce, mse = train.losses(x, y, scores, x + .25)
    expected = np.logaddexp(0, [-3., 2.]).mean() / np.log(2.)
    assert ce.item() == pytest.approx(expected)
    assert mse.item() == .25
    assert total.item() == pytest.approx((expected + .25) / 2)
    with pytest.raises(ValueError):
        train._inputs((x, scores), True, 'cpu')


def test_global_quota_and_frozen_gate_independence():
    model = train.Dictionary('Random', 4, 2)
    s = torch.tensor([[0., 3., 5., 4.], [2., 1., 2., -1.]])
    expected = torch.tensor([[0., 3., 5., 4.], [2., 0., 0., 0.]])
    torch.testing.assert_close(model.encoder.activate(s, train_gate=True), expected)
    model.encoder.cutoff.fill_(2)
    assert torch.equal(model.encoder.activate(s), s * (s > 2))
    assert torch.equal(model.encoder.activate(s[:1]), model.encoder.activate(s)[:1])


def test_selection_prioritizes_activity_then_loss():
    def row(ok, err, objective, epoch):
        return dict(eligible=ok, relative_error=err, objective=objective, epoch=epoch)
    bad = [row(False, .4, .01, 5), row(False, .2, .02, 10)]
    good = [row(True, 0., .5, 15), row(True, .09, .3, 20), row(True, .01, .3, 25)]
    assert min(bad, key=train.rank) == bad[1]
    assert min(good + bad, key=train.rank) == good[1]


@pytest.mark.parametrize('method', ['SAE', 'TC', 'JOINT', 'Random'])
def test_cpu_exports_and_observed_targets(tmp_path, method, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    x, y, _ = fixture()
    check = train.losses
    seen = []

    def inspect(a, labels, logits, rec):
        seen.append(1)
        assert (logits is None) == (method in ('SAE', 'Random'))
        assert (rec is None) == (method in ('TC', 'Random'))
        if logits is None:
            assert labels is None
        else:
            exact = a[:, ::3].reshape(-1, 3, 3).median(2).values.median(1).values
            assert torch.equal(labels, exact.long())
        return check(a, labels, logits, rec)

    monkeypatch.setattr(train, 'losses', inspect)
    data = (x, None if method in ('SAE', 'Random') else y)
    record = train.fit(tmp_path, method, 9, 7, 18, .003, 2, data, data)
    assert seen and record['eligible'] and not record['fallback']
    restored = json.loads(json.dumps(record, allow_nan=False))
    z, _, _ = train.load(restored, x)
    state = torch.load(record['checkpoint'], weights_only=True)['state']
    pre = (x - .5) @ state['encoder.affine.weight'].numpy().T + state['encoder.affine.bias'].numpy()
    expected = np.where(pre > record['threshold'], pre, 0.)
    # A one-ULP BLAS change can flip the observation at the fitted quantile.
    stable = np.abs(pre - record["threshold"]) > 1e-6
    np.testing.assert_allclose(z[stable], expected[stable], atol=1e-6)
    affine = torch.addmm(state["encoder.affine.bias"], torch.from_numpy(x) - .5,
                         state["encoder.affine.weight"].T)
    np.testing.assert_array_equal(z, (affine * (affine > record["threshold"])).numpy())
    with pytest.raises(ValueError):
        train.load(dict(restored, seed=123), x)


def test_threshold_ties_and_polarity():
    column = np.array([0, 0, 1, 1, 2, 3.])
    targets = np.array(list(itertools.product(range(2), repeat=6))).T
    cuts, flips = diagnostics._threshold(column, targets)
    correct = (((column[:, None] > cuts) ^ flips) == targets).sum(0)
    brute = np.max([(((column[:, None] > t) ^ flip) == targets).sum(0)
                    for t in [-1, 0, 1, 2, 3] for flip in [False, True]], axis=0)
    np.testing.assert_array_equal(correct, brute)


def test_coverage_uses_selection_and_unique_matching():
    v = np.array([[.99, .98], [.94, .5]])
    a = np.array([[.9, .89], [.99, 1.]])
    r = diagnostics._coverage(v, a, a, [1., 1.])
    assert r['feature'] == [0, 0]
    assert r['best'] == [.9, .89]
    assert r['matched_pairs'] == [[0, 1], [1, 0]]


def test_linear_positive_control_and_discrete_collision():
    x, y, oracle = fixture()
    for z, ceiling in [(oracle[:, 9:], 1.), (np.zeros((len(y), 3)), .5)]:
        r = diagnostics.evaluate((z,)*3, (y,)*3, (oracle,)*3, None, None, (x,)*3, True)
        assert r['ceiling'] == r['ridge'] == r['logistic'] == ceiling
        assert r['linear_ok']
        assert r['dead'] == int(ceiling < 1.)
        assert r['l2']['matched'] == ceiling
        json.dumps(r, allow_nan=False)
