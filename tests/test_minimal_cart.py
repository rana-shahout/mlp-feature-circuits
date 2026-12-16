"""Independent synthetic checks for minimal-teachers-cart-v1."""
import numpy as np
import pytest
import torch

from src.framework.direction1.dictionary.gates import Encoder

from src.framework.direction1 import minimal_cart as study


def test_two_independent_grids():
    observed = list(study.budgets())
    expected = [("depth", d) for d in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, None)]
    expected += [("leaves", 2**k) for k in range(1, 13)] + [("leaves", None)]
    assert len(observed) == len(expected)
    assert set(observed) == set(expected)


@pytest.mark.parametrize("axis,limit", [("depth", 1), ("leaves", 2), ("depth", None), ("leaves", None)])
def test_single_shared_split_and_logit_means(axis, limit):
    # Every argmax is class zero. Probability targets would erase the dominant
    # common shift. Independent trees would split the second output differently.
    z = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 64, axis=0).astype("f")
    logits = np.stack([10 + 20*z[:, 0], -4 + 2*z[:, 1]], axis=1)
    tree = study.fit_tree(z, logits, axis, limit, 43)
    assert tree.max_depth == (limit if axis == "depth" else None)
    assert tree.max_leaf_nodes == (limit if axis == "leaves" else None)
    assert tree.tree_.feature[0] == 0
    expected = logits.copy()
    if limit is not None:
        expected[:, 1] = -3
    np.testing.assert_allclose(tree.predict(z), expected)


def test_classification_units_and_fit_coordinate_centering():
    fit = np.array([[9., -7], [11, -3]])  # variances 1, 4
    t = np.array([[3., 1], [3, 1], [0, 2], [1, 3]])
    p = t.copy()
    p[0] = [1, 3]
    p[1] += 1
    y = np.array([0, 1, 1, 1])
    r = study.metrics(p, t, y, fit, np.array([1, 0]))
    assert r["teacher_score"] == pytest.approx(.75)
    assert r["accuracy"] == pytest.approx(.5)
    assert r["drop"] == pytest.approx(.25)
    assert r["agreement"] == pytest.approx(.75)
    assert r["rmse"] == pytest.approx((10/8)**.5)
    assert r["nmse"] == pytest.approx(10/20)
    assert not r["behavioral"] and not r["strict"]


@pytest.mark.parametrize("errors,other_errors,offset,behavior,strict", [
    (1, 1, 0, True, True), (2, 0, 0, False, False),
    (1, 2, 0, False, False), (0, 0, 2, True, False),
])
def test_conjunctive_classification(errors, other_errors, offset, behavior, strict):
    y = np.zeros(200, dtype=int)
    y[:other_errors] = 1
    t = np.tile([.01, 0.], (200, 1))
    p = t.copy()
    p[:errors+other_errors] = [0, .01]
    r = study.metrics(p + offset, t, y, np.array([[-1., 1], [1, -1]]), y[:2])
    assert bool(r["behavioral"]) is behavior
    assert bool(r["strict"]) is strict


def test_regression_full_vector_and_signed_difference():
    t = np.array([[0., 2], [3, 4]])
    y = t + [1, 0]
    p = t + [1, 2]
    r = study.metrics(p, t, y, np.array([[0., 1], [0, 5]]), np.array([[0., 9], [6, 9]]))
    assert r["rmse"] == pytest.approx(2.5**.5)
    assert r["nmse"] == pytest.approx(5/4)
    assert r["teacher_score"] == pytest.approx(1/9)
    assert r["gt_nmse"] == pytest.approx(4/9)
    assert r["delta"] == pytest.approx(3/9)
    assert not r["regression"]


@pytest.mark.parametrize("scale,expected", [(1., False), (4., True)])
def test_regression_at_teacher_boundary(scale, expected):
    y = np.zeros((2, 1))
    fit = np.array([[-1.], [1.]])
    r = study.metrics(y + .1, y, y, fit, fit*scale)
    assert r["nmse"] == pytest.approx(.01)
    assert bool(r["regression"]) is expected


@pytest.mark.parametrize("method,reg", [("joint", False), ("joint_logits", False),
                                        ("tc", False), ("joint_logits", True), ("tc", True)])
def test_detached_dictionary_target(method, reg):
    y = torch.tensor([[1., 2.], [-4., -3.]], requires_grad=True)
    out = study.targets(method, y, reg)
    assert not out.requires_grad
    if method == "joint":
        # Offsets of -5 disappear only for probability supervision.
        prob = 1 / (1 + np.e)
        torch.testing.assert_close(out, torch.tensor([[prob, 1-prob]]*2, dtype=torch.float32))
    else:
        torch.testing.assert_close(out, y.detach())


@torch.no_grad()
def test_lazy_gated_queries_and_reuse():
    encoder = Encoder(2, 3, "batchtopk", 1, torch.tensor([2., -1.]), .1).eval()
    encoder.affine.weight.copy_(torch.tensor([[0., 0.], [1., 0.], [0., 0.]]))
    encoder.affine.bias.copy_(torch.tensor([0., 1., 10.]))
    encoder.cutoff.fill_(2.)
    x = torch.stack([torch.arange(2., 10.), torch.zeros(8)], 1)
    # Equality at cutoff maps to zero. The largest feature is constant.
    feature = np.array([0., 0., 3., 4., 5., 6., 7., 8.])
    z = np.stack([np.zeros(8), feature, np.full(8, 10.)], 1)
    y = np.stack([feature, -feature], 1)
    tree = study.fit_tree(np.repeat(z, 64, axis=0), np.repeat(y, 64, axis=0), "depth", None, 21)
    pred, decisions, distinct = study.lazy(tree, x, encoder)
    np.testing.assert_allclose(pred, y)
    np.testing.assert_array_equal(decisions, np.diff(tree.decision_path(z).indptr) - 1)
    assert np.max(decisions) >= 3
    np.testing.assert_array_equal(distinct, np.ones(8))


def test_reliability_cannot_pool_across_budgets():
    rows = []
    for sweep, budget in study.budgets():
        for replica in range(5):
            n = {1: 3, 2: 4, 3: 2, None: 5}.get(budget, 0)
            rows.append(dict(task="mnist", method="raw", sweep=sweep, budget=budget,
                             replica=replica, behavioral=replica < n,
                             strict=replica < min(n, 3), regression=False, route="cart"))
    result = study.locks(rows[::-1])
    by_key = {(r["sweep"], r["criterion"], r["required"]): r["budget"] for r in result}
    for axis in ("depth", "leaves"):
        assert by_key[axis, "behavioral", 4] == 2
        assert by_key[axis, "behavioral", 5] == "unrestricted"
        for required in (4, 5):
            assert by_key[axis, "strict", required] == "UNMET"
    with pytest.raises(ValueError, match="Duplicate"):
        study.locks(rows + rows[:1])
    with pytest.raises(ValueError, match="Incomplete"):
        study.locks(rows[1:])


def test_cpu_shard_targets_and_replay(monkeypatch, tmp_path):
    import pickle
    from src.framework.direction1.minimal_cart import worker as w

    teacher = torch.nn.Linear(3, 2).eval().requires_grad_(False)
    teacher.weight.copy_(torch.tensor([[1., 2., 0.], [-2., 0., 1.]]))
    teacher.bias.copy_(torch.tensor([4., -1.]))
    before = {k: t.clone() for k, t in teacher.state_dict().items()}
    g = torch.Generator().manual_seed(124)
    data = {role: torch.randn(n, 3, generator=g) for role, n in
            (("FIT", 256), ("SELECT", 128), ("STUDENT_VAL", 256))}
    roles = []

    def split(meta, task, role, device="cpu"):
        roles.append(role)
        x = data[role]
        return x, torch.ones(len(x), dtype=torch.long), None

    fit = w.fit
    seen = []

    def spy(settings, prov, rules, net, fx, fy, sx, sy, path):
        seen.append(prov["method"])
        assert net is teacher
        for inputs, actual, role in [(fx, fy, "FIT"), (sx, sy, "SELECT")]:
            torch.testing.assert_close(inputs, data[role])
            a, b, c = inputs.T
            logits = torch.stack((a + 2*b + 4, c - 2*a - 1), 1)
            expected = logits.softmax(1) if seen[-1] == "joint" else logits
            torch.testing.assert_close(actual, expected)
            assert not actual.requires_grad
        return fit(settings, prov, rules, net, fx, fy, sx, sy, path)

    monkeypatch.setattr(w, "split", split)
    monkeypatch.setattr(w, "restore", lambda *args: teacher)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(w, "fit", spy)
    monkeypatch.setattr(w, "methods", lambda task: ["tc", "joint", "joint_logits"])
    monkeypatch.setattr(w, "budgets", lambda: [("depth", 2)])
    recipe = dict(boolean=[16, 4, 64, 4], lr=.001, calibration="fit_global_quantile_v1", ridge=.001)
    meta = dict(audit_recipe=recipe, cohorts={"mnist": dict(qualified=True)})
    rec = dict(sha256="fixture", identity=dict(seed=123), macs=6, params=8)
    args = tmp_path, "mnist", 0, meta, rec
    w.train(*args)
    assert roles == ["FIT", "SELECT"]
    assert seen == ["tc", "joint", "joint_logits"]
    w.cart(*args, "joint")
    assert roles[2:] == ["FIT", "STUDENT_VAL"]
    encoder = w.load_encoder(tmp_path/"joint-encoder.pt")
    assert not any(p.requires_grad for p in encoder.parameters())
    for k, t in teacher.state_dict().items():
        assert torch.equal(t, before[k])
    rows = w.read_json(tmp_path/"joint-rows.json")
    assert {r["route"] for r in rows} == {"cart", "native", "ridge", "reconstruction"}
    row, = [r for r in rows if r["route"] == "cart"]
    model = pickle.loads(w.checked(row["model"]).read_bytes())
    # Even probability-trained JOINT must regress both unshifted logits.
    np.testing.assert_allclose(model.tree_.value[0, :, 0],
                               teacher(data["FIT"]).double().mean(0).numpy(), atol=1e-6)
    pred = model.predict(study.encode(data["STUDENT_VAL"], encoder))
    error = pred - teacher(data["STUDENT_VAL"]).numpy()
    assert row["rmse"] == pytest.approx(np.sqrt(np.mean(error**2)))
