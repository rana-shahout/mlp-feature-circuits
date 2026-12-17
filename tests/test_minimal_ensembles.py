"""Synthetic checks independent of the saved CART and ensemble artifacts."""
import numpy as np
import pytest

from src.framework.direction1.minimal_ensembles import worker as w


FAMILIES = ("rf", "extra", "separate")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("outputs", [2, 10, 27])
def test_total_cap_and_infeasible_cells(family, outputs):
    trees = outputs if family == "separate" else 4
    for cap in [4, 16, 64, 256, 1024]:
        count, leaves = w.allocation(family, cap, outputs)
        assert count == trees
        assert leaves * count <= cap < (leaves + 1) * count
        if cap < 2 * trees:
            z = np.arange(48, dtype="f").reshape(16, 3)
            y = np.tile(z[:, :1], (1, outputs))
            assert w.fit_model(family, cap, 41, z, y) is None


@pytest.mark.parametrize("family", FAMILIES)
def test_joint_vs_separate_regression_and_no_softmax(family):
    # All targets have class zero. A classifier or softmax fit erases the shift.
    z = np.repeat([[0], [1]], 128, axis=0).astype("f")
    y = np.column_stack((11 + 20*z[:, 0], -3 + 20*z[:, 0]))
    m = w.fit_model(family, 16, 77, z, y)
    np.testing.assert_allclose(m.predict(z), y)
    n = 2 if family == "separate" else 4
    assert len(m.estimators_) == n
    assert sum(t.get_n_leaves() for t in m.estimators_) == 2*n
    if family != "separate":
        assert m.bootstrap is (family == "rf")
        assert m.max_features == "sqrt"
    for t in m.estimators_:
        assert t.criterion == "squared_error"
        assert t.n_outputs_ == (1 if family == "separate" else 2)
        assert t.max_leaf_nodes == 16 // n
    d, u = w.path_counts(m, z)
    np.testing.assert_array_equal(d, np.full(len(z), n))
    np.testing.assert_array_equal(u, np.ones(len(z)))


@pytest.mark.parametrize("family", FAMILIES)
def test_paths_and_predictions_against_scalar_traversal(family):
    rng = np.random.default_rng(163)
    x = rng.normal(size=(800, 6)).astype("f")
    y = np.column_stack((x[:, 1]**2, x[:, 0]-4, x[:, 5]+2*x[:, 0]))
    model = w.fit_model(family, 64, 141, x, y)
    z = rng.normal(size=(75, 6)).astype("f")
    expected, comparisons, distinct = [], [], []
    for row in z:
        features, values = [], []
        for estimator in model.estimators_:
            tree = estimator.tree_
            i = 0
            while tree.children_left[i] != -1:
                f = tree.feature[i]
                features.append(f)
                i = tree.children_left[i] if row[f] <= tree.threshold[i] else tree.children_right[i]
            values.append(tree.value[i, :, 0])
        expected.append(np.concatenate(values) if family == "separate" else np.mean(values, axis=0))
        comparisons.append(len(features))
        distinct.append(len(set(features)))
    np.testing.assert_allclose(model.predict(z), expected)
    d, u = w.path_counts(model, z)
    np.testing.assert_array_equal(d, comparisons)
    np.testing.assert_array_equal(u, distinct)
    assert sum(t.get_n_leaves() for t in model.estimators_) <= 64
    repeat = w.fit_model(family, 64, 141, x, y)
    np.testing.assert_array_equal(repeat.predict(z), model.predict(z))


@pytest.mark.parametrize("family", FAMILIES)
def test_stumps_without_queries(family):
    x = np.ones((10, 3), dtype="f")
    m = w.fit_model(family, 16, 19, x, np.ones((10, 2)))
    d, u = w.path_counts(m, x)
    np.testing.assert_array_equal(d, np.zeros(10))
    np.testing.assert_array_equal(u, np.zeros(10))


def test_dense_measurement_charges_extraction_once_per_batch(tmp_path, monkeypatch):
    import hashlib

    calls = []
    x = (np.arange(2065, dtype="f") % 2)[:, None]

    def features(a):
        calls.append(len(a))
        return 1 - a

    def timer(fn):
        before = len(calls)
        fn()
        return 2 + len(calls) - before

    monkeypatch.setattr(w, "timed", timer)
    model = w.fit_model("extra", 16, 55, 1-x, np.column_stack([x, -x]))
    path = tmp_path / "model.pkl"
    row = w.measure(model, path, features, x, 1-x, 517)
    assert row["tree_bytes"] == path.stat().st_size
    assert row["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["total_bytes"] == path.stat().st_size + 517
    assert row["nodes"] == 12 and row["leaves"] == 8 and row["internal"] == 4
    assert row["decisions"] == 4 and row["distinct"] == 1
    assert row["full_us"] == 3 and row["cached_us"] == 2
    assert calls and set(calls) == {256}
