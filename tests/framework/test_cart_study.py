import numpy as np
import pytest

from src.framework.direction1.cart.core import fit, grids, leaf_paths, measure, refine
from src.framework.direction1.cart.report import cells, ordered


def test_cart_path_metrics_and_logits():
    x = np.arange(16, dtype=np.float32).reshape(-1, 1)
    y = np.column_stack([x[:, 0], -x[:, 0]])
    labels = y.argmax(axis=1)
    model = fit(x, y, {"max_depth": 3}, 12, 1)
    path = leaf_paths(model)
    leaf = model.apply(x)
    np.testing.assert_array_equal(model.predict(x), model.tree_.value[leaf, :, 0])
    np.testing.assert_array_equal(path[0][leaf], np.diff(model.decision_path(x).indptr) - 1)
    assert model.get_depth() == 3 and path[2] == 1
    row = measure(model, x, y, labels, 1, {"selective": True, "input": 1}, path)
    assert row["path_max"] == 3 and row["distinct_mean"] == 1 and row["repeat_mean"] == 2
    assert row["dynamic_macs_mean"] == 1


def test_budgets_and_refinement():
    plan = dict(leaf_budgets=[2, 16, None], depth_budgets=[2, None],
                secondary_budgets=[], secondary=[], refinement_ratio=1.4, refinement_cap=4)
    rows = list(grids(plan, 10))
    assert ("leaf", 16, {"max_leaf_nodes": 16}) not in rows
    assert ("depth", 2, {"max_depth": 2}) in rows
    assert refine([[dict(study="leaf", budget=2, leaves=2, nodes=3),
                    dict(study="leaf", budget=16, leaves=16, nodes=31)]], plan) == [6]


def test_aggregation_and_plot_deduplication():
    entry = {"group": "a", "settings": {"seed": 1}, "id": "one"}
    with pytest.raises(ValueError, match="Duplicate seed"):
        cells([entry, entry], {"one": [{"key": "fit"}]})
    curves = [dict(study="leaf", budget=i, seed_nodes=nodes)
              for i, nodes in [(2, [3, 3]), (3, [5, 3]), (4, [5, 3]), (5, [5, 5])]]
    assert [row["budget"] for row in ordered(curves, "leaf")] == [2, 3, 5]


def test_development_serializes_artifacts_and_resumes(tmp_path, monkeypatch):
    from src.framework.direction1.cart import campaign

    x = np.arange(16, dtype=np.float32).reshape(-1, 1)
    y = np.column_stack([x[:, 0], -x[:, 0]])
    labels = y.argmax(axis=1)

    def load(raw, manifest, entry, directory):
        return {"fit": (x, y, labels), "select": (x, y, labels)}, {
            "input": 1, "full_macs": 1, "selective": True}

    monkeypatch.setattr(campaign, "banks", load)
    entry = dict(id="fixture", primary=True)
    plan = dict(leaf_budgets=[2, None], depth_budgets=[1, None], tree_seed=7,
                secondary_budgets=[], secondary=[])
    campaign.fit_candidate(tmp_path, {}, plan, entry, "primary")
    rows = campaign.fit_rows(tmp_path, entry)
    assert len(rows) == 5
    assert len(list(tmp_path.glob("trees/*/*.joblib"))) == 4
    campaign.fit_candidate(tmp_path, {}, plan, entry, "primary")
    assert campaign.fit_rows(tmp_path, entry) == rows
