import copy
import json

import numpy as np
import pytest
import torch

from src.framework.direction1.artifacts import digest
from src.framework.direction1.cart.batchtopk_report import aggregate
from src.framework.direction1.cart.batchtopk_sources import checked_encoder, verify_invariance
from src.framework.direction1.cart.batchtopk_study import cached_fit, measurements, points, positive_variance
from src.framework.direction1.cart.cache import cached_features
from src.framework.direction1.dictionary.gates import Encoder
from src.framework.direction1.training import save_torch


@pytest.mark.parametrize("dimension,outputs,regression", [(64, 2, False), (784, 10, False), (64, 64, True)])
def test_cart_batchtopk_prediction_and_reload(tmp_path, dimension, outputs, regression):
    random = np.random.default_rng(95)
    x = random.normal(size=(100, dimension)).astype(np.float32)
    targets = x[:, :outputs].copy()
    task = abs(targets) if regression else targets.argmax(1)
    scale = dict(teacher=positive_variance(targets))
    if regression:
        scale["task"] = positive_variance(task)
    encoder = Encoder(dimension, 24, "batchtopk", 8, torch.zeros(dimension), .1)
    encoder.cutoff.fill_(.14)
    verify_invariance(encoder, x)
    code = cached_features(tmp_path / "bank.npy", encoder, x, {"split": "fit", "preprocessing": "identity"})
    mean = targets.mean(0)
    row = measurements(None, code, targets, task, scale, mean)
    assert (row["depth"], row["nodes"], row["leaves"]) == (0, 1, 1)
    assert ("function_nmse" in row) == regression
    assert ("balanced_accuracy" in row) != regression
    entry = {"tree_seed": 31}
    source = {"banks": {"fit": {"synthetic": True}}, "scaler": scale}
    for study, opts, bounds in (("depth", {"max_depth": 3}, (3, 8)),
                                ("leaf", {"max_leaf_nodes": 7}, (6, 7))):
        tree, _, _ = cached_fit(tmp_path, entry, source, code, targets, study, opts)
        restored, _, _ = cached_fit(tmp_path, entry, source, code, targets, study, opts)
        result = measurements(restored, code, targets, task, scale, mean)
        assert restored.predict(code).shape == targets.shape
        np.testing.assert_array_equal(tree.predict(code), restored.predict(code))
        assert result["depth"] <= bounds[0] and result["leaves"] <= bounds[1]
        assert result["nodes"] == 2 * result["leaves"] - 1
        json.dumps(result, allow_nan=False)
        assert result["comparisons_mean"] >= result["distinct_mean"]


def test_checked_encoder_uses_frozen_best_state_and_cache_identity(tmp_path):
    encoder = Encoder(3, 6, "batchtopk", 2, torch.zeros(3), .1)
    encoder.cutoff.fill_(.1)
    export = tmp_path / "encoder.pt"
    checkpoint = tmp_path / "state.pt"
    state = {"encoder." + k: v.clone() for k, v in encoder.state_dict().items()}
    settings = dict(k=2, width=6, gate="batchtopk")
    provenance = dict(teacher="a", splits={"fit": "b"}, targets="c")
    save_torch(export, encoder.export())
    save_torch(checkpoint, dict(identity=dict(version=4, settings=settings, provenance=provenance),
                                best=state, current={k: torch.zeros_like(v) for k, v in state.items()},
                                finished=True, best_index=0))
    entry = dict(checkpoint=str(checkpoint), encoder=str(export), checkpoint_sha256=digest(checkpoint),
                 encoder_sha256=digest(export), settings=settings, checkpoint_provenance=provenance,
                 cutoff=float(encoder.cutoff), selected_index=0)
    model = checked_encoder(entry)
    for field in ("teacher", "splits", "targets"):
        invalid = copy.deepcopy(entry)
        invalid["checkpoint_provenance"][field] = "wrong"
        with pytest.raises(ValueError, match="identity"):
            checked_encoder(invalid)
    with pytest.raises(ValueError, match="checksum"):
        checked_encoder(entry | {"checkpoint_sha256": "wrong"})
    x = np.ones((20, 3), np.float32)
    path = tmp_path / "cache.npy"
    raw = dict(split="fit", preprocessing="raw", encoder_sha256=entry["encoder_sha256"])
    cached_features(path, model, x, raw)
    last = digest(path.with_suffix(".identity.json"))
    for label in ({"split": "validation"}, {"preprocessing": "centered"}, {"encoder_sha256": "new"}):
        cached_features(path, model, x, raw | label)
        assert digest(path.with_suffix(".identity.json")) != last
        last = digest(path.with_suffix(".identity.json"))
    model.cutoff.fill_(.2)
    cached_features(path, model, x, raw)
    assert digest(path.with_suffix(".identity.json")) != last
    first = digest(path)
    cached_features(path, model, x * 3, raw)
    assert digest(path) != first


def test_repeated_features_and_point_aggregation():
    from src.framework.direction1.cart.core import fit, leaf_paths

    x = np.arange(32, dtype=np.float32)[:, None]
    y = np.column_stack((x, x**2))
    tree = fit(x, y, {"max_depth": 4}, 0, 1)
    depth, unique, used = leaf_paths(tree)
    leaves = tree.apply(x)
    assert used == 1 and set(unique[leaves]) == {1} and max(depth[leaves]) == 4
    config = dict(leaf_budgets=[2, 3, None], depth_budgets=[1, None], secondary_budgets=[], secondary=[])
    assert len(points(config, len(x))) == 6
    rows = [dict(dataset="dnf", cohort="main", objective="tc", study="leaf", budget=k, min_samples_leaf=1,
                 split="test", replication=s, seed=s, width=512, k=64, nodes=k*2-1, nmse=.05)
            for k in (2, 3, 4) for s in range(5)]
    result = aggregate(rows)
    assert len(result) == 3 and all(r["nmse_sd"] == 0 and r["n"] == 5 for r in result)
    assert aggregate(rows[:4])[0]["seed_status"] == "incomplete"
    with pytest.raises(ValueError, match="independently"):
        aggregate([r | {"seed": 0} for r in rows[:5]])
