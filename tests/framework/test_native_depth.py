
from src.framework.direction1.cart.core import fit
from src.framework.direction2.native_depth import curves, planned_stages, series
import numpy as np


def test_planned_stages_keep_earlier_success_and_diagnostics():
    pair = dict(failure="Later fit failed",
                stages=[dict(stage=1, accepted=True, dense={}, sparse={}),
                        dict(stage=2, accepted=False, dense={}, sparse={}),
                        dict(stage=3, accepted=False, dense={})])
    assert planned_stages(pair, False) == [1]
    assert planned_stages(pair, True) == [1, 2]


def test_depth_aggregation_and_plot_data(tmp_path):
    rows = []
    for stage in (0, 2, 3):
        for seed in range(2 if stage != 3 else 1):
            rows.append(dict(dataset="absolute-value", objective="sae", k=8, width=32,
                             stage=stage, arm="sparse" if stage else "ordinary",
                             requested_sparsity={0:0., 2:.05, 3:.1}[stage],
                             achieved_sparsity={0:0., 2:.049, 3:.098}[stage],
                             split="test", study="depth", budget=4, min_samples_leaf=1,
                             seed=61+seed, replication=seed, nmse=.1+seed*.01,
                             depth=3+seed, cohort=f"k8-stage{stage}", cumulative_updates=400*stage))
    pooled = list(series(rows))
    assert [r["stage"] for r in pooled] == [0, 2, 3]
    assert pooled[1]["n"] == 2 and pooled[1]["nmse_sd"] > 0
    assert pooled[2]["n"] == 1 and pooled[2]["depth_sd"] is None
    paths = curves(tmp_path, pooled, dict(depth_budgets=[4, None],
                   primary_k={"absolute-value": [8]}, supplementary_k={},
                   primary_sparsity_percent=[5, 10]), {"absolute-value": {}})
    assert len(paths) == 2
    assert "0.049" in (tmp_path / "absolute-value-k8-cart-depth-nmse.csv").read_text()
    assert "x_sd" in (tmp_path / "absolute-value-k8-cart-max-depth-nmse.csv").read_text()


def test_depth_fit_uses_complete_logits_without_hidden_caps():
    x = np.eye(10)
    teacher = np.stack([np.arange(10), np.arange(10)**2, -np.arange(10)], axis=1)
    model = fit(x, teacher, {"max_depth":4}, 11, teacher.var(axis=0).mean())
    assert model.n_outputs_ == 3
    assert model.predict(x).shape == teacher.shape
    assert model.get_depth() <= 4
    assert model.max_leaf_nodes is None and model.ccp_alpha == 0 and model.max_features is None
