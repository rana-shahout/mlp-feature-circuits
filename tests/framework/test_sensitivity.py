from pathlib import Path

import yaml

from src.framework.direction1.sensitivity import plan
from src.framework.direction1.sensitivity_report import cross_method, summarize


def test_sensitivity_plan_deduplicates_anchor_and_respects_controls():
    config = yaml.safe_load(Path("configs/framework/sensitivity/v1.yaml").read_text())
    rows = plan(config)
    assert len(rows) == 56
    for family in ("sae", "tc", "output_aware_sae", "joint"):
        group = [r for r in rows if r["params"]["family"] == family]
        anchor = next(r for r in group if {"axis": "A", "value": 16} in r["curves"])
        assert {"axis": "B", "value": 128} in anchor["curves"]
        assert next(r for r in group if {"axis": "A", "value": 128} in r["curves"])["params"]["k"] is None
    joint = [r["params"] for r in rows if r["params"]["family"] == "joint"]
    assert all(r["alpha"] + r["beta"] == 1 for r in joint)


def test_cross_method_ignores_test_and_summary_keeps_configurations_separate():
    rows = [dict(id=i, budget="64", params={"family": "sae"}, seed=seed, nodes=30,
                 task_accuracy=test, agreement=.5, nmse=.5, select_accuracy=dev, select_nmse=.5,
                 test_active=4., test_dead=0.)
            for i, dev, test in (("a", .9, .5), ("b", .8, .99)) for seed in (1, 2, 3)]
    assert cross_method(rows) == {"sae:64": "a"}
    assert [(r["id"], r["n"]) for r in summarize(rows)] == [("a", 3), ("b", 3)]
