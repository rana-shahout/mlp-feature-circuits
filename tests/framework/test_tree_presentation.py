import math
from statistics import stdev

import pytest

from src.framework.direction1.tree_readouts.presentation import AV, checked, display, features, summaries


def records():
    return [
        dict(
            replica=i,
            config="fixed",
            accuracy=0.8 + i * 0.01,
            mse=i**2,
            function_mse=4 * i**2,
            nmse_minus_fit=0.1,
            nodes=1,
            array_bytes=1024,
            complete_us_256="",
        )
        for i in range(5)
    ]


def test_replica_first_and_timing_independence():
    group = dict(validation=records(), test=records())
    out = summaries(group, False)
    assert out["rmse"] == (2, stdev(range(5)))
    assert out["rmse"][0] != math.sqrt(6)
    assert out["task"] == pytest.approx((82, stdev(range(5))))
    assert out["latency"] == (None, None)
    assert summaries(group, True)["task"] == (4, 2 * stdev(range(5)))


@pytest.mark.parametrize("column,value", [("replica", 2), ("config", "swapped")])
def test_reject_bad_group(column, value):
    rows = records()
    rows[0][column] = value
    with pytest.raises(ValueError):
        checked(rows, "mse")


def test_labels():
    assert features(AV) == ["raw", "sae", "tc", "oa", "joint_vector"]
    assert features("mnist")[-2:] == ["joint_probs", "joint_logits"]
    assert display(99.9996, True) == "99.9996"
    assert display(0) == "0"
