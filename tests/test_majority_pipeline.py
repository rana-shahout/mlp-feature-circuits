import numpy as np
import pytest
from src.framework.direction1.majority_controls import worker as w
from src.framework.direction1.majority_controls import report as r


def test_crossed_design():
    trials = [w.identity(i) for i in range(80)]
    assert len({(x["experiment"],x["rep"],x["seed"]) for x in trials}) == 80
    for item in trials:
        grid = list(w.grid(item["rep"],item["experiment"]))
        assert len(grid) == len(set(grid))
        assert [b for f,b in grid if f == "mlp"] == list(range(1,65))
        assert ("rescue",6) in grid if (item["rep"],item["experiment"]) == ("l1","A") else ("rescue",6) not in grid
        assert len([f for f,b in grid if f == "rf"]) == 10
    with pytest.raises(ValueError):
        w.identity(80)


def test_joint_pass_and_strict_control():
    row = dict(accuracy="1", rep="l1", domain_accuracy="0.99", agreement=".99", drop=".005", nmse=".01")
    assert r.passed(row,"99%") and not r.passed(row,"Exact")
    assert r.passed(row,"Strict")
    assert not r.passed(row | dict(nmse=""),"Strict")
    assert not r.passed(row | dict(drop=".00501"),"Behavioral")
    assert not r.passed(row | dict(agreement=".989"),"Behavioral")


def test_predictor_targets():
    z = np.eye(2,dtype="f")
    y = np.array([0,1])
    t = np.array([[5,7],[3,1]],dtype="f")
    a = w.evaluate(lambda x:x,"raw","A","mlp",z,y,t,t)
    b = w.evaluate(lambda x:t,"raw","B","mlp",z,y,t,t)
    assert a["accuracy"] == 1 and a["agreement"] == 0 and a["nmse"] is None
    assert b["accuracy"] == 0 and b["agreement"] == 1 and b["nmse"] == 0
