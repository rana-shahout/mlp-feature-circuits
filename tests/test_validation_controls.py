"""Focused Phase 2.1 control checks, no external checkpoint dependency."""
import json
import torch
from src.framework.direction1.majority_validation.controls import constructed, describe, domain, load_model


def test_four_unit_formula_and_portable_export():
    x, y = domain()
    a, b, c = x.reshape(512, 3, 3).sum(2).T
    expected = ((68*a + 20*b + 16*c - 136).relu() + (5*a - 15*b + 56*c - 56).relu()
                - (37*a - 13*b + 16*c - 19).relu() - (-32*a - 17*b + 40*c - 31).relu() - 10)
    assert torch.equal((torch.stack([a,b,c]) >= 2).sum(0) >= 2, y)
    model = constructed()
    assert model[0].weight.shape == (4, 9)
    assert torch.equal(model(x).flatten(), expected)
    record = json.loads(json.dumps(describe(model, x, y)))
    assert record["correct"] == 512 and record["min_margin"] == 1
    assert torch.equal(load_model(record)(x).flatten(), expected)
