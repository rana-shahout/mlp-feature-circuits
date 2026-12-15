import math
from statistics import mean, stdev
import pytest
import torch
from src.framework.direction1.feature_distillation import core, presentation as view
from scripts.publish_figures import MLP, STUDIES


@pytest.mark.parametrize("classes", [2, 10])
def test_raw_logit_error(classes):
    values = []
    for i in range(1, 6):
        y = torch.arange(4 * classes).reshape(4, classes).double() * i
        x = y + torch.arange(classes) * i
        v = core.variance(y)
        scores = core.metrics(x, y, y.argmax(1), v)
        row = dict(space="logits", V=v, nmse=scores["nmse"])
        values.append(view.rmse(row, classes))
        assert values[-1] == pytest.approx((x - y).square().mean().sqrt().item())
    assert stdev(values) > 0
    assert mean(values) != pytest.approx(math.sqrt(mean(a * a for a in values)))
    assert (
        view.rmse(dict(space="probabilities", method="joint_probs", route="native", nmse=""), classes)
        is None
    )
    with pytest.raises(ValueError):
        view.rmse(dict(space="logits", V=0, nmse=1), classes)


def test_sparse_architecture_panels():
    records = {
        ("dnf", "x", "tc", route, ()): {} for route in ("suffix", "native", "student", "reconstruction")
    }
    for shape in ((4,), (64,), (16, 64), (64, 16), (4, 4)):
        records["dnf", "x", "tc", "student", shape] = {}

    def widths(k):
        return {w for m, w in view.points(records, "dnf", k, "x")}

    assert widths("one") == {(4,), (64,)}
    assert widths("unequal") == {(16, 64), (64, 16)}
    assert widths("two") == {(4, 4)}
    assert widths("linear") == {()}
    assert not view.points(records, "dnf", "one", "h1")
    assert len(STUDIES[MLP].captions) == 26
    assert "dnf-three-accuracy" not in STUDIES[MLP].captions


def test_derived_tables_keep_replica_and_checkpoint_identity(tmp_path):
    import json

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.yaml").write_text("shapes: {dnf: [64, 256, 2]}")
    (source / "choices.json").write_text("{}")
    seal = {"choices": view.sha(source / "choices.json")}
    (source / "seal.json").write_text(json.dumps(seal))
    common = dict(
        dataset="dnf",
        site="x",
        method="tc",
        split="test",
        route="student",
        shape="[]",
        space="logits",
        accuracy="0.875",
    )
    rows = [dict(common, replica=i, sha256=str(i), V=2 * i * i, nmse=1) for i in range(1, 6)]
    view.write(source / "metrics.csv", rows)
    view.write(source / "aggregates.csv", [dict(common, accuracy_sd=0)])
    (a,) = view.derive(source, tmp_path).values()
    assert a["rmse"] == 3 and a["rmse_sd"] == stdev(range(1, 6))
    assert a["accuracy"] == common["accuracy"]
    assert [r["sha256"] for r in view.read_csv(tmp_path / "metrics.csv")] == list("12345")
    (source / "choices.json").write_text("changed")
    with pytest.raises(ValueError, match="modified choices"):
        view.derive(source, tmp_path)
