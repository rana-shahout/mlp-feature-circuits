"""Independent Phase 2.1 checks on synthetic T2 fixtures. No historical fits needed."""

from itertools import product
from math import log

import pytest
import torch

from src.framework.direction1.majority_validation import controls, report, train
from src.framework.direction1.minimal_teachers import learn


def test_paired_ground_truth_and_frozen_recipe(monkeypatch):
    # Minimal representatives with just two ones per winning triple.
    # The all-positive reduced vector can carry 18 ones but the smallest
    # positive T2 input carries only eight, well below flat majority.
    z = torch.tensor(list(product([0, 1], repeat=9)), dtype=torch.float32)
    x = torch.stack((z, torch.zeros_like(z), z), dim=-1).flatten(1)
    y = ((z.reshape(-1, 3, 3).sum(2) > 1).sum(1) > 1).long()
    assert x[y == 1].sum(1).min() == 8
    roles = []

    def split(meta, task, role, device):
        assert task == "majority-t2"
        roles.append(role)
        return x, y, torch.arange(len(y))

    monkeypatch.setattr(train, "split", split)
    for rep, features in (("raw", x), ("l1", z)):
        study = train.Matched(None, rep, {})
        for actual_x, actual_y in (study.train, study.tune, study.width):
            assert torch.equal(actual_x, features)
            assert torch.equal(actual_y, y)
            assert actual_y.ndim == 1 and actual_y.dtype == torch.long
        assert study.fit.__func__ is learn.Study.fit
        assert (study.reg, study.dim, study.depth, study.outputs) == (False, features.shape[1], 2, 2)
        assert (study.batch, study.epochs, study.patience, study.decay) == (2048, 50, 10, 0)
        assert study.cfg["strong_multiplier"] == 2 and study.cfg["refit_fraction"] == .5
        logits = torch.tensor([[0., log(3.)], [0., log(3.)]])
        assert learn.loss(logits, actual_y[[0, -1]]).item() == pytest.approx(-log(.25*.75)/2)
    assert roles == ["TRAIN", "TUNE", "WIDTH"] * 2


def test_all_scalar_gaps_and_ties():
    x, labels = controls.domain()
    model = controls.constructed()
    margins = []
    for row in x.tolist():
        a, b, c = [sum(row[i:i+3]) for i in (0, 3, 6)]
        positive = sorted([a, b, c])[1] >= 2
        s = (max(0, 68*a + 20*b + 16*c - 136) + max(0, 5*a - 15*b + 56*c - 56)
             - max(0, 37*a - 13*b + 16*c - 19) - max(0, -32*a - 17*b + 40*c - 31) - 10)
        margins.append(s if positive else -s)
    assert len(set(map(tuple, x.tolist()))) == 512
    assert min(margins) == 1
    assert controls.describe(model, x, labels)["margins"] == margins
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.zero_()
    with pytest.raises(ValueError):
        controls.describe(model, x, labels)


@pytest.mark.parametrize("rep", ("raw", "l1"))
def test_replay_exact_requires_domain_and_best_tune(monkeypatch, tmp_path, rep):
    # A constant classifier is perfect on this one validation input only.
    monkeypatch.setattr(train, "restore", lambda rec: lambda x: torch.tensor([[1., 0.]]).repeat(len(x), 1))
    monkeypatch.setattr(train, "_validation", lambda rep: (torch.zeros(1, 27 if rep == "raw" else 9),
                                                          torch.zeros(1, dtype=torch.long)))
    history = [dict(epoch=1, score=.7, loss=.01), dict(epoch=2, score=.8, loss=.4),
               dict(epoch=3, score=.8, loss=.2)]
    record = dict(identity=dict(seed=17, width=4, lr=.003), measurements={
        key: dict(score=.8) for key in ("train", "tune", "width")},
        history=history, epochs=3, best_epoch=3, converged=False, early_stop=False,
        path="", sha256="", job="mock", gpu="", seconds=0.)
    path = tmp_path / "trial.json"
    path.touch()
    row = train._row(record, rep, 5, 1, path)
    assert row["accuracy"] == 1 and row["exact"] == (rep == "raw")
    assert row["domain_accuracy"] == (.5 if rep == "l1" else None)
    assert row["route"] == "pruned" and row["steps"] == 3 * 245
    for wrong in (1, 2):
        with pytest.raises(ValueError, match="Checkpoint selection"):
            train._row(dict(record, best_epoch=wrong), rep, 5, 1, path)


def test_only_fresh_confirmations_count_at_the_same_width():
    def group(width, values, domain=1., route="scratch", stage="confirm"):
        return [dict(stage=stage, seed=i, route=route, width=width, rep="l1", accuracy=a,
                     domain_accuracy=domain) for i, a in enumerate(values)]
    rows = (group(4, [1]*3, stage="diagnostic") + group(5, [1]*5, route="pruned")
            + group(6, [1]*3 + [.98995]*2) + group(7, [.99]*4 + [.8])
            + group(8, [1]*5, 511/512) + group(9, [1]*4 + [.99]))
    data = report.groups(rows)
    assert report.minimum(data, "l1", "scratch", False) == "7 (4/5)"
    assert report.minimum(data, "l1", "scratch", True) == "9 (4/5)"
    assert report.minimum(data, "l1", "pruned", True) == "5 (5/5)"
    for malformed in (rows[:-1], rows[:-1]+[rows[-2]], rows[:-1]+[dict(rows[-1], seed=99)]):
        with pytest.raises(ValueError):
            report.groups(malformed)


def test_screen_brackets_separate_thresholds_without_student_val():
    from src.framework.direction1.majority_validation.worker import screen
    grid = {"raw": [8,16,24,32,40,43,48,64], "l1": [*range(1,14),16]}
    calls = set()

    def fit(rep, width):
        calls.add((rep, width))
        if rep == "raw":
            scores = [1, 1] if width >= 55 else ([.98, 1] if width >= 34 else [.9, .98])
            domain = None
        else:
            scores = [1, 1] if width >= 8 else [.91, .94]
            domain = 1 if width >= 11 else 511/512
        return [dict(width_accuracy=a, domain_accuracy=domain) for a in scores]

    decision = screen(dict(grid=grid), fit)
    assert {33,34,35,43,50,54,55,56} <= set(decision["raw"])
    assert {4,5,6,7,8,9,10,11,12,13,16} <= set(decision["l1"])
    for rep, widths in grid.items():
        assert decision[rep] == sorted(set(decision[rep]))
        assert all((rep, w) in calls for w in widths)


def test_stage_coverage_replay_and_locked_decisions(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import yaml
    from src.framework.direction1.majority_validation import worker

    plan = Path(__file__).parents[1] / "configs/framework/majority-training-validation.yaml"
    cfg = yaml.safe_load(plan.read_text())
    assert cfg["grid"] == {"raw": [8,16,24,32,40,43,48,64], "l1": [*range(1,14),16]}
    seeds = [cfg[k] for k in ("dev", "seeds", "positive_seeds", "diagnostic")]
    assert [len(s) for s in seeds] == [2, 5, 5, 3]
    assert len(set(sum(seeds, []))) == 15
    (tmp_path / "config.yaml").write_bytes(plan.read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps({"config_sha256": worker.digest(plan)}))

    def fake(raw, rep, seed, width, steps):
        return [dict(checkpoint=f"{rep}/{seed}/{width}/{n}", seed=seed, rep=rep, width=width-n,
                     accuracy=1., domain_accuracy=.5 if rep == "l1" else None, width_accuracy=.95)
                for n in range(steps + 1)]

    monkeypatch.setattr(worker, "checks", lambda *args: None)
    monkeypatch.setattr(train, "run", fake)
    monkeypatch.setattr(train, "replay", fake)
    rows = worker.execute(tmp_path, "pilot", 0, tmp_path)
    rows += worker.execute(tmp_path, "screen", 0, tmp_path)
    for i in range(5):
        rows += worker.execute(tmp_path, "confirm", i, tmp_path)
    path = tmp_path / "decisions.json"
    assert json.loads(path.read_text()) == {"raw": [43,50,63,64], "l1": [4,5,6,13,15,16]}
    assert len(set(r["checkpoint"] for r in rows)) == len(rows)
    assert len(rows) == (2 * (8 + 1 + 14 + 1) + 5 * 9 + 3 * 3 + 5 * (4 + 6 + 2*7))
    replay = worker.execute(tmp_path, "report", 0, tmp_path)
    assert sorted(rows, key=str) == sorted(replay, key=str)
    path.write_text("{}")
    with pytest.raises(ValueError, match="Selection changed"):
        worker.execute(tmp_path, "report", 0, tmp_path)
