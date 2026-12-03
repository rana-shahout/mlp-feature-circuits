import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.framework.direction1.config import load_config
from src.framework.direction1.data import generate, labels
from src.framework.direction1.models import FAMILIES, FeatureLearner, make_teacher
from src.framework.direction1.training import freeze, predictions
from src.framework.direction1.trees import Replacement, costs, feature_settings, fit_tree, tree_settings


def settings():
    return load_config(Path("configs/framework/direction1-smoke.yaml"))


def test_signed_dnf_and_disjoint_splits():
    options = settings()["data"]
    clauses, splits = generate(options)
    terms = list(map(set, clauses))
    assert all(not a <= b for i, a in enumerate(terms) for j, b in enumerate(terms) if i != j)
    assert len({index for clause in clauses for index, _ in clause}) == options["relevant"]
    assert {value for term in clauses for _, value in term} == {0, 1}
    assert [len(rows) for rows in splits.values()] == options["sizes"]
    joined = np.concatenate(list(splits.values()))
    assert len(np.unique(joined, axis=0)) == len(joined)
    assert 0.1 < labels(joined, clauses).mean() < 0.9
    assert generate(options)[0] == clauses


def test_teacher_boundary_and_frozen_final_logits():
    teacher = freeze(make_teacher(6, 9))
    assert sum(isinstance(module, nn.Linear) for module in teacher.modules()) == 2
    x = torch.randn(5, 6)
    with torch.no_grad():
        teacher.W2.bias.fill_(-10)
    logits = predictions(teacher, x)
    torch.testing.assert_close(logits, teacher.W2(teacher.W1(x).relu()))
    assert logits.max() < 0
    assert not logits.requires_grad
    assert all(not parameter.requires_grad for parameter in teacher.parameters())


@pytest.mark.parametrize("family", FAMILIES)
def test_training_only_heads_and_encoder_gradients(family, monkeypatch):
    torch.manual_seed(50)
    teacher = freeze(make_teacher(5, 7))
    x = torch.rand(40, 5)
    target = predictions(teacher, x)
    teacher_state = {name: value.clone() for name, value in teacher.state_dict().items()}
    learner = FeatureLearner(5, 8, 2, x.mean(0), family)
    rec, out = learner.losses(teacher, x, target, 1., 1.)
    weight = learner.encoder.affine.weight
    if family != "tc":
        assert torch.autograd.grad(rec, weight, retain_graph=True)[0].abs().sum() > 0
    if family != "sae":
        assert torch.autograd.grad(out, weight, retain_graph=True)[0].abs().sum() > 0
    if family == "joint":
        assert learner.prediction is not learner.reconstruction
        assert torch.autograd.grad(out, learner.reconstruction.weight, allow_unused=True, retain_graph=True)[0] is None
    (rec+out).backward()
    assert all(parameter.grad is None for parameter in teacher.parameters())
    for name, tensor in teacher.state_dict().items():
        torch.testing.assert_close(tensor, teacher_state[name], rtol=0, atol=0)
    encoder = freeze(learner.encoder)
    z = predictions(encoder, x)
    assert (z.count_nonzero(dim=1) <= 2).all()
    params = dict(max_depth=2, max_leaf_nodes=3, min_samples_leaf=2, pruning_quantile=None)
    tree, _ = fit_tree(params, z.numpy(), target.numpy(), 12)
    program = Replacement(encoder, tree)
    monkeypatch.setattr(teacher, "forward", lambda _: pytest.fail("teacher called"))
    for head in (learner.reconstruction, learner.prediction):
        if head is not None:
            monkeypatch.setattr(head, "forward", lambda _: pytest.fail("training decoder called"))
    np.testing.assert_allclose(program.predict(x.numpy()), tree.predict(z.numpy()))
    inventory = costs(teacher, program, x.numpy())
    assert inventory["nodes"] == 2 * inventory["leaves"] - 1
    assert inventory["macs"] == 5 * 8
    assert inventory["depth"] <= 2
    assert inventory["leaves"] <= 3


def test_analytic_tree_cost_and_configured_search():
    teacher = freeze(make_teacher(2, 3))
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], dtype=np.float32)
    y = np.column_stack((x[:, 0], -x[:, 0]))
    tree, _ = fit_tree(dict(max_depth=1, max_leaf_nodes=2, min_samples_leaf=1,
                            pruning_quantile=None), x, y, 42)
    raw = costs(teacher, Replacement(None, tree), x)
    assert raw["nodes"] == 3 and raw["avg_comparisons"] == raw["worst_comparisons"] == 1
    assert raw["macs"] == 0 and costs(teacher, None, x)["macs"] == 12
    config = settings()
    assert config["campaign"] == "direction1_final_logits"
    search = config["search"]
    assert [(f["width"], f["k"]) for f in feature_settings(search, "sae")] == [(8, 2), (16, None)]
    assert len(list(tree_settings(search, 2))) == 2
    assert "test" not in inspect.signature(fit_tree).parameters


def test_stage_resume_and_counts(tmp_path, monkeypatch):
    from src.framework.direction1 import evaluation, run

    monkeypatch.setenv("MLP_RUNS", str(tmp_path))
    monkeypatch.setenv("SLURM_JOB_ID", "cpu-fixture")
    monkeypatch.setattr(run, "cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "CPU fixture")
    path = Path("configs/framework/direction1-smoke.yaml")
    raw = run.init(path, "fixture", publish=False)
    config = run.config_for(raw)
    teacher = run.teacher_stage(raw, config)
    assert teacher["status"] == "ready"
    assert teacher["fit_rows"] == 512
    original = run.digest(raw / "teacher.pt")
    assert run.teacher_stage(raw, config)["checkpoint_hash"] == original
    for family in ("raw", *FAMILIES):
        run.search_group(raw, config, family)
    assert not (raw / "selection_lock.json").exists()
    sae = run.read_json(raw / "sae" / "complete.json")
    assert all(row["feature_fit_rows"] == row["tree_fit_rows"] == 512 for row in sae["exploration"])
    evaluation.evaluate(raw, config)
    assert run.read_json(raw / "evaluation.json")["test_rows"] == 128
    assert run.digest(raw / "teacher.pt") == original


def test_digits_splits_and_ten_logit_feature_heads():
    from src.framework.direction1.data import digits_splits

    config = load_config(Path("configs/framework/direction1-digits.yaml"))
    splits = digits_splits(config["data"])
    assert [len(x) for x, _, _ in splits.values()] == [1257, 270, 270]
    assert len(set(np.concatenate([ids for _, _, ids in splits.values()]))) == 1797
    for x, y, _ in splits.values():
        assert set(y) == set(range(10))
        assert x.min() >= 0 and x.max() <= 1
    x = torch.from_numpy(splits["fit"][0][:8])
    teacher = freeze(make_teacher(64, 256, 10))
    y = teacher(x)
    for family in FAMILIES:
        model = FeatureLearner(64, 32, 4, x.mean(0), family, 10)
        assert all(loss.isfinite() for loss in model.losses(teacher, x, y, 1., 1.))
    assert y.shape == (8, 10)


def test_presentation_groups_seeds_and_selects_without_test():
    from src.framework.direction1.analysis import aggregate, frontiers

    tree = {"max_depth": 3, "pruning_quantile": None}
    feature = {"width": 32, "k": 8, "seed": 1}
    base = {"family": "tc", "tree": tree, "feature": feature}
    candidates = [base | {"artifact": "a"}, base | {"artifact": "b", "feature": feature | {"seed": 2}},
                  base | {"artifact": "c", "tree": tree | {"max_depth": 4}}]
    metric = {"nodes": 7, "select_nmse": 0.2, "latency_us_1": 25}
    metrics = {"a": metric | {"test_nmse": 0.3}, "b": metric | {"test_nmse": 0.5},
               "c": metric | {"test_nmse": 0.01, "select_nmse": 0.5, "nodes": 9}}
    groups, points = aggregate(candidates, metrics, [1])
    assert len(points) == 3 and len(groups) == 2
    repeated = next(row for row in groups if row["n"] == 2)
    assert repeated["test_nmse"] == pytest.approx(0.4)
    assert repeated["test_nmse_sd"] == pytest.approx(0.2 / np.sqrt(2))
    assert frontiers(groups)["tc"] == [repeated]
