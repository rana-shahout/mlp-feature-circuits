import os

import pytest
import torch

from src.framework.direction1.cart import batchtopk_study as cart
from src.framework.direction1.cart.batchtopk_sources import verify_invariance
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.training import cpu_state
from src.framework.direction2.native_constraints import OutputCoordinates, certify, damage_exact
from src.framework.direction2.native_training import continuation
from src.models import OriginalMLP


def test_reference_damage_and_rank_deficient_conversion():
    torch.manual_seed(10)
    w1, w2 = torch.randn(6, 4, dtype=torch.double), torch.randn(3, 6, dtype=torch.double)
    x = torch.randn(18, 4, dtype=torch.double)
    delta = torch.randn(5, 4, dtype=torch.double) * 1e-5
    z = torch.rand(18, dtype=x.dtype) + .6
    changed = x + z[None, :, None] * delta[:, None, :]
    a = x @ w1.T
    anew = changed @ w1.T
    measured = ((changed - x).square().sum(-1) + .25 * (anew - a).square().sum(-1)
                + ((anew.relu() - a.relu()) @ w2.T).square().sum(-1)).mean(-1)
    torch.testing.assert_close(damage_exact(delta, z.square(), w1, w2, a > 0, 1., .25, 1.),
                               measured, atol=1e-16, rtol=1e-6)
    weight = torch.tensor([[1., 1.], [2., 2.]])
    coords = OutputCoordinates.from_weight(weight, 1e-10)
    assert coords.rank == 1
    valid = torch.tensor([[1.], [2.]])
    atom, bias = coords.convert(valid, valid[:, 0], 1e-8, 1e-8)
    torch.testing.assert_close(weight.double() @ coords.decoder_basis @ atom, valid.double())
    torch.testing.assert_close(coords.image @ bias, valid[:, 0].double())
    with pytest.raises(AssertionError):
        coords.convert(torch.ones(2, 1), valid[:, 0], 1e-8, 1e-8)


def test_certification_rejects_arbitrary_zeroing():
    w = torch.eye(2)
    d = torch.ones(2, 1)
    with pytest.raises(ValueError, match="Forbidden"):
        certify(w, torch.zeros(2), d, torch.zeros(2), torch.tensor([[True], [False]]),
                torch.ones(2, 1), atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("family", ["sae", "tc", "oa", "joint"])
def test_paired_native_adam_and_resume(family, tmp_path):
    torch.manual_seed(45)
    device = os.getenv("NATIVE_C_TEST_DEVICE", "cpu")
    teacher = OriginalMLP(8, 10, 4).to(device).eval().requires_grad_(False)
    x = torch.randn(104, 8, device=device)
    y = teacher(x)
    settings = dict(seed=4, family=family, width=12, k=3, gate="batchtopk", alpha=1., beta=.7,
                    bandwidth=.5, learned_center=False, initialization="aligned", score_scale=.15,
                    batch=16, dead_after=1, recycle_every=2, recycle_limit=2, aux_k=3, aux=.03, betas=[.9, .999], adam_eps=1e-8,
                    weight_decay=0., lr=.001, clip=5., normalization="unit", calibration_rows=64)
    protocol = dict(steps=4, evaluate_every=2, lr=.001, pre_weight=0., min_norm=1e-7,
                    rank_rtol=1e-10, conversion_atol=2e-6, structural_atol=2e-6, structural_rtol=2e-6)
    fit, val = (x[:80], y[:80]), (x[80:], y[80:])
    parent = cpu_state(Dictionary(*fit, settings))

    def run(name, density, **kwargs):
        return continuation(teacher, fit, val, settings, protocol, parent, tmp_path / name,
                            {"source": "fixture"}, density=density, **kwargs)

    dense, dense_certificate, _ = run("dense.pt", 1.)
    model, audit, history = run("sparse.pt", .8)
    run("resumed.pt", .8, stop=2)
    resumed, _, _ = run("resumed.pt", .8)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, resumed.state_dict()[k], atol=0, rtol=0)
    assert audit["max_forbidden"] < 2e-6
    assert audit["sparse_C"][~audit["support"]].count_nonzero() == 0
    assert dense_certificate["support"].all()
    assert not torch.equal(model.encoder.affine.weight, dense.encoder.affine.weight)
    torch.testing.assert_close(model.norm_squared(), torch.ones(12, device=device))
    verify_invariance(model.encoder.cpu(), x.cpu().numpy())
    if family == "joint":
        assert model.output_head is not model.input_head
        assert model.output_head.weight.shape[0] == 4
    assert history[-1]["validation"]["main"] > 0
    with pytest.raises(ValueError, match="identity"):
        continuation(teacher, fit, val, settings, protocol, parent, tmp_path / "sparse.pt",
                     {"source": "different"}, density=.8)


def test_rank_feasibility_and_nested_constraints():
    from src.framework.direction2.native_constraints import select_support

    w = torch.tensor([[1., 0.], [0., 1.], [2., 0.]], dtype=torch.double)
    d = torch.tensor([[.3], [1.]], dtype=torch.double)
    keep = torch.ones_like(w[:, :1], dtype=torch.bool)

    def select(d, keep, density):
        return select_support(w, d, keep, density, lambda j, delta: delta.square().sum(1),
                              rank_rtol=1e-10, min_norm=1e-7)

    first, d, _, rank, _ = select(d, keep, 2 / 3)
    assert rank == [1]
    second, d, _, rank, blocked = select(d, first, .01)
    assert rank == [1]
    assert blocked and (~second).sum() == 2
    assert not (second & ~first).any()
    torch.testing.assert_close((w @ d)[~second], torch.zeros(2, dtype=w.dtype))


def test_causal_cart_inputs_and_paired_report():
    import numpy as np
    from src.framework.direction2.native_campaign import paired_issues
    from src.framework.direction2.native_report import paired_differences

    assert not paired_issues({"lx": .02, "l0": 2}, {"lx": .021, "l0": 2},
                             {"family": "sae", "schema": 4, "k": 2},
                             {"paired_absolute_nmse_budget": .002, "paired_relative_nmse_budget": .1,
                              "paired_relative_l0": .05})
    torch.manual_seed(2)
    x = torch.randn(80, 3)
    from src.framework.direction1.dictionary.gates import Encoder
    enc = Encoder(3, 5, "batchtopk", 2, x.mean(0), .5, False)
    enc.cutoff.fill_(.1)
    y = OriginalMLP(3, 7, 2)(x).detach().numpy()
    code = enc(x).detach().numpy()
    metadata = {"C": torch.eye(5), "support": torch.eye(5, dtype=torch.bool)}
    tree = cart.core.fit(code, y, {"max_depth": 4}, 17, cart.positive_variance(y))
    metadata["C"].zero_()
    metadata["support"].zero_()
    other_codes = enc(x).detach().numpy()
    same = cart.core.fit(other_codes, y, {"max_depth": 4}, 17, cart.positive_variance(y))
    np.testing.assert_array_equal(code, other_codes)
    np.testing.assert_array_equal(tree.predict(code), same.predict(other_codes))
    classes = y.argmax(1)
    classify = cart.measurements(tree, code, y, classes, {"teacher": cart.positive_variance(y)}, y.mean(0))
    regress = cart.measurements(tree, code, y, y, {"teacher": cart.positive_variance(y),
                                                  "task": cart.positive_variance(y)}, y.mean(0))
    assert "balanced_accuracy" in classify and "function_nmse" in regress
    base = dict(dataset="dnf", objective="sae", k=2, sweep="leaf", criterion="nmse", target=.05)
    rows = [base | dict(seed=seed, arm=arm, reached=True, nodes=nodes, depth=3)
            for seed, a, b in ((1, 21, 15), (2, 41, 43))
            for arm, nodes in (("dense", a), ("sparse", b))]
    rows += [base | dict(seed=3, arm=arm, reached=False) for arm in ("dense", "sparse")]
    _, aggregate = paired_differences(rows)
    assert aggregate[0]["successful_seeds"] == 3
    assert aggregate[0]["both_reached"] == 2
    assert aggregate[0]["delta_nodes"] == -2


def test_small_dictionary_to_cart_report(tmp_path):
    from pathlib import Path

    import numpy as np
    import yaml

    from src.framework.direction1.artifacts import read_json, save_json
    from src.framework.direction1.cart.batchtopk_sources import DATASETS
    from src.framework.direction2.native_campaign import export_for_cart, paired_issues
    from src.framework.direction2.native_report import publish, validation_choices

    torch.manual_seed(21)
    teacher = OriginalMLP(4, 8, 2).eval().requires_grad_(False)
    x = torch.randn(96, 4)
    y = teacher(x)
    settings = dict(seed=24, family="sae", width=10, k=2, gate="batchtopk", alpha=1., beta=1.,
                    bandwidth=.5, learned_center=False, initialization="aligned", score_scale=.15,
                    batch=16, dead_after=1000, aux_k=3, aux=.03, betas=[.9, .999], adam_eps=1e-8,
                    weight_decay=0., lr=.001, clip=5., normalization="unit", calibration_rows=64, schema=4)
    protocol = dict(steps=4, evaluate_every=1, lr=.001, pre_weight=0., min_norm=1e-7,
                    rank_rtol=1e-10, conversion_atol=2e-6, structural_atol=2e-6, structural_rtol=2e-6)
    fit, val = (x[:64], y[:64]), (x[64:80], y[64:80])
    parent = cpu_state(Dictionary(*fit, settings))
    raw = tmp_path / "raw"
    raw.mkdir()
    bundle = tmp_path / "results" / "direction2" / "native-c-cart" / "smoke"
    bundle.mkdir(parents=True)
    (bundle.parents[2] / "INDEX.md").write_text("# Experiment results\n\n")
    (bundle / "RESUME.md").touch()
    (bundle / "logs").mkdir()
    save_json(raw / "run.json", dict(bundle=str(bundle)))
    save_json(bundle / "metadata.json", dict(jobs=[]))
    config = yaml.safe_load(Path("configs/framework/cart-batchtopk-v2.yaml").read_text()) | dict(
        depth_budgets=[1, 2], leaf_budgets=[2, 3], secondary=[], secondary_budgets=[],
        secondary_depth_budgets=[], refinement_cap=0, nmse_targets=[1.], agreement_targets=[.5],
        primary_k={d: [2] for d in DATASETS}, supplementary_k={},
    )
    (raw / "config.yaml").write_text(yaml.safe_dump(config))
    entries = []
    diagnostics = {}
    for arm, density in (("dense", 1.), ("sparse", .8)):
        location = raw / arm
        location.mkdir()
        from src.framework.direction1.artifacts import digest
        checkpoint = location / "checkpoint.pt"
        model, audit, history = continuation(teacher, fit, val, settings, protocol, parent, checkpoint,
                                              {"source": "smoke"}, density=density)
        diagnostics[arm] = history[-1]["validation"]
        entry = dict(id="dnf-sae-k2-s24", dataset="dnf", k=2, objective="sae", width=10, settings=settings,
                     checkpoint="fixture", checkpoint_sha256="fixture", replication=0, tree_seed=44,
                     cohort="main", seed=24)
        entries.append(export_for_cart(model, audit, dict(checkpoint=str(checkpoint),
                       checkpoint_sha256=digest(checkpoint), validation=diagnostics[arm],
                       active_density=density, achieved_density=density, interface="input-C"), location, entry, 1, arm))
    assert not paired_issues(diagnostics["dense"], diagnostics["sparse"], settings,
                             dict(paired_absolute_nmse_budget=1., paired_relative_nmse_budget=1.,
                                  paired_relative_l0=.5))
    for dataset in DATASETS:
        location = cart.dataset_dir(raw, dataset)
        banks = {}
        for role, a, b in (("fit", 0, 64), ("validation", 64, 80), ("test", 80, 96)):
            arrays = x[a:b].numpy(), y[a:b].numpy(), y[a:b].argmax(1).numpy()
            records = cart.write_bank(location, role, *arrays)
            if role == "test":
                save_json(location / "test.json", records)
            else:
                banks[role] = records
        save_json(location / "source.json", dict(dataset=dataset, banks=banks,
                  entries=entries if dataset == "dnf" else [], teacher={"preprocessing": "fixture"},
                  scaler={"teacher": cart.positive_variance(y[:64].numpy())},
                  fit_mean=np.mean(y[:64].numpy(), axis=0).tolist(), test_exposure="Synthetic smoke."))
        save_json(location / "refinement.json", {"budgets": []})
    for idx in range(2):
        cart.fit_stage(raw, config, idx, "base")
    cart.seal(raw, config, select=validation_choices)
    for idx in range(2):
        cart.test_stage(raw, idx)
    fixture_development = raw / "development" / "fixture"
    fixture_development.mkdir(parents=True)
    development_parent = {key: value for key, value in entry.items() if key != "width"}
    save_json(fixture_development / "pair.json", {"parent": development_parent, "stages": [],
                                                "failure": "fixture rejected"})
    publish(raw, config)
    assert "fixture rejected" in (bundle / "accepted-and-rejected-settings.csv").read_text()
    assert read_json(bundle / "metadata.json")["complete_test_entries"] == 2
    assert (bundle / "figures" / "dnf-k2-nodes-nmse.pdf").is_file()
    assert (bundle / "figures" / "dnf-k2-test-family-depth-nmse.pdf").is_file()
    assert "-sparse-stage1" in (bundle / "metrics.csv").read_text()


def test_reference_diagonal_and_separate_population_scales():
    from src.framework.direction2.native_constraints import diagonal_curvature

    torch.manual_seed(42)
    x, z = torch.randn(20, 3, dtype=torch.float64), torch.rand(20, 2, dtype=torch.float64)
    w1 = torch.diag(x.new_tensor([1., 2., 4.]))
    w2 = torch.diag(x.new_tensor([5., 1., .25]))
    first = x @ w1.T
    target = first.relu() @ w2.T
    variance = [a.var(0, unbiased=False).mean() for a in (x, first, target)]
    assert len(set(map(float, variance))) == 3
    coeffs = [weight / (x.shape[1] * v) for weight, v in zip((1., .25, 1.), variance)]
    gates = first > 0
    delta = torch.randn(6, 3, dtype=x.dtype) * 1e-5
    approx = diagonal_curvature(z.square(), w1, w2, gates, *coeffs)
    exact = damage_exact(delta, z[:, 0].square(), w1, w2, gates, *coeffs)
    torch.testing.assert_close(delta.square() @ approx[0], exact)
    perturbed = x + z[:, :1] * delta[0]
    actual = sum(weight * (a - b).square().mean() / v for weight, v, a, b in zip(
        (1., .25, 1.), variance, (perturbed, perturbed @ w1.T, (perturbed @ w1.T).relu() @ w2.T),
        (x, first, target)))
    torch.testing.assert_close(actual, exact[0], atol=1e-16, rtol=1e-7)
