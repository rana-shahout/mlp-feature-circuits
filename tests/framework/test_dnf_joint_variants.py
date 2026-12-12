import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction2.dnf_joint import fit, metrics, publish, report, run
from src.framework.direction2.dnf_joint.protocol import auxiliary_readouts, tasks
from src.models import OriginalMLP


def config():
    return yaml.safe_load(publish.CONFIG.read_text())


def fixture():
    torch.manual_seed(135)
    x = torch.rand(48, 7)
    x[:, 5] = 1
    teacher = OriginalMLP(7, 8, 2).requires_grad_(False)
    a, t = teacher.hidden(x)
    assert (a < 0).any() and (a > 0).any()
    return teacher, {"x": x, "pre": a, "post": t}


def tiny():
    plan = config() | dict(seeds=[3043], percentages=[0, 15], warm_steps=3, refit_steps=2,
                           batch=8, calibration_rows=24, lr_warmup=1, checkpoint_every=2)
    plan["dictionary"].update(width=8, k=2, aux_k=2, dead_after=8)
    return plan


def test_inventory_and_objectives():
    plan = config()
    assert len(tasks(plan)) == len(set(tasks(plan))) == 25
    assert len(run.inventory(plan)) == len(set(run.inventory(plan))) == 125
    assert sum(len(auxiliary_readouts(plan, f, p)) for f, _, p in run.inventory(plan)) == 20
    _, targets = fixture()
    x = targets["x"]
    shared = None
    for family, spec in tiny()["targets"].items():
        model = fit.dictionary(family, 3043, tiny(), x, targets)
        enc = model.encoder.state_dict()
        if shared is None:
            shared = enc
        for key, value in enc.items():
            torch.testing.assert_close(value, shared[key], rtol=0, atol=0)
        scores = model.encoder.scores(x)
        z = model.encoder.activate(scores, train_gate=True)
        main, predictions = model.losses(targets, z)
        norm, expected, expected_aux = 0, 0, 0
        values, indices = scores.relu().topk(2, dim=1)
        code = torch.zeros_like(scores).scatter_(1, indices, values)
        for i, (name, head) in enumerate(model.decoders.items()):
            u, w = targets[name], spec["weights"][name]
            v = ((u - u.mean(0)) ** 2).mean()
            torch.testing.assert_close(model.variance[i], v)
            torch.testing.assert_close(head.bias, u.mean(0))
            torch.testing.assert_close(predictions[name], z @ head.weight.T + head.bias)
            residual = u - predictions[name]
            loss = w * residual.square().mean() / v
            expected += loss
            expected_aux += w * (code @ head.weight.T - residual).square().mean() / v
            norm += w * head.weight.square().sum(0) / (u.shape[1] * v)
            assert torch.autograd.grad(loss, model.encoder.affine.weight, retain_graph=True)[0].abs().sum() > 0
        torch.testing.assert_close(norm, torch.ones_like(norm))
        torch.testing.assert_close(main, expected)
        torch.testing.assert_close(model.auxiliary_loss(targets, predictions, scores,
                                                       torch.ones(z.shape[1], dtype=torch.bool)), expected_aux)
        main.backward()
        model.project()
        radial = sum((h.weight * h.weight.grad).sum(0) for h, _ in model.heads())
        torch.testing.assert_close(radial, torch.zeros_like(radial), atol=1e-7, rtol=0)


def test_post_update_matches_corrected_v2_and_three_resumes(tmp_path):
    _, targets = fixture()
    x, t = targets["x"], targets["post"]
    plan = tiny()
    old = yaml.safe_load(Path("configs/framework/dnf-joint-layer1-post-v2.yaml").read_text())
    old.update({k: v for k, v in plan.items() if k not in ("protocol", "targets")})
    before = fit.dictionary("joint", 3043, old, x, t)
    after = fit.dictionary("joint_post", 3043, plan, x, targets)

    def compare():
        for one, two in [(before.encoder, after.encoder), (before.input_head, after.input_head),
                         (before.output_head, after.output_head)]:
            for key, value in one.state_dict().items():
                torch.testing.assert_close(value, two.state_dict()[key], atol=0, rtol=0)
    compare()
    for target, model, cfg, name in ((t, before, old, "old"), (targets, after, plan, "new")):
        fit.fit_stage(model, x, target, tmp_path / name, name, 3043, cfg, 4)
    compare()
    fit.fit_stage(fit.dictionary("joint_three", 3043, plan, x, targets), x, targets,
                  tmp_path / "direct", "direct", 3043, plan, 4)
    for stop in (2, None):
        fit.fit_stage(fit.dictionary("joint_three", 3043, plan, x, targets), x, targets,
                      tmp_path / "resume", "resume", 3043, plan, 4, stop=stop)
    for key, value in fit.load(tmp_path / "direct")["model"].items():
        torch.testing.assert_close(value, fit.load(tmp_path / "resume")["model"][key], atol=0, rtol=0)


def test_all_family_fit_lock_evaluate_and_publish(tmp_path, monkeypatch):
    plan = tiny()
    teacher, targets = fixture()
    x = targets["x"]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(plan))
    identity = digest(config_path)
    teacher_before = {key: value.clone() for key, value in teacher.state_dict().items()}
    actual_fit = run.fit_stage

    def check_targets(model, xs, ys, *args):
        for name, value in ys.items():
            torch.testing.assert_close(value, targets[name], atol=0, rtol=0)
            assert not value.requires_grad
        return actual_fit(model, xs, ys, *args)

    monkeypatch.setattr(run, "fit_stage", check_targets)
    for family, seed in tasks(plan):
        run.train_family(tmp_path, family, seed, teacher, x, x.flip(0), plan, identity)
    for family, seed, percent in run.inventory(plan):
        path = run.endpoint(tmp_path, family, seed, percent)
        audit = read_json(path.with_suffix(".json"))
        state = run.locked_deployment(path, audit)
        enc = run.encoder(state, "cpu")
        z = enc(x)
        torch.testing.assert_close(z, torch.cat([enc(chunk) for chunk in x.split(7)]))
        if family == "tc":
            torch.testing.assert_close(fit.hidden(state, z), z @ state["weight"].T + state["bias"])
        else:
            support = state["certificate"]["support"]
            assert int((~support).sum()) == round(percent * support.numel() / 100)
            assert (state["weight"][~support] == 0).all()
            reconstructed = z @ state["input_weight"].T + state["input_bias"]
            torch.testing.assert_close(fit.affine(state, z), teacher.W1(reconstructed).double(),
                                       atol=2e-5, rtol=2e-5)
        names = auxiliary_readouts(plan, family, percent)
        if names:
            aux = run.locked_auxiliary(audit, names)
            model = fit.dictionary(family, seed, plan, x, targets)
            model.load_state_dict(fit.load(audit["checkpoint"])["model"])
            model.encoder.load_state_dict(state["encoder"])
            for name in names:
                affine = z @ aux[name]["weight"].T + aux[name]["bias"]
                assert (affine < 0).any()
                torch.testing.assert_close(fit.hidden(aux[name], z), affine.relu() if name == "pre" else affine)
                with torch.no_grad():
                    model.decoders[name].weight.fill_(50)
                    model.decoders[name].bias.fill_(-100)
            dest = tmp_path / "mutated.pt"
            fit.save(dest, fit.deploy(model, teacher, x, support, plan))
            torch.testing.assert_close(fit.logits(state, teacher, z), fit.logits(fit.load(dest), teacher, z),
                                       rtol=0, atol=0)
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value, teacher_before[key], rtol=0, atol=0)

    test = np.array(list(np.ndindex((2,) * 7)), dtype=np.float32)
    test = test[test[:, 5] == 0]
    formula = [[(0, 0), (1, 1)], [(2, 1), (3, 0)]]
    labels = metrics.clauses(test, formula).any(1).astype(np.int64)
    run.lock(tmp_path, plan, test, formula, fit=x.numpy(), teacher=teacher)
    monkeypatch.setattr(run, "checked_split", lambda *args: (test, labels))
    run.evaluate(tmp_path, plan, None, {"clauses": formula}, teacher, x.numpy(), x.numpy())
    scores = read_json(tmp_path / "scores.json")
    assert len(scores["records"]) == 9 and len(scores["secondary"]) == 4
    for record in scores["records"] + scores["secondary"]:
        assert record["energy"] == pytest.approx(sum(flip["energy"] for flip in record["flip_types"].values()))
        if record["near_zero"]:
            assert all(0 <= v["disagreements"] <= v["denominator"] for v in record["near_zero"].values())
    bundle = tmp_path / "results" / "direction2" / publish.SUBTREE.name / "test-run"
    bundle.mkdir(parents=True)
    (bundle.parents[2] / "INDEX.md").write_text("# Experiment results\n")
    (bundle / "config.yaml").write_bytes(config_path.read_bytes())
    save_json(tmp_path / "registration.json", {"bundle": str(bundle)})
    from src.framework.direction2.dnf_joint.protocol import protocol_identity
    save_json(bundle / "metadata.json", protocol_identity(plan) | dict(
        config_sha256=identity, seeds=plan["seeds"], slurm_job_ids=dict(fit="123", evaluate="124", report="125")))
    monkeypatch.setattr(report.sys, "argv", ["report", str(tmp_path)])
    report.main()
    assert len(list((bundle / "figures").iterdir())) == 6
    assert "JOINT_three learned pre − induced" in (bundle / "SUMMARY.md").read_text()
    with (bundle / "metrics.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 14
    job_ids = [f"123_{i}" for i in range(len(tasks(plan)))] + ["124", "125"]
    monkeypatch.setattr(publish, "output", lambda *args: "\n".join(
        f"{job}|test|COMPLETED|0:0|2026-12-12T00:00:00|" for job in job_ids))
    publish.reconcile(tmp_path)
    meta = read_json(bundle / "metadata.json")
    assert meta["scored_models"] == 9 and {r["job"] for r in meta["trials"]} == set(job_ids[:-2])

    first = scores["secondary"][0]
    path = Path(first["auxiliary_path"])
    payload = fit.load(path)
    payload["readouts"]["pre"]["bias"].zero_()
    fit.save(path, payload)
    monkeypatch.setattr(run, "checked_split", lambda *args: pytest.fail("TEST opened after readout changed"))
    with pytest.raises(ValueError, match="Changed auxiliary"):
        run.evaluate(tmp_path, plan, None, None, teacher, x.numpy(), x.numpy())
