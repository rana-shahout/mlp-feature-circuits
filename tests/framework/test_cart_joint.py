from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.artifacts import digest
from src.framework.direction1.cart import core
from src.framework.direction1.cart import joint_report as report
from src.framework.direction1.cart import joint_sources as study
from src.framework.direction1.cart.cache import cached_features
from src.framework.direction1.cart.site_sources import check_cache
from src.framework.direction1.cart.site_study import predict
from src.framework.direction1.dictionary import batch_quality, optimization
from src.framework.direction1.dictionary.checkpoints import (
    load_dictionary,
    load_encoder,
)
from src.framework.direction1.dictionary.gates import topk
from src.framework.direction1.dictionary.named_joint import NamedJoint, banks
from src.framework.direction1.dictionary.recovery import recover_starved
from src.models import OriginalMLP

PLAN = yaml.safe_load(Path("configs/framework/cart-joint-pre-vs-three.yaml").read_text())
QUALITY = yaml.safe_load(Path("configs/framework/batchtopk-quality-v1.yaml").read_text())


def fixture(d, q, site, f):
    torch.manual_seed(57)
    net = OriginalMLP(d, 256, q)
    with torch.no_grad():
        net.W1.bias.fill_(0.17)
        net.W2.bias.fill_(-0.21)
    x = torch.randn(96, d)
    y = net(x).detach()
    u, t = banks(net, x, y, site, f)
    s = batch_quality.settings(QUALITY, "dnf", "joint", 7143, 64, 4, 8, width=16, recover=True)
    s.update(
        steps=8,
        batch=16,
        eval_every=2,
        min_steps=8,
        lr_warmup=1,
        sparsity_warmup=2,
        aux_k=3,
        dead_after=48,
        recycle_every=2,
        calibration_rows=32,
    )
    return net, x, y, u, t, study.recipe(s, PLAN, site, f, 7143)


@pytest.mark.parametrize("d,q", [(64, 2), (784, 10)])
@pytest.mark.parametrize("site,f", [("x", "joint_pre"), ("x", "joint_three"), ("h1", "joint_pre")])
def test_heads_and_resume(tmp_path, d, q, site, f):
    net, x, y, u, t, s = fixture(d, q, site, f)
    assert not any(p.requires_grad for p in net.parameters())
    a = x @ net.W1.weight.T + net.W1.bias
    assert a.min() < 0 < a.max()
    for k, v in t.items():
        torch.testing.assert_close(v, {"x": x, "pre": a, "post": a.relu(), "h1": a.relu(), "logits": y}[k])
    fit, select = ({k: v[z] for k, v in t.items()} for z in (slice(64), slice(64, None)))
    model = NamedJoint(u[:64], fit, s)
    assert set(model.decoders) == set(PLAN["weights"][site][f])
    if f == "joint_three":
        pre = s | {"family": "joint_pre", "weights": PLAN["weights"]["x"]["joint_pre"]}
        assert study.initial(u[:64], fit, s) == study.initial(u[:64], {k: fit[k] for k in pre["weights"]}, pre)
    scores = model.encoder.scores(u[:64])
    z = model.encoder.activate(scores, train_gate=True)
    losses, preds, _ = model.terms(net, u[:64], fit, z)
    aux = model.residual_loss(u[:64], fit, preds, None, scores, torch.ones(16, dtype=torch.bool))
    total = expected_aux = 0
    for i, (k, head) in enumerate(model.decoders.items()):
        v = fit[k].var(0, unbiased=False).mean()
        torch.testing.assert_close(model.variance[i], v)
        torch.testing.assert_close(head.bias, fit[k].mean(0))
        w = s["weights"][k]
        total += w * ((z @ head.weight.T + head.bias - fit[k]) ** 2).mean() / v
        expected_aux += w * ((topk(scores, 3) @ head.weight.T - (fit[k] - preds[k]).detach()) ** 2).mean() / v
        assert torch.autograd.grad(losses[k], model.encoder.affine.weight, retain_graph=True)[0].norm() > 0
    torch.testing.assert_close(losses["main"], total)
    torch.testing.assert_close(aux, expected_aux)
    (losses["main"] + s["aux"] * aux).backward()
    model.project()
    assert all(h.weight.grad.norm() > 0 for h in model.decoders.values())
    torch.testing.assert_close(model.norm_squared(), torch.ones(16))
    model.age.fill_(100)
    before = {k: h.weight.clone() for k, h in model.decoders.items()}
    assert recover_starved(model, torch.optim.AdamW(model.parameters()), net, u[:64], fit, 2) == 2
    assert all(not torch.equal(before[k], h.weight) for k, h in model.decoders.items())
    args = (s, {"test": True}, QUALITY["targets"], net, u[:64], fit, u[64:], select)
    full, history, idx, _ = optimization.fit(*args, tmp_path / "full")
    assert history[idx]["calibration"]["rows"] == 32
    path = tmp_path / "resume"
    optimization.fit(*args, path, stop=4)
    resumed = optimization.fit(*args, path)[0]
    loaded = load_dictionary(path, u[:64], fit)
    for m in (resumed, loaded):
        torch.testing.assert_close(m.state_dict(), full.state_dict(), rtol=0, atol=0)
    export = tmp_path / "export"
    torch.save(loaded.encoder.export(), export)
    encoder = load_encoder(export)
    assert not encoder.activate(encoder.cutoff.expand(2, 16)).any()
    code = encoder(u)
    torch.testing.assert_close(code, full.encoder(u))
    path = tmp_path / "tree"
    tree = core.fit(code.numpy(), y.numpy(), {"max_depth": 3}, 4043, 1.0)
    joblib.dump(tree, path)
    row = {"artifact": str(path), "artifact_sha256": digest(path), "site": site, "objective": f}
    net.W2 = None
    loaded.decoders.clear()
    actual = predict(x, row, None, net.W1 if site == "h1" else None, encoder)
    assert actual.shape == (len(x), q)
    np.testing.assert_array_equal(actual, tree.predict(code.numpy()))


def test_asymmetry_and_pairing(tmp_path):
    assert len(study.cells(PLAN, True)) == 30
    cells = study.cells(PLAN)
    assert len(cells) == 110 and sum(site == "x" for _, site, _, _ in cells) == 60
    with pytest.raises(ValueError):
        study.cells(PLAN | {"inventory": PLAN["inventory"] | {"h1": PLAN["inventory"]["x"]}})
    rows = []
    for cell in cells:
        _d, site, f, i = cell
        e = study.base(PLAN, *cell)
        row = e | {
            "entry": e["id"],
            "study": "depth",
            "budget": 4,
            "split": "test",
            "options": {"max_depth": 4},
            "min_samples_leaf": 1,
            "accuracy": 0.5 + (i * 0.01 if f == "joint_three" else 0),
            "nmse": 0.3,
            "agreement": 0.7,
            "nodes": 31,
            "leaves": 16,
            "depth": 4,
            "k": None,
            "width": None,
        }
        rows.append(row)
    delta, ag = report.differences(rows, "three-minus-pre")
    assert len(delta) == 10 and ag[0]["n"] == 5 and ag[0]["accuracy_pp"] == pytest.approx(2)
    assert ag[0]["accuracy_pp_sd"] == pytest.approx(np.std(range(5), ddof=1))
    cross, _ = report.differences(rows, "h1-minus-x")
    assert len(cross) == 50 and all(r["objective"] != "joint_three" for r in cross)
    with pytest.raises((KeyError, ValueError)):
        report.differences(
            [r | {"options": {}} if r["objective"] == "joint_three" else r for r in rows], "three-minus-pre"
        )
    with pytest.raises(ValueError):
        report.validate_point(tmp_path, rows[0], rows[0] | {"artifact": "/archive/old.joblib"})
    for site, n in (("x", 6), ("h1", 5)):
        fig, ax = plt.subplots()
        report.panel(
            ax,
            report.aggregate(rows),
            "dnf",
            site,
            PLAN["inventory"][site],
            "depth",
            "budget",
            "accuracy",
            1.0,
            PLAN,
        )
        assert len(ax.lines) == n + 1
        plt.close(fig)


def test_cache_identity(tmp_path):
    _, _, _, u, t, s = fixture(64, 2, "x", "joint_three")
    enc = NamedJoint(u, t, s).encoder.export()
    folder = tmp_path / "features" / "trial"
    folder.mkdir(parents=True)
    x = u.numpy()
    np.save(tmp_path / "input.npy", x)
    bank = {
        "x": {
            "array_sha256": study.tensor_hash(u),
            "sha256": digest(tmp_path / "input.npy"),
            "path": str(tmp_path / "input.npy"),
        }
    }
    e = {
        "site": "x",
        "id": "trial",
        "encoder_sha256": "A",
        "checkpoint_sha256": "B",
        "objective": "joint_three",
    }
    cached_features(
        folder / "fit.npy",
        enc,
        x,
        {
            "site": "x",
            "split": "fit",
            "split_sha256": bank["x"]["sha256"],
            "encoder_sha256": "A",
            "checkpoint_sha256": "B",
            "entry_sha256": study.study.identity(e),
        },
    )
    check_cache(tmp_path, e, "fit", bank, enc)
    with pytest.raises(ValueError):
        check_cache(tmp_path, e | {"objective": "joint_pre"}, "fit", bank, enc)


def test_train_and_reload_records(tmp_path, monkeypatch):
    from src.framework.direction1.artifacts import save_json
    from src.framework.direction1.cart.joint_study import check_pair

    net, x, y, _, targets, s = fixture(64, 2, "x", "joint_pre")
    monkeypatch.setattr(study, "cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(study.src, "frozen_teacher", lambda *args: net)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    save_json(tmp_path / "manifest.json", {"git_commit": "test"})
    folder = tmp_path / "x" / "banks" / "dnf"
    folder.mkdir(parents=True)
    info = {
        "teacher": {"provenance": {}},
        "schedule": s,
        "targets": QUALITY["targets"],
        "banks": {},
        "signed": {},
    }
    for role, idx in (("fit", slice(64)), ("select", slice(64, None))):
        info["banks"][role] = study.study.write_bank(
            folder, role, x[idx].numpy(), y[idx].numpy(), np.zeros(len(x[idx]))
        )
        path = folder / f"{role}-pre.npy"
        np.save(path, targets["pre"][idx].numpy())
        info["signed"][role] = {"path": str(path), "sha256": digest(path)}
    save_json(folder / "development.json", info)
    pre, three = [study.train(tmp_path, PLAN, ("dnf", "x", f, 0)) for f in ("joint_pre", "joint_three")]
    check_pair(pre, three)
    assert study.train(tmp_path, PLAN, ("dnf", "x", "joint_three", 0)) == three
