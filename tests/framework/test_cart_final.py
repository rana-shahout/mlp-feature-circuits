from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.artifacts import digest
from src.framework.direction1.cart import joint_report as report
from src.framework.direction1.cart import joint_sources as study
from src.framework.direction1.cart.final_joint import preservation, targets
from src.framework.direction1.cart.final_report import parity
from src.framework.direction1.cart.site_sources import check_cache
from src.framework.direction1.dictionary import batch_quality, optimization
from src.framework.direction1.dictionary.checkpoints import load_encoder
from src.framework.direction1.dictionary.objectives import Dictionary
from src.models import OriginalMLP

PLAN = yaml.safe_load(Path("configs/framework/cart-joint-final-v1.yaml").read_text())
QUALITY = yaml.safe_load(Path("configs/framework/batchtopk-quality-v1.yaml").read_text())


@pytest.mark.parametrize("method", study.OUTPUTS)
@pytest.mark.parametrize("site", ["x", "h1"])
@pytest.mark.parametrize("d,q", [(64, 2), (784, 10)])
def test_final(tmp_path, monkeypatch, method, site, d, q):
    torch.manual_seed(57)
    net = OriginalMLP(d, 256, q)
    with torch.no_grad():
        net.W1.bias.fill_(0.21)
        net.W2.bias.copy_(torch.linspace(-0.5, 0.5, q))
    suffix = preservation(net, site, method)
    x = torch.randn(96, d)
    h = net.W1(x).relu()
    u = x if site == "x" else h
    y = net(x)
    assert y.min() < 0 < y.max() and not any(p.requires_grad for p in net.parameters())
    torch.testing.assert_close(y, net.W2(h), rtol=0, atol=0)
    t = targets(method, y.requires_grad_())
    assert not t.requires_grad
    y = y.detach()
    offset = torch.randn(96, 1)
    if method == "joint_probs":
        torch.testing.assert_close(t.sum(1), torch.ones(96))
        torch.testing.assert_close(t, targets(method, y + offset))
    else:
        assert torch.equal(t, y)
        torch.testing.assert_close(targets(method, y + offset), t + offset)
    torch.testing.assert_close(suffix(u), t)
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
    if d == 64:
        s.update(normalization="none", beta=4.0, alternate_every=4, alternate_ridge=0.001)
    m = Dictionary(u[:64], t[:64], s)
    for i, v in enumerate((u, t)):
        torch.testing.assert_close(m.variance[i], v[:64].var(0, unbiased=False).mean())
    z = m.encoder.activate(m.encoder.scores(u), train_gate=True)
    losses, rec, pred = m.terms(suffix, u, t, z, diagnostics=True)
    torch.testing.assert_close(pred, z @ m.output_head.weight.T + m.output_head.bias)
    original = net if site == "x" else net.W2
    torch.testing.assert_close(
        losses["oa"],
        (targets(method, original(rec)) - t).square().mean() / m.variance[1],
    )
    for k in ("lx", "ly"):
        assert torch.autograd.grad(losses[k], m.encoder.affine.weight, retain_graph=True)[0].norm() > 0
    prov = {"method": method, "hash": study.tensor_hash(t)}
    args = (s, prov, QUALITY["targets"], suffix, u[:64], t[:64], u[64:], t[64:])
    full = optimization.fit(*args, tmp_path / "full")[0]
    path = tmp_path / "resume"
    optimization.fit(*args, path, stop=4)
    with pytest.raises(ValueError):
        optimization.fit(s, prov | {"method": "other"}, *args[2:], path)
    resumed = optimization.fit(*args, path)[0]
    torch.testing.assert_close(full.state_dict(), resumed.state_dict(), atol=0, rtol=0)
    torch.save(full.encoder.export(), tmp_path / "enc")
    enc = load_encoder(tmp_path / "enc")
    torch.testing.assert_close(enc(u), full.encoder(u))
    assert not enc.activate(enc.cutoff.expand(1, 16)).any()
    entry = {
        "id": "trial",
        "objective": method,
        "target": prov,
        "site": site,
        "encoder_sha256": digest(tmp_path / "enc"),
        "checkpoint_sha256": digest(path),
    }
    bank = study.study.write_bank(tmp_path, "fit", u.numpy(), y.numpy(), np.zeros(len(y)))
    monkeypatch.setattr(study.study, "checked_encoder", lambda _: enc)
    codes, cart_y, _ = study.study.feature_bank(
        tmp_path,
        {
            "dataset": "dnf",
            "teacher": {"preprocessing": "test"},
            "banks": {"fit": bank},
        },
        entry,
        "fit",
    )
    np.testing.assert_array_equal(cart_y, y.numpy())
    np.testing.assert_allclose(codes, enc(u).numpy(), atol=1e-6)
    check_cache(tmp_path, entry, "fit", bank, enc)
    with pytest.raises(ValueError):
        check_cache(tmp_path, entry | {"target": prov | {"hash": "stale"}}, "fit", bank, enc)


def test_inventory_and_contrast():
    cells = study.cells(PLAN)
    assert len(cells) == 120
    for site in ("x", "h1"):
        assert (
            set(PLAN["inventory"][site])
            == set(report.FINAL_STYLE)
            == {"raw", "sae", "tc", "oa", "joint_probs", "joint_logits"}
        )
    rows = []
    for cell in cells:
        d, site, f, i = cell
        rows.append(
            study.base(PLAN, *cell)
            | {
                "study": "depth",
                "budget": 4,
                "split": "test",
                "options": {"max_depth": 4},
                "min_samples_leaf": 1,
                "accuracy": 0.5 + (i * 0.01 if f == "joint_probs" else 0),
                "nmse": 0.3,
                "mse": 0.2,
                "agreement": 0.7,
                "nodes": 31,
                "leaves": 16,
                "depth": 4,
                "k": None,
                "width": None,
            }
        )
    delta, ag = report.differences(rows, "probs-minus-logits")
    assert len(delta) == 20 and len(ag) == 4 and ag[0]["accuracy_pp"] == pytest.approx(2)
    assert ag[0]["accuracy_pp_sd"] == pytest.approx(np.std(range(5), ddof=1))
    assert len(report.differences(rows, "tc")[0]) == 40
    old = [
        r | {"options": str(r["options"]), "objective": "joint"}
        for r in rows
        if r["objective"] == "joint_logits"
    ]
    assert len(parity(rows, old)) == 20
    for site in PLAN["inventory"]:
        fig, ax = plt.subplots()
        report.panel(
            ax,
            report.aggregate(rows),
            d,
            site,
            PLAN["inventory"][site],
            "depth",
            "budget",
            "accuracy",
            1.0,
            PLAN,
        )
        assert len(ax.lines) == 7
        plt.close(fig)
