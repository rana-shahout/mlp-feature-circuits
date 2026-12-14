import torch
import pytest
from src.framework.direction1.feature_distillation import core as c, sources as s, students as g
from src.framework.direction1.recursive_majority.teacher import Teacher
from src.framework.direction1.cart.decoder_check import parity
from src.framework.direction1.dictionary.gates import Encoder
from pathlib import Path
import yaml


@pytest.mark.parametrize("dims", [[64, 256, 2], [784, 256, 10], [27, 256, 256, 256, 2]])
def test_layers(dims):
    net = Teacher(dims)
    x = torch.randn(8, dims[0])
    h, y = s.compose(net, x)
    assert torch.equal(y, net(x))
    for key, u in [("x", x), ("h1", h)]:
        p, f = c.parts(net, key)
        assert torch.equal(f(p(x)), y)
        r = u.clone().requires_grad_()
        (f(r) - y - 1).square().sum().backward()
        assert r.grad.abs().sum() > 0 and all(
            v.grad is None and not v.requires_grad for v in net.parameters()
        )
        costs = c.costs(p, torch.nn.Identity(), f)
        assert costs["total_params"] == sum(a.numel() for a in net.parameters())
        assert costs["total_macs"] == sum(i * j for i, j in zip(dims, dims[1:]))
        assert y.size(1) == dims[-1]
    assert len([l for l in f if isinstance(l, torch.nn.Linear)]) == len(dims) - 2


def test_fit(tmp_path):
    torch.manual_seed(4)
    x = torch.randn(45, 7)
    x[:, 3] = 0
    y = x @ torch.randn(7, 2) + 5
    _, head = next(c.affine(x, y, [0]))
    torch.testing.assert_close(head(x), y)
    net = c.mlp(7, [4, 8], 2)
    expect = net(x / c.rms(x))
    torch.testing.assert_close(c.fold(net, c.rms(x))(x), expect)
    args = (
        dict(student=42, lr=0.003, shape=[4]),
        dict(batch=16, epochs=6, minimum=4, interval=2, patience=10),
        x,
        y,
        x,
        y,
        c.variance(y),
    )
    c.train(tmp_path / "a", *args, stop=2)
    a = c.train(tmp_path / "a", *args)
    b = c.train(tmp_path / "b", *args)
    assert torch.equal(a[0](x), b[0](x)) and a[1:] == b[1:]
    with pytest.raises(ValueError):
        c.train(tmp_path / "a", args[0] | dict(cache="bad"), *args[1:])


def test_gate():
    x = torch.randn(32, 3)
    e = Encoder(3, 8, "batchtopk", 2, x.mean(0), 0.5).export()
    e.cutoff.fill_(float(e.scores(x).max() / 2))
    m = torch.nn.Module()
    m.encoder = e
    z = e(x)
    assert not z.requires_grad and torch.equal(parity(e, m, x, z), z)
    with pytest.raises(ValueError):
        parity(e, m, x, z.flip(0))
    a = c.costs(torch.nn.Identity(), e, c.mlp(8, [1], 2))
    assert a["total_macs"] == 34 and a["g_params"] == 13 and a["e_buffers"] == 4


def test_grid_and_lock():
    cfg = yaml.safe_load(Path("configs/framework/feature-mlp-distillation-v1.yaml").read_text())
    assert (
        len(g.cells(cfg)) == 210
        and sum(len(g.grid(cfg, d, s)) * 2 for d, s, _, _ in g.cells(cfg, True)) == 1128
    )
    rows = [
        dict(
            replica=i,
            split="validation",
            nmse=0.001,
            agreement=1.0,
            drop=0.0,
            accuracy=1.0,
            method="tc",
            g_params=15,
            g_macs=10,
            total_macs=40,
            shape=[],
        )
        for i in range(1, 6)
    ]
    rows[0]["agreement"] = 0.97
    result = c.select([rows])
    assert result["behavior_smallest"]["count"] == 4 and "behavior_robust" not in result
    rows[0]["split"] = "test"
    with pytest.raises(ValueError):
        c.select([rows])


def test_rare_and_dormant_inputs():
    x = torch.tensor([[2., 0., 0.], [2., 1e-8, 0.]])
    scale = c.rms(x)
    torch.testing.assert_close(scale[1:], x.square().mean().sqrt().expand(2))
    assert torch.equal(c.rms(x*0), torch.ones(3))
    new = torch.tensor([[0., 0., 1.]])
    net = c.mlp(3, [2], 2)
    expected = net(new/scale)
    torch.testing.assert_close(c.fold(net, scale)(new), expected)
    assert 0 < (new/scale).max() < 1
