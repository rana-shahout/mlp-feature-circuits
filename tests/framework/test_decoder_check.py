import pytest
from src.framework.direction1.cart.decoder_check import *


def test_choice():
    rows = [
        dict(replication=i, split=split, study="leaf", options="{}", budget=b, nmse=val, nodes=n, depth=1)
        for i in range(5)
        for split, b, val, n in [("test", "4", 0, 1), ("validation", "", 1, 10), ("validation", "8", 1, 5)]
    ]
    assert choose(rows)["selected"]["config"][1] == "8"
    with pytest.raises(ValueError):
        choose(rows[:-1])


def test_paths():
    u = torch.randn(12, 4)
    model = torch.nn.Module()
    model.encoder = torch.nn.Identity()
    model.input_head = torch.nn.Linear(4, 4)
    model.output_head = torch.nn.Linear(4, 2)
    suffix = torch.nn.Linear(4, 2)
    z = parity(model.encoder, model, u, u)
    with pytest.raises(ValueError):
        parity(model.encoder, model, u, torch.zeros_like(u))
    p = predictions(model, z, suffix)
    torch.testing.assert_close(p[RECON], suffix(model.input_head(u)))
    torch.testing.assert_close(p[DIRECT], model.output_head(u))
    y = np.array([[2.0, -1.0], [-1.0, 2.0]])
    m = score(y, y, np.array([0, 1]), {PROB: 1}, PROB)
    assert m["accuracy"] == 1 and "nmse" not in m
    assert score(y, y, y, dict(teacher=1, task=1), "continuous_vector")["function_nmse"] == 0


def test_selected_deployment(tmp_path):
    import yaml
    from src.framework.direction1.dictionary import batch_quality
    from src.framework.direction1.dictionary.objectives import Dictionary
    from src.models import OriginalMLP

    plan = yaml.safe_load(Path("configs/framework/batchtopk-quality-v1.yaml").read_text())
    settings = batch_quality.settings(plan, "dnf", "joint", 7143, 64, 4, 8, width=16, recover=True)
    net = OriginalMLP(4, 256, 2).eval().requires_grad_(False)
    x = torch.randn(64, 4)
    y = net(x)
    for site, u in (("x", x), ("h1", net.W1(x).relu())):
        torch.testing.assert_close(site_suffix(net, site)(u), y)
        model = Dictionary(u, y, settings)
        with torch.no_grad():
            model.encoder.cutoff.fill_(0.5)
            model.output_head.bias.fill_(-3)
            model.input_head.bias.fill_(2)
        path = tmp_path / "state.pt"
        torch.save(
            dict(
                identity=dict(version=4, settings=settings),
                best=model.state_dict(),
                bandwidth=1,
                last={"output_head.bias": torch.ones(2)},
            ),
            path,
        )
        restored = load_dictionary(path, u, y)
        enc = model.encoder.export()
        scores = torch.tensor([0.49999, 0.5, 0.50001])
        assert enc.activate(scores).count_nonzero() == 1
        z = parity(enc, restored, u, enc(u))
        torch.testing.assert_close(
            predictions(restored, z, site_suffix(net, site))[DIRECT], model.output_head(z)
        )
        torch.testing.assert_close(restored.input_head.bias, model.input_head.bias)
        with pytest.raises(AssertionError):
            parity(enc, restored, u, enc(u) + enc(u).sign())


def test_unpaired():
    a = dict(
        entry="a",
        split="test",
        route=DIRECT,
        budget="",
        teacher_sha256="q",
        bank="b",
        seed=1,
        tree_seed=2,
        replication=1,
    )
    for field in ("teacher_sha256", "bank", "seed", "tree_seed"):
        with pytest.raises(ValueError, match="Unpaired"):
            list(gaps([a, a | {"route": "cart", "budget": "selected", field: "wrong"}]))
