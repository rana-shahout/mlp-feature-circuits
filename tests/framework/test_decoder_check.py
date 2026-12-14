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
    model.encoder.scores = lambda x: x
    model.encoder.cutoff = torch.tensor(0.)
    model.input_head = torch.nn.Linear(4, 4)
    model.output_head = torch.nn.Linear(4, 2)
    suffix = torch.nn.Linear(4, 2)
    z = parity(model.encoder, model, u, u)
    with pytest.raises(ValueError):
        parity(model.encoder, model, u, torch.zeros_like(u))
    with pytest.raises(ValueError, match="Feature value mismatch"):
        parity(model.encoder, model, u, torch.nextafter(u, u * 2))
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
        with pytest.raises(ValueError, match="Feature value mismatch"):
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


def test_complete_report(tmp_path):
    """A synthetic one-panel fixture exercises both sites and all four route labels."""
    from src.framework.direction1.cart.report import write_csv
    from src.framework.direction1.artifacts import save_json, digest
    from src.framework.direction1.cart import decoder_check as dc

    raw = tmp_path / "run"
    bundle = tmp_path / "bundle"
    raw.mkdir()
    bundle.mkdir()
    (raw / "config.yaml").write_text("fixture")
    plan = dict(inventory={"dnf": ["raw", "sae", "tc"]}, sites=["x", "h1"], selection="fixture")
    choices = []
    metrics = []
    aggregate = []
    entries = []
    for j, (d, s, f) in enumerate(dc.cells(plan)):
        choice = dict(dataset=d, site=s, objective=f, trees={"selected": {"config": ["leaf", "4", "{}"]}})
        choices.append(choice)
        aggregate.append(dict(dataset=d, site=s, objective=f, study="leaf", split="test", accuracy=0.75))
        for i in range(5):
            name = f"{s}-{f}-{i}"
            e = dict(id=name, objective=f, replication=i)
            rows = []
            for role in ("fit", "validation", "test", "select"):
                a = dict(
                    dataset=d,
                    site=s,
                    objective=f,
                    replication=i,
                    split=role,
                    seed=i,
                    tree_seed=i,
                    teacher_sha256="teacher",
                    bank=role,
                    entry=name,
                    target_space="logits",
                    n_rows=10,
                    accuracy=0.75,
                    agreement=0.75,
                    nmse=0.32,
                    budget="",
                )
                rows.append(a | dict(route="teacher"))
                for label in ("selected", "unrestricted"):
                    c = a | dict(
                        route="cart", budget=label, options="{}", artifact_sha256=label, nodes=7, depth=3
                    )
                    metrics.append(c | dict(study="leaf"))
                    rows.append(c)
                if f != "raw":
                    rows.append(a | dict(route=dc.RECON if f == "sae" else dc.DIRECT, accuracy=0.80))
            entries.append((j, i, dict(entry=e, rows=rows, job="1", proof={}, host="test", cpu="test")))
    for n, data in [("metrics", metrics), ("aggregates", aggregate)]:
        write_csv(tmp_path / (n + ".csv"), data)
    for choice in choices:
        choice["source"] = dict(
            bundle=str(tmp_path),
            metrics=digest(tmp_path / "metrics.csv"),
            aggregates=digest(tmp_path / "aggregates.csv"),
        )
    for j, i, entry in entries:
        save_json(raw / f"{j}-{i}.json", entry | dict(choice=dc.study.identity(choices[j])))
    save_json(raw / "choices.json", choices)
    save_json(
        raw / "lock.json", dict(config=digest(raw / "config.yaml"), choices=digest(raw / "choices.json"))
    )
    dc.report(raw, plan, bundle)
    assert (bundle / "figures/dnf.png").is_file()
    assert "native head ahead" in (bundle / "SUMMARY.md").read_text()
