from pathlib import Path

import pytest
import torch
import yaml

from src.framework.direction2.local import Deployment, compose, interfaces
from src.framework.direction2.train import fit, local_stage_support
from src.models import OriginalMLP


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("layer", [1, 2])
@pytest.mark.parametrize("family", ["sae", "tc", "oa", "joint"])
def test_native_layerwise_fit_and_resume(tmp_path, layer, family, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(71)
    teacher = OriginalMLP(5, 4, 3).eval().requires_grad_(False).to(device)
    inputs = torch.randn(48, 5).to(device)
    pairs = interfaces(teacher, inputs)
    bank = (*pairs[layer - 1], pairs[1][1])
    config = yaml.safe_load(Path("configs/framework/direction2-layerwise-v1.yaml").read_text())
    plan = config["training"] | dict(width=8, k=2, batch=16, warm_steps=6,
                                      refit_steps=4, evaluate_every=2, recovery_every=2,
                                      dead_after=16, checkpoint_every=1, oa_warmup=2)
    args = teacher, layer, bank, bank, family, plan, 173
    fit(*args, tmp_path / "resume.pt", "warm", native_local=True, stop=3)
    model, payload, _ = fit(*args, tmp_path / "resume.pt", "warm", native_local=True)
    _, reference, _ = fit(*args, tmp_path / "full.pt", "warm", native_local=True)
    torch.testing.assert_close(payload["C"], reference["C"], rtol=0, atol=0)
    support, _, _, _, blocked = local_stage_support(model, teacher, bank[0], .8, plan)
    assert not blocked
    model, payload, _ = fit(*args, tmp_path / "sparse.pt", "sparse",
                            base=model.state_dict(), support=support, native_local=True)
    if family == "joint":
        assert model.constraint_head is model.output_head.coordinate
        assert model.constraint_head is not model.input_head
    decoder = payload["decoder"]
    induced = model.W.cpu().double() @ decoder["weight"]
    torch.testing.assert_close(induced, payload["C"].double(), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(model.b.cpu().double() + model.W.cpu().double() @ decoder["bias"],
                               payload["bias"].double(), rtol=2e-6, atol=2e-6)
    assert not payload["C"][~support.cpu()].count_nonzero()
    dense = Deployment(payload)
    sparse = Deployment(payload, sparse=True, static=True)
    x = bank[0][:12].cpu()
    torch.testing.assert_close(dense(x), sparse(x))
    torch.testing.assert_close(dense(x[:1]), dense(x)[:1])
    torch.testing.assert_close(dense(x.flip(0)), dense(x).flip(0))


def test_compose_uses_replaced_hidden():
    torch.manual_seed(3)
    teacher = OriginalMLP(5, 4, 3)
    x = torch.randn(8, 5)
    first = lambda inputs: teacher.W1(inputs) + 2
    second = lambda hidden: teacher.W2(hidden) - 1
    torch.testing.assert_close(compose(teacher, x, first), teacher.W2(first(x).relu()))
    torch.testing.assert_close(compose(teacher, x, second=second), second(teacher.W1(x).relu()))
    torch.testing.assert_close(compose(teacher, x, first, second), second(first(x).relu()))


def test_rank_exhaustion_and_exact_column_omission(tmp_path):
    torch.manual_seed(17)
    teacher = OriginalMLP(5, 4, 2).eval().requires_grad_(False)
    inputs = torch.randn(32, 5)
    hidden, output = interfaces(teacher, inputs)[1]
    bank = hidden, output, output
    config = yaml.safe_load(Path("configs/framework/direction2-layerwise-v1.yaml").read_text())
    plan = config["training"] | dict(width=4, k=2, batch=16, warm_steps=2, evaluate_every=2)
    args = teacher, 2, bank, bank, "tc", plan, 29
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[:, 0] = False
    _, payload, _ = fit(*args, tmp_path / "omit.pt", "omit", support=mask, native_local=True)
    omitted = Deployment(payload, static=True, sparse=True)
    assert omitted.columns.tolist() == [1, 2, 3]
    torch.testing.assert_close(omitted(hidden), Deployment(payload)(hidden))

    # Identical output rows make forbidding just one row exhaust the image.
    with torch.no_grad():
        teacher.W2.weight[1].copy_(teacher.W2.weight[0])
    output = teacher.W2(hidden).detach()
    mask[1, 0] = True
    bank = hidden, output, output
    with pytest.raises(ValueError, match="effective computation subspace"):
        fit(teacher, 2, bank, bank, "tc", plan, 29, tmp_path / "rank.pt", "rank",
            support=mask, native_local=True)


def test_layerwise_metrics_and_complete_cost():
    from src.framework.direction2.layerwise_report import costs, quality
    from src.framework.direction1.dictionary.gates import Encoder

    teacher = OriginalMLP(5, 4, 2)
    y = torch.tensor([[2., 1.], [0., 1.]])
    cls = quality(y.flip(0), y, torch.tensor([0, 1]), 1.)
    assert cls == {"output_nmse": 2., "accuracy": 0., "agreement": 0.}
    reg = quality(y, y, y + 1, 1., 2.)
    assert reg == {"output_nmse": 0., "true_nmse": .5, "mae": 1.}
    enc = Encoder(5, 3, "batchtopk", 1, torch.zeros(5), .5, False)
    c = torch.tensor([[1., 0., 0.], [0., 0., 2.], [0., 0., 0.], [0., 0., 3.]])
    deployment = Deployment({"encoder": enc, "C": c, "bias": torch.zeros(4)},
                            static=True, sparse=True)
    assert costs(teacher, (None, None))["executed_macs"] == 28
    result = costs(teacher, (deployment, None))
    assert result["reference_macs"] == 5 * 3 + 3 + 4 * 2
    assert result["executed_macs"] == 5 * 2 + 3 + 4 * 2
    assert result["csr_index_bytes"] > 0


def test_export_accounts_for_float32_readout_rounding(monkeypatch):
    from src.framework.direction2.local import NativeLocalDictionary

    torch.manual_seed(187)
    teacher = OriginalMLP(5, 256, 3).eval().requires_grad_(False)
    hidden, output = interfaces(teacher, torch.randn(32, 5))[1]
    config = yaml.safe_load(Path("configs/framework/direction2-layerwise-v1.yaml").read_text())
    model = NativeLocalDictionary(teacher, 2, hidden, output, output, "sae",
                                  config["training"] | dict(width=8, k=2))
    with torch.no_grad():
        model.input_head.weight[:, 0].fill_(1.)
        teacher_row = torch.tensor([1., -1.]).repeat(128) * 10
        model.W[0].copy_(teacher_row)
        exact_c, exact_b = model.readout()
        approximate_c = exact_c.clone()
        approximate_c[0, 0] += 4e-6
    monkeypatch.setattr(model, "readout", lambda: (approximate_c, exact_b))
    payload = model.certified_export(torch.ones(4, 8), atol=2e-6, rtol=2e-6)
    assert payload["C"][0, 0] == 0
    approximate_c[0, 0] += 1
    with pytest.raises(ValueError, match="disagrees"):
        model.certified_export(torch.ones(4, 8), atol=2e-6, rtol=2e-6)
