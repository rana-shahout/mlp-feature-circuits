import pytest
import torch

from src.framework.direction1.dictionary.gates import Jump, RecoveryJump
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.optimization import sparsity_schedule
from src.framework.direction1.dictionary.selection import selection_indices


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_recovery_jump(device):
    scores = torch.tensor([[0., .8, 1., 1.2, 2.]], device=device, requires_grad=True)
    threshold = torch.tensor(1., device=device, requires_grad=True)
    for gate, expected in ((Jump, [0, 0, 0, 1, 1]), (RecoveryJump, [0, 1, 1, 2, 1])):
        output = gate.apply(scores, threshold, 1., False)
        torch.testing.assert_close(output, scores.new_tensor([[0, 0, 0, 1.2, 2]]))
        dx, dt = torch.autograd.grad(output.sum(), (scores, threshold))
        torch.testing.assert_close(dx, scores.new_tensor([expected]))
        torch.testing.assert_close(dt, scores.new_tensor(-3.))


def make_model(family, gate="jump", **overrides):
    x = torch.arange(32, dtype=torch.float64).reshape(16, 2) / 10
    y = x[:, :1] * 2
    settings = dict(family=family, gate=gate, width=3, k=1, alpha=1., beta=1.,
                    bandwidth=.5, learned_center=False, normalization="none",
                    initialization="aligned", score_scale=.15, jump_penalty="tanh",
                    tanh_sharpness=5., batch=4)
    return Dictionary(x, y, settings | overrides), x


@pytest.mark.parametrize("family", ["tc", "sae", "oa", "joint"])
def test_penalty_value_and_gradients(family):
    model, _ = make_model(family)
    heads = model.heads()
    z = torch.full((2, 3), .12, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        for head, scale in heads:
            head.weight.fill_(scale / 2)
    r = torch.stack([(head.weight / scale).square().sum(0) for head, scale in heads]).sum(0).sqrt()
    expected = (5 * r * z).tanh()
    penalty = model.penalty(None, z)
    torch.testing.assert_close(penalty, expected.sum() / len(z))
    dz, *dw = torch.autograd.grad(penalty, (z, *(head.weight for head, _ in heads)))
    slope = 5 * (1 - expected.square()) / len(z)
    torch.testing.assert_close(dz, slope * r)
    for (head, scale), gradient in zip(heads, dw):
        torch.testing.assert_close(gradient, (slope * z).sum(0) * head.weight / (scale.square() * r))


@pytest.mark.parametrize("cutoff", [0., .12])
def test_batchtopk_transfer(cutoff):
    parent, x = make_model("joint", "batchtopk")
    parent.encoder.cutoff.fill_(cutoff)
    model, _ = make_model("joint", batchtopk_warm_start=True, jump_surrogate="recovery")
    model.initialize_from_batchtopk(parent.state_dict(), x)
    torch.testing.assert_close(model.encoder(x), parent.encoder(x), atol=0, rtol=0)
    torch.testing.assert_close(model.encoder.features(x, [2, 0]), model.encoder(x)[:, [2, 0]])
    for (head, _), (original, _) in zip(model.heads(), parent.heads()):
        torch.testing.assert_close(head.weight, original.weight)
        torch.testing.assert_close(head.bias, original.bias)


def test_ramp_checkpoint_eligibility():
    settings = dict(sparsity_schedule="fidelity_first", steps=100, sparsity_hold=10,
                    sparsity_adaptation=10, sparsity_warmup=100, selection_warmup=5,
                    lr_warmup=2, k=8)
    assert sparsity_schedule(settings, 5) == (0., "fidelity")
    assert sparsity_schedule(settings, 50) == (.5, "ramp")
    assert sparsity_schedule(settings, 90) == (1., "fixed")
    history = [{"step": step, "select": {"l0": 8, "main": loss}}
               for step, loss in ((1, .01), (15, .02), (100, .03))]
    assert selection_indices(history, settings, .1)["selected"] == 1
