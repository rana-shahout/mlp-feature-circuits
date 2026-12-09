import pytest
import torch
import yaml

from src.framework.direction1.dictionary.checkpoints import load_dictionary, load_encoder
from src.framework.direction1.dictionary.evaluation import evaluate
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.optimization import fit
from src.framework.direction1.dictionary.prepost import settings
from src.framework.direction1.training import cpu_state, save_torch
from src.models import OriginalMLP


@pytest.fixture
def fixture():
    torch.manual_seed(23)
    teacher = OriginalMLP(3, 4, 2).double().eval().requires_grad_(False)
    x = torch.randn(60, 3, dtype=torch.float64) * 2 + 1
    y = teacher(x)
    plan = yaml.safe_load(open("configs/framework/prepost-crosscoder-v1.yaml"))
    plan.update(max_steps=8, evaluate_every=2, sparsity_warmup=2, batch=12)
    return teacher, x, y, plan, settings(plan, len(x), 10, .005, 9)


def test_loss_and_scale(fixture):
    teacher, x, y, _, opts = fixture
    model = Dictionary(x, y, opts)
    z = model.encoder(x)
    alternate = Dictionary(x, 2*y+1, opts)
    alternate.encoder.load_state_dict(model.encoder.state_dict())
    torch.testing.assert_close(alternate.encoder(x), z)
    for head, scale in model.heads():
        head.weight.data.zero_()
    dx, sx = model.heads()[0]
    dy, sy = model.heads()[1]
    dx.weight.data[0, 0] = sx*3
    dy.weight.data[0, 0] = sy*4
    dy.weight.data[0, 1] = sy*2
    dx.weight.data[0, 2] = sx*1e-24
    z = model.encoder(x)
    torch.testing.assert_close(model.penalty(z, z), (7*z[:, 0]+2*z[:, 1]).mean())
    terms, xhat, yhat = model.terms(None, x, y, z)
    for loss, pred, target in [(terms["lx"], xhat, x), (terms["ly"], yhat, y)]:
        expected = (pred-target).square().sum(1).mean() / (target-target.mean(0)).square().sum(1).mean()
        torch.testing.assert_close(loss, expected)
    norm_grads = torch.autograd.grad(model.penalty(z, z), (dx.weight, dy.weight), retain_graph=True)
    assert all(g[:, 0].abs().sum() > 0 for g in norm_grads)
    assert all(g.isfinite().all() for g in norm_grads)
    penalty = model.penalty(z, z).detach()
    (terms["main"] + .005 * model.penalty(z, z)).backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    with torch.no_grad():
        model.encoder.affine.weight[0].mul_(3)
        model.encoder.affine.bias[0].mul_(3)
        dx.weight[:, 0].div_(3)
        dy.weight[:, 0].div_(3)
        zx = model.encoder(x)
        torch.testing.assert_close(dx(zx), xhat)
        torch.testing.assert_close(dy(zx), yhat)
        torch.testing.assert_close(model.penalty(zx, zx), penalty)
    with pytest.raises(ValueError, match="FIT target variance"):
        Dictionary(x, y*0, opts)
    with pytest.raises(ValueError, match="Invalid pre/post"):
        Dictionary(x, y, opts | {"normalization": "unit"})


def test_analytic_pipeline_and_export(fixture, tmp_path):
    teacher, x, y, _, opts = fixture
    model = Dictionary(x, y, opts)
    eye = torch.eye(3, dtype=x.dtype)
    with torch.no_grad():
        affine = model.encoder.affine
        affine.weight.copy_(torch.cat((eye, -eye, teacher.W1.weight)))
        affine.bias.copy_(affine.weight @ model.encoder.center + torch.cat((x.new_zeros(6), teacher.W1.bias)))
        model.input_head.weight.copy_(torch.cat((eye, -eye, x.new_zeros(3, 4)), 1))
        model.input_head.bias.zero_()
        model.output_head.weight.copy_(torch.cat((x.new_zeros(2, 6), teacher.W2.weight), 1))
        model.output_head.bias.copy_(teacher.W2.bias)
    metrics = evaluate(model, teacher, x, y, 17)
    assert max(metrics[k] for k in ("lx", "ly", "oa")) < 1e-25
    ids = [0, 6, 9]
    z = model.encoder(x)
    torch.testing.assert_close(model.encoder.features(x, ids), z[:, ids])
    torch.testing.assert_close(torch.cat([model.encoder(chunk) for chunk in x.split(7)]), z)
    path = tmp_path / "state.pt"
    save_torch(path, dict(identity=dict(version=3, settings=opts), best=cpu_state(model), bandwidth=1.))
    loaded = load_dictionary(path, x, y)
    torch.testing.assert_close(loaded.output_head(loaded.encoder(x)), y)
    save_torch(tmp_path / "encoder.pt", model.encoder.export())
    torch.testing.assert_close(load_encoder(tmp_path / "encoder.pt")(x), z)


def test_resume_exact(fixture, tmp_path):
    teacher, x, y, plan, opts = fixture
    args = (opts, {"data": "fixture"}, plan["targets"], teacher, x[:40], y[:40], x[40:], y[40:])
    teacher_state = cpu_state(teacher)
    reference, resumed = tmp_path / "reference.pt", tmp_path / "resume.pt"
    fit(*args, reference)
    fit(*args, resumed, stop=4)
    fit(*args, resumed)
    a, b = [torch.load(p, weights_only=True) for p in (reference, resumed)]
    for key in ("current", "best", "optimizer", "sampler", "best_index", "step"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert a["identity"] == b["identity"]
    torch.testing.assert_close(cpu_state(teacher), teacher_state, rtol=0, atol=0)
    with pytest.raises(ValueError, match="identity"):
        fit(opts | {"lambda": .02}, *args[1:], resumed)
