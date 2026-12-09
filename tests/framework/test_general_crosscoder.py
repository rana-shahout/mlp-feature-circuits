import pytest
import torch
import yaml

from src.framework.direction1.dictionary.general_activations import cached_split, collect
from src.framework.direction1.dictionary.general_crosscoder import GeneralCrosscoder, load_crosscoder
from src.framework.direction1.dictionary.general_training import evaluate, optimize
from src.framework.direction1.training import cpu_state, save_torch
from src.models import OriginalMLP


@pytest.fixture
def fixture():
    torch.manual_seed(39)
    teacher = OriginalMLP(3, 5, 2).double().eval().requires_grad_(False)
    x = torch.randn(30, 3, dtype=torch.double)
    samples = collect(teacher, x, ("input", "hidden_post_relu", "output"))
    model = GeneralCrosscoder({k:v.shape[1] for k,v in samples.items()}, 20, dtype=x.dtype)
    model.fit_normalization(samples)
    return teacher, samples, model


def test_all_sites_sum_before_relu(fixture):
    _, sites, model = fixture
    with torch.no_grad():
        model.encoder.weight.fill_(.25)
        model.encoder.bias.fill_(1.)
    normalized = model.normalized(sites)
    ref = (normalized @ model.encoder.weight.T + model.encoder.bias).relu()
    torch.testing.assert_close(model.encode(dict(reversed(list(sites.items())))), ref)
    zeros = model.unpack(model.mean.unsqueeze(0))
    assert torch.all(model.encode(zeros) == 1.)
    for i, site in enumerate(model.sites):
        changed = dict(zeros)
        changed[site] = zeros[site] + model.scale[i]
        torch.testing.assert_close(model.encode(changed), torch.full_like(ref[:1], 1+.25*model.dimensions[i]))
    z, decoded = model(sites)
    assert {k:v.shape for k,v in decoded.items()} == {k:v.shape for k,v in sites.items()}
    model.losses(model.decoder(z), normalized).sum().backward()
    for block in model.encoder.weight.grad.split(model.dimensions, dim=1) + model.decoder.weight.grad.split(model.dimensions):
        assert block.abs().sum() > 0
    with pytest.raises(ValueError, match="missing"):
        model.encode({"input": sites["input"]})
    with pytest.raises(ValueError, match="batch sizes"):
        model.encode(sites | {"input": sites["input"][:2]})
    with pytest.raises(ValueError, match="shape"):
        model.encode(sites | {"input": sites["input"][:, :2]})


def test_norm_sum_gradient_and_scaling(fixture):
    _, sites, model = fixture
    with torch.no_grad():
        model.decoder.weight[:, 0].zero_()
        model.decoder.weight[0, 0] = 3
        model.decoder.weight[3, 0] = 4
    z = torch.zeros(1, model.width, dtype=torch.double)
    z[0, 0] = 2
    loss = model.penalty(z)
    assert loss == 14
    loss.backward()
    expected = torch.zeros_like(model.decoder.weight)
    expected[0, 0] = expected[3, 0] = 2
    torch.testing.assert_close(model.decoder.weight.grad, expected)
    codes, reconstruction = model(sites)
    penalty = model.penalty(codes)
    with torch.no_grad():
        model.encoder.weight[0].mul_(4)
        model.encoder.bias[0].mul_(4)
        model.decoder.weight[:, 0].div_(4)
    new_codes, new_reconstruction = model(sites)
    torch.testing.assert_close(reconstruction, new_reconstruction)
    torch.testing.assert_close(penalty, model.penalty(new_codes))


def test_exact_normalization_selection_and_export(fixture, tmp_path):
    _, sites, model = fixture
    with torch.no_grad():
        eye = torch.eye(10, dtype=torch.double)
        model.encoder.weight.copy_(torch.cat((eye,-eye)))
        model.decoder.weight.copy_(torch.cat((eye,-eye), dim=1))
        model.encoder.bias.zero_()
        model.decoder.bias.zero_()
    z, reconstructed = model(sites)
    torch.testing.assert_close(reconstructed, sites, atol=1e-14, rtol=1e-14)
    x = model.normalized(sites)
    assert max(evaluate(model, x, 7)["nmse"].values()) < 1e-28
    torch.testing.assert_close(model.encode(sites, [1,9]), z[:,[1,9]])
    torch.testing.assert_close(torch.cat([model.encode({k:v[i:i+7] for k,v in sites.items()})
                                         for i in range(0,len(z),7)]), z)
    for i, block in enumerate(x.split(model.dimensions, dim=1)):
        torch.testing.assert_close(block.mean(0), torch.zeros_like(block.mean(0)))
        assert float(block.square().sum(1).mean()) == pytest.approx(1)
        assert model.scale[i] > 0
    path = tmp_path / "export.pt"
    save_torch(path, model.artifact())
    loaded = load_crosscoder(path)
    assert loaded.sites == model.sites
    torch.testing.assert_close(loaded(sites), model(sites))
    with pytest.raises(ValueError, match="already frozen"):
        loaded.fit_normalization({k:v+10 for k,v in sites.items()})
    one = GeneralCrosscoder({"x":3}, 4, dtype=torch.double)
    with pytest.raises(ValueError, match="site x"):
        one.fit_normalization({"x":torch.zeros_like(sites["input"])})
    one.fit_normalization({"x":sites["input"]})
    v = (sites["input"]-one.mean)/one.scale
    code, output = one({"x":sites["input"]})
    torch.testing.assert_close(code, one.encoder(v).relu())
    torch.testing.assert_close(output["x"], one.decoder(code)*one.scale+one.mean)


def test_cache_and_exact_resume(fixture, tmp_path):
    teacher, sites, _ = fixture
    before = cpu_state(teacher)
    ids = torch.arange(30).flip(0)
    x, y = sites["input"], sites["output"]
    payload, proof = cached_split(tmp_path, {"split":"fit"}, teacher, x, y, y, ids, tuple(sites))
    repeated, same_proof = cached_split(tmp_path, {"split":"fit"}, teacher, x, y, y, ids, tuple(sites))
    assert proof == same_proof
    torch.testing.assert_close(payload, repeated)
    torch.testing.assert_close(payload["ids"], ids)
    torch.testing.assert_close(payload["activations"], sites)
    with pytest.raises(AssertionError):
        cached_split(tmp_path, {"split":"fit"}, teacher, x, y, y, ids.flip(0), tuple(sites))
    plan = yaml.safe_load(open("configs/framework/general-crosscoder-v1.yaml"))
    plan.update(batch=8, eval_batch=7)
    args = ({"fit":payload,"select":payload},
            {"width":12,"lambda":.01,"seed":432,"steps":8,"warmup":2,"evaluate":2}, plan)
    _, expected, _, _ = optimize(*args, tmp_path/"whole.pt")
    optimize(*args, tmp_path/"resumed.pt", stop=4)
    _, resumed, _, _ = optimize(*args, tmp_path/"resumed.pt")
    for key in ("optimizer","sampler","step"):
        torch.testing.assert_close(expected[key], resumed[key], rtol=0, atol=0)
    for key in ("selected","final"):
        torch.testing.assert_close(expected[key]["state"], resumed[key]["state"], rtol=0, atol=0)
    torch.testing.assert_close(cpu_state(teacher), before, rtol=0, atol=0)
    torch.testing.assert_close(teacher(x), y, rtol=0, atol=0)
