import numpy as np
import pytest
import torch
from sklearn.tree import DecisionTreeRegressor

from src.framework.benchmarks import BENCHMARKS, GELU, SWIGLU, make_dataset, make_teacher
from src.framework.methods import Affine, Dictionary, Tree, compile_native, project_atoms, topk


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_disjoint_groups(benchmark):
    dataset = make_dataset(benchmark, 1043, 43, sequence_sizes=(100, 50, 50))
    groups = [set(split.groups) for split in (dataset.fit, dataset.select, dataset.test)]
    assert len(set.union(*groups)) == sum(map(len, groups))
    if benchmark == BENCHMARKS[0]:
        assert [len(split.inputs) for split in (dataset.fit, dataset.select, dataset.test)] == [128, 64, 64]


def test_topk_ties_and_zero_scores():
    scores = torch.tensor([[2., 2., -5., 1., 0.]])
    torch.testing.assert_close(topk(scores, 1), torch.tensor([[2., 0., 0., 0., 0.]]))
    assert topk(scores, 0).count_nonzero() == 0
    torch.testing.assert_close(topk(scores, 5), scores.relu())


def test_tree_threshold_and_vector_output():
    x = torch.tensor([[0.], [1.], [2.], [3.]])
    y = torch.cat((x, -x), dim=-1)
    estimator = DecisionTreeRegressor(max_depth=2).fit(x, y)
    tree = Tree.from_estimator(estimator)
    probes = torch.tensor([[0.500000001], [1.5], [2.5]], dtype=torch.float64)
    np.testing.assert_allclose(tree(probes).numpy(), estimator.predict(probes))


def test_constrained_decoder():
    weight = torch.eye(3, dtype=torch.float64)
    decoder = torch.ones((3, 2), dtype=torch.float64)
    mask = torch.tensor([[True, False], [True, False], [False, True]])
    projected = project_atoms(weight, decoder, mask, 1e-12)
    torch.testing.assert_close((weight @ projected)[mask], torch.zeros(3, dtype=weight.dtype))
    torch.testing.assert_close(projected.norm(dim=0), torch.ones(2, dtype=weight.dtype))
    with pytest.raises(ValueError, match="annihilates"):
        project_atoms(weight, decoder, torch.ones_like(mask), 1e-12)


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_compiled_identity(benchmark, monkeypatch):
    model = make_teacher(benchmark).double()
    bank, down = model.operators()

    def identity(width):
        operator = Affine(torch.eye(width, dtype=torch.float64), torch.zeros(width, dtype=torch.float64))
        return Dictionary(operator, operator.bias, operator, None, rectify=False)

    x = torch.randn(3, bank.up.weight.shape[1], dtype=torch.float64)
    expected = model.region(x)
    program = compile_native(identity(x.shape[-1]), identity(len(bank.up.bias)), bank, down)
    monkeypatch.setattr(model.region, "forward", lambda _: pytest.fail("called original region"))
    torch.testing.assert_close(program(x), expected)


@pytest.mark.parametrize("benchmark", [GELU, SWIGLU])
def test_causal_lookup_prefix(benchmark):
    model = make_teacher(benchmark).eval()
    x = torch.zeros((2, 12), dtype=torch.long)
    changed = x.clone()
    changed[:, -1] = 7
    torch.testing.assert_close(model.prefix(x)[:, :-1], model.prefix(changed)[:, :-1])
    assert model(x).shape == (2, 32)


def test_fit_three_directions():
    from src.framework.fitting import capture, fit_bridges, fit_features, fit_tree, induced

    benchmark = BENCHMARKS[0]
    teacher = make_teacher(benchmark).eval().requires_grad_(False)
    data = make_dataset(benchmark, 1043, 43)
    fit = capture(teacher, data.fit.inputs, 128)
    select = capture(teacher, data.select.inputs, 64)
    before = {key: value.clone() for key, value in teacher.state_dict().items()}
    source = fit_features(fit.inputs, select.inputs, 2, 31)
    hidden = fit_features(fit.hidden, select.hidden, 2, 32)
    bank, down = teacher.operators()
    programs = [fit_tree(fit, source, 2, 42), induced(source, bank, down, "up")]
    programs.extend(program for _, _, program in fit_bridges(fit, source, hidden, bank, down))
    for program in programs:
        prediction = program(select.inputs)
        assert prediction.shape == select.outputs.shape
        assert prediction.isfinite().all()
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(before[key], value, rtol=0, atol=0)


def test_persistent_edit_noop_and_original_unchanged():
    from src.framework.editing import fit_edits, request
    from src.framework.fitting import capture, fit_tree

    benchmark = BENCHMARKS[0]
    teacher = make_teacher(benchmark).requires_grad_(False)
    dataset = make_dataset(benchmark, 1043, 43)
    fit, select = dataset.fit.inputs, dataset.select.inputs
    original = fit_tree(capture(teacher, fit, 128), None, 2, 43)
    before = original(select).clone()
    patches = list(fit_edits(teacher, original, fit, select, 43, updates=1))
    assert len(patches) == 24
    for patch, edited in patches:
        if patch["budget"] == 0:
            torch.testing.assert_close(edited(select), before)
    torch.testing.assert_close(original(select), before)
    assert sum(int(request(torch.cat((fit, select, dataset.test.inputs)), clause)[0].sum())
               for clause in range(3)) == 108


def test_dense_bridge_exports_without_teacher_calls(monkeypatch):
    from src.framework.fitting import capture, fit_dense_bridge, fit_features

    benchmark = BENCHMARKS[0]
    teacher = make_teacher(benchmark).eval().requires_grad_(False)
    data = make_dataset(benchmark, 1043, 43)
    fit = capture(teacher, data.fit.inputs, 128)
    select = capture(teacher, data.select.inputs, 64)
    source = fit_features(fit.inputs, select.inputs, 2, 31)
    target = fit_features(fit.hidden, select.hidden, 2, 32)
    _, down = teacher.operators()
    program = fit_dense_bridge(fit, select, source, target, down, 2, 41)
    monkeypatch.setattr(teacher.region, "forward", lambda _: pytest.fail("called teacher"))
    assert program(select.inputs).shape == select.outputs.shape


@pytest.mark.cuda
def test_cuda_topk_ties_and_compiled_swiglu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model = make_teacher(SWIGLU).cuda().eval()
    bank, down = model.operators()
    x = torch.randn(2, 12, 32, device="cuda")
    scores = torch.tensor([[2., 2., 1.]], device="cuda")
    torch.testing.assert_close(topk(scores, 1).cpu(), topk(scores.cpu(), 1))

    def identity(width):
        op = Affine(torch.eye(width, device="cuda"), x.new_zeros(width))
        return Dictionary(op, op.bias, op, None, rectify=False)

    program = compile_native(identity(32), identity(128), bank, down)
    torch.testing.assert_close(program(x), model.region(x))
