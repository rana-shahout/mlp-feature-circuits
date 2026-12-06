import itertools
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.dictionary.checkpoints import load_dictionary
from src.framework.direction1.dictionary.campaign import FAMILIES, GATES, parameters
from src.framework.direction1.dictionary.gates import Jump, batch_topk, topk
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.optimization import fit
from src.framework.direction1.trees import Replacement, fit_tree
from src.framework.methods import topk as reference
from src.models import OriginalMLP


PLAN = yaml.safe_load(Path("configs/framework/dictionary-v3/development.yaml").read_text())


def config(family, gate, **overrides):
    return parameters(PLAN, family, gate, 8, 3, 43, steps=6, min_steps=2,
                      eval_every=2, batch=8, lr_warmup=0, sparsity_warmup=0,
                      dead_after=12, **{"lambda": .015 if gate in ("relu", "jump") else 0}) | overrides


def fixture():
    torch.manual_seed(1)
    x = torch.randn(40,5)
    teacher = OriginalMLP(5,7,3).requires_grad_(False)
    return x, teacher(x), teacher


@pytest.mark.parametrize("family,gate",list(itertools.product(FAMILIES,GATES)))
def test_training_export_and_tree(tmp_path,family,gate):
    x,y,teacher = fixture()
    p=config(family,gate)
    m, history, _, _=fit(p,{"teacher":"fixture"},PLAN["targets"],teacher,x[:32],y[:32],x[32:],y[32:],tmp_path/"model.pt")
    assert len(history)>=3 and history[-1]["optimization"]["grad"]>0
    assert all(parameter.grad is None for parameter in teacher.parameters())
    torch.testing.assert_close(m.norm_squared(),torch.ones(8),atol=1e-5,rtol=1e-5)
    e=m.encoder.export()
    torch.save(e,tmp_path/"encoder.pt")
    loaded=torch.load(tmp_path/"encoder.pt",weights_only=False)
    torch.testing.assert_close(loaded(x[0:1]),loaded(x)[0:1])
    torch.testing.assert_close(e(x),loaded(x))
    tree,_=fit_tree(dict(max_depth=None,max_leaf_nodes=4,min_samples_leaf=1,pruning_quantile=None),
                    loaded(x[:32]).numpy(),y[:32].numpy(),43)
    joblib.dump(Replacement(loaded,tree),tmp_path/"tree")
    np.testing.assert_allclose(joblib.load(tmp_path/"tree").predict(x[32:].numpy()),
                               tree.predict(e(x[32:]).numpy()))
    if gate=="jump":
        assert any(row["optimization"]["threshold_grad"] > 0 for row in history[1:])


def test_gates_and_surrogate_gradients():
    x=torch.tensor([[2.,2.,2.,1.],[0.,0.,0.,0.]])
    torch.testing.assert_close(topk(x,2),reference(x,2))
    assert torch.count_nonzero(batch_topk(x,1)[0])==2
    scores=torch.tensor([[.9,1.05,1.5]],requires_grad=True)
    theta=torch.ones(3,requires_grad=True)
    y=Jump.apply(scores,theta,.4,False)
    torch.testing.assert_close(y,torch.tensor([[0.,1.05,1.5]]))
    y.sum().backward()
    torch.testing.assert_close(scores.grad,torch.tensor([[0.,1.,1.]]))
    torch.testing.assert_close(theta.grad,torch.tensor([-2.5,-2.5,0.]))
    theta.grad=None
    Jump.apply(scores,theta,.4,True).sum().backward()
    torch.testing.assert_close(theta.grad,torch.tensor([-2.5,-2.5,0.]))


@pytest.mark.parametrize("family",FAMILIES)
def test_objectives_and_auxiliary(family):
    x,y,teacher=fixture()
    model=Dictionary(x,y,config(family,"topk",alpha=.4,beta=.7))
    scores=model.encoder.scores(x)
    z=model.encoder.activate(scores)
    terms, rx, ry=model.terms(teacher,x,y,z)
    lx=None if rx is None else (rx-x).square().mean()/model.variance[0]
    ly=None if ry is None else (ry-y).square().mean()/model.variance[1]
    wanted={"sae":lambda:lx,"tc":lambda:ly,
            "oa":lambda:.4*lx+.7*(teacher(rx)-y).square().mean()/model.variance[1],
            "joint":lambda:.4*lx+.7*ly}[family]()
    torch.testing.assert_close(terms["main"],wanted)
    terms["main"].backward(retain_graph=True)
    assert model.encoder.affine.weight.grad.norm()>0
    model.zero_grad(set_to_none=True)
    dead=torch.tensor([True]+[False]*7)
    assert model.residual_loss(x,y,rx,ry,scores,~torch.ones_like(dead))==0
    model.residual_loss(x,y,rx,ry,scores,dead).backward()
    assert model.encoder.affine.weight.grad[0].norm()>0
    assert model.encoder.affine.weight.grad[1:].count_nonzero()==0
    for head,_ in model.heads():
        assert head.bias.grad is None
        assert head.weight.grad[:,0].norm()>0


def test_joint_normalization_and_scale_invariance():
    x,y,_=fixture()
    m=Dictionary(x,y,config("joint","relu",normalization="weighted_l1"))
    z=m.encoder(x)
    value=m.penalty(m.encoder.scores(x),z)
    ratio=m.input_head.weight.norm(dim=0)/m.output_head.weight.norm(dim=0)
    m.settings["normalization"]="unit"
    m.normalize()
    torch.testing.assert_close(ratio,m.input_head.weight.norm(dim=0)/m.output_head.weight.norm(dim=0))
    torch.testing.assert_close(m.norm_squared(),torch.ones(8))
    m.settings["normalization"]="weighted_l1"
    before=m.penalty(m.encoder.scores(x),z)
    with torch.no_grad():
        for head,_ in m.heads():
            head.weight.mul_(2)
    torch.testing.assert_close(before,m.penalty(m.encoder.scores(x),z/2))
    assert value > 0
    for alpha,beta in ((0,1),(1,0)):
        endpoint=Dictionary(x,y,config("joint","relu",alpha=alpha,beta=beta))
        assert len(endpoint.heads())==1


def test_resume_and_selective_features(tmp_path):
    x,y,teacher=fixture()
    p=config("joint","batchtopk")
    args=(p,{"teacher":"fixture"},PLAN["targets"],teacher,x[:32],y[:32],x[32:],y[32:])
    fit(*args,tmp_path/"resume.pt",stop=2)
    resumed,_,_,_=fit(*args,tmp_path/"resume.pt")
    direct,_,_,_=fit(*args,tmp_path/"direct.pt")
    torch.testing.assert_close(resumed.encoder(x),direct.encoder(x),rtol=0,atol=0)
    torch.testing.assert_close(resumed.encoder(x)[:,[1,4]],resumed.encoder.features(x,[1,4]))
    restored = load_dictionary(tmp_path / "resume.pt", x[:32], y[:32])
    torch.testing.assert_close(restored.encoder(x), resumed.encoder(x), rtol=0, atol=0)

    with pytest.raises(ValueError,match="identity"):
        fit(p,{"teacher":"different"},PLAN["targets"],teacher,x[:32],y[:32],x[32:],y[32:],tmp_path/"resume.pt")


def test_v2_checkpoint_loader(tmp_path):
    x, y, _ = fixture()
    p = config("joint", "jump")
    model = Dictionary(x, y, p)
    path = tmp_path / "v2.pt"
    torch.save(dict(identity=dict(version=2, configuration=p), best=model.state_dict(),
                    bandwidth=model.encoder.bandwidth), path)
    restored = load_dictionary(path, x, y)
    torch.testing.assert_close(restored.encoder(x), model.encoder(x), rtol=0, atol=0)


def test_legacy_encoder_import_for_pickles():
    from src.framework.direction1.dictionary.gates import Encoder
    from src.framework.direction1.dictionary_v2.gates import Encoder as LegacyEncoder

    assert LegacyEncoder is Encoder
