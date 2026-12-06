import numpy as np
import pytest
import torch

from src.framework.direction2.local import (
    Deployment, LocalDictionary, compose, export, interfaces, native_support,
    null_projectors, suffix,
)
from src.framework.direction2.train import fit
from src.models import OriginalMLP


def fixture():
    torch.manual_seed(4)
    teacher=OriginalMLP(5,8,3).requires_grad_(False)
    x=torch.randn(96,5)
    local=interfaces(teacher,x)
    y=teacher(x)
    plan=dict(width=8,k=3,aux_k=2,rank_rtol=1e-8,zero_tolerance=3e-6,lr=.003,
              warm_steps=6,refit_steps=6,batch=16,lr_warmup=1,evaluate_every=2,
              calibration_rows=31,dead_after=20,aux=.03125)
    return teacher,x,local,y,plan


@pytest.mark.parametrize("family",["sae","tc","oa","joint"])
@pytest.mark.parametrize("layer",[1,2])
def test_local_interfaces_and_losses(family,layer):
    teacher,x,local,y,plan=fixture()
    u,a=local[layer-1]
    model=LocalDictionary(teacher,layer,u,a,y,family,plan)
    torch.testing.assert_close(model.encoder.center,u.mean(0))
    torch.testing.assert_close(model.variance[1],a.var(0,unbiased=False).mean())
    torch.testing.assert_close(local[0][1].relu(),local[1][0])
    torch.testing.assert_close(compose(teacher,x),y)
    z=model.encoder(u)
    terms,recon,pred=model.losses(teacher,u,a,y,z)
    if model.native:
        torch.testing.assert_close(pred,(teacher.W1 if layer==1 else teacher.W2)(recon))
    if family=="joint":
        assert model.input_head.weight.data_ptr()!=model.output_head.weight.data_ptr()
    pre=((pred-a)**2).mean()/model.variance[1]
    end=((suffix(teacher,layer,pred)-y)**2).mean()/model.log_variance
    torch.testing.assert_close(terms["pre"],pre)
    torch.testing.assert_close(terms["end"],end)
    if family=="oa":
        grad=torch.autograd.grad(terms["end"],model.encoder.affine.weight)[0]
        assert grad.norm()>0 and all(p.grad is None for p in teacher.parameters())
    native=Deployment(export(model,3e-6))
    torch.testing.assert_close(native(u),pred)


def test_nir_nullspace_reference_and_infeasibility():
    teacher,_,local,y,plan=fixture()
    x,a=local[0]
    m=LocalDictionary(teacher,1,x,a,y,"oa",plan)
    support=torch.ones_like(m.support)
    support[:3,0]=False
    projection,rank=null_projectors(m.W,support,1e-8)
    _,s,vh=np.linalg.svd(m.W[:3].numpy().astype(np.float64),full_matrices=True)
    basis=vh[int((s>max(1e-13,s[0]*1e-8)).sum()):]
    np.testing.assert_allclose(projection[0].numpy(),basis.T@basis,atol=1e-10)
    assert rank[0]==3
    with torch.no_grad():
        constrained,ranks,missing=native_support(m,x,m.encoder(x),teacher,48,1e-8)
    assert missing and int(ranks.max())<m.W.shape[1]
    assert constrained.sum()>m.support.numel()-48


@pytest.mark.parametrize("family",["oa","tc","joint"])
def test_actual_adam_constraints_and_resume(tmp_path,family):
    teacher,_,local,y,plan=fixture()
    x,a=local[0]
    train=tuple(t[:64] for t in (x,a,y))
    select=tuple(t[64:] for t in (x,a,y))
    warm,_,_=fit(teacher,1,train,select,family,plan,4,tmp_path/"warm",{"arm":"warm"})
    original=warm.state_dict()
    support=torch.ones_like(warm.support)
    support[:2,:]=False
    args=(teacher,1,train,select,family,plan,4)
    options=dict(base=original,support=support)
    fit(*args,tmp_path/"resume",{"arm":"branch"},stop=2,**options)
    model,payload,_=fit(*args,tmp_path/"resume",{"arm":"branch"},**options)
    _,direct,_=fit(*args,tmp_path/"direct",{"arm":"branch"},**options)
    torch.testing.assert_close(payload["C"],direct["C"],rtol=0,atol=0)
    assert payload["C"][~support].count_nonzero()==0
    assert model.readout()[0][~support].abs().max()<3e-6
    assert payload["training_dead"]>=0
    if model.native:
        assert model.input_head.weight.norm(dim=0).min()>0
    eager=Deployment(payload)
    sparse=Deployment(payload,static=True,sparse=True)
    torch.testing.assert_close(eager(x),sparse(x))
    torch.testing.assert_close(sparse(x),torch.cat([sparse(t) for t in x.split(11)]))
    z=payload["encoder"](x)
    torch.testing.assert_close(payload["encoder"].features(x,[1,5]),z[:,[1,5]])
    with pytest.raises(ValueError,match="identity"):
        fit(*args,tmp_path/"resume",{"arm":"different"},**options)


def test_composition_reads_replaced_hidden():
    teacher,x,_,_,_=fixture()
    modified=lambda z:teacher.W1(z)+.4
    scale=lambda h:teacher.W2(h)*.9
    torch.testing.assert_close(compose(teacher,x,modified,scale),scale(modified(x).relu()))
    assert not torch.allclose(compose(teacher,x,modified,scale),scale(teacher.W1(x).relu()))
