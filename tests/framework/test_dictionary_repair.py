from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.cart.cache import cached_features
from src.framework.direction1.cart.core import fit as cart_fit
from src.framework.direction1.dictionary.calibration import calibrate_deployment
from src.framework.direction1.dictionary.diagnostics import development_probe, relevant, readiness
from src.framework.direction1.dictionary.gates import Encoder
from src.framework.direction1.dictionary.mnist import development_split, grouped_indices
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.optimization import fit
from src.framework.direction1.dictionary.repair import settings_for
from src.framework.direction1.dictionary.selection import selection_indices
from src.framework.direction1.trees import fit_tree
from src.models import OriginalMLP


PLAN=yaml.safe_load(Path("configs/framework/dictionary-repair-v4.yaml").read_text())


def test_selection_independent_of_minimum_and_stability():
    p=dict(lr_warmup=100,sparsity_warmup=100,min_steps=10000,k=16)
    def row(step,l0,main,stable=False):
        return dict(step=step,stable=stable,select=dict(l0=l0,main=main))
    first=row(6000,16,.01)
    assert selection_indices([first,row(10000,25,.1,True)],p,.1)["selected"]==0
    assert selection_indices([first,row(10000,16,.1,True)],p,.1)["selected"]==0
    assert selection_indices([first,row(10000,16,.005)],p,.1)["selected"]==1
    fallback=selection_indices([row(6000,20,.02),row(10000,25,.01)],p,.1)
    assert fallback["reason"]=="activity_fallback" and fallback["unconstrained"]==1 and fallback["selected"]==0


def test_epoch_schedule_and_objective_endpoints():
    s=settings_for(PLAN,"digits8x8","joint","jump",23,1257)
    assert s["eval_every"]==20 and s["min_steps"]==236
    assert relevant(s)==("lx","ly")
    assert relevant(s|{"alpha":0})==("ly",)
    assert relevant(s|{"beta":0})==("lx",)
    fit_metrics=dict(lx=.01,ly=.01,oa=.02,l0=16.)
    data=dict(fit=fit_metrics,select=fit_metrics|{"oa":.8},training=dict(dead=0,width=128))
    assert readiness(s,data,True,16,PLAN["targets"])==[]
    with pytest.raises(ValueError,match="positive active weight"):
        Dictionary(torch.randn(16,3),torch.randn(16,2),s|{"alpha":0,"beta":0})


def test_quantile_gate_and_cache_alignment(tmp_path):
    x=torch.arange(1.,41.).view(-1,2)
    enc=Encoder(2,2,"batchtopk",1,torch.zeros(2),.5)
    with torch.no_grad():
        enc.affine.weight.copy_(torch.eye(2))
        enc.affine.bias.zero_()
    cal=calibrate_deployment(enc,x,6,"fit_global_quantile_v1")
    assert cal["calibration_l0"]==1
    torch.testing.assert_close(enc.features(x,[1]),enc(x)[:,[1]])
    torch.testing.assert_close(torch.cat([enc(c) for c in x.split(3)]),enc(x))
    p=tmp_path/"features.npy"
    np.testing.assert_allclose(cached_features(p,enc,x.numpy(),{"split":"fit"}),enc(x).detach())
    np.testing.assert_allclose(cached_features(p,enc,x.flip(0).numpy(),{"split":"fit"}),enc(x.flip(0)).detach())
    ties=calibrate_deployment(enc,torch.ones_like(x),6,"fit_global_quantile_v1")
    assert not ties["exact"] and ties["cutoff_ties"]==40


def test_ccp_alpha_and_split_firewall(tmp_path):
    x=np.arange(64).reshape(-1,1)
    y=np.column_stack([x[:,0],-x[:,0]])
    a=cart_fit(x,y,{"ccp_alpha":1e6},7,1)
    assert a.tree_.node_count==1 and a.ccp_alpha==1e6
    older, alpha=fit_tree({"ccp_alpha":1e6},x.astype(np.float32),y,7)
    assert older.tree_.node_count==1 and alpha==1e6
    with pytest.raises(ValueError,match="not both"):
        cart_fit(x,y,{"ccp_alpha":.1,"pruning_factor":.1},7,1)
    for name in ("test","tree-validation-reserved"):
        with pytest.raises(ValueError,match="Only FIT and SELECT"):
            development_split(tmp_path,name)
    f,s,t=grouped_indices(np.array([[1],[1],[2],[3],[4]]),3,2,1)
    assert sum({0,1}.intersection(v)!=set() for v in (f,s,t))==1


def test_learnable_frozen_fixture_and_exact_resume(tmp_path):
    torch.manual_seed(12)
    x=torch.rand(192,5)
    teacher=OriginalMLP(5,9,3).requires_grad_(False)
    initial={k:v.clone() for k,v in teacher.state_dict().items()}
    y=teacher(x)
    s=settings_for(PLAN,"digits8x8","tc","relu",8,128,width=24,dense=True,batch=32,normalization="none")
    s.update(steps=160,min_steps=120,eval_every=8,lr_warmup=2,sparsity_warmup=4,lr=.015)
    args=(s,{"fixture":12},PLAN["targets"],teacher,x[:128],y[:128],x[128:],y[128:])
    fit(*args,tmp_path/"resume.pt",stop=80)
    m,h,i,_=fit(*args,tmp_path/"resume.pt")
    direct,_,_,_=fit(*args,tmp_path/"direct.pt")
    torch.testing.assert_close(m.encoder(x),direct.encoder(x),rtol=0,atol=0)
    state=torch.load(tmp_path/"resume.pt",weights_only=True)
    assert state["step"]==160 and state["identity"]["version"]==4
    assert state["selection"]["selected"]==i and state["alternatives"]["unconstrained"]
    assert h[i]["select"]["main"]<.15*h[0]["select"]["main"]
    assert all(torch.equal(v,teacher.state_dict()[k]) for k,v in initial.items())
    probe=development_probe(m,*args[4:],32,[0.,.001])
    z=m.encoder(x[:128]).detach()
    a=torch.cat((z,torch.ones_like(z[:,:1])),dim=1).double()
    target=y[:128].double()
    best=a@torch.linalg.lstsq(a,target,driver="gelsd").solution
    w=torch.zeros(a.shape[1],target.shape[1],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w],line_search_fn="strong_wolfe",max_iter=300,
                          tolerance_change=1e-14,tolerance_grad=1e-10)
    def closure():
        opt.zero_grad()
        loss=(a@w-target).square().mean()
        loss.backward()
        return loss
    opt.step(closure)
    torch.testing.assert_close((a@w-target).square().mean(),(best-target).square().mean(),
                               rtol=.03,atol=3e-6)
    assert probe["selected"]["select"]["nmse"]<.2
