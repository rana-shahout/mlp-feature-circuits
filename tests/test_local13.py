"""Independent sentinels for a single local MLP intervention."""
import os

import numpy as np
import pytest
import torch

from src.framework.direction1.local13 import data, fit, interpret


@pytest.fixture(scope="module")
def frozen():
    if "MLP_MODEL_WEIGHTS" not in os.environ:
        pytest.skip("Requires pinned ORCD assets")
    return data.model.load(data.parent._assets(), "cpu")


@torch.inference_mode()
def test_site_and_future_sentinel(frozen):
    layer = frozen.model.layers[13]
    x = torch.arange(64).view(2,32) + 1024
    h0, attn = [], []
    with layer.input_layernorm.register_forward_pre_hook(lambda m,a:h0.append(a[0])), \
         layer.self_attn.register_forward_hook(lambda m,a,out:attn.append(out[0])):
        got = data.observe(frozen,x)
    residual = h0[0] + attn[0]
    norm = layer.post_attention_layernorm
    h = residual * (residual.square().mean(-1,keepdim=True) + norm.variance_epsilon).rsqrt() * norm.weight
    mlp = layer.mlp
    g = torch.nn.functional.silu(h @ mlp.gate_proj.weight.T)*(h @ mlp.up_proj.weight.T)
    u = g @ mlp.down_proj.weight.T
    assert g.shape==(2,32,1536) and h.shape==u.shape==(2,32,576)
    for name,expected in dict(h=h,g=g,u=u,r=residual,out=residual+u).items():
        torch.testing.assert_close(got[name],expected)
    x[:,17:] += 120
    other = data.observe(frozen,x)
    for name in ("h","u","g"):
        torch.testing.assert_close(other[name][:,:17],got[name][:,:17])
        assert not torch.equal(other[name][:,17:],got[name][:,17:])


@torch.inference_mode()
def test_replace_no_original_call_or_residual_leak(frozen):
    layer=frozen.model.layers[13]
    mlp=layer.mlp
    x=torch.arange(32)[None]+50
    pred=torch.arange(32).float().view(1,32,1).expand(1,32,576)/32
    with mlp.register_forward_hook(lambda m,a,y:pred):
        expected=frozen(input_ids=x,use_cache=False).logits
    def forbidden(*args):
        raise AssertionError("Original MLP leaked")
    with mlp.register_forward_pre_hook(forbidden):
        actual,write=data.inject(frozen,x,lambda h:pred[0])
        with pytest.raises(ValueError):
            data.inject(frozen,x,lambda h:h[:,:1])
    assert layer.mlp is mlp
    assert torch.equal(write,pred) and torch.equal(expected,actual)


@torch.inference_mode()
def test_full_replay_shift_ce_and_training_mean(monkeypatch,tmp_path,frozen):
    ids=torch.arange(66).view(2,33)+2000
    x=ids[:,:32].contiguous()
    got=data.observe(frozen,x)
    packet=dict(ids=ids,h=got['h'].reshape(-1,576),u=got['u'].reshape(-1,576))
    train=torch.ones((64,576))*.03
    monkeypatch.setattr(data.model,"load",lambda p:frozen)
    monkeypatch.setattr(data.parent,"_assets",lambda:None)
    monkeypatch.setattr(data,"load",lambda root,role,n:dict(u=train) if role=="TRAIN" else packet)
    monkeypatch.setattr(torch.Tensor,"cuda",lambda t:t)
    out=data.evaluate(tmp_path,"SCREEN",64,{"copy-h":lambda h:h},train_n=64)
    logits=frozen(input_ids=x,use_cache=False).logits
    truth=ids[:,1:]
    logp=logits.log_softmax(-1)
    ce=-logp.gather(-1,truth.unsqueeze(-1)).mean().item()
    assert out["intact"]["ce"]==pytest.approx(ce,rel=1e-6)
    assert out["replay"]["agreement"]==1 and out["replay"]["nmse"]==0
    assert out["mean"]["nmse"]==pytest.approx(1)
    assert out["intact"]["example"]["target"]==int(ids[0,-1])
    nmse=((packet["u"]-packet["h"])**2).sum()/((packet["u"]-.03)**2).sum()
    assert out["copy-h"]["nmse"]==pytest.approx(float(nmse))


def test_validation_and_test_sealed(tmp_path):
    for role in ("TEST","VAL"):
        with pytest.raises(ValueError):
            data._ids(tmp_path,role,32)


def test_training_targets(monkeypatch,tmp_path):
    h=torch.randn((64,576),generator=torch.Generator().manual_seed(111))
    u=2*h.roll(130,1)+.7
    monkeypatch.setattr(fit,"_pairs",lambda *args:(h,u))
    monkeypatch.setattr(fit,"SUB",64)
    monkeypatch.setattr(fit,"_ridge",lambda *args:([],{}))
    seen=[]
    def observe(model,x,y,*args):
        seen.append((x.clone(),y.clone()))
        return {}
    monkeypatch.setattr(fit,"_fit",observe)
    state=fit.train(tmp_path,2,True)
    def scaled(a):
        delta=a-a.mean(0)
        return delta/(delta.norm()/delta.numel()**.5)
    sh,su=scaled(h),scaled(u)
    encoder_targets=[y for x,y in seen if x.shape==h.shape and torch.allclose(x,sh,atol=1e-5)]
    for expected in (sh,su,torch.cat([sh,su],1)):
        assert any(t.shape==expected.shape and torch.allclose(t,expected,atol=1e-5) for t in encoder_targets)
    for x,y in seen:
        if x.size(1)==1024:
            torch.testing.assert_close(y,su)
    assert set(state["encoders"])=={"TC","SAE","JOINT","RANDOM"}


def test_exact_vector_tree_caps(tmp_path,monkeypatch):
    from sklearn.tree import DecisionTreeRegressor
    g=torch.Generator().manual_seed(461)
    h=torch.randn((640,5),generator=g)
    u=torch.randn((640,576),generator=g)
    hold=torch.randn((75,5),generator=g)
    monkeypatch.setattr(fit,"_pairs",lambda *args:(h,u))
    monkeypatch.setattr(fit,"METHODS",("RAW",))
    state=dict(hs=None,us=None,encoders={},heads={"RAW-affine":{"meta":{"method":"RAW"}}})
    fit._save(fit._file(tmp_path,10,True,"neural"),state)
    heads=fit.tree(tmp_path,10,True)["heads"]
    for cap in (8,32,128,512):
        reg=DecisionTreeRegressor(random_state=10,max_leaf_nodes=cap).fit(h.numpy(),u.numpy())
        model=fit.Predictor(state,heads[f"RAW-tree-{cap}"])
        np.testing.assert_allclose(reg.predict(hold.numpy()),model(hold).numpy(),atol=1e-6)
        assert model.meta["nodes"]==2*cap-1 and model.meta["depth"]==reg.get_depth()
        np.testing.assert_array_equal((model.paths(hold)>=0).sum(1).numpy(),
                                      np.asarray(reg.decision_path(hold.numpy()).sum(1)).ravel()-1)


def test_interpretation_contrast_and_tag_alignment():
    ids=torch.arange(33).repeat(20,1)
    a=torch.zeros(20,32)
    a[:,11]=2
    tags=interpret._tags(ids)
    assert int(tags["after"][11])==10 and int(tags["token"][11])==11
    chosen=interpret._hypothesis(a.flatten(),tags)
    assert chosen["hits"]==20 and chosen["kind"]=="token" and chosen["token"]==11
    label,_=interpret._meaning({"hypothesis":chosen},tags,a.roll(1,1).flatten(),str)
    assert label=="unclear"
    high,low=interpret._contexts(ids,a.flatten(),str)
    assert len(high)==3 and len({x.split("story ")[-1] for x in high+[low]})==4
    assert all("**⟦[11]⟧**" in x and "12" not in x for x in high)


def test_diagnostics_count_distinct_features_and_path_length(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from src.framework.direction1.local13 import worker
    h=torch.ones(3,576)
    monkeypatch.setattr(torch.Tensor,"cuda",lambda x:x)
    monkeypatch.setattr(data,"load",lambda *args:dict(h=h))
    z=torch.tensor([[1.,0.,2.],[0.,0.,1.],[3.,0.,0.]])
    rep=SimpleNamespace(features=lambda x:z,reconstruct=lambda x:x*.5,hs=(0.,1.),meta=dict(family="affine"))
    t=SimpleNamespace(meta=dict(family="tree"),tree={"feature":torch.tensor([6,3,6,7])},
                      paths=lambda x:torch.tensor([[0,1,2],[0,3,-1],[0,-1,-1]]))
    models={m+"-affine":rep for m in ("TC","SAE","JOINT","RANDOM")}
    features=worker.diagnostics(tmp_path,"SCREEN",3,dict(models,tree=t))
    assert features["TC"]["frequency"]==pytest.approx([2/3,0.,2/3])
    assert features["SAE"]["reconstruction"]==.25
    assert features["JOINT"]["activity"]==pytest.approx(4/3)
    assert features["RANDOM"]["dead"]==1
    assert t.meta["path_length"]==2
    assert t.meta["distinct"]==pytest.approx(5/3)


def test_development_lock_precedes_capture(monkeypatch,tmp_path):
    from src.framework.direction1.local13 import campaign
    from src.framework.direction1.artifacts import digest
    (tmp_path/"samples.json").write_text("{}")
    cfg=dict(samples_hash=digest(tmp_path/"samples.json"),seeds=[621301])
    monkeypatch.setattr(interpret,"selection",lambda root:{"chosen":[1,2,3,4,5]})
    monkeypatch.setattr(campaign,"fixed",lambda *args:{"models":["frozen"]})
    def capture(root,role):
        assert role=="VAL" and (root/"selection.json").exists() and (root/"lock.json").exists()
    monkeypatch.setattr(data,"capture",capture)
    campaign.execute(tmp_path,"lock",0,cfg)
    monkeypatch.setattr(campaign,"fixed",lambda *args:{"models":["different"]})
    with pytest.raises(ValueError,match="Changed lock"):
        campaign.execute(tmp_path,"assess",0,cfg)


def test_capture_and_evaluate_retain_parameter_version_tracking(monkeypatch,tmp_path):
    def check(*args):
        assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        param = torch.nn.Parameter(torch.ones(1),requires_grad=False)
        assert param._version == 0
        raise RuntimeError("verified model construction context")
    monkeypatch.setattr(data.model,"load",check)
    monkeypatch.setattr(data.parent,"_assets",lambda:None)
    monkeypatch.setattr(data,"_ids",lambda *args:None)
    monkeypatch.setattr(data,"load",lambda *args:{})
    with pytest.raises(RuntimeError,match="verified model"):
        data.capture(tmp_path,"SCREEN")
    with pytest.raises(RuntimeError,match="verified model"):
        data.evaluate(tmp_path,"SCREEN",8192,{})
