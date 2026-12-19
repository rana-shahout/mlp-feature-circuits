"""Independent Phase 6 sentinels. No pretrained assets needed."""
import json
import math

import numpy as np
import pytest
import torch

from src.framework.direction1.exit6 import data, learn, model


def test_shift_and_isolation(tmp_path, monkeypatch):
    roles = {"TRAIN": 32, "VAL": 32}
    monkeypatch.setattr(data, "SIZES", roles)
    rows = {r: [dict(index=i, sha256=str(i), ids=list(range(i*100+1,i*100+34)))]
            for i,r in enumerate(roles)}
    path = tmp_path/"documents.json"
    path.write_text(json.dumps(dict(roles=rows)))
    docs = data.digest(path)
    torch.save({r:torch.zeros(32,dtype=torch.long) for r in roles},tmp_path/"predictions.pt")
    torch.save(dict(layer=2,documents=docs,**{r:torch.zeros(32,576) for r in roles}),
               tmp_path/"layer-2.pt")
    files = {p.name:data.digest(p) for p in tmp_path.glob("*.pt")}
    (tmp_path/"reference.json").write_text(json.dumps(dict(documents=docs,files=files)))
    assert data.load(tmp_path,2)["VAL"][1].tolist()==list(range(102,134))
    rows["VAL"][0]["sha256"]="0"
    path.write_text(json.dumps(dict(roles=rows)))
    with pytest.raises(ValueError):
        data.tokens(tmp_path)
    with pytest.raises(ValueError):
        data.load(tmp_path,2)


def test_prefix_stops_before_mlp():
    from transformers import LlamaConfig,LlamaForCausalLM,DynamicCache
    net=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,num_hidden_layers=3,
        intermediate_size=32,num_attention_heads=2,num_key_value_heads=1)).eval().requires_grad_(False)
    orig={k:t.clone() for k,t in net.state_dict().items()}
    seq=torch.tensor([[2,4,6,7,3]])
    for i,b in enumerate(net.model.layers):
        seen=[]
        with b.post_attention_layernorm.register_forward_hook(lambda m,x,y:seen.append(y)):
            net(seq)
        def unexpected(*_):
            pytest.fail("MLP ran at exit")
        with b.mlp.register_forward_hook(unexpected):
            h=model.prefix(net,seq,i)
            torch.testing.assert_close(h,seen[0])
            torch.testing.assert_close(model.prefix(net,seq[:,:3],i),h[:,:3])
            cache=DynamicCache()
            model.prefix(net,seq[:,:4],i,cache)
            torch.testing.assert_close(model.prefix(net,seq[:,4:],i,cache),h[:,4:])
    assert all(torch.equal(orig[k],v) for k,v in net.state_dict().items())


def test_cart_repeated_coordinate_and_coverage():
    x=torch.arange(8).float()[:,None]
    y=torch.tensor([8,8,8,8,3,3,6,6])
    for cap,limits in (("depth",[1,2]),("leaves",[2,3])):
        left,right=list(learn.trees(x.numpy(),y.numpy(),limits,cap))
        assert left[1]["depth"]==1
        state=right[1]
        assert state["depth"]==2 and len(state["branches"][0])==5
        assert learn._cost(state,0)["bytes"]==100
        assert torch.equal(learn.predict(state,x),y)
        assert learn._path(state,x,True)==dict(path=1.5,distinct=1.)


@pytest.mark.parametrize("method",["RAW","SAE","TC","JOINT","RANDOM","DIRECT","COMPUTE"])
def test_probe_targets_and_replay(method,tmp_path,monkeypatch):
    gen=torch.Generator().manual_seed(777)
    ds={r:(torch.randn(32,9,generator=gen),torch.full((32,),j+1),torch.zeros(32,dtype=torch.long))
        for j,r in enumerate(("TRAIN","SELECT","FIT","TUNE","VAL"))}
    cfg=dict(epochs=2,affine_epochs=2,batch=8,lr=.01,vocab=11,penalties=[0.,.1],
             widths=[3],compute=[4],leaves=[2],depths=[1],device="cpu")
    d,k=(0,0) if method in ("RAW","COMPUTE") else (6,2)
    seen=[]
    original=learn.F.cross_entropy
    def record(logits,y,**kw):
        assert logits.shape==(len(y),11)
        seen.extend(y.tolist())
        return original(logits,y,**kw)
    monkeypatch.setattr(learn.F,"cross_entropy",record)
    rows=learn.run(ds,method,d,k,21,cfg,tmp_path,"VAL")
    assert set(seen)==({1,2,3,4,5} if method in ("JOINT","TC","DIRECT","COMPUTE") else {3,4,5})
    assert rows
    for row in rows:
        state=torch.load(row["checkpoint"],weights_only=True)
        z=ds["VAL"][0]
        if d:
            mu,gain,w,b=state["projection"]
            z=((z-mu)*gain)@w.T+b
            z=z*(z>state["threshold"])
        if "branches" in state:
            assert row["accuracy"]<=row["ceiling"]
            assert row["tokens"]<=row["leaves"]
            continue
        if "scale" in state:
            mu,gain=state["scale"]
            z=(z-mu)*gain
        if "hidden" in state:
            w,b=state["hidden"]
            z=(z@w.T+b).relu()
        w,b=state["output"]
        scores=z@w.T+b
        pred=scores.argmax(1)
        assert row["accuracy"]==int((pred==5).sum())/32
        assert row["agreement"]==int((pred==0).sum())/32
        assert row["ce"]==pytest.approx(float(-scores.log_softmax(1)[:,5].mean()))
        n=d or 9
        u=row["width"]
        assert row["macs"]==9*d+n*u+(u or n)*11
        assert row["params"]==row["macs"]+d+u+11
