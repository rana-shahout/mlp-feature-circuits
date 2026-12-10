import itertools

import numpy as np
import pytest
import torch
import yaml

from src.framework.direction1.artifacts import digest, save_json
from src.framework.direction1.recursive_majority import concepts, data, dictionary, evaluation, teacher
from src.framework.direction1.recursive_majority.plan import entries, teacher_dir


def test_oracle():
    values = np.array(list(itertools.product((0,1),repeat=3)),dtype=np.uint8)
    np.testing.assert_array_equal(data.reduce3(values)[:,0],[0,0,0,1,0,1,1,1])
    row = np.array([int(x) for x in "110110000110110000000000000"],dtype=np.uint8)[None]
    assert row.sum()==8
    a,b,t = data.oracle(row)
    np.testing.assert_array_equal(a,[[1,1,0,1,1,0,0,0,0]])
    np.testing.assert_array_equal(b,[[1,1,0]])
    assert t.item()==1
    xs = np.random.default_rng(3).integers(0,2,(200,27),dtype=np.uint8)
    def recursive(xs):
        return xs[0] if len(xs)==1 else int(sum(recursive(t) for t in np.split(xs,3))>=2)
    np.testing.assert_array_equal(data.oracle(xs)[2],[recursive(row) for row in xs])
    for original, opposite in zip(data.oracle(xs),data.oracle(1-xs)):
        np.testing.assert_array_equal(original,1-opposite)
    assert data.oracle(np.zeros((1,27),dtype=np.uint8))[2].item()==0
    assert data.oracle(np.ones((1,27),dtype=np.uint8))[2].item()==1


@pytest.mark.parametrize("depth",[2,4])
def test_prefix_and_parameter_count(depth):
    dims = [27]+[256]*(depth-1)+[2]
    model = teacher.Teacher(dims)
    x = torch.rand(16,27)
    captured = []
    hooks = [layer.register_forward_pre_hook(lambda _, inputs:captured.append(inputs[0])) for layer in model.layers]
    model(x)
    for hook in hooks:
        hook.remove()
    prefix = model.export_prefix(depth-1)
    torch.testing.assert_close(list(prefix(x).values()),captured)
    assert all(not p.requires_grad for p in prefix.parameters())
    assert evaluation.affine_cost(dims,dict(sites=["x"],width=0),5)==(0,0)
    if depth==4:
        next_layer = model.layers[2]
        h2 = captured[2]
        enc = dictionary.Encoder(["h2"],dims,256)
        enc.fit_stats({"h2":h2})
        with torch.no_grad():
            enc.blocks["h2"].weight.copy_(next_layer.weight*enc.scale_h2)
            enc.bias.copy_(next_layer(enc.mean_h2))
        torch.testing.assert_close(enc({"h2":h2}),captured[3])
        assert evaluation.affine_cost(dims,dict(sites=["x","h1","h2"],width=512),1)[1]==72448+539
        assert sum(a*b for a,b in zip(dims,dims[1:]))==138496


def test_cancellation_and_gradient():
    model = dictionary.Dictionary(["x","h1"],[2,3,2],2)
    x,h = torch.ones(4,2),torch.ones(4,3)
    with torch.no_grad():
        model.encoder.blocks["x"].weight.fill_(1.)
        model.encoder.blocks["h1"].weight.fill_(-1.)
    assert model.encoder({"x":x,"h1":h}).sum()==0
    z = model.encoder({"x":x,"h1":-h})
    torch.testing.assert_close(z,torch.full_like(z,5))
    torch.testing.assert_close(model.encoder({"x":x,"h1":-h},[0]),z[:,:1])
    model.penalty(z).backward()
    assert all(p.grad.abs().sum()>0 for name,p in model.named_parameters() if name!="decoder.bias")
    with pytest.raises(ValueError):
        dictionary.Encoder(["y"],[2,3,2],2)


def tiny_plan():
    with open("configs/framework/recursive-majority-27-v1.yaml") as stream:
        p = yaml.safe_load(stream)
    p.update(splits=dict(teacher_train=256,teacher_val=64,fit=320,select=96,tree_val=96,test=320),
             architectures={2:[27,12,2]},site_sets={2:[["x"],["h1"],["x","h1"]]},width=8,
             epochs=2,steps=8,batch=32,lr_warmup=2,sparsity_warmup=2,evaluate=2,
             teachers=[27043],dictionaries=[24107],carts=[4043],depth_budgets=[2,8,None],leaf_budgets=[2,None],
             lambdas=[0.],probe_depths=[2],sensitivity=dict(depth=4))
    return p


def test_pipeline_lock_and_resume(tmp_path):
    from src.framework.direction1.recursive_majority.run import train_dictionary,train_teacher

    p=tiny_plan()
    configuration=tmp_path/"config.yaml"
    configuration.write_text(yaml.safe_dump(p,sort_keys=False))
    manifest=dict(git_commit="fixture",config_sha256=digest(configuration))
    save_json(tmp_path/"manifest.json",manifest)
    data.register(tmp_path/"data",p)
    data.audit(tmp_path/"data",p)
    with pytest.raises(ValueError,match="lock"):
        data.examples(tmp_path/"data","test")
    with pytest.raises(ValueError,match="lock"):
        data.examples(tmp_path/"data","test",locked_depth=2)
    depth,seed=2,p["teachers"][0]
    train_teacher(tmp_path,depth,seed,p,manifest,"cpu")
    td=teacher_dir(tmp_path,depth,seed)
    f,s=(teacher.bank(td,split) for split in ("fit","select"))
    contract=dict(seed=5,width=8,sites=["x","h1"],dimensions=p["architectures"][2],coefficient=.003)
    _,full,_=dictionary.optimize(f,s,contract,p,tmp_path/"full.pt")
    dictionary.optimize(f,s,contract,p,tmp_path/"resume.pt",stop=4)
    _,resumed,_=dictionary.optimize(f,s,contract,p,tmp_path/"resume.pt")
    torch.testing.assert_close(full["last"],resumed["last"],rtol=0,atol=0)
    torch.testing.assert_close(full["sampler"],resumed["sampler"],rtol=0,atol=0)
    save_json(tmp_path/"t2/recipes.json",{m["name"]:0. for m,_,_ in entries(p,2,"confirmation")})
    for m,_,i in entries(p,2,"confirmation"):
        train_dictionary(tmp_path,p,manifest,2,m,i,None,"cpu")
    for m,_,i in entries(p,2,"cart"):
        evaluation.validate(tmp_path,p,2,m,i)
    evaluation.seal(tmp_path,p,manifest,2)
    for m,_,i in entries(p,2,"cart"):
        evaluation.heldout(tmp_path,p,2,m,i)
        path=evaluation.cart_dir(tmp_path,2,m,i)/"test.json"
        assert path.is_file()
    best = concepts.fit(f["x"].numpy(),concepts.gates(f["x"].numpy()))
    assert len(best)==12 and min(r["fit"] for r in best)>=.5
    record=teacher.load(td,__import__("json").loads((td/"done.json").read_text()),"cpu")
    assert all(not p.requires_grad for p in record.parameters())
