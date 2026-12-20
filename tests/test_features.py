"""Independent Phase 6.1B controls. No research data required."""
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.framework.direction1.features import data, train


def test_fresh_document_exclusions_and_causal_shift(tmp_path):
    corpus = tmp_path / 'stories'
    texts = ['ignored','id','seen  body','short','special'] + [str(i) for i in range(3125)]
    corpus.write_text('<|endoftext|>'.join(texts) + '<|endoftext|>')
    def encode(text, add_special_tokens):
        assert not add_special_tokens
        if text == 'short':
            ids = list(range(32))
        elif text == 'special':
            ids = [49151] * 40
        else:
            ids = [10 * int(text) + i for i in range(48)]
        return SimpleNamespace(ids=ids)
    tok = SimpleNamespace(backend_tokenizer=SimpleNamespace(encode=encode), all_special_ids=[49151])
    draw = data._draw(tok, corpus, 1, {1}, {hashlib.sha256(b'seen body').hexdigest()})
    assert draw['index'].tolist() == list(range(5,3130))
    assert len(set(draw['sha256'])) == 3125
    assert draw['offsets'].max() == 47
    assert draw['offsets'].min() == 1
    labels = 10 * torch.arange(3125)[:,None] + draw['offsets']
    assert torch.equal(draw['ids'][:,1:],labels)
    assert torch.equal(draw['ids'][:,:-1],labels-1)
    with pytest.raises(ValueError, match='sealed'):
        data.load(tmp_path,0,500000,'VAL')
    with pytest.raises(ValueError):
        data.load(tmp_path,0,500000,'TEST')


def test_signed_factor_and_rank_collapse():
    torch.manual_seed(11)
    affine = train.Net(7,11,family='factor',k=3)
    relu = train.Net(7,11,family='mlp',k=3)
    relu.load_state_dict(affine.state_dict())
    x = torch.randn(23,7)
    a,b = affine.hidden, affine.head
    w = b.weight @ a.weight
    assert torch.linalg.matrix_rank(w) == 3
    torch.testing.assert_close(affine.logits(x),x@w.T+a.bias@b.weight.T+b.bias)
    assert not torch.allclose(relu.logits(x),affine.logits(x))
    torch.testing.assert_close(relu.logits(x),(x@a.weight.T+a.bias).clamp_min(0)@b.weight.T+b.bias)
    assert train.score(affine,x,torch.arange(23)%11)['collapse_error'] < 1e-5


def test_sparse_empirical_calibration():
    net = train.Net(4,5,d=4,sparse=True)
    with torch.no_grad():
        net.encoder.weight.copy_(torch.eye(4))
    x = torch.arange(1.,17.).view(4,4)
    expected = torch.where(x>12,x,0)
    torch.testing.assert_close(net.features(x),expected)
    net.calibrate(x)
    net.eval()
    assert net.threshold == 12
    torch.testing.assert_close(torch.cat([net.features(t) for t in x.split(1)]),expected)
    assert net.features(-x).count_nonzero() == 0


def test_frozen_projection_rms_alignment():
    torch.manual_seed(9)
    gamma, eps, weight = torch.randn(6), .003, torch.randn(19,6)
    net = train.Net(7,19,family='mlp',k=4,projection=(gamma,eps,weight))
    x = torch.randn(11,7)
    z = net.head(net.hidden(x).relu())
    expected = (gamma*z/torch.sqrt(eps+z.square().sum(1,keepdim=True)/6)) @ weight.T
    torch.testing.assert_close(net.logits(x),expected)
    net.logits(x).sum().backward()
    assert net.head.weight.grad.abs().sum()>0 and gamma.grad is None and weight.grad is None


@pytest.mark.parametrize('k',[0,32])
def test_joint_uses_actual_labels(k):
    torch.manual_seed(42)
    net = train.Net(4,13,8,family='mlp' if k else 'affine',k=k,reconstruct=True)
    x = torch.randn(10,4)
    y = torch.arange(10)
    z = net.encoder(x).relu()
    rec = (net.rec(z)-x).square().mean()
    logits = net.head(net.hidden(z).relu() if k else z)
    nll = torch.logsumexp(logits,1)-logits[torch.arange(10),y]
    torch.testing.assert_close(net.loss(x,y),(rec+nll.mean()/math.log(13))/2)
    assert not torch.allclose(net.loss(x,y),net.loss(x,y.roll(1)))


@pytest.mark.parametrize('method',['JOINT','JNL'])
def test_independent_transfer_heads(tmp_path,method):
    torch.manual_seed(88)
    inputs = {s:(torch.randn(24,4),torch.randint(13,(24,)))
              for s in ['TRAIN','FIT','SELECT','TUNE','SCREEN']}
    cfg = dict(method=method,d=256,sparse=False,batch=12,epochs=2,lr=.004,
               vocab=13,device='cpu',heads=[('affine',0,False),('mlp',8,False),('mlp',32,False)])
    rows = train.run(inputs,1,cfg,tmp_path)
    assert [(r['family'],r['k']) for r in rows] == [('native',32 if method=='JNL' else 0),
                                                     ('affine',0),('mlp',8),('mlp',32)]
    saved = torch.load(rows[0]['checkpoint'],weights_only=True)['weights']
    assert ('hidden.weight' in saved) == (method=='JNL')
    assert 'rec.weight' in saved
    cfg.update(encoder_path=rows[0]['encoder_path'],encoder_sha256=rows[0]['encoder_sha256'])
    inputs['TRAIN'] = (inputs['TRAIN'][0],inputs['TRAIN'][1].roll(1))
    fresh = train.run(inputs,1,cfg,tmp_path)
    for before,after in zip(rows[1:],fresh,strict=True):
        assert before['correct']==after['correct'] and before['ce']==after['ce']
    assert hashlib.sha256(Path(cfg['encoder_path']).read_bytes()).hexdigest()==cfg['encoder_sha256']
    cfg['encoder_sha256']='tampered'
    with pytest.raises(ValueError,match='Changed frozen'):
        train.run(inputs,1,cfg,tmp_path)


def test_staged_grid_and_ties():
    from src.framework.direction1.features import campaign as c
    import yaml
    plan = yaml.safe_load(Path('configs/framework/transformer-feature-scaling.yaml').read_text())
    initial = c.screen(plan)
    assert len(initial)==34
    assert len(initial['RAW',0,False])==14
    for k in (8,32,64,128,256,576):
        assert all((f,k,False) in initial['RAW',0,False] for f in ('factor','mlp'))
    fake = [dict(method=m,d=d,sparse=s,family=f,k=k,pretrained=p,
                 accuracy=.6 if d==256 and f=='mlp' and k==32 else .5)
            for (m,d,s),heads in initial.items() for f,k,p in heads]
    choice = c.select(fake[::-1])
    assert choice['winner']==['JOINT',256,False]
    extra = c.remaining(plan,choice,False)
    for rep,heads in extra.items():
        assert not set(heads).intersection(initial.get(rep,[]))
        assert len(set(heads))==len(heads)
    for m in ('SAE','TC','JOINT'):
        for d in (32,1024):
            assert ('mlp',128,False) in extra[m,d,False]
    final = c.remaining(plan,choice,True)
    assert len(final)==5
    assert sorted(final['TWIN',256,False])==[('mlp',8,False),('mlp',32,False),('mlp',32,True)]
    choice['winner']=['TC',1024,True]
    final = c.remaining(plan,choice,True)
    for m in ('TWIN','RANDOM','TC'):
        assert ('mlp',32,False) in final[m,1024,True]
    for m in ('JOINT','JNL'):
        assert sorted(final[m,256,False])==[('affine',0,False),('mlp',8,False),('mlp',32,False)]


def test_reject_encoder_or_seed_grafting(tmp_path):
    import json
    from src.framework.direction1.features.campaign import checked
    path=tmp_path/'metrics.json'
    spec=dict(rep=['TC',32,False],heads=[['mlp',8,False]],seed=9,stage='screen',reuse='a')
    row=dict(method='TC',d=32,sparse=False,family='mlp',k=8,pretrained=False,seed=9,
             ce=3.,accuracy=0.,correct='0'*2048,encoder_sha256='a',encoder_path=None,checkpoint=None)
    def check(**updates):
        path.write_text(json.dumps(dict(spec=spec,job='1',rows=[dict(row,**updates)])))
        path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
        return checked(path,spec)
    assert check()['rows']==[row]
    for update in [dict(seed=10),dict(encoder_sha256='b'),dict(accuracy=.1)]:
        with pytest.raises(ValueError):
            check(**update)


def test_negative_paired_difference():
    from src.framework.direction1.features.aggregate import intervals
    import numpy as np
    rows = [dict(stage=stage,layer=0,method="RAW",d=0,sparse=False,family=f,k=k,
                 pretrained=False,seed=s,accuracy=float(k==0),full=.9,
                 correct=("ff" if k==0 else "00")*12500)
            for stage,num in (("screen",1),("confirm",5)) for s in range(num)
            for f,k in (("affine",0),("mlp",32))]
    intervals(rows,np.ones((2,3125)))
    assert rows[-1]["affine_pp"] == rows[-1]["affine_low"] == -100.
