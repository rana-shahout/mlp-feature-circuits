"""Independent sentinels for the Phase 6.1A sampling and optimization design."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.framework.direction1.scaling import samples, train


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def tiny_stories(tmp_path, monkeypatch):
    from transformers import AutoTokenizer
    base = {s: 32 for s in ('TRAIN','SELECT','FIT','TUNE','SCREEN','VAL')}
    monkeypatch.setattr(samples, 'BASE', base)
    monkeypatch.setattr(samples, 'RANDOM', dict(base, TRAIN=64, FIT=64))
    corpus = tmp_path/'stories'
    prior = tmp_path/'old'
    strings = ['story 0','story 1','story 2','story   2'] + [f'story {i}' for i in range(3,22)]
    corpus.write_text(''.join(s+'<|endoftext|>' for s in strings))
    prior.write_text(json.dumps(dict(roles={'VAL':[dict(index=0,sha256=hashlib.sha256(
        b'story 1').hexdigest())]})))
    monkeypatch.setattr(samples,'PRIOR',fingerprint(prior))
    monkeypatch.setattr(samples,'CORPUS',fingerprint(corpus))

    def encode(text,add_special_tokens):
        assert not add_special_tokens
        j = int(text.split()[1])
        ids = [j*1000+k for k in range(600 if j!=3 else 22)]
        if j==4:
            ids[52]=0
        return SimpleNamespace(ids=ids)
    class Toy:
        all_special_ids=[0]
        backend_tokenizer=SimpleNamespace(encode=encode)
        def __len__(self):
            return 49152
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *args,**kw: Toy())
    result = samples.prepare(tmp_path,tmp_path,corpus,prior)
    assert result == fingerprint(tmp_path/'samples.json')
    return tmp_path,base,strings


def test_shift_disjoint_nesting_and_histories(tiny_stories):
    root,base,strings=tiny_stories
    used=set()
    for role in base:
        rand,rd=samples.windows(root,'random',role)
        opening,od=samples.windows(root,'opening',role)
        assert torch.equal(rd[:32],od)
        assert opening.shape==(1,33)
        assert opening[0,0]%1000==0
        for condition,x in [('opening',opening),('random',rand)]:
            assert torch.all(x[:,1:]-x[:,:-1]==1)
            y,docs=samples.labels(root,condition,role)
            assert torch.equal(y,(x[:,:-1]+1).flatten())
            assert [int(strings[d].split()[1]) for d in docs]==(y//1000).tolist()
        assert torch.equal(rand[:1],samples.windows(root,'random',role,0,32)[0])
        long,ld=samples.windows(root,'c512',role)
        assert long.shape==(32,513)
        assert len(set(long[:,-1].tolist()))==32
        for size in [32,128,512]:
            context,docs=samples.windows(root,f'c{size}',role)
            assert torch.equal(context,long[:,-size-1:]) and torch.equal(docs,ld)
            assert torch.equal(samples.labels(root,f'c{size}',role)[0],long[:,-2]+1)
        for ds in [rd,ld]:
            ids=set(ds.tolist())
            assert len(ids)==len(ds)//32
            assert not ids.intersection(used|{0,1,3,4,5})
            used.update(ids)
    assert len(used)==14
    p=root/'ordinary-VAL.pt'
    p.write_bytes(p.read_bytes()+b'extra')
    with pytest.raises(ValueError):
        samples.windows(root,'random','VAL')


@pytest.mark.parametrize('fixed',[False,True])
def test_update_control_and_selection(monkeypatch,fixed):
    ids=[]
    m=train.Net(3,10)
    n=10
    x=torch.arange(n).float()[:,None].expand(n,3)
    y=torch.arange(n)
    vals=iter([.25,.5,.75,1.,1.25])
    def objective(a,b):
        if torch.is_grad_enabled():
            assert torch.equal(a[:,0],b)
            ids.extend(b.tolist())
            return m.head(a).mean()
        return torch.tensor(next(vals))
    monkeypatch.setattr(m,'loss',objective)
    rec=train.fit(m,(x,y),(x[:2],y[:2]),13,dict(batch=4,steps=5,interval=1,
                                                      fixed=fixed,lr=.001))
    assert rec['selected_step']==(5 if fixed else 1)
    assert rec['steps']==(5 if fixed else 4)
    assert sorted(ids[:10])==list(range(10))
    if fixed:
        assert len(ids)==20 and sorted(ids[10:])==list(range(10))


def test_normalized_joint_loss_and_supervision():
    x=torch.randn(9,7)
    y=torch.tensor([2,5,0,3,6,0,3,1,4])
    net=train.Net(7,7,encoder=True,rec=True)
    z=torch.clamp_min(x@net.encoder.weight.T+net.encoder.bias,0.)
    logits=z@net.head.weight.T+net.head.bias
    ce=(torch.logsumexp(logits,1)-logits[torch.arange(9),y]).mean()
    mse=((x-z@net.rec.weight.T-net.rec.bias)**2).mean()
    torch.testing.assert_close(net.loss(x,y),.5*(ce/np.log(7)+mse))
    sae=train.Net(7,7,encoder=True,rec=True,predict=False)
    torch.testing.assert_close(sae.loss(x,y),sae.loss(x,y.roll(2)))


def test_all_controls_and_independent_replay(tmp_path,monkeypatch):
    rng=torch.Generator().manual_seed(56)
    data={s:(torch.randn(16,5,generator=rng)+i,torch.full((16,),i+1),torch.arange(16))
          for i,s in enumerate(['TRAIN','SELECT','FIT','TUNE','VAL','opening'])}
    calls=[]
    original=train.fit
    def record(net,training,valid,*args,**kwargs):
        calls.append((training[1][0].item(),valid[1][0].item()))
        return original(net,training,valid,*args,**kwargs)
    monkeypatch.setattr(train,'fit',record)
    cfg=dict(device='cpu',batch=8,epochs=2,lr=.003,vocab=13,extra=True,retain=True,
             other=['opening'])
    rows=train.run(data,90,cfg,tmp_path,evaluation='VAL')
    assert len(rows)==15
    assert calls.count((1,2))==6 and calls.count((3,4))==13 and len(calls)==19
    for row in rows:
        p=row['checkpoint']
        assert row['sha256']==fingerprint_path(p)
        w=torch.load(p,weights_only=True)
        raw=data['FIT' if row['method']=='FIT' else 'TRAIN'][0]
        torch.testing.assert_close(w['norm'][0],raw.mean(0))
        if row['method'] in ('TC','JOINT','SAE','RANDOM'):
            enc=torch.load(row['encoder_path'],weights_only=True)
            for a,b in zip(w['encoder'],enc['encoder'],strict=True):
                assert torch.equal(a,b)
        for split,r in [('VAL',row),('opening',row['other']['opening'])]:
            x,y,_=data[split]
            for k in ['norm','encoder','scale','hidden','head']:
                if w[k] is None:
                    continue
                a,b=w[k]
                if k in ('norm','scale'):
                    x=(x-a)*b
                else:
                    x=x@a.T+b
                    if k!='head':
                        assert x.shape[1]==32
                        x=x.clamp_min(0)
            assert x.shape==(16,13)
            expected=(x.argmax(1)==y).numpy()
            assert r['correct']==np.packbits(expected).tobytes().hex()
            assert r['accuracy']==expected.mean()
            assert r['ce']==pytest.approx((torch.logsumexp(x,1)-x[torch.arange(16),y]).mean().item())
    with pytest.raises(ValueError):
        train.run(data,90,cfg,tmp_path,evaluation='TEST')


def fingerprint_path(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


@pytest.mark.parametrize('condition',['random','c32','c128'])
def test_activation_alignment_and_provenance(tiny_stories,condition):
    from src.framework.direction1.scaling import capture
    root,_,_=tiny_stories

    class Site(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm=torch.nn.Identity()
            self.mlp=torch.nn.Identity()

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers=torch.nn.ModuleList(Site() for _ in range(30))
        def forward(self,input_ids,**kwargs):
            y=(input_ids%1000).float().unsqueeze(-1).expand(-1,-1,576)
            for layer in self.layers:
                y=layer.mlp(layer.post_attention_layernorm(y+1))
            return y

    class Sentinel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model=Backbone()
        def forward(self,input_ids,logits_to_keep=0,**kwargs):
            self.model(input_ids)
            ids=input_ids[:,-logits_to_keep:]+1
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids,22000).float())

    net=Sentinel()
    for start in range(0,samples.count(condition,'TRAIN'),32):
        info=capture.extract(root,None,condition,'TRAIN',start,start+32,'cpu',net)
        assert info['correct']==32 and info['rounding_ratio']==0
    for site in [0,16,29]:
        x,y,d=capture.load(root,condition,'TRAIN',site)
        expected=(y%1000+site).float()[:,None].expand(-1,576)
        torch.testing.assert_close(x,expected)
        assert torch.equal(d,samples.labels(root,condition,'TRAIN')[1])
    assert capture.references(root,condition,condition,'TRAIN',32)['full']==1
    for layer in net.model.layers:
        assert not layer.mlp._forward_pre_hooks
    path=root/'cache'/condition/'TRAIN'/'0-32'/'layer-0.pt'
    path.write_bytes(path.read_bytes()+b'corrupt')
    with pytest.raises(ValueError):
        capture.load(root,condition,'TRAIN',0)


def test_campaign_grid_and_lock(tmp_path):
    import yaml
    from src.framework.direction1.scaling import campaign
    cfg=yaml.safe_load(campaign.PLAN.read_text())
    (tmp_path/'lock.json').write_text('{}')
    settings=list(campaign._settings(cfg,False))
    assert len(set(settings))==len(settings)==60
    paths=set()
    for layer in range(30):
        rates={str(layer):dict.fromkeys(campaign.ALL,.001)}
        for setting in settings:
            path,key=campaign._spec(tmp_path,cfg,'revision',layer,setting,dict(rates=rates))
            paths.add(path)
            c,n,f,s,_=setting
            assert s!=cfg['dev'] and key['evaluation']=='VAL'
            if f:
                assert c=='random' and list(key['rates'])==['RAW']
            elif n==100000 and c in ('opening','random'):
                assert set(key['other'])=={'opening','random'}-{c}
            else:
                assert key['other']==[]
        for setting in campaign._settings(cfg,True):
            _,key=campaign._spec(tmp_path,cfg,'revision',layer,setting,None)
            assert key['evaluation']=='SCREEN' and not key['other']
    assert len(paths)==1800


def test_paired_document_deltas():
    from src.framework.direction1.scaling.aggregate import paired
    rows=[]
    for seed in range(5):
        for family,prefix in [('mlp','00'),('affine','ff')]:
            rows.append(dict(layer=0,condition='random',eval_condition='random',
                             n=8192,fixed=False,method='RAW',family=family,seed=seed,
                             correct=prefix*4+'00'*12496,
                             accuracy=32/100000 if family=='affine' else 0.))
    draws=np.zeros((2,3125))
    draws[0,0]=draws[1,1]=3125
    paired(rows,draws)
    assert rows[1]['gap_low']==pytest.approx(2.5)
    assert rows[1]['gap_high']==pytest.approx(97.5)
    assert rows[0]['vs_affine_low']==pytest.approx(-97.5)
    with pytest.raises(ValueError):
        paired(rows[:-1],draws)
    rows[0]['accuracy']=1.
    with pytest.raises(ValueError):
        paired(rows,draws)
