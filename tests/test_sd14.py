"""Independent causal, statistical and scoring oracles for SD1.4."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import yaml

from src.framework.direction1.sd14 import campaign, data, generate, neural, scoring, worker


def test_capture_and_prefix_sentinel(monkeypatch):
    class Block:
        def __init__(self):
            self.post_attention_layernorm=nn.Identity()
            self.mlp=nn.Identity()

    class Body:
        layers=[Block() for _ in range(30)]
        norm=nn.Identity()
        def __call__(self,input_ids,use_cache):
            start=input_ids.float().cumsum(1)[:,:,None].expand(-1,-1,576)
            for i,b in enumerate(self.layers):
                b.mlp(b.post_attention_layernorm(start+i))
            return SimpleNamespace(last_hidden_state=self.norm(start+100))

    class Net:
        model=Body()
        lm_head=nn.Identity()
        def __call__(self,input_ids,use_cache):
            x=self.lm_head(self.model(input_ids,use_cache).last_hidden_state)
            y=torch.zeros((*x.shape[:2],49152))
            return SimpleNamespace(logits=y.scatter_(2,x[:,:,:1].long(),1))

    def prefix(net,p,site):
        return (p.cumsum(1)+site).float()[:,:,None].expand(-1,-1,576)
    monkeypatch.setattr(data.model,'prefix',prefix)
    x=torch.full((1,33),3)
    net=Net()
    h,b=data._base(net,x[:,:32])
    assert set(h)=={'13','19','24','29','final'}
    for k in h:
        torch.testing.assert_close(h[k],prefix(net,x[:,:32],100 if k=='final' else int(k)))
    y=b*2
    assert data._sentinel(net,x,h,b,y,1)['y']==296
    with pytest.raises(Exception,match='Wrong branch'):
        data._sentinel(net,x,h,b,b,1)


def test_one_site_only(monkeypatch):
    packet={k:torch.tensor(i) for i,k in enumerate(data.SITES)}
    monkeypatch.setattr(data,'_load',lambda *a:packet)
    for i,k in enumerate(data.SITES):
        v=data.load(None,'FIT',site=k)
        assert set(v)=={'h'} and v['h'].item()==i
    with pytest.raises(Exception,match='Unregistered'):
        data.load(None,'FIT',site='fusion')


def test_document_oof(monkeypatch):
    doc=torch.tensor([12,21,12,3,7,4,7,9,9,12])
    train=dict(doc=doc,y=2*doc,history=doc[:,None],b=doc+1)
    def generate_spy(fit,query,seed,pilot):
        assert set(query)=={'doc','b','history'}
        assert set(fit['doc'].tolist()).isdisjoint(query['doc'].tolist())
        ids=query['doc'].numpy()[:,None]+np.arange(10)
        return {'forest':(ids,ids*0.,np.full(len(ids),int(fit['y'].sum())))}
    monkeypatch.setattr(generate,'generate',generate_spy)
    (ids,_,support),fold=generate.oof(train,4)
    np.testing.assert_array_equal(ids[:,0],doc)
    assert set(fold)=={0,1}
    for i,f in enumerate(fold):
        assert support[i]==train['y'][fold!=f].sum()
        assert len(set(fold[doc.numpy()==doc[i].item()]))==1


@pytest.mark.parametrize('kind,width',[('affine',0),('mlp',1),('mlp',128),('bilinear',1),('bilinear',32)])
def test_streamed_scores(kind,width):
    torch.manual_seed(11)
    x=torch.randn(7,119,dtype=torch.double)
    c=torch.randn(7,10,34,dtype=torch.double)
    model=scoring.Head(119,kind,width).double()
    expected=model.first(torch.cat([x[:,None].expand(-1,10,-1),c],2))
    if kind=='mlp':
        expected=model.out(expected.relu())
    expected=expected.squeeze(-1)
    if kind=='bilinear':
        interaction=model.u.weight.T@model.v.weight
        expected+=torch.einsum('ij,jk,ifk->if',x[:,107:],interaction,c[:,:,2:])
    actual=model(x,c)
    torch.testing.assert_close(actual,expected)
    if kind=='affine':
        alt=model(-x,c)
        torch.testing.assert_close(actual-actual[:,:1],alt-alt[:,:1])


def test_token_normalization():
    x=torch.zeros(513,49152,dtype=torch.double)
    x[:,100]=np.log(49152)
    ids=np.tile(np.arange(10),(len(x),1))
    p=neural.probabilities(nn.Identity(),x,ids)
    np.testing.assert_allclose(p,1/(49152+49151),rtol=1e-5)


def test_selection():
    cfg=yaml.safe_load(campaign.CFG.read_text())
    items=[]
    for s in ('13','19','24','29','final'):
        names=set()
        for rep in ('TC','JOINT','RAW','RANDOM','MATCHED','history'):
            cells=list(worker.grid(s,rep,None))
            if rep!='history':
                assert [w for k,w in cells if k=='mlp']==[1,2,4,8,16,32,64,128]
            for k,w in cells:
                uid=f'{rep}-{k}'+(f'-{w}' if w else '')
                names.add(uid)
                r,v=.4,.6
                if k=='mlp':
                    if s=='19' and rep=='TC':
                        r=.55
                    if s=='24' and rep=='JOINT':
                        v=.8
                    if s=='final' and rep in ('TC','MATCHED'):
                        r=.7
                    if s=='29' and rep=='RAW':
                        v=.9
                items.append(dict(site=s,id=uid,agreement=r,**{'50':dict(precision=v)}))
        if s=='13':
            names.add('confidence')
        assert names==campaign.expected(cfg,s)
    lock=campaign.select(items,cfg)
    assert lock['sites']==cfg['sites']
    assert lock['finalists']['R']['absolute']['site']=='final'
    assert lock['finalists']['R']['advantage']['site']=='19'
    assert lock['finalists']['V']['absolute']['site']=='29'
    assert lock['finalists']['V']['advantage']['site']=='24'
    assert lock['ranks']['13']['RAW']==1


def test_paired_bootstrap():
    from src.framework.direction1.sd14.aggregate import comparisons
    doc=np.array([0,0,1,2,2,2,3,3,4,4])
    score=dict(doc=torch.tensor(doc),index=torch.arange(len(doc)))
    y=np.arange(10)%2==0
    cfg=dict(seeds=list(range(5)),bootstrap=107)
    arrays={(seed,'13',name):(y, sign*np.arange(10),y)
            for seed in cfg['seeds'] for name,sign in [('a',-1),('b',1)]}
    lock=dict(contrasts=[dict(task='V',site='13',right_site='13',left='a',right='b')])
    effect,=comparisons(lock,score,arrays,cfg)
    rng=np.random.default_rng(934526)
    draws=[]
    for _ in range(cfg['bootstrap']):
        samples=np.concatenate([np.flatnonzero(doc==d) for d in rng.integers(5,size=5)])
        order=np.sort(samples)
        n=len(order)//2
        draws.append(y[order[:n]].mean()-y[order[-n:]].mean())
    np.testing.assert_allclose([effect['low'],effect['high']],np.quantile(draws,[.025,.975]))
    assert effect['delta']==pytest.approx(.2)


def test_fresh_linear_agreement_forward():
    net = neural.Linear(3)
    x = torch.randn(2,3)
    torch.testing.assert_close(net(x), net.head(x))
    assert net(x).shape == (2,49152)
