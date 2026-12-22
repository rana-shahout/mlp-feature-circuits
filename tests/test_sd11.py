"""Independent temporal SD1.1 oracles, synthetic data only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.framework.direction1.sd11 import data


def test_original_positions_before_eos_filter():
    ids = torch.arange(99).reshape(3,33)
    b = torch.full((3,32),9)
    b[:,15:] = data.EOS
    b[0,15], b[0,19], b[0,31], b[2,15] = 16,1,32,82
    row,col = data._indices(b,4)
    r = data._tokens(ids,torch.tensor([3,7,9]),row,col,b[row,col])
    assert r['index'].tolist()==[15,19,31,79]
    assert r['doc'].tolist()==[3,3,3,9]
    assert r['following'].tolist()==[17,-1,-1,83]
    for i, end in enumerate([15,19,31,81]):
        for L in (1,2,3,5,8,16):
            assert r['history'][i,-L:].tolist()==list(range(end+1-L,end+1))
    with pytest.raises(Exception,match='EOS reserve'):
        data._indices(b,5)
    with pytest.raises(Exception):
        data._paths(None,'TEST',False)


def test_history_causal_long_branch(monkeypatch):
    class Net:
        def __init__(self):
            layer=SimpleNamespace(mlp=torch.nn.Identity(),post_attention_layernorm=torch.nn.Identity())
            self.model=SimpleNamespace(layers=[None]*13+[layer])
        def __call__(self,input_ids,use_cache,logits_to_keep=None):
            assert not use_cache
            s=input_ids.cumsum(1)
            layer=self.model.layers[13]
            layer.mlp(layer.post_attention_layernorm(s[...,None].float().expand(-1,-1,576)))
            logits=torch.zeros(*s.shape,49152)
            logits.scatter_(2,((s+1)%49152)[...,None],2.)
            return SimpleNamespace(logits=logits)

    def hidden(net,p,layer):
        assert layer==13
        return p.cumsum(1)[...,None].float().expand(-1,-1,576)
    monkeypatch.setattr(data.model,'prefix',hidden)
    x=torch.arange(1,34)[None]
    net=Net()
    h,b=data._base(net,x[:,:32])
    y=b*2
    result=data._sentinel(net,x,h,b,y)
    assert result==dict(row=0,col=30,b=497,y=994,observed=32)
    assert data._unknown(net,x[:,:31],b[:,30]).item()==994
    assert data._unknown(net,torch.tensor([[49150]]),torch.tensor([1])).item()==0
    with pytest.raises(Exception,match='Greedy branch'):
        data._sentinel(net,x,h,b,torch.roll(b,-1,1))
    wrong=h.clone()
    wrong[0,15,7]+=1
    with pytest.raises(AssertionError):
        data._sentinel(net,x,wrong,b,y)


def _toy(n=48):
    g=np.random.default_rng(708)
    endpoints=np.arange(15,32*n,32)
    inputs=g.normal(size=(32*n,512)).astype('f')
    tokens=g.choice([2,6,111,49151],size=(n,16))
    b=g.normal(size=(n,576)).astype('f')
    labels=g.choice([0,2,222,33,49151],size=n)
    return inputs,endpoints,tokens,b,labels


@pytest.mark.parametrize('arms',[('Current','B'),('A','C')])
def test_redundant_one_position(arms):
    from src.framework.direction1.sd11 import trees
    x,idx,ids,b,y=_toy()
    views=[trees.design(x,idx,ids,b,a,1) for a in arms]
    models=[trees.fit(v,y,'RF',32,4,12) for v in views]
    assert np.array_equal(*[trees.predict(m,v) for m,v in zip(models,views)])
    assert trees.stats(models[0])['used']==trees.stats(models[1])['used']


@pytest.mark.parametrize('lag',[0,2,15])
@pytest.mark.parametrize('membership',[False,True])
def test_categorical_lag(lag,membership):
    from src.framework.direction1.sd11 import trees
    _,idx,ids,b,y=_toy()
    ids.fill(19)
    b.fill(0)
    ids[:,-1-lag]=np.tile([2,9,500,49151],12)
    y=np.where(np.isin(ids[:,-1-lag],[9,49151] if membership else [9]),49151,0)
    v=trees.design(None,idx,ids,b,'E',16)
    m=trees.fit(v,y,'CART',2,1,17,all_ids=True,membership=membership)
    assert np.array_equal(trees.predict(m,v)[:,0],y)
    stats=trees.stats(m)
    assert (stats['nodes'],stats['depth'],stats['leaves'])==(3,1,2)
    assert stats['used'][f'X:{lag}']==1
    assert all(stats['proposed'][f'X:{i}'] for i in range(16))
    assert trees.usage(m,v)[f'X:{lag}']==len(y)


def test_unfiltered_hidden_lag():
    from src.framework.direction1.sd11 import trees
    x,idx,ids,b,y=_toy()
    x.fill(0)
    x[idx-2]=np.arange(len(idx))[:,None]%2
    y=np.arange(len(idx))%2
    b.fill(0)
    for arm,L in [('B',3),('B',2),('Current',1)]:
        v=trees.design(x,idx,ids,b,arm,L)
        m=trees.fit(v,y,'CART',2,1,17,quota=16)
        if L==3:
            assert trees.stats(m)['used']['Z:2']==1
            assert np.array_equal(trees.predict(m,v)[:,0],y)
        else:
            assert trees.stats(m)['nodes']==1


@pytest.mark.parametrize('kind',['CART','RF','ET'])
def test_temporal_full_dense_reference(kind):
    from src.framework.direction1.sd11 import trees
    x,idx,ids,b,y=_toy()
    v=trees.design(x,idx,ids,b,'C',3)
    m=trees.fit(v,y,kind,16,1 if kind=='CART' else 4,81,all_ids=True,membership=True)
    expected=[]
    used={k:0 for k in m['groups']}
    for i,end in enumerate(idx):
        prob=np.zeros(49152)
        for nodes,cuts,hist,sets in m['forest']:
            node=0
            while nodes[node,0]>=0:
                j,ch,start,stop=nodes[node,:4]
                cut=cuts[node]
                if j<1536:
                    lag,f=divmod(j,512)
                    group=f'Z:{lag}'
                    left=x[end-lag,f]<=cut
                elif j<2112:
                    group='b:0'
                    left=b[i,j-1536]<=cut
                else:
                    lag=j-2112
                    group=f'X:{lag}'
                    tok=ids[i,-lag-1]
                    left=tok==cut if cut>=0 else tok in sets[start:stop]
                used[group]+=1
                node=ch+int(not left)
            d=hist[slice(*nodes[node,2:4])]
            prob[d[:,0]]+=d[:,1]/d[:,1].sum()
        expected.append(np.argsort(-prob,kind='stable')[:5])
    assert np.array_equal(trees.predict(m,v),expected)
    assert used==trees.usage(m,v)


def test_neural_alignment():
    from src.framework.direction1.sd11 import neural
    table=torch.arange(100)[:,None].float()
    rows=dict(all_h=torch.arange(64)[:,None].float(),history=torch.arange(32).reshape(2,16),
              index=torch.tensor([16,47]),b=torch.tensor([44,6]),y=torch.tensor([99,88]))
    def build(arm,L):
        return neural.History(rows,arm,L,table,table+1000,None,device='cpu')
    for arm in ('Current','A','B','C','D','E','F'):
        x=build(arm,3)[:]
        expected=[] if arm=='E' else [47] if arm in ('Current','A') else [45,46,47]
        if arm in ('A','C','E','F'):
            expected.extend([1029,1030,1031])
        assert x[1].tolist()==expected+[6]
    for a,b in [('B','Current'),('C','A')]:
        torch.testing.assert_close(build(a,1)[:],build(b,1)[:])
    rows['index'][1]=33
    with pytest.raises(ValueError):
        build('F',3)


def test_suffix_support_and_exposure():
    from src.framework.direction1.sd11 import history
    def rows(z):
        return dict(history=torch.tensor([[0]*15+[a] for a,b,c in z]),
                    b=torch.tensor([b for a,b,c in z]), y=torch.tensor([c for a,b,c in z]))
    train=rows([(3,5,11),(4,5,11),(3,9,8)])
    fit=rows([(2,5,2),(3,9,8),(3,9,49151)])
    tune=rows([(2,5,11)])
    score=rows([(2,5,2),(3,9,2),(2,77,8)])
    result=list(history.counts(train,fit,tune,score,3,[1,2]))
    assert result[-1][:3]==(17,2,[0.,1.])
    assert result[-1][-1].tolist()==[[11,2,0,1,3],[8,49151,0,1,2],[8,11,2,49151,0]]
    score['y'].fill_(49151)
    assert np.array_equal(list(history.counts(train,fit,tune,score,3,[1,2]))[-1][-1],result[-1][-1])


@pytest.mark.parametrize('method,arm',[('RAW','D'),('RAW','F'),('TOKEN','E')])
def test_pooled_exposure(monkeypatch,tmp_path,method,arm):
    from src.framework.direction1.sd11 import neural
    trace=[]
    marks=dict(TRAIN=4,FIT=5,SELECT=6,TUNE=7,SCREEN=8)
    def load(root,split,pilot):
        value=marks[split]
        return dict(index=torch.tensor([15,16]),history=torch.zeros(2,16,dtype=torch.long),
                    b=torch.tensor([1,2]),all_h=torch.ones(32,2),y=torch.tensor([value]*2))
    def fit(net,train,valid,seed,cfg,tag,init=True):
        trace.append((train[1].tolist(),valid[1].tolist(),init))
        return {}
    class Fake(torch.nn.Module):
        def __init__(self,*args):
            super().__init__()
            self.head=None
    monkeypatch.setattr(neural,'_fit',fit)
    monkeypatch.setattr(neural,'Probe',Fake)
    monkeypatch.setattr(neural,'rank',lambda net,x:torch.zeros(2,5,dtype=torch.long))
    monkeypatch.setattr(neural.data,'load',load)
    monkeypatch.setattr(neural.data,'embedding',lambda root:torch.ones(4,576))
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    monkeypatch.setattr(torch.nn.Module,'cuda',lambda self:self)
    monkeypatch.setattr(neural.History.__init__,'__defaults__',(None,'cpu'))
    neural.heads(tmp_path,method,arm,3,42,2,True)
    assert trace==[([5,5],[7,7],True)]*2+[([4,4],[6,6],True),([5,5],[7,7],False)]*2
