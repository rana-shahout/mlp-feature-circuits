"""Independent SD1 references. No pretrained weights or story assets needed."""
from collections import Counter
from types import SimpleNamespace
import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.framework.direction1.sd1 import trees, data, neural


def impurity(y):
    return len(y) - sum(c*c for c in Counter(y).values())/len(y)


def test_cart_best_first():
    rng = np.random.default_rng(73)
    X = rng.normal(size=(101, 6)).astype('f')
    y = rng.choice([1, 49151, 5, 27], len(X))
    nodes, cuts, hist = trees.fit(X,y,"CART",7,1,33)["forest"][0]
    active = {0: np.arange(len(X))}
    for child in range(1, 13, 2):
        candidates = []
        for i, rows in active.items():
            for j in range(X.shape[1]):
                vals = np.unique(X[rows,j]).astype(float)
                for cut in (vals[1:]+vals[:-1])/2:
                    mask = X[rows,j] <= cut
                    gain = impurity(y[rows])-impurity(y[rows[mask]])-impurity(y[rows[~mask]])
                    candidates.append((gain,i,j,cut))
        i, = np.flatnonzero(nodes[:,1]==child)
        j = nodes[i,0]
        gain, = [g for g,k,l,c in candidates if k==i and l==j and c==cuts[i]]
        assert gain == pytest.approx(max(candidates)[0])
        rows = active.pop(i)
        mask = X[rows,j] <= cuts[i]
        active[child],active[child+1] = rows[mask],rows[~mask]
    for i,rows in active.items():
        _,_,a,b,_,n=nodes[i]
        assert n==len(rows) and dict(hist[a:b])==Counter(y[rows])


@pytest.mark.parametrize('kind,count',[('CART',1),('RF',8),('ET',8)])
def test_exact_full_vocab(kind,count):
    rng=np.random.default_rng(55)
    X=rng.integers(-5,6,(201,4)).astype('f')
    y=rng.choice([0, 33, 123, 75, 9, 8, 49151],len(X))
    m=trees.fit(X,y,kind,64,count,87)
    pred=trees.predict(m,X[:19])
    assert trees.stats(m)['nodes']==2*64-count
    for x,top in zip(X,pred):
        dense=np.zeros(49152)
        for t,(nodes,cuts,hist) in enumerate(m['forest']):
            i=0
            path=[]
            while nodes[i,0]>=0:
                f,left=nodes[i,:2]
                go=x[f]>cuts[i]
                path.append((i,f,'right' if go else 'left'))
                i=left+int(go)
            if t==0:
                assert path==[(s['node'],s['feature'],s['branch']) for s in trees.trace(m,x)]
            a,b=nodes[i,2:4]
            v=hist[a:b]
            assert v[:,1].sum()==nodes[i,5]
            dense[v[:,0]]+=v[:,1]/v[:,1].sum()
        assert np.array_equal(top,np.argsort(-dense,kind='stable')[:5])


def test_ties_and_validation():
    X=np.ones((4,2))
    m=trees.fit(X,[49151,11,11,49151],'CART',64,1,2)
    assert trees.predict(m,X)[0].tolist()==[11,49151,0,1,2]
    for bad in (-1,49152):
        with pytest.raises(ValueError):
            trees.fit(X,[bad]*4,'CART',64,1,2)


class Sentinel:
    def __init__(self):
        self.layer=SimpleNamespace(post_attention_layernorm=nn.Identity(),mlp=nn.Identity())
        self.model=SimpleNamespace(layers=[None]*13+[self.layer])

    def __call__(self,input_ids,use_cache,logits_to_keep=None):
        assert not use_cache
        s=input_ids.cumsum(1)
        self.layer.mlp(self.layer.post_attention_layernorm(s[...,None].expand(-1,-1,576).float()))
        logits=torch.zeros(*s.shape,49152)
        logits.scatter_(2,((s+1)%49152)[...,None],2.)
        return SimpleNamespace(logits=logits)


def test_causality_and_branch():
    net=Sentinel()
    x=torch.arange(1,34).reshape(1,-1)
    h,b=data._base(net,x[:,:32])
    x[:,3:]=999
    h2,b2=data._base(net,x[:,:32])
    assert h[0,2,0]==6 and b[0,2]==7
    assert torch.equal(h[:,:3],h2[:,:3]) and torch.equal(b[:,:3],b2[:,:3])
    assert data._unknown(net,x[:,:3],b[:,2]).item()==14
    assert data._unknown(net,torch.tensor([[49150]]),torch.tensor([1])).item()==0
    assert data._greedy(torch.zeros(2,49152)).tolist()==[0,0]


def test_position_filter():
    ids=torch.arange(66).reshape(2,33)
    b=torch.zeros(2,32,dtype=torch.long)
    b[0,1]=2
    b[0,31]=32
    b[1,0]=25
    r,c=data._indices(b,3)
    v=data._tokens(ids,torch.tensor([25,42]),r,c,b[r,c])
    assert v['history'][0].tolist()==[-1]*30+[0,1]
    assert v['history'][2].tolist()==[-1]*31+[33]
    assert v['doc'].tolist()==[25,25,42]
    assert v['observed'].tolist()==[2,32,34]
    assert v['following'].tolist()==[3,-1,-1]


@pytest.mark.parametrize('arm,key',[('A','b'),('B','y'),('O','observed')])
def test_training_targets(arm,key):
    t=torch.randn(3,576)
    rows=dict(h=t,b=torch.tensor([1,2,3]),observed=torch.tensor([4,5,6]),y=torch.tensor([49151,0,99]))
    embedding=torch.randn(4,576)
    x=neural._raw(rows,embedding,arm)
    assert torch.equal(x,t if arm!='B' else torch.cat([t,embedding[1:]],1))
    y=neural._labels(rows,arm)
    assert torch.equal(y,rows[key])
    with torch.no_grad():
        for method in ('SAE','TC','JOINT'):
            enc=neural.Encoder(method,7,arm)
            z=F.relu(enc.encoder(t))
            if enc.head:
                classification=F.cross_entropy(enc.head(torch.cat([z,x[:,576:]],1)),rows[key])
            if enc.rec:
                rec=(enc.rec(z)-t).square().mean()
            expected=rec if method=='SAE' else classification if method=='TC' else (classification/math.log(49152)+rec)/2
            torch.testing.assert_close(enc.loss(x,y),expected)


def test_distinct_estimands():
    from src.framework.direction1.sd1 import worker
    rows=dict(b=torch.tensor([3,6]),y=torch.tensor([9,49151]),
              observed=torch.tensor([9,6]),following=torch.tensor([-1,0]))
    ids=np.array([[9,8,7,6,3],[0,1,2,3,49151]])
    for arm in ('A','O'):
        m=worker.metrics(ids,rows,arm)
        assert (m['agreement'],m['coverage'],m['accuracy'],m['observed_n'])==(0,.5,.5,2)
    m=worker.metrics(ids,rows,'B')
    assert (m['agreement'],m['coverage'],m['accuracy'],m['observed_n'])==(.5,1.,1.,1)
    with pytest.raises(ValueError):
        worker.metrics(np.zeros((2,5),int),rows,'B')


def test_history_backoff():
    from src.framework.direction1.sd1 import worker
    train=dict(history=torch.tensor([[3,4,6],[2,9,5],[2,9,5],[3,4,6]]),
               b=torch.tensor([77,77,77,4]),y=torch.tensor([9,10,10,9]))
    score=dict(history=torch.tensor([[3,4,6],[2,9,5],[8,8,8]]),b=torch.tensor([77,77,66]))
    pred=dict(worker.token_predictions(train,score,"B"))
    assert pred[0][:,0].tolist()==[9,9,9]
    assert pred[1][:,0].tolist()==[10,10,9]
    assert pred[4][:,0].tolist()==[9,10,9]


def test_document_resampling():
    from src.framework.direction1.sd1.aggregate import bootstrap
    doc=np.array([3,3,3,7,9])
    values=np.array([[0,1,1,-1,1],[1,0,1,0,1]])
    rng=np.random.default_rng(71339)
    ref=[]
    for _ in range(205):
        sample=rng.choice([3,7,9],3)
        ref.append(np.concatenate([values[:,doc==s] for s in sample],axis=1).mean(1))
    np.testing.assert_allclose(bootstrap(doc,values,205),np.percentile(ref,[2.5,97.5],axis=0))


def test_sd1_plan(tmp_path):
    import yaml
    from src.framework.direction1.sd1 import worker as w, aggregate
    cfg=yaml.safe_load(w.PLAN.read_text())
    assert cfg['splits']==data.SIZES and cfg['splits']['VAL']>=100000
    assert len(set(cfg['seeds']+[cfg['dev'],cfg['pilot']]))==7
    expected=[('CART',l,1,'plain') for l in (64,256,1024,4096,16384)]
    expected.extend((k,l,t,'plain') for k in ('RF','ET') for l in (4096,16384) for t in (8,16,32,64))
    assert sorted(w.grid(cfg))==sorted(expected)
    rows=[]
    for a in ('A','O','B'):
        for m in ('RAW','RANDOM','SAE','TC','JOINT','TOKEN'):
            for width in ([0] if m in ('RAW','TOKEN') else [512,1024,2048]):
                for kind,l,t,role in expected:
                    score=1 if m=='RAW' else .9 if m=='RANDOM' else .7 if width==1024 else .1
                    if width==1024 and kind=='ET' and m=='JOINT':
                        score=.8
                    rows.append(dict(method=m,arm=a,width=width,n=100000,seed=cfg['dev'],kind=kind,
                                     cap=l,count=t,role=role,agreement=score,accuracy=1-score))
    plan=w.selection(rows)
    for a,c in plan.items():
        assert (c['method'],c['width'],c['kind'],c['cap'],c['count'])==('JOINT',1024,'ET',4096,8)
        assert c['widths']['RANDOM']==1024
        assert ('ET',4096,8,'pooled') in w.requests(plan,a,'RAW')
        assert (('ET',4096,8,'ablated') in w.requests(plan,a,'JOINT'))==(a=='B')
    with pytest.raises(ValueError,match="grid"):
        aggregate.validate_grid(rows,cfg,plan)
    (tmp_path/'lock.json').write_text('{}')
    (tmp_path/'lock.sha256').write_text('bad')
    with pytest.raises(ValueError,match='drift'):
        w.frozen(tmp_path)


def test_sd1_publisher_and_window_integrity(tmp_path):
    from scripts import publish_figures as p
    spec=p.STUDIES["direction1/sd1-layer13-token-trees"]
    assert spec.branch=='main' and set(spec.captions)=={'tree-size','comparisons','coverage'}
    (tmp_path/'SUMMARY.md').write_text('![plot](figures/tree-size.png)')
    with pytest.raises(Exception,match="Broken report link"):
        p.check_images(tmp_path,tmp_path,spec)
    (tmp_path/'samples.json').write_text('{"files":{"windows-FIT.pt":"bad"}}')
    (tmp_path/'windows-FIT.pt').write_bytes(b'wrong-window')
    with pytest.raises(Exception,match="Window hash"):
        data._windows(tmp_path,'FIT')


def test_sd1_accounting_requires_each_screen_task():
    from scripts.publish_figures import sd1_job_id

    assert [sd1_job_id("123", "screen", i) for i in range(3)] == ["123_0", "123_1", "123_2"]
    for stage in ("scale", "train", "tree"):
        assert sd1_job_id("123", stage, 1) == "123_1"
    for stage in ("pilot", "ptree", "peval", "capture", "validate", "lock", "report"):
        assert sd1_job_id("123", stage, 0) == "123"
