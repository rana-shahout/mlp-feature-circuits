"""Independent indexed-tree replay, sampling and decision tests for SD1.3."""
import joblib
import numpy as np
import pytest
import torch
from src.framework.direction1.sd13 import campaign as c, scoring as s, worker as w, data


def fixture(mask=False, n=57):
    r = np.random.default_rng(139)
    ids = np.array([r.choice(50, 10, replace=False) for _ in range(n)])
    rows = dict(history=r.integers(50, size=(n,16)), b=r.integers(50, size=n))
    table = r.standard_normal((50,32)).astype('f')
    support = r.integers(30, size=n)
    scores = r.random((n,10)).astype('f')
    bank = r.normal(size=(n,12)).astype('f')
    y = ids[np.arange(n), np.arange(n)%10].copy()
    y[::4] = 50-1
    return (rows, table, ids, scores, support, bank), y


def dense(args, mask):
    rows, table, ids, scores, support, bank = args
    out = []
    for i, group in enumerate(ids):
        for j, candidate in enumerate(group):
            history = [*rows['history'][i,-2:], rows['b'][i]]
            out.append(np.r_[np.log1p(support[i]), scores[i], table[history].ravel(),
                             bank[i], j, scores[i,j], table[candidate]*(not mask or j==0)])
    return np.asarray(out,'f')


@pytest.mark.parametrize("mask", [True,False])
def test_identity(mask):
    args,y = fixture()
    v = s.inputs(*args, masked=mask)
    x = dense(args,mask)
    np.testing.assert_allclose(v.rows(np.arange(len(y))).reshape(x.shape), x)
    lab = s.labels(v,y)
    assert lab.sum(1).tolist()==[int(b in a) for a,b in zip(args[2],y)]
    assert not lab.all() and not lab[::4].all(axis=1).any() and not lab.sum(1).min()
    args[0]['y']=y[::-1]
    args[0]['history'][:,:14]=0
    swapped=args[2].copy()
    swapped[1,[7,8]]=swapped[1,[8,7]]
    new=s.inputs(*args[:2],swapped,*args[3:],masked=mask)
    changed=np.any(new.rows(np.arange(len(y))).reshape(x.shape)!=x,axis=1)
    assert np.flatnonzero(changed).tolist()==([] if mask else [17,18])
    swapped[2,1]=swapped[2,0]
    with pytest.raises(ValueError):
        s.inputs(*args[:2],swapped,*args[3:])


@pytest.mark.parametrize("route,mask",[("rf",False),("balanced",True)])
def test_bootstrap_tree_oracle(tmp_path, route, mask):
    args,y=fixture()
    x=dense(args,mask)
    labels=(args[2]==y[:,None]).ravel()
    v=s.inputs(*args,masked=mask)
    path=tmp_path/'fit'
    out,t,diag=s.fit(path,[v]*3,[y,y],701,route)
    state=joblib.load(path)
    assert len(state['trees'])==8 and max(diag['depth'])<=20
    estimates=[]
    for i,tree in enumerate(state['trees']):
        # Recover the full prefix bootstrap with MT19937, then recompute every
        # reached node's Gini reduction, class fraction, and the scored leaves.
        random=np.random.RandomState(701*8+i)
        prefix=random.randint(0,2**32,size=len(y),dtype=np.uint32)%len(y)
        train=(prefix[:,None]*10+np.arange(10)).ravel()
        prob=np.empty(len(x))
        stack=[(0,train,np.arange(len(x)))]
        while stack:
            node,ix,q=stack.pop()
            feature,cut,left,p,gain=tree[node]
            assert p==pytest.approx(labels[ix].mean())
            if feature<0:
                prob[q]=p
                continue
            side=x[ix,int(feature)]>cut
            right=x[q,int(feature)]>cut
            assert 0<side.sum()<len(ix)
            assert gain==pytest.approx(2*sum(len(j)*(labels[j].mean()-p)**2 for j in (ix[side],ix[~side])))
            stack.extend([(int(left),ix[~side],q[~right]),(int(left)+1,ix[side],q[right])])
        estimates.append(prob)
    a=state['shrink']
    np.testing.assert_allclose(out.ravel(),(1-a)*np.mean(estimates,0)+a*labels.mean(),atol=2e-7)
    np.testing.assert_array_equal(out,t)


@pytest.mark.parametrize("kind",["affine","mlp"])
def test_neural(tmp_path,kind):
    args,y=fixture()
    v=s.inputs(*args)
    x=torch.tensor(dense(args,False))
    p=tmp_path/'net'
    out,_,_=s.fit(p,[v]*3,[y,y],17,kind,True)
    ck=joblib.load(p)
    torch.testing.assert_close(x.mean(0),ck['mean'])
    torch.testing.assert_close(x.std(0,unbiased=False).clamp_min(1e-4),ck['std'])
    a=(x-ck['mean'])/ck['std']
    weights=ck['weights']
    for k in ([''] if kind=='affine' else ['0.','2.']):
        a=a@weights[k+'weight'].T+weights[k+'bias']
        if k=='0.':
            a=a.relu()
    np.testing.assert_allclose(a.sigmoid().numpy().reshape(-1,10),out,atol=1e-6)


def test_decisions():
    ids=np.tile(np.arange(10),(4,1))
    y=np.array([1,0,11,0])
    s1=np.zeros_like(ids,dtype=float)
    s1[:,0]=[.8,.7,.6,.3]
    s1[:,1]=[.9,.7,.2,.8]
    result,row=w.rerank(ids,y,s1.argmax(1))
    assert result.tolist()==[1,0,0,1]
    assert row==pytest.approx(dict(coverage=.75,agreement=.5,conditional=2/3,corrections=.25,regressions=.25))
    v=w.rates(s1[:,0],y==0,np.arange(4),.65)
    assert v['50']['precision']==v['50']['recall']==.5
    assert v['50']['counts']==[25]*4


def test_roles_and_selection(tmp_path):
    assert data.SIZES==dict(TRAIN=500000,FIT=500000,SELECT=8192,TUNE=8192,SCREEN=8192,VAL=100000)
    assert set(data.CAPTURE_HASHES)==set(data.PILOT)==set(data.SIZES)-{'VAL'}
    for split,pilot in [('TEST',False),('VAL',True)]:
        with pytest.raises(Exception,match='Unexpected role'):
            data._paths(tmp_path,split,pilot)
    x=data._tokens(torch.arange(66).reshape(2,33),torch.tensor([42,43]),
                   torch.tensor([0,1]),torch.tensor([15,31]))
    assert x['history'][:,-2:].tolist()==[[14,15],[63,64]]
    assert len(c.expected("rf"))==17
    rows=[dict(id='shared-'+k+'-rf',agreement=a,**{'50':dict(precision=b)})
          for k,a,b in [('TC',.3,.7),('JOINT',.2,.9),('RAW',1,1)]]
    assert c.objective(rows,'rf')==pytest.approx(.525)
