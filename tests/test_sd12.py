"""Independent checks of SD1.2 candidate identities and conditional probabilities."""
import joblib
import numpy as np
import pytest
import torch

from src.framework.direction1.sd12 import data, generate as g, heads


def test_endpoint():
    x = torch.arange(66).reshape(2,33)
    r = data._tokens(x, torch.tensor([7,99]), torch.tensor([1,0]), torch.tensor([15,31]))
    assert r["history"].tolist() == [list(range(33,49)),list(range(16,32))]
    assert r["index"].tolist() == [47,31]
    assert r["doc"].tolist() == [99,7]
    with pytest.raises(Exception,match="endpoint"):
        data._tokens(x,torch.tensor([7,99]),torch.tensor([1]),torch.tensor([14]))


def check(output,i,p,y,support):
    ids,prob,n = output
    positive = list(np.argsort(-p,kind="stable")[:np.count_nonzero(p)])
    prior = np.argsort(-np.bincount(y,minlength=49152),kind="stable")
    expected = positive + [j for j in prior[:100] if p[j]==0]
    np.testing.assert_array_equal(ids[i],expected[:50])
    np.testing.assert_allclose(prob[i],p[ids[i]])
    assert n[i] == pytest.approx(support)


def test_dense_suffix_and_truncation():
    x = np.array([[1,2,3,4,5]]*60 + [[1,2,3,6,5]]*3 + [[2,3,4,5,6]])
    y = np.array(list(range(60))+[49151]*3+[1])
    q = np.array([[1,2,3,4,5],[1,2,3,6,5],[0,0,0,0,5],[0,0,0,0,7]])
    output = g.suffix(x,y,q)
    for i,idx in enumerate((slice(60),slice(60,63),slice(63),slice(None))):
        check(output,i,np.bincount(y[idx],minlength=49152)/len(y[idx]),y,len(y[idx]))


def test_forest_no_query_labels(monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.integers(0,6,(80,16))
    b = rng.integers(0,6,80)
    y = rng.choice([0,1,42,49151],80)
    emb = rng.standard_normal((6,576)).astype("f")
    monkeypatch.setattr(g,"embedding",lambda _:emb)
    train = dict(history=x,b=b,y=y,doc=np.arange(80))
    q = dict(history=x[:7],b=b[:7],doc=np.arange(80,87))
    out = g.generate(train,q,31,True)
    other = g.generate(train,dict(q,y=np.full(7,3911),following=np.arange(7)),31,True)
    for k in out:
        for a,c in zip(out[k],other[k],strict=True):
            np.testing.assert_array_equal(a,c)
    with pytest.raises(ValueError,match="overlap"):
        g.generate(train,train,31,True)
    view = g.trees.design(None,None,x[:,-4:],emb[b],"E",2)
    m = g.trees.fit(view,y,"RF",1024,8,31,quota=12)
    for i in range(7):
        p = np.zeros(49152)
        support = 0
        for nodes,cuts,hist,_ in m["forest"]:
            node = 0
            while nodes[node,0]>=0:
                j,left = nodes[node,:2]
                condition = emb[b[i],j]<=cuts[node] if j<576 else x[i,575-j]==cuts[node]
                node = left+int(not condition)
            counts = hist[slice(*nodes[node,2:4])]
            total = counts[:,1].sum()
            support += total
            p[counts[:,0]] += counts[:,1]/total
        check(out["forest"],i,p/8,y,support/8)


@pytest.mark.parametrize("classes,kind",[(2,"rf"),(51,"extra"),(11,"support"),(6,"capacity")])
def test_fitted_class_mapping(tmp_path,classes,kind):
    rng = np.random.default_rng(43)
    xs = [rng.normal(size=(n,4)).astype("f") for n in (60,20,10)]
    ys = [rng.choice([0,classes-1],len(x)) for x in xs]
    path = tmp_path/"test.joblib"
    with pytest.raises(ValueError,match="only FIT"):
        heads.fit(path,xs,ys,77,classes,kind)
    score,tune,diag = heads.fit(path,xs,ys[:2],77,classes,kind)
    state = joblib.load(path)
    prior = np.bincount(ys[0],minlength=classes)/60
    for prob,x in [(score,xs[2]),(tune,xs[1])]:
        expected = np.zeros_like(prob,dtype=float)
        for tree in state["model"].estimators_:
            for i,node in enumerate(tree.apply(x)):
                counts = tree.tree_.value[node,0]
                expected[i,[0,-1]] += counts/counts.sum()/8
        s = diag["shrink"]
        np.testing.assert_allclose(prob,(1-s)*expected+s*prior,atol=1e-6)


def test_rank_fallback_and_corrections():
    from src.framework.direction1.sd12 import worker as w
    ids = np.tile([7,41,49151],(5,1))
    y = np.array([7,49151,9,7,41])
    assert w.rank_target(ids,y).tolist() == [0,2,3,0,1]
    pred,m = w.rerank(ids,y,np.array([3,2,3,1,3]))
    assert pred.tolist() == [7,49151,7,41,7]
    assert m == pytest.approx(dict(coverage=.8,conditional=.5,agreement=.4,corrections=.2,regressions=.2))
    pred,m = w.rerank(ids,np.zeros(5),np.full(5,3))
    assert m["conditional"] == m["agreement"] == m["coverage"] == 0


def test_tied_rates():
    from src.framework.direction1.sd12 import worker as w
    keys = w.tie(np.arange(8))
    assert len(set(keys)) == 8
    y = np.zeros(8,bool)
    y[np.argsort(keys)[[0,1,3,7]]] = True
    rates = w.rates(np.full(8,.5),y,keys,.5)
    assert rates["25"]["precision"] == 1
    assert rates["50"]["counts"] == [37.5,12.5,12.5,37.5]
    assert rates["75"]["recall"] == .75
    assert rates["threshold"]["rate"] == 1
    assert rates["brier"] == .25 and rates["ece"] == 0


def test_input_order_and_isolation():
    from src.framework.direction1.sd12 import worker as w
    rows = dict(history=torch.tensor([[4,2,3]]),b=torch.tensor([5]),y=torch.tensor([99]))
    table = np.arange(20).reshape(10,2)
    out = w.inputs(rows,table,np.array([[1,99]]),np.array([[.6,.2]]),np.array([2]),np.array([[88]]))
    np.testing.assert_allclose(out,[[4,5,6,7,10,11,2,3,.6,.2,np.log(3),88]])


def test_pilot_split_access(monkeypatch,tmp_path):
    from src.framework.direction1.sd12 import worker as w
    def load(root,split,pilot):
        label = {"TRAIN":9,"FIT":1,"TUNE":4,"SCREEN":0}[split]
        return dict(history=torch.ones(8,16,dtype=torch.long),doc=torch.arange(8)+label*10,
                    b=torch.ones(8,dtype=torch.long),index=torch.arange(8),
                    y=torch.full((8,),label),h=torch.zeros(8,2))
    def generate(train,query,seed,pilot):
        assert set(query)=={"doc","b","history"} and train["y"].eq(9).all()
        result = (np.tile(np.arange(50),(24,1)),np.full((24,50),.02),np.ones(24))
        return {"suffix":result,"forest":result}
    def fit(path,xs,ys,seed,classes,kind,pilot):
        assert len(ys)==2 and len(xs)==3
        assert np.all(ys[0]==(0 if classes==2 else 1))
        assert np.all(ys[1]==(0 if classes==2 else 3))
        return np.eye(classes)[np.zeros(8,int)],np.full((8,classes),1/classes),{}
    monkeypatch.setattr(w.data,"load",load)
    monkeypatch.setattr(w.generate,"generate",generate)
    monkeypatch.setattr(w.neural,"train",lambda *a:None)
    monkeypatch.setattr(w.neural,"transform",lambda _,p:p["h"])
    monkeypatch.setattr(w.data,"embedding",lambda _:torch.eye(5))
    monkeypatch.setattr(w.neural,"token_projection",lambda:torch.eye(5))
    monkeypatch.setattr(w,"references",lambda *a:{})
    monkeypatch.setattr(w.heads,"fit",fit)
    records = w.study(tmp_path,8,77,{"K":[3]},True)
    assert len(records)==56
    assert all(r["agreement"]==1 for r in records if r.get("task")=="R")
    assert all(r["prevalence"]==1 for r in records if r.get("task")=="V")
