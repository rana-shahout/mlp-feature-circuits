"""Development round one only. All data and checkpoints here are synthetic."""
import hashlib
import json
import math

import numpy as np
import pytest

from src.framework.direction1.sdv1 import balanced, data, fit


def _factors(n):
    # Match the groups' L1 weights on unit magnitudes while retaining total energy.
    rel = np.ones(36 + n)
    if n:
        rel[36:] = 36/n
    return rel / np.sqrt(np.mean(rel**2))


@pytest.mark.parametrize("n", [0, 576, 30*576])
def test_scaled_design_and_budget(n):
    d = n + 36
    q, gain = balanced.factors(d)
    units = _factors(n)
    assert gain == pytest.approx(units[0])
    assert q == pytest.approx(units[-1]/units[0])
    mu = np.linspace(-1, 1, d, dtype=np.float32)
    scale = np.linspace(.5, 2, d, dtype=np.float32)
    x = np.stack([mu+scale, mu-scale, mu+3*scale, mu])
    want = ((x.astype(float)-mu)/scale)*units
    balanced.transform(x, mu, scale)
    np.testing.assert_allclose(x, want, rtol=3.e-6, atol=1.e-7)
    assert np.square(x[0]).sum() == pytest.approx(d, rel=2.e-6)
    if n:
        assert x[0, :36].sum() == pytest.approx(x[0, 36:].sum(), rel=2.e-6)
    config = fit._settings(False)
    frozen = json.dumps(config, sort_keys=True)
    variant = balanced.settings(config, d)
    assert json.dumps(config, sort_keys=True) == frozen
    np.testing.assert_allclose(np.asarray(variant["C"])*gain**2, [.0001,.001,.01,.1,1.])
    # fit._mlp has its own dimension multiplier, so verify the effective LR.
    effective = np.asarray(variant["lrs"])*min(1.,math.sqrt(612/d))
    np.testing.assert_allclose(effective*gain, [.00075,.003])
    for key in ("epochs","batch","decay","widths","seeds","tol","max_iter","patience"):
        assert variant[key] == config[key]


@pytest.mark.parametrize("family,ok1,ok2,loss2,use_alt", [
    ("logistic",True,False,.20,False),
    ("logistic",False,True,.70,True),
    ("logistic",True,True,.29,True),
    ("logistic",True,True,.30,False),
    ("logistic",False,False,.40,False),
    ("logistic",False,False,.28,True),
    ("mlp",False,True,.31,False),
    ("mlp",True,False,.29,True),
    ("mlp",True,True,.30,False),
])
def test_choice_uses_tune_bce_and_original_on_tie(family,ok1,ok2,loss2,use_alt):
    a=dict(family=family,tune_bce=.30,converged=ok1,tune_filtered=0)
    b=dict(family=family,tune_bce=loss2,converged=ok2,tune_filtered=40)
    assert bool(balanced.prefer(a,b)) == use_alt


def _artificial(n,start):
    rng = np.random.default_rng(1024+start)
    y = np.arange(n)%2==0
    state = rng.normal(loc=.01*start,size=(n,30,576)).astype(np.float32)
    state[:,10,3] = 3*y
    state[:,:,0] = 3  # constant coordinate
    return dict(doc=np.arange(start,start+n), round=np.zeros(n,int),
                step=np.ones(n,int), candidate=rng.integers(1,500,n),
                confidence=(.3+.4*y).astype(np.float32), entropy=rng.random(n),
                margin=.1*rng.random(n), y=y, h=state, u=-state,
                final=state[:,4].copy())


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _independent_replay(raw,row,tune,alternative):
    rep = row["rep"]
    if row["family"]=="score":
        return tune['confidence'] if rep=="CONFIDENCE" else np.ones(len(tune['doc']))
    x = fit.design(tune,rep,row['layer'])
    with np.load(raw / row['checkpoint']) as c:
        z = (x.astype(float)-c['mean'])/c['scale']
        if alternative:
            z *= _factors(z.shape[1]-36)
        if row['family']=='logistic':
            score = z @ c['weight'] + c['bias']
        elif row['family']=='mlp':
            hidden = np.maximum(0, z @ c['0.weight'].T + c['0.bias'])
            score = (hidden @ c['2.weight'].T + c['2.bias']).ravel()
        else:
            assert not alternative
            def walk(item):
                n = 0
                while c['left'][n] >= 0:
                    left = item[c['feature'][n]] <= c['threshold'][n]
                    n = c['left' if left else 'right'][n]
                return c['prob'][n]
            return np.array([walk(item) for item in z])
    return 1/(1+np.exp(-score))


@pytest.mark.parametrize('selected',[11,13])
def test_balanced_grid_and_replay(tmp_path,monkeypatch,selected):
    raw = tmp_path
    d = {'FIT': _artificial(30,0), 'TUNE': _artificial(18,50)}
    allowed=[]
    def synthetic(root,role):
        assert root==raw
        allowed.append(role)
        return d[role]
    monkeypatch.setattr(data, 'load', synthetic)
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','1')
    monkeypatch.setattr(fit,'_best',lambda rows:selected)
    base = fit.run(raw,smoke=True)
    frozen = {p:_hash(p) for p in raw.rglob('*') if p.is_file()}
    allowed.clear()
    calls=[]
    original_job=fit._fit_one
    def record(folder,rep,layer,family,size,seed,*args):
        calls.append((rep,layer,family,size,seed))
        return original_job(folder,rep,layer,family,size,seed,*args)
    monkeypatch.setattr(fit,'_fit_one',record)
    d['TUNE']['y'][0] ^= True
    with pytest.raises(ValueError,match='Changed TUNE'):
        balanced.run(raw)
    d['TUNE']['y'][0] ^= True
    assert not calls
    allowed.clear()
    result = balanced.run(raw)
    assert allowed==['FIT','TUNE']
    assert result['best']==selected and result['screen']==base['screen']
    assert all(_hash(p)==digest for p,digest in frozen.items())
    assert len(result['models'])==len(result['records'])==26
    arms = {'FINAL','L13','H','U'} if selected==13 else {'FINAL','L13','BEST','H','U'}
    expected={(arm,{'L13':13,'BEST':selected}.get(arm),family,size,seed)
              for arm in arms for family,size,seed in
              [('logistic',0,0),('mlp',16,73101),('mlp',64,73101)]}
    assert set(calls)==expected and len(calls)==len(expected)
    calls.clear()
    allowed.clear()
    assert balanced.run(raw)==result and not calls and not allowed
    tune=d['TUNE']
    with pytest.raises(ValueError):
        list(balanced.predict(raw,tune))
    inputs={k:v for k,v in tune.items() if k not in ('y','doc','round','eligible')}
    preds=list(balanced.predict(raw,inputs))
    aliased={}
    for orig,record,(row,scores) in zip(base["models"],result["records"],preds,strict=True):
        assert record['original']==orig
        alt=record['alternative']
        if orig['family'] in ('score','cart') or orig['rep']=='COMMON':
            assert alt is None
            assert record['choice']=='original'
        else:
            assert alt is not None
            assert (orig['layer'],orig['size'],orig['seed'])==(alt['layer'],alt['size'],alt['seed'])
            if orig['rep']=='BEST':
                assert alt['layer']==selected
            g=_factors(orig['dim']-36)[0]
            if orig['family']=='logistic':
                assert alt['C']==pytest.approx(.001/g**2)
            else:
                assert alt['lr']==pytest.approx(.003/g)
            p = _independent_replay(raw/'balanced',alt,tune,True)
            loss = -np.mean(np.log(np.where(tune['y'],p,1-p)))
            assert loss==pytest.approx(alt['tune_bce'],abs=2.e-6)
        from_alt=record['choice']=='alternative'
        expect=_independent_replay(raw,row,tune,from_alt)
        np.testing.assert_allclose(scores,expect,atol=2.e-6)
        if selected==13 and row['rep']=='L13':
            aliased[row['checkpoint']]=scores
        if selected==13 and row['rep']=='BEST':
            np.testing.assert_array_equal(aliased[row['checkpoint']],scores)
    marker=raw/'balanced.json'
    payload=marker.read_bytes()
    bad=json.loads(payload)
    bad['records'][0]['choice']='alternative'
    marker.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        balanced.verify(raw)
    marker.write_bytes(payload)
    next((raw/'balanced'/'heads').glob('*.npz')).write_bytes(b'damaged')
    with pytest.raises(ValueError):
        balanced.verify(raw)
