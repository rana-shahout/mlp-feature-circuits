"""Independent regressions for the paired ground-truth readouts."""
import pickle

import numpy as np
import pytest
import torch
from torch import nn
from sklearn.tree import DecisionTreeRegressor

from src.framework.direction1.paired import classical, mlp


def sample():
    rng = np.random.default_rng(42)
    out = {}
    for role, n in [('FIT', 1039), ('TUNE', 91), ('WIDTH', 71), ('STUDENT_VAL', 83)]:
        x = rng.normal(size=(n, 5)).astype(np.float32)
        y = ((x[:, 0] * x[:, 1] > 0) ^ (x[:, 2] > 0)).astype(np.int64)
        x[:, 3] = 2 if role == 'FIT' else 8
        x[:, 4] = 0
        x[1, 4] = .001
        out[role] = x, y
    return out


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def test_batched_step_matches_standalone_with_partial_batch():
    data = sample()
    seed = 178
    x, y = data['FIT']
    z = torch.tensor(x)
    scale = z.std(0, unbiased=False)
    z = (z - z.mean(0)) / scale.clamp_min(.01)
    rows = mlp.fit(data, [1, 4, 11], seed, epochs=1)
    for width, r in rows.items():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(5, width), nn.ReLU(), nn.Linear(width, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=0.)
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
        for idx in order.split(1024):
            opt.zero_grad()
            nn.CrossEntropyLoss()(net(z[idx]), torch.tensor(y)[idx]).backward()
            opt.step()
        for actual, expected in zip(r['weights'], net.parameters(), strict=True):
            torch.testing.assert_close(torch.tensor(actual), expected, atol=2e-6, rtol=2e-5)
        assert r['steps'] == 2 and r['params'] == sum(a.numel() for a in net.parameters())
        assert r['normalization']['gain'][3:] == [0., 100.]


def test_selection_independent_of_assessment():
    data = sample()
    alt = {k: (x, 1-y if k in ('STUDENT_VAL', 'WIDTH') else y) for k,(x,y) in data.items()}
    for train in (lambda d: list(classical._linear(d)),
                  lambda d: list(mlp.fit(d,[3,7],44,epochs=15).values())):
        for r,s in zip(train(data),train(alt),strict=True):
            assert r['weights'] == s['weights'] and r['history'] == s['history']
            assert r['accuracy'] + s['accuracy'] == pytest.approx(1)
            assert r['screening'] + s['screening'] == pytest.approx(1)
            best = min(r['history'], key=lambda h: (not h.get('converged',True),-h['accuracy'],h['loss']))
            assert r['tune'] == best['accuracy']
            assert r.get('best_epoch') == best.get('epoch')


def test_linear_and_domain_checks(tmp_path):
    data = sample()
    for x,y in data.values():
        x[:,0] = y
    x,y = data['STUDENT_VAL']
    data['domain'] = x, 1-y
    for r in classical.fit(data,42,tmp_path,pilot=True):
        assert r['accuracy'] == 1 and r['domain_accuracy'] == 0 and not r['exact']
    del data['domain']
    scores = np.eye(2)[1-y]
    rows = classical.fit(data,42,tmp_path,scores,pilot=True)
    assert next(r for r in rows if r['family']=='native')['accuracy'] == 0


def test_cart_independent_caps_predictions_and_paths(tmp_path):
    data = sample()
    rows = list(classical._trees(data, 82, tmp_path, False))
    assert len(rows) == 28
    x,y = data['FIT']
    z,t = data['STUDENT_VAL']
    for r in rows:
        model = DecisionTreeRegressor(random_state=82,max_depth=r['depth_cap'],
                                      max_leaf_nodes=r['leaf_cap']).fit(x,np.eye(2)[y])
        saved = pickle.loads((tmp_path/(r['setting']+'.pkl')).read_bytes())
        np.testing.assert_array_equal(saved.predict(z),model.predict(z))
        assert r['accuracy'] == np.mean(model.predict(z).argmax(1)==t)
        assert (r['nodes'],r['depth']) == (model.tree_.node_count,model.get_depth())
        paths = model.decision_path(z)
        features = [model.tree_.feature[paths[i].indices[:-1]] for i in range(len(z))]
        assert r['comparisons'] == np.mean([len(f) for f in features])
        assert r['distinct'] == np.mean([len(set(f)) for f in features])


def test_bad_labels_and_duplicate_widths(tmp_path):
    data = sample()
    with pytest.raises(ValueError):
        mlp.fit(data,[1,1],4,epochs=1)
    data['FIT'][1][0] = 2
    with pytest.raises(ValueError):
        mlp.fit(data,[1,2],4,epochs=1)
    with pytest.raises(ValueError):
        classical.fit(data,1,tmp_path)
