"""Independent synthetic checks, with no study data or held-out inputs."""
import pytest
import torch

from src.framework.direction1.fullcost import controls, train


@pytest.mark.parametrize("d,k,w,mac,raw", [(23,17,3,696,24), (23,0,8,821,28), (34,26,10,1278,44)])
def test_dense_charge(d, k, w, mac, raw):
    net = controls.JointControl(d, k, w, 51, 53)
    assert sum(p.numel() for p in net.parameters() if p.ndim == 2) == mac
    assert sum(p.numel() for p in net.parameters()) == mac + d + w + 2
    assert 29 * raw <= mac < 29 * (raw + 1)


def test_gate_tie_and_order():
    rec = dict(d=3, k=1, width=1, seed=1, readout_seed=2, threshold=.5,
               encoder=[torch.eye(3,27).tolist(), [0., .5, 1.]],
               weights=[[[10., 2., -1.]], [1.], [[1.], [-1.]], [0., 1.]])
    enc, head = controls.load(rec)
    x = torch.stack([torch.zeros(27), torch.ones(27)])
    assert enc(x).tolist() == [[0.,0.,0.], [0.,1.,1.5]]
    assert head(enc(x)).tolist() == [[1.,0.], [1.5,-.5]]
    with pytest.raises(ValueError):
        controls.load(dict(rec, threshold=float('nan')))


@pytest.mark.parametrize("k", [0, 17])
def test_label_path_and_replay(monkeypatch, k):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    g = torch.Generator().manual_seed(333)
    data = {}
    for role, n in zip(["TRAIN","SELECT","FIT","TUNE","WIDTH"], [128,45,98,32,201]):
        x = torch.randint(2, (n,27), generator=g)
        y = x
        for _ in range(3):
            y = (y.reshape(n,-1,3).sum(-1) >= 2).long()
        data[role] = x.float(), y.flatten()
    original = torch.nn.functional.cross_entropy
    calls = []
    def check(logits, target):
        assert logits.shape == (len(target), 2)
        calls.append((len(target), int(target.sum())))
        return original(logits, target)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", check)
    row = train.fit(data, 51, 53, 23, k, 8, pilot=True)
    assert calls == [(len(data[r][1]), int(data[r][1].sum())) for r in
                     ["TRAIN"]*5 + ["SELECT"] + ["FIT"]*5 + ["TUNE"]]
    assert row["steps"] == 10 and row["examples"] == 1130
    assert row["assessment"] == "WIDTH"
    init = controls.JointControl(23, k, 8, 51, 53)
    params = [torch.tensor(v) for v in row["encoder"] + row["weights"]]
    for a,b in zip(init.parameters(), params, strict=True):
        assert not torch.equal(a, b)
    x,y = data["WIDTH"]
    a,b,c,d,e,f = params
    z = (x-.5) @ a.T + b
    z = z * (z > row["threshold"])
    scores = (z @ c.T + d).clamp_min(0) @ e.T + f
    assert row["accuracy"] == int((scores.argmax(1) == y).sum()) / len(y)
    assert row["l0"] == int((z > 0).sum()) / len(y)


def test_selection():
    base = dict(eligible=True, relative_error=.09, accuracy=.98, objective=.1, epoch=10)
    for delta in (dict(eligible=False, accuracy=1.), dict(accuracy=.97, objective=.05),
                  dict(objective=.2), dict(epoch=15)):
        assert train.rank(base) < train.rank(dict(base, **delta))
