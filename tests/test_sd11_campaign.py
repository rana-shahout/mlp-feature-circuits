"""Independent synthetic checks for the SD1.1 development and confirmation boundary."""
import hashlib
import json
from collections import Counter

import pytest
import torch

from src.framework.direction1.sd11 import campaign as c, history


def packet(records):
    x = torch.tensor(records)
    return dict(history=x[:, :-2], b=x[:, -2], y=x[:, -1])


def test_locked_suffixes_include_emitted_token_and_back_off_recursively():
    records = [(1, 2, 3, 49151), (1, 2, 3, 9), (7, 2, 3, 8),
               (7, 4, 3, 8), (7, 2, 4, 5), (1, 2, 4, 5)]
    test = [(1, 2, 3, 9), (8, 2, 3, 8), (0, 0, 0, 0), (7, 2, 4, 5)]
    lock = {"suffix-0": 1, "suffix-1": 2, "suffix-2": 3, "suffix-3": 2}
    results = list(history.counts(packet(records[:3]), packet(records[3:]),
                                  packet(test[:1]), packet(test), 3, [1, 2, 3], 3, lock))
    assert len(results) == 4
    for k, threshold, _, ranks in results:
        assert threshold == lock[f"suffix-{k}"]
        for query, rank in zip(test, ranks, strict=True):
            for size in range(k, -1, -1):
                freq = Counter(r[-1] for r in records if r[-1-size:-1] == query[-1-size:-1])
                if freq.total() >= threshold or not size:
                    break
            assert rank.tolist() == sorted(range(49152), key=lambda i: (-freq[i], i))[:5]


def grid(recipe, opts, gain=0):
    for arm in ("Current", "A", "B", "C", "D", "E", "F"):
        for kind in (["tree", "pooled-tree"] if arm in "DEF" else ["tree"]):
            yield dict(arm=arm, kind=kind, n=100000, seed=3, recipe=recipe, options=opts,
                       L=1 if arm == "Current" else 8,
                       method={"D":"RAW", "E":"TOKEN", "F":"RAW"}.get(arm, "TC"),
                       agreement={"B":.28, "C":.30 + gain, "E":.30}.get(arm,.20))


def test_strongest_history_across_families_and_matched_temporal_control():
    rows = list(grid(0, {}, .01))
    assert c.standings(rows)["target"]
    rows.append(dict(rows[-1], arm="E", method="TOKEN", L=16, kind="mlp", agreement=.301))
    assert not c.standings(rows)["target"]
    rows[-1]["agreement"] = .3
    next(r for r in rows if r["arm"] == "A")["agreement"] = .31
    assert not c.standings(rows)["target"]
    rows[0]["agreement"] = .31
    next(r for r in rows if r["arm"] == "B")["agreement"] = .33
    state = c.standings(rows)
    assert state["target"] and state["current"]["arm"] == "Current"


def seal(path, payload):
    path.write_text(json.dumps(payload))
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())


def test_round_stopping_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "grid_rows", lambda _: list(grid(0, {})))
    for key in ("heads", "controls"):
        (tmp_path / f"{key}.json").write_text("[]")
    cfg = dict(dev=3, base={})
    for j, change in enumerate(("quota", "membership"), 1):
        path = tmp_path / f"round{j}-plan.json"
        seal(path, dict(number=j, cap=10, before=0, weakness="split imbalance",
                        hypothesis="limited coverage", change=change, baseline="grid",
                        criterion="increase margin"))
        opts = {"quota":12} if j == 1 else {"membership":True}
        rows = list(grid(j, opts))
        results = tmp_path / f"round{j}.json"
        results.write_text(json.dumps(rows[:-1]))
        with pytest.raises(ValueError, match="Incomplete paired"):
            c.development(tmp_path, cfg, j)
        results.write_text(json.dumps(rows))
        _, state = c.development(tmp_path, cfg, j)
        assert state["stop"] == (j == 2)
        assert state["stale"] == j
        assert state["raw"]["arm"] == "F"
    with pytest.raises(ValueError, match="already stopped"):
        c.development(tmp_path, cfg, 3)
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="preregistration"):
        c.development(tmp_path, cfg, 2)


@pytest.mark.parametrize("stage", ["capture", "heads", "controls", "grid", "round1", "lock"])
def test_no_screen_after_validation(tmp_path, stage):
    (tmp_path / "capture-VAL.json").touch()
    with pytest.raises(ValueError, match="development after validation"):
        c.execute(tmp_path, stage, 0, {"dev":3})


def test_confirm_unmatched_token_winner_and_locked_supports(tmp_path, monkeypatch):
    calls = []
    class Session:
        def __init__(self, root, n, seed):
            assert (n, seed) == (500000, 71)
        def suffix(self, cfg, supports):
            assert supports == {"suffix-1":2}
        def tree(self, *args):
            calls.append(args)
        def finish(self, tag):
            assert tag == "tree-71"
    monkeypatch.setattr(c, "Session", Session)
    path = tmp_path / "lock.json"
    seal(path, dict(primary=dict(L=8, recipe=1), history=dict(kind="pooled-tree", recipe=0, L=16),
                    options=[{}, {"quota":12}], supports={"suffix-1":2}))
    cfg = dict(dev=3, seeds=[71])
    c.execute(tmp_path, "tree", 0, cfg)
    assert len(calls) == 13
    assert ("E",16,"TOKEN",0,{},True) in calls
    assert ("B",8,"RANDOM",1,{"quota":12}) in calls
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed decision"):
        c.execute(tmp_path, "tree", 0, cfg)


def synthetic_fits():
    cfg = dict(dev=9, seeds=[10,11,12,13,14], lengths=[1,2,3,5,8,16], support=[1,5], bootstrap=101)
    lock = dict(options=[{},{"quota":12}], supports={f"suffix-{i}":5 for i in range(18)})
    rows = []
    def add(arm, length, method, kind, recipe=0):
        spec = dict(arm=arm, L=length, method=method, kind=kind, recipe=recipe)
        name = f"{n}-{seed}-{arm}-{length}-{method}-{kind}-{recipe}"
        rows.append(dict(spec, n=n, seed=seed, id=name))
        return spec
    for seed in [9]+cfg["seeds"]:
        n = 100000 if seed == 9 else 500000
        if seed in (9,10):
            for k in range(18):
                add("E",max(0,k-1),"TOKEN",f"suffix-{k}")
                rows[-1].update(support=5,tune=[.1,.2])
        add("Current",1,"TC","native")
        for kind in ("mlp","affine"):
            for arm in ["Current","A","B","C"]:
                add(arm,1 if arm=="Current" else 8,"TC",kind)
            for arm in "BC":
                add(arm,8,"RANDOM",kind)
            for arm in "DEF":
                for prefix in ("","pooled-"):
                    add(arm,8,"TOKEN" if arm=="E" else "RAW",prefix+kind)
        if seed == 9:
            for length in cfg["lengths"]:
                for arm in "ABCDEF":
                    if length == 1 and arm in "BC":
                        continue
                    method = "RAW" if arm in "DF" else "TOKEN" if arm=="E" else "TC"
                    add(arm,length,method,"tree")
                    if arm in "DEF":
                        add(arm,length,method,"pooled-tree")
            add("Current",1,"TC","tree")
            for arm in "BC":
                add(arm,8,"RANDOM","tree")
        else:
            lock["history"] = add("E",16,"TOKEN","pooled-tree")
        for arm in "BC":
            add(arm,8,"RANDOM","tree",1)
        add("Current",1,"TC","tree",1)
        lock["primary"] = add("C",8,"TC","tree",1)
        lock["current"] = add("A",8,"TC","tree",1)
        add("B",8,"TC","tree",1)
        for arm in "DEF":
            method = "TOKEN" if arm == "E" else "RAW"
            lock["raw"] = add(arm,8,method,"tree",1)
            lock["pooled"] = add(arm,8,method,"pooled-tree",1)
    return rows,cfg,lock


def test_aggregate_grid_identity():
    from src.framework.direction1.sd11 import aggregate
    rows,cfg,lock = synthetic_fits()
    assert len(rows) == 110 + 5*38 + 18
    aggregate.validate_grid(rows,cfg,lock)
    for bad in [rows[:-1],rows+[rows[-1]],rows[1:]+[dict(rows[0],id="changed")],
                rows[1:]+[dict(rows[0],support=1)],rows[1:]+[dict(rows[0],tune=[.3,.1])]]:
        with pytest.raises(ValueError):
            aggregate.validate_grid(bad,cfg,lock)


@pytest.mark.parametrize("suffix", [True, False])
def test_paired_contrasts_include_losses_and_document_multiplicity(suffix):
    import numpy as np
    from src.framework.direction1.sd11 import aggregate
    rows,cfg,lock = synthetic_fits()
    if suffix:
        lock["history"] = dict(arm="E",L=0,method="TOKEN",kind="suffix-0",recipe=0)
    correct = {}
    for row in rows:
        key = row["id"]
        correct[key] = np.array([False,False,False,False])
        if row["kind"] == "suffix-0" or (row["kind"] == "pooled-tree" and row["L"] == 16):
            correct[key][0] = True
        if row["arm"]=="C" and row["method"]=="TC" and row["recipe"]==1:
            correct[key][1:] = row["seed"] != 14
    aggregate.contrast(rows[::-1],lock,dict(doc=torch.tensor([1,2,2,2])),cfg,correct)
    result = lock["contrasts"][0]
    assert result["wins"] == 4
    assert result["paired"] == [.5,.5,.5,.5,-.25]
    assert result["delta"] == pytest.approx(.35)
    assert (result["low"],result["high"]) == pytest.approx((-1,.8))
    for row in rows:
        if row["id"].endswith("C-8-TC-tree-1") and row["n"] == 500000:
            assert row["corrections"] == (.75 if row["seed"] != 14 else 0)
            assert row["regressions"] == .25


@pytest.mark.parametrize("rounds",[0,3])
def test_publisher_stage_accounting(tmp_path,monkeypatch,rounds):
    from scripts import publish_figures as p
    run = "20261222t010403z-3436e780-277c-4c4b-9525-65fcf17aa2be"
    raw = tmp_path/"runs"/p.SD11/run
    bundle = tmp_path/"results"/p.SD11/run
    monkeypatch.setenv("MLP_RUNS",str(tmp_path/"runs"))
    monkeypatch.setenv("MLP_POOL_ROOT",str(tmp_path))
    monkeypatch.setattr(p,"git",lambda *_: b"abc")
    for path in (raw,bundle):
        path.mkdir(parents=True)
        (path/"config.yaml").write_bytes(b"abc")
    (raw/"pilot-code.tar").write_bytes(b"abc")
    (raw/"lock.json").write_text(json.dumps(dict(rounds=list(range(rounds)))))
    (raw/"manifest.json").write_text("{}")
    jobs,records = [],[]
    stages = ["pilot","ptree","peval","capture","heads","grid","controls","lock","validate",
              "train","tree","report"]+[f"round{i+1}" for i in range(rounds)]
    for index,stage in enumerate(stages):
        size = {"train":5,"tree":5,"grid":6}.get(stage,1)
        part = "mit_normal_gpu" if stage in ("pilot","capture","heads","validate","train") else "mit_normal"
        jobs.append(dict(id=str(index),indices=list(range(size)),stage=stage,partition=part))
        for i in range(size):
            name = str(index) + (f"_{i}" if size>1 else "")
            records.append(f"{name}|{part}|COMPLETED|0:0")
    meta = dict(run_id=run, source_branch="main",protocol=raw.parent.name,raw=str(raw),bundle=str(bundle),
                status="incomplete",git_commit="fake",pilot_commit="pilot",config_sha256=p.sha(b"abc"),
                pilot_snapshot=p.sha(b"abc"),seeds=[713111,713117,713121,713127,713133],
                slurm_records=records,slurm_job_ids=[job["id"] for job in jobs],jobs=jobs,tree="tree",
                full_gate=dict(tree="tree",sha="fake",science="PASS",testing="PASS",pilots="PASS"),
                snapshot="stop before replay")
    for missing in (None,"grid","train","tree",stages[-1]):
        if missing is not None:
            bad = str(stages.index(missing))
            meta["slurm_records"] = [r for r in records if r.split("|")[0] not in (bad,bad+"_4")]
        (bundle/"metadata.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError,match="Missing successful "+missing if missing else "Changed code"):
            p.verify_minimal_cart(bundle,True,p.SD11)
