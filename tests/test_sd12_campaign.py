"""Selection, audit and stage accounting tests for layer 13 SD1.2."""

import json

import numpy as np
import pytest

from src.framework.direction1.sd12 import worker


def test_prefix_hash_independent_of_truth():
    # Use Python integers to independently verify modulo 2**64 on the whole prefix index.
    ids=np.array([0,1,2,98765431,2**63-1],np.int64)
    expected=[]
    for v in ids:
        n=(int(v)+0x9e3779b97f4a7c15)%2**64
        n=((n^(n>>30))*0xbf58476d1ce4e5b9)%2**64
        n=((n^(n>>27))*0x94d049bb133111eb)%2**64
        expected.append(n^(n>>31))
    assert worker.tie(ids).tolist()==expected


@pytest.mark.parametrize("cut", [0.,.45,1.])
def test_fixed_rate_and_threshold_are_distinct(cut):
    s=np.array([.45,.5,.45,.1,.8,.45,.1,.8])
    y=np.array([False,True,False,False,True,True,True,False])
    ids=np.array([16,14,3,12,19,1,4,20])
    out=worker.rates(s,y,ids,cut)
    for key,n in (("25",2),("50",4),("75",6),("100",8),("threshold",None)):
        take={i for i,v in enumerate(s) if v>=cut} if n is None else set([4,7,1,5,2,0,6,3][:n])
        values=[sum((i in take)==forward and y[i]==truth for i in range(8))
                for forward in (True,False) for truth in (True,False)]
        np.testing.assert_allclose(out[key]["counts"],np.array(values)*12.5)
        assert out[key]["rate"]==len(take)/8
        assert out[key]["recall"]==values[0]/4
        assert out[key]["precision"]==(values[0]/len(take) if take else None)
    assert out["brier"]==pytest.approx(np.mean((s-y)**2))


def choices():
    rows=[]
    for source,base in [('suffix',.43),('forest',.52)]:
        rows.append(dict(id=f'original-{source}',agreement=base))
        rows.append(dict(id=f'baseline-{source}-confidence',**{'50':dict(precision=.64)}))
        for task,ks in [('V',[1]),('R',[5,10,20,50])]:
            for k in ks:
                for rep in ('history','TC','RAW','RANDOM'):
                    for kind in ('rf','mlp','affine'):
                        row=dict(task=task,id=f"{task}-{source}-{k}-{rep}-{kind}",
                                 kind=kind,source=source,k=k,rep=rep)
                        if task=='V':
                            p=.91 if source=='suffix' else .74 if rep=='TC' else .63
                            row["50"]=dict(precision=p if kind=='rf' else .99)
                        else:
                            row['agreement']=.4
                        rows.append(row)
    return rows


def test_independent_source_and_stronger_other_history():
    from src.framework.direction1.sd12 import campaign
    rows=choices()
    lookup={r['id']:r for r in rows}
    lookup['R-suffix-20-TC-rf']['agreement']=.62
    lookup['R-suffix-20-history-rf']['agreement']=.48
    lookup['R-forest-10-history-rf']['agreement']=.56
    lookup['R-forest-20-TC-mlp']['agreement']=.99
    lookup['R-forest-10-RAW-rf']['agreement']=.93
    for order in [rows,rows[::-1]]:
        out=campaign.select(order)
        assert out['R']==dict(source='suffix',k=20,rep='TC',kind='rf')
        assert out['V']==dict(source='forest',k=1,rep='TC',kind='rf')
        assert out['token']=='R-forest-10-history-rf'
        assert out['original']=='original-forest'
        assert out['margins']==pytest.approx([.06,.10])


def test_upstream_frequencies_and_unseen_context():
    train=dict(b=np.array([49151,49151,49151,4]),history=np.array([[49151],[49151],[6],[49151]]),
               y=np.array([49150,49150,5,2]))
    q=dict(b=np.array([49151,49151,49151,3]),history=np.array([[49151],[6],[4],[49151]]))
    ids=np.array([[49150,5],[5,49150],[49150,5],[5,49150]])
    expected=[[np.log(4),2/3,1/3,np.log(3),1,0],
              [np.log(4),1/3,2/3,np.log(2),1,0],
              [np.log(4),2/3,1/3,0,0,0],
              [0,0,0,0,0,0]]
    for labels in [np.zeros(4),np.full(4,49150)]:
        got=worker.upstream(train,dict(q,y=labels),ids)
        assert got.dtype==np.float32
        np.testing.assert_allclose(got,expected,rtol=1e-6)


@pytest.mark.parametrize("size",[8,129,400])
def test_document_bootstrap_reranks_at_sampled_rate(size):
    from src.framework.direction1.sd12.aggregate import ranked_precision
    rng=np.random.default_rng(77)
    docs=rng.integers(4,size=size)
    docs[:8]=[0,0,1,2,2,2,3,3]
    s=rng.integers(4,size=size)
    y=rng.integers(2,size=size).astype(bool)
    tie=rng.permutation(size)
    order=np.lexsort([tie,-s])
    weights=np.vstack([np.eye(4,dtype=int)*4,rng.multinomial(4,[.25]*4,size=128)]).astype(np.int32)
    sizes=np.array([w[docs].sum()//2 for w in weights])
    actual=ranked_precision(weights,docs[order],y[order],sizes)
    expected=[]
    for w in weights:
        ids=np.repeat(np.arange(size),w[docs])
        rank=np.lexsort([tie[ids],-s[ids]])
        expected.append(y[ids][rank[:len(ids)//2]].mean())
    np.testing.assert_allclose(actual,expected)

@pytest.mark.parametrize("rounds",[0,3])
def test_publisher_stage_accounting(tmp_path,monkeypatch,rounds):
    from scripts import publish_figures as p
    run = "20261222t010403z-3436e780-277c-4c4b-9525-65fcf17aa2be"
    raw = tmp_path/"runs"/p.SD12/run
    bundle = tmp_path/"results"/p.SD12/run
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
    stages = ["pilot","capture","heads","lock","validate",
              "train","report"]+[f"round{i+1}" for i in range(rounds)]
    for index,stage in enumerate(stages):
        size = {"train":5}.get(stage,1)
        part = "mit_normal_gpu" if stage.startswith("round") or stage in ("pilot","capture","heads","validate","train") else "mit_normal"
        jobs.append(dict(id=str(index),indices=list(range(size)),stage=stage,partition=part))
        for i in range(size):
            name = str(index) + (f"_{i}" if size>1 else "")
            records.append(f"{name}|{part}|COMPLETED|0:0")
    meta = dict(run_id=run, source_branch="main",protocol=raw.parent.name,raw=str(raw),bundle=str(bundle),
                status="incomplete",git_commit="fake",pilot_commit="pilot",config_sha256=p.sha(b"abc"),
                pilot_snapshot=p.sha(b"abc"),seeds=[714221,714227,714231,714237,714241],
                slurm_records=records,slurm_job_ids=[job["id"] for job in jobs],jobs=jobs,tree="tree",
                full_gate=dict(tree="tree",sha="fake",science="PASS",testing="PASS",pilots="PASS"),
                snapshot="stop before replay")
    for missing in (None,"capture","train","validate",stages[-1]):
        if missing is not None:
            bad = str(stages.index(missing))
            meta["slurm_records"] = [r for r in records if r.split("|")[0] not in (bad,bad+"_4")]
        (bundle/"metadata.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError,match="Missing successful "+missing if missing else "Changed code"):
            p.verify_minimal_cart(bundle,True,p.SD12)


def test_confirmation_cross_source_and_resume(tmp_path,monkeypatch):
    import torch

    splits=dict(TRAIN=2,FIT=3,TUNE=4,VAL=5)
    def load(root,split,pilot):
        token=splits[split]
        return dict(b=torch.ones(8,dtype=torch.long),doc=torch.arange(8)+10*token,
                    history=torch.ones(8,16,dtype=torch.long),index=torch.arange(8)+15,
                    y=torch.full((8,),token),h=torch.ones(8,3))
    def generate(train,query,seed,pilot):
        assert 'y' not in query
        lists=(np.tile(np.arange(50),(24,1)),np.full((24,50),.02),np.ones(24))
        return dict(forest=lists,suffix=lists)
    def fit(path,xs,ys,seed,classes,kind,pilot):
        from hashlib import sha256
        path.write_bytes(b'fixture')
        p=np.full((8,classes),1/classes)
        return p,p,dict(sha=sha256(b'fixture').hexdigest())
    monkeypatch.setattr(worker.data,'load',load)
    monkeypatch.setattr(worker.generate,'generate',generate)
    monkeypatch.setattr(worker.neural,'train',lambda *a:None)
    monkeypatch.setattr(worker.neural,'transform',lambda _,p:p['h'])
    monkeypatch.setattr(worker.data,'embedding',lambda _:torch.eye(50))
    monkeypatch.setattr(worker.neural,'token_projection',lambda:torch.eye(50))
    monkeypatch.setattr(worker,'references',lambda *a:{})
    monkeypatch.setattr(worker.heads,'fit',fit)
    plan=dict(R=dict(source='suffix',k=20,rep='TC',kind='capacity'),
              V=dict(source='forest',k=1,rep='TC',kind='rf'),
              token='R-forest-10-history-affine',original='original-forest')
    def run():
        return worker.study(tmp_path,8,9,dict(K=[5,10,20,50]),lock=plan)
    rows=run()
    ids={r['id'] for r in rows}
    assert len(ids)==len(rows)
    assert {k for k in ids if k.startswith('R-forest')}=={plan['token']}
    assert 'V-forest-1-TC-rf' in ids
    assert 'R-suffix-20-RAW-capacity' in ids
    assert not any(k.startswith('V-suffix') for k in ids)
    monkeypatch.setattr(worker.heads,'fit',lambda *a:pytest.fail('repeated fit'))
    monkeypatch.setattr(worker.generate,'generate',lambda *a:pytest.fail('repeated lists'))
    assert run()==rows
    (tmp_path/'models'/'9'/(plan['token']+'.npz')).write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        run()


def test_round_plan_tamper_and_stop(monkeypatch,tmp_path):
    from hashlib import sha256
    from src.framework.direction1.sd12 import campaign as c

    cfg=dict(dev=1,K=[5,10,20,50],max_rounds=3)
    base=choices()
    lock=c.select(base)
    def checked(root,seed,n,name,ids):
        if name=='base':
            return list(base)
        return [dict(id=uid,task=uid[0],rep=uid.split('-')[3],kind=name,k=int(uid.split('-')[2]),
                     source=uid.split('-')[1],agreement=.30,**{'50':dict(precision=.4)}) for uid in ids]
    monkeypatch.setattr(c,'checked',checked)
    for j,kind in enumerate(['capacity','support','extra'],1):
        p=dict(number=j,kind=kind,before=lock['margins'],cap=8,
               targets={t:[lock[t]['source'],lock[t]['k']] for t in ('R','V')},
               weakness='a',hypothesis='b',change='c',baseline='d',budget='e',criterion='f')
        path=tmp_path/f'round{j}-plan.json'
        path.write_text(json.dumps(p))
        path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest())
    assert not c.development(tmp_path,cfg,1)[1]['stop']
    done=c.development(tmp_path,cfg,2)[1]
    assert done['stop'] and done['stale']==2
    with pytest.raises(ValueError):
        c.development(tmp_path,cfg,3)
    (tmp_path/'round1-plan.json').write_text((tmp_path/'round1-plan.json').read_text()+' ')
    with pytest.raises(ValueError):
        c.development(tmp_path,cfg,1)
