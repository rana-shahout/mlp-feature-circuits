"""SDV1 independent synthetic checks. No study documents or learned weights."""
import csv
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.framework.direction1.sdv1 import balanced, data, evaluate, fit, prompts, trace


@pytest.mark.parametrize("draft,target,budget,tokens,eligible,hits,bonus", [
    ([3,4,5,6], [8,4,5,6,1], 6, [8], 1, 0, -1),
    ([3,4,5,6], [3,4,0,6,1], 7, [3,4,0], 3, 2, -1),
    ([3,4,5,6], [3,4,5,9,1], 5, [3,4,5,9], 4, 3, -1),
    ([3,4,5,6], [3,4,5,6,0], 5, [3,4,5,6,0], 4, 4, 0),
    ([3,4,5,6], [3,4,5,6,7], 4, [3,4,5,6], 4, 4, -1),
    ([3,4], [3,4,5], 2, [3,4], 2, 2, -1),
    ([3,0], [3,0,5], 5, [3,0], 2, 2, -1),
    ([0], [9,1], 1, [9], 1, 0, -1),
])
def test_correction_mask_and_bonus(draft,target,budget,tokens,eligible,hits,bonus):
    expected=(tokens, [i<eligible for i in range(len(draft))],
              [i<hits for i in range(len(draft))], bonus)
    assert trace.commit(draft,target,budget)==expected


def test_mask_does_not_confuse_real_eos_with_padding():
    ids,mask=trace._batch([[14]*32+[0],[8]*32],"cpu")
    assert ids[0,32]==ids[1,32]==0
    assert mask[0,32]==1 and mask[1,32]==0
    assert mask.sum(1).tolist()==[33,32]
    with pytest.raises(ValueError):
        trace.commit([1,0,3],[1,0,3,4],7)


class _Shift(nn.Module):
    def __init__(self,shift):
        super().__init__()
        self.shift=shift

    def forward(self,x):
        return x+self.shift


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList()
        for i in range(30):
            layer=nn.Module()
            layer.post_attention_layernorm=_Shift(10*i)
            layer.mlp=_Shift(1000)
            self.layers.append(layer)
        self.norm=_Shift(2000)

    def forward(self,input_ids,attention_mask=None,use_cache=False):
        assert not use_cache
        values=input_ids.float().unsqueeze(-1).expand(-1,-1,576)
        for layer in self.layers:
            layer.mlp(layer.post_attention_layernorm(values))
        return SimpleNamespace(last_hidden_state=self.norm(values))


class _Toy(nn.Module):
    """Two causal token oracles. Draft skips 5, target counts normally. 12 emits EOS."""
    def __init__(self,draft):
        super().__init__()
        self.model=_Body()
        self.draft=draft

    def lm_head(self,x):
        t=x[...,0].long()-2000
        nxt=torch.where(t==12,0,t+1)
        if self.draft:
            nxt=torch.where(t==4,6,nxt)
        z=torch.zeros((*nxt.shape,trace.VOCAB))
        z.scatter_(-1,nxt[...,None],10.)
        return z

    def forward(self,input_ids,attention_mask=None,use_cache=False,logits_to_keep=0):
        h=self.model(input_ids,attention_mask,use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h[:,-logits_to_keep:]))


@pytest.fixture
def shard(monkeypatch,tmp_path):
    draft,target=_Toy(True),_Toy(False)
    monkeypatch.setattr(trace,"_load",lambda *a:(draft,target))
    docs=np.array([73,58,90])
    x=np.repeat(np.array([[2],[4],[20]]),32,axis=1)
    dest=tmp_path/"shard.npz"
    trace.generate(None,None,docs,x,dest,"cpu")
    with np.load(dest) as f:
        return dict(f)


def test_independent_greedy_trace(shard):
    z=shard
    expected=np.array([list(range(t+1,13))+[0]+[-1]*(t+3)
                       for t in (2,4)] + [list(range(21,37))])
    np.testing.assert_array_equal(z["output"],expected)
    np.testing.assert_array_equal(z["reference"],expected)
    # The accepted prefix is 3,4. The rejected proposal 6 is corrected to 5.
    # Step 4 would match the target after the rejected 6 and must be censored.
    assert z["candidate"][:5].tolist()==[3,4,6,7,6]
    assert z["target"][:5].tolist()==[3,4,5,7,6]
    assert z["eligible"][:5].tolist()==[True,True,True,False,True]
    assert z["y"][:5].tolist()==[True,True,False,False,True]
    assert z["round"][:5].tolist()==[0,0,0,0,1]
    assert z["prefix_len"][:5].tolist()==[32,33,34,35,35]
    assert z["prefix_sha256"][4]==hashlib.sha256(np.array([2]*32+[3,4,5],'<i8').tobytes()).hexdigest().encode()
    assert z["bonus"][z["doc"]==90].tolist()==[-1,-1,-1,25,-1,-1,-1,30,-1,-1,-1,35,-1]
    data.validate(z,z["doc_ids"],z["prompts"])
    for field in ("y","eligible","candidate","output","prefix_len"):
        bad=z[field].copy()
        bad[3 if field in ("y","eligible") else 0] = True if bad.dtype.kind=="b" else 9
        with pytest.raises((ValueError,AssertionError)):
            data.validate(dict(z,**{field:bad}),z["doc_ids"],z["prompts"])


def test_actual_hook_position_and_statistics(shard):
    prefix_end=np.array([2,3,4,6,5])
    for layer in range(30):
        expected=np.repeat((prefix_end+10*layer)[:,None],576,axis=1)
        np.testing.assert_array_equal(shard['h'][:5,layer],expected)
        np.testing.assert_array_equal(shard['u'][:5,layer],expected+1000)
    np.testing.assert_array_equal(shard["final"][:5,57],prefix_end+2000)
    denominator=np.exp(10)+49151
    p=np.exp(10)/denominator
    for key,expected in [('confidence',p),('margin',p-1/denominator),('entropy',np.log(denominator)-10*p)]:
        np.testing.assert_allclose(shard[key],expected,rtol=5e-5)


def test_real_attention_and_position_on_small_cpu_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg=LlamaConfig(vocab_size=49152,hidden_size=16,intermediate_size=32,
                    num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                    max_position_embeddings=64,attention_dropout=0.)
    cfg._attn_implementation="eager"
    with torch.random.fork_rng(),torch.inference_mode():
        torch.manual_seed(191)
        target=LlamaForCausalLM(cfg).eval()
        prefixes=[list(range(2,34)),list(range(31,67))]
        block=trace._target(target,prefixes,"cpu")
        for row,prefix in enumerate(prefixes):
            serial=target(torch.tensor([prefix]),use_cache=False).logits[0].argmax(-1)
            assert block[row,:len(prefix)-31].tolist()==serial[31:].tolist()
        assert trace._target(target,[prefixes[0]+[7,2,3,9]],"cpu")[0,0]==block[0,0]


def test_sampling_excludes_heldout_and_normalized_duplicates():
    roles={role:1 for role in ("smoke","fit","tune","cal","eval")}
    encoder=lambda text,**kw:SimpleNamespace(ids=[ord(text.strip()[0])]*40)
    tokenizer=SimpleNamespace(all_special_ids=[0],backend_tokenizer=SimpleNamespace(encode=encoder))
    held={hashlib.sha256(b"B").hexdigest()}
    d=["A","B","C"," C  ","D","D2","E","F","G","H"]
    arrays,records=prompts._select(d,tokenizer,roles,1,held,{(ord('E'),)*32})
    info=dict(counts=roles,special=[0],roles=records,start_index=1)
    prompts._validate(arrays,info)
    assert {int(arrays[k+'_doc'][0]) for k in roles}=={2,4,7,8,9}
    with pytest.raises(ValueError):
        prompts._validate(dict(arrays,eval_prompt=arrays["fit_prompt"]),info)


def _fake(n,offset):
    rng=np.random.default_rng(103+offset)
    h=rng.normal(size=(n,30,576)).astype(np.float32)
    return dict(doc=np.arange(n)+offset,round=np.zeros(n,int),step=np.ones(n,int),
                candidate=np.arange(n)+2, confidence=.5+.5*rng.random(n), entropy=rng.random(n),
                margin=.5*rng.random(n), y=np.arange(n)%3!=0, h=h,u=-h,
                final=h[:,2]+3,eligible=np.ones(n,bool))


def test_no_target_fields_or_other_sites_in_design():
    d=_fake(8,0)
    base=np.column_stack([np.random.default_rng(73100).standard_normal((49152,32),dtype=np.float32)[d['candidate']],
                          d["confidence"],d["entropy"],d["margin"],d["step"]]).astype(np.float32)
    for rep,x in (("COMMON",np.empty((8,0))),("FINAL",d["final"]),("L13",d["h"][:,13]),
                  ("BEST",d["h"][:,29]),("H",d["h"].reshape(8,-1)),("U",d["u"].reshape(8,-1))):
        bad=dict(d,y=~d["y"],target=np.arange(8),bonus=d["candidate"],doc=d["doc"]+9,
                 round=d["round"]+12,prefix_len=np.arange(8)+33)
        for rows in (d,bad):
            np.testing.assert_array_equal(fit.design(rows,rep,29),np.column_stack([base,x]))
    with pytest.raises(ValueError):
        fit._labels(dict(d,eligible=np.zeros(8,bool)))
    np.testing.assert_array_equal(fit._labels(d),d["y"])
    np.testing.assert_array_equal(fit._labels(dict(d,y=~d["y"])),~d["y"])


def test_seed_schedule_layer_selection_and_coordinate_count():
    assert set(fit._grid(fit._settings(False)))=={("cart",32,0),("logistic",0,0)} | {
        ("mlp",w,s) for w in (16,64) for s in [73101,73103,73109,73121,73127]}
    assert fit._best([dict(layer=i,tune_filtered=t) for i,t in [(5,17),(3,17),(2,11)]])==3
    u=fit._usage("U",None,"cart",dict(feature=np.array([-2,3,36,36,611,612,17315])))
    assert u['coordinates']==5 and u['state_coordinates']==4 and u['layer_ids']==[0,1,29]


def test_end_to_end_fitting_controls_and_leakage(tmp_path,monkeypatch):
    fitset,tune=_fake(28,0),_fake(18,80)
    seen=[]
    def load(path,role):
        seen.append(role)
        return {"FIT":fitset,"TUNE":tune}[role]
    monkeypatch.setattr(data,"load",load)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK","1")
    lock=fit.run(tmp_path,smoke=True)
    assert seen==["FIT","TUNE"]
    assert len(lock["screen"])==30 and len(lock["models"])==26
    bare={k:v for k,v in tune.items() if k not in ("y","doc","round","eligible")}
    with pytest.raises(ValueError):
        list(fit.predict(tmp_path,tune))
    pairs=list(fit.predict(tmp_path,bare))
    assert len(pairs)==26
    for row,scores in pairs:
        if row["family"]=="score":
            want=tune["confidence"] if row["rep"]=="CONFIDENCE" else np.ones(len(scores))
            np.testing.assert_array_equal(scores,want)
            continue
        d=36+{"COMMON":0,"L13":576,"BEST":576,"FINAL":576,"H":17280,"U":17280}[row["rep"]]
        with np.load(tmp_path/row["checkpoint"]) as c:
            assert len(c["mean"])==d
            if row["rep"]=="FINAL":
                np.testing.assert_allclose(c["mean"][36:],fitset["final"].mean(axis=0,dtype=float),atol=1e-6)
        if row["family"]=="cart":
            assert row['nodes']==2*row['leaves']-1 and row['leaves']<=32
        if row["family"]=="logistic":
            assert row["params"]==d+1
        if row["family"]=="mlp":
            assert row["params"]==(d+2)*row["size"]+1
        assert row["tune_brier"]==pytest.approx(np.mean((scores-tune["y"])**2),abs=1e-6)
    pref=tmp_path/lock["screen"][0]["checkpoint"]
    pref.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        list(fit.predict(tmp_path,bare))


@pytest.mark.parametrize("positive",[1,19,20,21,40,211])
def test_inclusive_highest_retention_cutoff_and_ties(positive):
    s=np.random.default_rng(positive).integers(0,11,positive*2)/10
    y=np.arange(len(s))%2==0
    expected=max(v for v in set(s) if 20*sum(s[y]>=v)>=19*positive)
    assert fit.cutoff(s,y)==evaluate.cutoff(s,y)==expected


def test_fractional_score_tie_and_fixed_round_truncation():
    # Half of the upper score tie is needed to reach 25% recall, taking
    # half of one error and leaving the other 1.5 out of six proposals.
    y=np.array([1,1,0,1,1,0],bool)
    s=np.array([.9,.9,.9,.1,.1,.1])
    np.testing.assert_allclose(evaluate.curve(s,y,[.25,.5,.95,1]),
                               [25,100/6,100/60,0],atol=1.e-12)
    d=dict(doc=np.array([1]*4+[2]*3), round=np.array([0]*4+[0,1,1]),
           step=np.array([1,2,3,4,1,1,2]),y=np.array([1,1,1,0,0,1,1],bool))
    result=evaluate.measure(np.array([.8,.2,.7,.1,.3,.9,.6]),.6,evaluate.layout(d))
    assert result['filtered']==pytest.approx(200/7)
    assert result['lost']==pytest.approx(100/7)
    assert result['precision']==1 and result['forward']==pytest.approx(4/7)
    assert result['retention']==.8
    assert result['kept_length']==1 and result['lost_length']==pytest.approx(2/3)
    assert result['empty']==pytest.approx(1/3)
    d['y'][1]=False
    with pytest.raises(ValueError):
        evaluate.layout(d)


def test_threshold_lock_and_paired_document_bootstrap(tmp_path,monkeypatch):
    docs=[]
    for doc in range(10):
        docs.extend((doc,0,k,k!=4 or doc%2==0) for k in range(1,5))
        if doc%3:
            docs.append((doc,1,1,False))
    v={key:np.array(col) for key,col in zip(['doc','round','step','y'],zip(*docs))}
    v.update({k:np.zeros(len(docs)) for k in data.FIELDS if k not in v})
    n=len(docs)
    split=[]
    def load(raw,role,small=False):
        split.append(role)
        return dict(v,doc=v['doc']+(100 if role=='cal' else 0))
    rng=np.random.default_rng(242)
    scores={}
    for name in ("H","BEST","L13","FINAL","U","CONFIDENCE"):
        for seed in ([0] if name=="CONFIDENCE" else list(fit.SEEDS)):
            # Eval scores hold no information about the calibration threshold.
            scores[name,seed]=rng.uniform(.3,.7,size=n)
    def predict(raw,inputs):
        assert set(inputs)<=set(data.FIELDS)-{'doc','round'}
        for (name,seed),s in scores.items():
            m=dict(rep=name,seed=seed,family='mlp' if seed else 'score',size=16 if seed else 0)
            yield m,(s if split[-1]=='eval' else np.full(n,.5))
    monkeypatch.setattr(evaluate,"load",load)
    monkeypatch.setattr(balanced,"predict",predict)
    data.save(tmp_path/"balanced.json",dict(best=10))
    data.save(tmp_path/'lock.json',dict(best=10,screen=[
        dict(layer=j,tune_filtered=int(j==10),tune_retention=1.) for j in range(30)]))
    evaluate.score_stage(tmp_path,'cal')
    assert split==['cal']
    assert all(m['cutoff']==.5 for m in data.read(tmp_path/'cal.json')['models'])
    evaluate.score_stage(tmp_path,'eval')
    assert split==['cal','eval']
    evaluate.summarize(tmp_path,tmp_path)
    stats=data.read(tmp_path/"rounds.json")
    assert stats['accepted']==[6,0,0,5,5] and stats['mean_length']==35/16
    assert stats['rejection']==[5,6,0,0,5]
    sample=np.random.default_rng(73199).multinomial(10,np.ones(10)/10,size=1000)
    # Explicitly expand each collection of repeated whole documents,
    # including all their rounds. Use both arms' predictions on the same rows.
    rows=[np.where(v['doc']==k)[0] for k in range(10)]
    h=np.array([scores["H",i] for i in fit.SEEDS])
    best=np.array([scores["BEST",i] for i in fit.SEEDS])
    difference=((h<.5).astype(int)-(best<.5).astype(int))*(~v['y'])
    estimates=[]
    for counts in sample:
        ix=np.concatenate([rows[j] for j in np.repeat(np.arange(10),counts)])
        estimates.append(100*difference[:,ix].mean())
    with (tmp_path/'contrasts.csv').open() as f:
        item=next(r for r in csv.DictReader(f) if
                  (r['left'],r['right'],r['metric'])==('H','BEST','filtered'))
    np.testing.assert_allclose([float(item[k]) for k in ('mean','sd','low','high')],
        [100*difference.mean(),100*difference.mean(1).std(ddof=1),
         *np.percentile(estimates,[2.5,97.5])],atol=1.e-10)


def test_eligible_only_and_splits_before_scores(tmp_path):
    from src.framework.direction1.sdv1 import campaign
    root=tmp_path/'traces'/'smoke'
    root.mkdir(parents=True)
    docs=np.arange(100,132)
    d=_fake(128,100)
    d.update(doc_ids=docs, doc=np.repeat(docs,4), round=np.zeros(128,dtype=int),
             eligible=np.tile([True,True,False,False],32),
             step=np.tile([1,2,3,4],32),y=np.tile([True,False,False,False],32),
             target=np.full(128,813),bonus=np.full(128,-1))
    path=root/'00000.npz'
    np.savez(path,**d)
    np.savez(tmp_path/'prompts.npz',smoke_doc=docs)
    (tmp_path/'config.yaml').write_text("counts: {smoke: 32}\n")
    data.save(root/'manifest.json',dict(role='smoke',documents=32,
        prompts=data.sha(tmp_path/'prompts.npz'),config=data.sha(tmp_path/'config.yaml'),
        files={path.name:data.sha(path)}))
    campaign.seal(tmp_path,'smoke',['traces/smoke/manifest.json'])
    campaign.verify(tmp_path,'smoke')
    for role,expected in [('FIT',docs[:16]),('TUNE',docs[16:24]),
                          ('cal',docs[24:28]),('eval',docs[28:])]:
        rows=data.load(tmp_path/'smoke',role)
        np.testing.assert_array_equal(rows['doc'],np.repeat(expected,2))
        np.testing.assert_array_equal(rows['step'],np.tile([1,2],len(expected)))
        np.testing.assert_array_equal(rows['y'],np.tile([True,False],len(expected)))
        assert 'target' not in rows and 'bonus' not in rows
        assert rows['h'].shape==(len(expected)*2,30,576)
    path.write_bytes(b'drift')
    with pytest.raises(ValueError):
        data.load(tmp_path/'smoke','FIT')
    (root/'manifest.json').write_text('{}')
    with pytest.raises(ValueError):
        campaign.verify(tmp_path,'smoke')
