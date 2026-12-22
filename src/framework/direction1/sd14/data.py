"""SD1.4 joint capture with single-site access and isolated greedy branches."""
import hashlib
from contextlib import ExitStack
from functools import lru_cache
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json
from ..exit6 import model
from ..features import data as parent
from ..scaling import samples
from ..scaling.samples import require, VOCAB

from ..sd1 import data as prior
from ..sd11 import data as temporal
from ..sd12 import data as sd12
from ..sd11.data import _indices
from ..sd13 import data as sd13
from ..sd1.data import (EOS, tokenizer, embedding, _save, _greedy, _unknown,
                         _windows)

SIZES = dict(TRAIN=500000, SELECT=8192, FIT=500000, TUNE=8192, SCREEN=8192, VAL=100000)
PILOT = dict(TRAIN=2048, SELECT=512, FIT=2048, TUNE=512, SCREEN=512)
SEED = 716201

SITES = ("13","19","24","29","final")
SD13 = "20261222t153213z-56283c7a-592e-46a7-88f4-59ab081b34e5"
SD13_HASH = "ccdf45cd189b0b7358ccd381424a2a6810a9f397e4c94da6b0b930b81686b9da"
CAPTURE_HASHES = {
    "TRAIN": "673a1c612fc235a182e6b82aa503ec7cc35189e0bdc8f46619f8eb994b6b7e92",
    "SELECT": "d9ff761432d2dc6a061dfdbcfab80464dfef7f7f7513715f04dd6d4b026cf36e",
    "FIT": "5e6b8feabb7c96e9a9d5c2bdd387eefdcff4de31e019b75138a49f2648c1a7d5",
    "TUNE": "e00254075d42c0f03b4a08c3ef58d0f396c41f1c83ee499f142930d7fe5ef45b",
    "SCREEN": "7b028accdf9040461f7fe1e18df1c29d7c5e60cdedc05191a2dc84cedad16db8",
}


def _source():
    folder = Path(os.environ["MLP_RUNS"])/"direction1"/"sd13-layer13-candidate-scoring"/SD13
    require(digest(folder/"samples.json")==SD13_HASH, "SD1.3 manifest drift")
    info = read_json(folder/"samples.json")
    require(info["sizes"] == SIZES and info["revision"] == model.REV and
            info["assets"] == parent._plan()["assets"] and info["corpus"] == samples.CORPUS,
            "SD1.3 incompatible assets or budget")
    return folder


def _exclusions():
    start, keys, windows = sd13._exclusions()
    folder = _source()
    for name,sha in read_json(folder/"samples.json")["files"].items():
        require(digest(folder/name)==sha, "SD1.3 window drift")
        packet = torch.load(folder/name, weights_only=True)
        start = max(start, max(packet["index"])+1)
        keys.update(packet["sha256"])
        windows.update(map(tuple,packet["ids"]))
    return start, keys, windows


def prepare(root):
    """Fresh random contiguous windows from distinct documents, including EOS reserve."""
    root = Path(root)
    tok = tokenizer()
    plan = parent._plan()
    corpus = Path(os.environ["MLP_DATASETS"])/plan["corpus"]
    require(digest(corpus) == samples.CORPUS, "Corpus drift")
    skip, keys, windows = _exclusions()
    rng = np.random.default_rng(SEED)
    special = set(tok.all_special_ids)
    counts = {k: (n+16)//17 + max(64, n//170) for k, n in SIZES.items() if k=="VAL"}
    rows = []
    for i, text in enumerate(samples.documents(corpus)):
        if i < skip or not text:
            continue
        key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if key in keys:
            continue
        ids = tok.backend_tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) < 33 or special.intersection(ids):
            continue
        start = int(rng.integers(len(ids)-32))
        window = tuple(ids[start:start+33])
        if window in windows:
            continue
        keys.add(key)
        windows.add(window)
        rows.append((i, key, start, window))
        if len(rows) == sum(counts.values()):
            break
    require(len(rows) == sum(counts.values()), "Insufficient fresh stories")
    rng.shuffle(rows)
    source = _source()
    files = {}
    for role in CAPTURE_HASHES:
        dst = root/f"windows-{role}.pt"
        if not dst.exists():
            atomic(dst, lambda tmp: shutil.copyfile(source/dst.name, tmp))
        files[dst.name] = digest(dst)
        require(files[dst.name]==read_json(source/"samples.json")["files"][dst.name], "Window drift")
    for split, count in counts.items():
        packet = dict(zip(("index","sha256","start","ids"), map(list, zip(*rows[:count]))))
        rows = rows[count:]
        path = root/f"windows-{split}.pt"
        if path.exists():
            require(torch.load(path, weights_only=True) == packet, "Window drift")
        else:
            _save(path, packet)
        files[path.name] = digest(path)
    info = dict(seed=SEED, skip=skip, corpus=samples.CORPUS, revision=model.REV,
                assets=plan["assets"], exclusions=[samples.PRIOR, plan["samples_hash"], prior.B_HASH, prior.LOCAL_HASH, temporal.SD1_HASH, sd12.SD11_HASH, sd13.SD12_HASH, SD13_HASH],
                sizes=SIZES, pilot=PILOT, files=files)
    path = root/"samples.json"
    if path.exists():
        require(read_json(path) == info, "Manifest drift")
    else:
        save_json(path, info)
    return info


def _paths(root, split, pilot):
    require(split in (PILOT if pilot else SIZES), "Unexpected role")
    p = root/(("pilot-" if pilot else "")+"capture-"+split)
    return p.with_suffix(".pt"), p.with_suffix(".json")


def _tokens(ids, docs, row, col):
    require(((col>=15)&(col<=31)).all(), "Invalid history endpoint")
    pos = col[:, None] + torch.arange(-15,1)
    history = ids[row[:,None],pos]
    return dict(index=row*32+col, doc=docs[row], history=history)


@torch.no_grad()
def capture(root, split, pilot=False):
    root = Path(root)
    path, meta = _paths(root, split, pilot)
    if meta.exists():
        load(root, split, pilot)
        return digest(meta)
    ids, docs = _windows(root, split)
    n = (PILOT if pilot else SIZES)[split]
    old = None
    if not pilot and split in CAPTURE_HASHES:
        source = _source()
        require(digest(source/meta.name)==CAPTURE_HASHES[split], "Changed upstream capture")
        sd13.load(source,split)
        old = torch.load(source/path.name,weights_only=True,mmap=True)
    reused = 0
    net = model.load(parent._assets())
    require(net.config.eos_token_id == EOS and not net.training and
            not any(p.requires_grad for p in net.parameters()), "Frozen model")
    version = [p._version for p in net.parameters()]
    result = dict(b=torch.empty(n,dtype=torch.long),
                  y=torch.empty(n,dtype=torch.long))
    result.update({site:torch.empty(n,576) for site in SITES})
    ledger = []
    cursor = 0
    for batch in ids.split(256):
        x = batch.cuda()
        h,b = _base(net,x[:, :32].contiguous())
        y = torch.full_like(b, -1)
        keep = b != EOS
        keep[:,:15] = False
        k = min(n-cursor,int(keep.sum()))
        # Only reuse y when all preceding emitted IDs and offsets agree.
        start = len(ledger)*256
        if old is not None and not torch.equal(old["ledger"][start:start+len(x)],b.cpu()):
            old = None
        if old is not None:
            y[keep] = 0
            ii,jj = keep.nonzero(as_tuple=True)
            y[ii[:k],jj[:k]] = old["result"]["y"][cursor:cursor+k].cuda()
            reused += k
        else:
            for t in range(15,32):
                mask = keep[:,t]
                if mask.any():
                    y[mask,t] = _unknown(net,x[mask,:t+1],b[mask,t])
        if not cursor:
            sentinel = _sentinel(net, x, h, b, y, k)
        ledger.append(b.cpu())
        for key, src in {**h,"b":b,"y":y}.items():
            result[key][cursor:cursor+k].copy_(src[keep][:k])
        cursor += k
        if len(ledger)%10==0 or cursor==n:
            print("Captured",split,cursor,"of",n,flush=True)
        if cursor == n:
            break
    full = torch.cat(ledger)
    row, col = _indices(full,n)
    require(cursor == n and version == [p._version for p in net.parameters()], "Capture drift")
    result.update(_tokens(ids,docs,row,col))
    require(all(torch.isfinite(result[site]).all() for site in SITES) and (result["y"] >= 0).all(), "Nonfinite capture")
    _save(path, dict(result=result, ledger=full))
    save_json(meta,dict(split=split, pilot=pilot, n=n, sites=list(SITES), reused_y=reused, upstream=CAPTURE_HASHES.get(split) if reused else None, sha=digest(path),
                        samples=digest(root/"samples.json"), revision=model.REV,
                        skipped=int(row[-1]*17+col[-1]-14-n), sentinel=sentinel,
                        terminal_y=int((result["y"]==EOS).sum())))
    return digest(meta)


@lru_cache(maxsize=6)
def _load(root, split, pilot=False):
    root = Path(root)
    path, meta = _paths(root, split, pilot)
    info = read_json(meta)
    n = (PILOT if pilot else SIZES)[split]
    require(info["split"] == split and info["pilot"] == pilot and info["n"] == n and
            info["sites"] == list(SITES) and info["revision"] == model.REV and
            info["samples"] == digest(root/"samples.json") and info["sha"] == digest(path),
            "Changed capture")
    obj = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    result, ledger = obj["result"], obj["ledger"]
    row,col = _indices(ledger,n)
    require(all(result[k].shape == (n,576) and result[k].dtype == torch.float32 for k in SITES) and
            torch.equal(result["b"],ledger[row,col]) and result["y"].shape == (n,) and
            ((result["y"]>=0)&(result["y"]<VOCAB)).all(), "Malformed capture")
    ids,docs = _windows(root, split)
    for key,val in _tokens(ids,docs,row,col).items():
        require(torch.equal(result[key],val), "Misaligned "+key)
    require(set(result)=={"b","y","doc","index","history",*SITES}, "Unexpected predictors or invalid state")
    return result


def load(root, split, pilot=False, site="13"):
    require(str(site) in SITES, "Unregistered site")
    rows = _load(root,split,pilot)
    return dict(h=rows[str(site)], **{k:v for k,v in rows.items() if k not in SITES})


def _base(net,x):
    seen = {k:[] for k in SITES}
    with ExitStack() as hooks:
        for site in SITES:
            if site=="final":
                norm, consumer = net.model.norm, net.lm_head
            else:
                block = net.model.layers[int(site)]
                norm, consumer = block.post_attention_layernorm, block.mlp
            hooks.enter_context(norm.register_forward_hook(
                lambda m,a,o,k=site: seen[k].append(o)))
            hooks.enter_context(consumer.register_forward_pre_hook(
                lambda m,a,k=site: seen[k].append(a[0])))
        logits = net(input_ids=x,use_cache=False).logits
    for site,(a,b) in seen.items():
        require(a.shape == b.shape == (*x.shape,576) and torch.equal(a,b), "Hook mismatch "+site)
    require(not torch.equal(seen["29"][1],seen["final"][1]), "Final input aliases layer 29")
    return {k:v[1] for k,v in seen.items()}, _greedy(logits)


def _sentinel(net,x,h,b,y,k):
    ii,jj = ((b!=EOS)&(torch.arange(32,device=b.device)>=15)).nonzero(as_tuple=True)
    ii,jj = ii[:k],jj[:k]
    valid = (jj<31)&(b[ii,jj]!=x[ii,jj+1])
    require(valid.any(),"No divergent emission")
    i,j = int(ii[valid][0]),int(jj[valid][0])
    p = x[i:i+1,:j+1]
    ref = net(input_ids=p,use_cache=False).logits[0,-1].argmax()
    target = net(input_ids=torch.cat((p,ref.reshape(1,1)),1),use_cache=False).logits[0,-1].argmax()
    require(ref==b[i,j] and target==y[i,j],"Wrong branch")
    changed = x[:,:32].clone()
    changed[:,j+1:] = (changed[:,j+1:]+1)%VOCAB
    h2,b2 = _base(net,changed)
    require(torch.equal(b2[:,:j+1],b[:,:j+1]),"Suffix changed b")
    for site in SITES:
        hidden = (net.model(input_ids=p,use_cache=False).last_hidden_state if site=="final"
                  else model.prefix(net,p,int(site)))
        torch.testing.assert_close(hidden[0,-1],h[site][i,j],atol=.0005,rtol=.0005)
        torch.testing.assert_close(h2[site][:,:j+1],h[site][:,:j+1],atol=.0001,rtol=.0001)
    return dict(row=i,col=j,b=int(ref),y=int(target),observed=int(x[i,j+1]))
