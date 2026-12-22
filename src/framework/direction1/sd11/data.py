"""SD1.1. Histories index unfiltered [story * 32 + position, 576] layer 13 states.

Only the layer-13 MLP pre-hook captures predictors. y is computed with
the emitted token appended to each exact prefix, without KV reuse.
"""
import hashlib
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch

from ..artifacts import digest, read_json, save_json
from ..exit6 import model
from ..features import data as parent
from ..scaling import samples
from ..scaling.samples import require, VOCAB

from ..sd1 import data as prior
from ..sd1.data import (EOS, tokenizer, embedding, _save, _base, _unknown,
                         _windows)

SIZES = dict(TRAIN=500000, SELECT=8192, FIT=500000, TUNE=8192, SCREEN=8192, VAL=100000)
PILOT = dict(TRAIN=2048, SELECT=512, FIT=2048, TUNE=512, SCREEN=512)
SEED = 713101
SD1 = "20261221t200748z-6b7bd6d3-f6a0-482a-af51-60c5bbba34d2"
SD1_HASH = "ba812ae1134b9daf0cddef83e4874b22af81f1963dabc470d58273fb1603987f"


def _exclusions():
    start, keys = prior._exclusions()
    folder = Path(os.environ["MLP_RUNS"])/"direction1"/"sd1-layer13-token-trees"/SD1
    require(digest(folder/"samples.json")==SD1_HASH,"SD1 manifest drift")
    windows = set()
    for name,sha in read_json(folder/"samples.json")["files"].items():
        require(digest(folder/name)==sha, "SD1 window drift")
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
    counts = {k: (n+16)//17 + max(64, n//170) for k, n in SIZES.items()}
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
    files = {}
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
                assets=plan["assets"], exclusions=[samples.PRIOR, plan["samples_hash"], prior.B_HASH, prior.LOCAL_HASH, SD1_HASH],
                sizes=SIZES, pilot=PILOT, files=files)
    path = root/"samples.json"
    if path.exists():
        require(read_json(path) == info, "Manifest drift")
    else:
        save_json(path, info)
    return info


def _sentinel(net, x, h, b, y):
    """Independently truncate a divergent prefix and change its hidden future."""
    pairs = ((b[:,15:31] != x[:,16:32]) & (b[:,15:31] != EOS)).nonzero()
    require(len(pairs)>0,"No divergent prefix")
    row, offset = pairs[pairs[:,1].argmax()].tolist()
    col = offset + 15
    p = x[row:row+1, :col+1]
    with torch.no_grad():
        ref = net(input_ids=p, use_cache=False).logits[0,-1].argmax()
        hidden = model.prefix(net, p, 13)[0,-16:]
        target = net(input_ids=torch.cat([p,ref.reshape(1,1)],1),
                     use_cache=False).logits[0,-1].argmax()
    require(ref == b[row,col] and target == y[row,col], "Greedy branch drift")
    torch.testing.assert_close(hidden, h[row,col-15:col+1], atol=.0005, rtol=.0005)
    changed = x[:, :32].clone()
    changed[:, col+1:] = (changed[:, col+1:]+1) % VOCAB
    h2, b2 = _base(net, changed)
    require(torch.equal(b2[:,:col+1], b[:,:col+1]), "Future changed known token")
    torch.testing.assert_close(h2[:,:col+1], h[:,:col+1], atol=.0001, rtol=.0001)
    mask = b[:, col] != EOS
    changed_y = _unknown(net, changed[mask,:col+1], b2[mask,col])
    require(torch.equal(y[mask,col], changed_y), "Future changed target")
    return dict(row=row, col=col, b=int(ref), y=int(target), observed=int(x[row,col+1]))


def _paths(root, split, pilot):
    require(split in (PILOT if pilot else SIZES), "Unexpected role")
    p = root/(("pilot-" if pilot else "")+"capture-"+split)
    return p.with_suffix(".pt"), p.with_suffix(".json")


def _indices(b, n):
    chosen = (b[:,15:] != EOS).nonzero()[:n]
    require(len(chosen) == n, "EOS reserve exhausted")
    return chosen[:,0], chosen[:,1]+15


def _tokens(ids, docs, row, col, b):
    require(((col>=15)&(col<=31)).all(), "Invalid history endpoint")
    pos = col[:, None] + torch.arange(-15,1)
    history = ids[row[:,None],pos]
    observed = ids[row,col+1]
    following = ids[row,(col+2).clamp_max(32)].masked_fill((col==31)|(b!=observed), -1)
    return dict(index=row*32+col, doc=docs[row], history=history, observed=observed, following=following)


@torch.no_grad()
def capture(root, split, pilot=False):
    root = Path(root)
    path, meta = _paths(root, split, pilot)
    if meta.exists():
        load(root, split, pilot)
        return digest(meta)
    ids, docs = _windows(root, split)
    n = (PILOT if pilot else SIZES)[split]
    net = model.load(parent._assets())
    require(net.config.eos_token_id == EOS and not net.training and
            not any(p.requires_grad for p in net.parameters()), "Frozen model")
    version = [p._version for p in net.parameters()]
    result = dict(h=torch.empty(n,576), b=torch.empty(n,dtype=torch.long),
                  y=torch.empty(n,dtype=torch.long))
    ledger = []
    states = []
    cursor = 0
    for batch in ids.split(256):
        x = batch.cuda()
        h,b = _base(net,x[:, :32].contiguous())
        states.append(h.cpu())
        y = torch.full_like(b, -1)
        for t in range(15,32):
            mask = b[:,t] != EOS
            if mask.any():
                y[mask,t] = _unknown(net,x[mask,:t+1],b[mask,t])
        if not cursor:
            sentinel = _sentinel(net, x, h, b, y)
        ledger.append(b.cpu())
        keep = b != EOS
        keep[:,:15] = False
        k = min(n-cursor,int(keep.sum()))
        for key, src in (("h", h), ("b", b), ("y", y)):
            result[key][cursor:cursor+k].copy_(src[keep][:k])
        cursor += k
        if len(ledger)%10==0 or cursor==n:
            print("Captured",split,cursor,"of",n,flush=True)
        if cursor == n:
            break
    full = torch.cat(ledger)
    row, col = _indices(full,n)
    require(cursor == n and version == [p._version for p in net.parameters()], "Capture drift")
    result.update(_tokens(ids,docs,row,col,result["b"]))
    result["all_h"] = torch.cat(states).reshape(-1,576)
    del states
    require(torch.isfinite(result["all_h"]).all() and (result["y"] >= 0).all(), "Nonfinite capture")
    _save(path, dict(result=result, ledger=full))
    save_json(meta,dict(split=split, pilot=pilot, n=n, layer=13, sha=digest(path),
                        samples=digest(root/"samples.json"), revision=model.REV,
                        skipped=int(row[-1]*17+col[-1]-14-n), sentinel=sentinel,
                        terminal_y=int((result["y"]==EOS).sum())))
    return digest(meta)


@lru_cache(maxsize=6)
def load(root, split, pilot=False):
    root = Path(root)
    path, meta = _paths(root, split, pilot)
    info = read_json(meta)
    n = (PILOT if pilot else SIZES)[split]
    require(info["split"] == split and info["pilot"] == pilot and info["n"] == n and
            info["layer"] == 13 and info["revision"] == model.REV and
            info["samples"] == digest(root/"samples.json") and info["sha"] == digest(path),
            "Changed capture")
    obj = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    result, ledger = obj["result"], obj["ledger"]
    row,col = _indices(ledger,n)
    require(result["h"].shape == (n,576) and result["h"].dtype == torch.float32 and
            torch.equal(result["b"],ledger[row,col]) and result["y"].shape == (n,) and
            ((result["y"]>=0)&(result["y"]<VOCAB)).all(), "Malformed capture")
    ids,docs = _windows(root, split)
    for key,val in _tokens(ids,docs,row,col,result["b"]).items():
        require(torch.equal(result[key],val), "Misaligned "+key)
    require(result["all_h"].shape==(ledger.numel(),576) and result["all_h"].dtype==torch.float32,
            "Invalid history matrix")
    for i in range(0,n,8192):
        j = slice(i,i+8192)
        require(torch.equal(result["all_h"][result["index"][j]],result["h"][j]),"Misaligned state")
    return result
