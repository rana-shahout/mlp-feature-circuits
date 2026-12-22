"""SD1.3 verified training captures and fresh VAL single-position layer 13 captures and greedy branch targets."""
import hashlib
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
from ..sd11.data import _indices, _sentinel
from ..sd1.data import (EOS, tokenizer, embedding, _save, _base, _unknown,
                         _windows)

SIZES = dict(TRAIN=500000, SELECT=8192, FIT=500000, TUNE=8192, SCREEN=8192, VAL=100000)
PILOT = dict(TRAIN=2048, SELECT=512, FIT=2048, TUNE=512, SCREEN=512)
SEED = 715201

SD12 = "20261222t035908z-f9aefd20-dd29-4487-abc6-1aebce27fb12"
SD12_HASH = "036428673cd1badc002cff47912f0cb7f953990f2c54ee6db8658cf9dadfcf80"
CAPTURE_HASHES = {
    "FIT": "ef1e4d78046b034b0ccb010298a14f089ee61adb5e34b6488156eca0748453a8",
    "SCREEN": "da028c70f7c5498f041c3109f415850a93c34a83b16ffbabfd2a68abb9a526ba",
    "SELECT": "e64b6d69ba0de904f778eb97aa2276b93a9d4d51798d9f00ba6fafd0e7a33174",
    "TRAIN": "8d2183d77c4fb52b7588d0c930b28e52088ec1269f5cc602de51ebfdcea98cbc",
    "TUNE": "001ac2ffbaaf6dfd19dbb9fab987f67d6972abe1c63a46d7da103bf28ae93c1e",
}


def _source():
    folder = Path(os.environ["MLP_RUNS"])/"direction1"/"sd12-layer13-candidate-trees"/SD12
    require(digest(folder/"samples.json")==SD12_HASH, "SD1.2 manifest drift")
    info = read_json(folder/"samples.json")
    require(info["sizes"] == SIZES and info["revision"] == model.REV and
            info["assets"] == parent._plan()["assets"] and info["corpus"] == samples.CORPUS,
            "SD1.2 incompatible assets or budget")
    return folder


def _exclusions():
    start, keys, windows = sd12._exclusions()
    folder = _source()
    for name,sha in read_json(folder/"samples.json")["files"].items():
        require(digest(folder/name)==sha, "SD1.2 window drift")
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
                assets=plan["assets"], exclusions=[samples.PRIOR, plan["samples_hash"], prior.B_HASH, prior.LOCAL_HASH, temporal.SD1_HASH, sd12.SD11_HASH, SD12_HASH],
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
    if not pilot and split in CAPTURE_HASHES:
        source = _source()
        require(digest(source/meta.name)==CAPTURE_HASHES[split], "Changed upstream capture")
        upstream = read_json(source/meta.name)
        require(upstream["samples"]==SD12_HASH and
                digest(source/path.name)==upstream["sha"], "SD1.2 capture provenance")
        atomic(path, lambda tmp: shutil.copyfile(source/path.name, tmp))
        save_json(meta, dict(upstream, samples=digest(root/"samples.json"),
                             reused=SD12, upstream=CAPTURE_HASHES[split]))
        load(root, split)
        return digest(meta)
    net = model.load(parent._assets())
    require(net.config.eos_token_id == EOS and not net.training and
            not any(p.requires_grad for p in net.parameters()), "Frozen model")
    version = [p._version for p in net.parameters()]
    result = dict(h=torch.empty(n,576), b=torch.empty(n,dtype=torch.long),
                  y=torch.empty(n,dtype=torch.long))
    ledger = []
    cursor = 0
    for batch in ids.split(256):
        x = batch.cuda()
        h,b = _base(net,x[:, :32].contiguous())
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
    result.update(_tokens(ids,docs,row,col))
    require(torch.isfinite(result["h"]).all() and (result["y"] >= 0).all(), "Nonfinite capture")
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
    for key,val in _tokens(ids,docs,row,col).items():
        require(torch.equal(result[key],val), "Misaligned "+key)
    require(set(result)=={"h","b","y","doc","index","history"} and
            torch.isfinite(result["h"]).all(), "Unexpected predictors or invalid state")
    return result
