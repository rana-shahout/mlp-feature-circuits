"""SD1. Frozen normalized h [N,576], known b, unknown y and separate observed targets.

Only the layer-13 MLP pre-hook captures predictors. y is computed with
the emitted token appended to each exact prefix, without KV reuse.
"""
import hashlib
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json
from ..exit6 import model
from ..features import data as parent
from ..scaling import samples
from ..scaling.samples import require, VOCAB

SIZES = dict(TRAIN=500000, SELECT=8192, FIT=500000, TUNE=8192, SCREEN=8192, VAL=100000)
PILOT = dict(TRAIN=4096, SELECT=1024, FIT=4096, TUNE=1024, SCREEN=1024)
SEED = 71301
EOS = 0
B = "20261220t145500z-bfd497f3-c53d-48cc-bf3f-ff599b474710"
B_HASH = "bc07cc8d79e34b07444db5342907e1d4d3281d15c22f9a06d0f3030d36fd7366"
LOCAL = "20261221t153824z-a2efbb77-ee35-4714-9b84-dbd888f6235d"
LOCAL_HASH = "4139cc4bbab8f7c3aea5f4503d4897c1d94f85d96481890a6545f6960bc18d28"


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(parent._assets(), local_files_only=True)
    require(tok.eos_token_id == EOS and len(tok) == VOCAB, "Tokenizer drift")
    return tok


@lru_cache(maxsize=1)
def embedding(root):
    """Only the fixed input lookup is used. No fitted output weights."""
    from safetensors import safe_open
    with safe_open(str(parent._assets()/"model.safetensors"), framework="pt", device="cpu") as src:
        table = src.get_tensor("model.embed_tokens.weight").float()
    require(table.shape == (VOCAB, 576), "Input embedding")
    return table


def _exclusions():
    a = parent._source()
    base = a.parent.parent
    prior = base/"transformer-mlp-trees-v1"/parent._plan()["prior"]/"documents.json"
    require(digest(prior) == samples.PRIOR, "Previous split")
    old = [row for rows in read_json(prior)["roles"].values() for row in rows]
    idx = {d["index"] for d in old}
    keys = {d["sha256"] for d in old}
    for folder, expected in (
        (a, parent._plan()["samples_hash"]),
        (base/"transformer-feature-scaling"/B, B_HASH),
        (base/"transformer-local-mlp-l13"/LOCAL, LOCAL_HASH),
    ):
        require(digest(folder/"samples.json") == expected, "Previous manifest")
        for name, sha in read_json(folder/"samples.json")["files"].items():
            require(digest(folder/name) == sha, "Previous windows")
            pkt = torch.load(folder/name, weights_only=True, mmap=True, map_location="cpu")
            idx.update(pkt["index"].tolist())
            keys.update(pkt["sha256"])
    return max(max(idx)+1, read_json(a/"samples.json")["coverage"]["scanned"]), keys


def _save(path, packet):
    def write(tmp):
        with tmp.open("wb") as stream:
            torch.save(packet, stream)
    atomic(path, write)


def prepare(root):
    """Fresh random contiguous windows from distinct documents, including EOS reserve."""
    root = Path(root)
    tok = tokenizer()
    plan = parent._plan()
    corpus = Path(os.environ["MLP_DATASETS"])/plan["corpus"]
    require(digest(corpus) == samples.CORPUS, "Corpus drift")
    skip, keys = _exclusions()
    rng = np.random.default_rng(SEED)
    special = set(tok.all_special_ids)
    counts = {k: n//32 + max(64, n//320) for k, n in SIZES.items()}
    rows, windows = [], set()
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
                assets=plan["assets"], exclusions=[samples.PRIOR, plan["samples_hash"], B_HASH, LOCAL_HASH],
                sizes=SIZES, pilot=PILOT, files=files)
    path = root/"samples.json"
    if path.exists():
        require(read_json(path) == info, "Manifest drift")
    else:
        save_json(path, info)
    return info


def _windows(root, split):
    path = root/f"windows-{split}.pt"
    require(digest(path) == read_json(root/"samples.json")["files"][path.name], "Window hash")
    rows = torch.load(path, weights_only=True)
    return torch.tensor(rows["ids"]), torch.tensor(rows["index"])


def _greedy(logits):
    require(logits.shape[-1] == VOCAB and torch.isfinite(logits).all(), "Vocabulary scores")
    return logits.argmax(-1)  # first (lowest ID) on exact ties


def _base(net, x):
    layer = net.model.layers[13]
    seen = []
    with layer.post_attention_layernorm.register_forward_hook(lambda m,a,o: seen.append(o)), \
         layer.mlp.register_forward_pre_hook(lambda m,a: seen.append(a[0])):
        logits = net(input_ids=x, use_cache=False).logits
    require(len(seen) == 2 and seen[0] is seen[1] and seen[1].shape == (*x.shape,576),
            "Layer 13 normalized input")
    return seen[1], _greedy(logits)


def _unknown(net, prefix, b):
    require((b != EOS).all(), "Terminal known token")
    inp = torch.cat((prefix, b[:, None]), dim=1)
    return _greedy(net(input_ids=inp, use_cache=False, logits_to_keep=1).logits[:, -1])


def _sentinel(net, x, h, b, y):
    """Independently truncate a divergent prefix and change its hidden future."""
    row, col = ((b[:, :16] != x[:, 1:17]) & (b[:, :16] != EOS)).nonzero()[0].tolist()
    p = x[row:row+1, :col+1]
    with torch.no_grad():
        ref = net(input_ids=p, use_cache=False).logits[0,-1].argmax()
        hidden = model.prefix(net, p, 13)[0,-1]
        target = net(input_ids=torch.cat([p,ref.reshape(1,1)],1),
                     use_cache=False).logits[0,-1].argmax()
    require(ref == b[row,col] and target == y[row,col], "Greedy branch drift")
    torch.testing.assert_close(hidden, h[row,col], atol=.0005, rtol=.0005)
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
    chosen = (b.flatten() != EOS).nonzero().flatten()[:n]
    require(len(chosen) == n, "EOS reserve exhausted")
    return chosen // 32, chosen % 32


def _tokens(ids, docs, row, col, b):
    pos = col[:, None] + torch.arange(-31,1)
    history = ids[row[:,None],pos.clamp_min(0)].masked_fill(pos < 0, -1)
    observed = ids[row,col+1]
    following = ids[row,(col+2).clamp_max(32)].masked_fill((col==31)|(b!=observed), -1)
    return dict(doc=docs[row], history=history, observed=observed, following=following)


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
    cursor = 0
    for batch in ids.split(256):
        x = batch.cuda()
        h,b = _base(net,x[:, :32].contiguous())
        y = torch.full_like(b, -1)
        for t in range(32):
            mask = b[:,t] != EOS
            if mask.any():
                y[mask,t] = _unknown(net,x[mask,:t+1],b[mask,t])
        if not cursor:
            sentinel = _sentinel(net, x, h, b, y)
        ledger.append(b.cpu())
        keep = b != EOS
        k = min(n-cursor,int(keep.sum()))
        for key, src in (("h", h), ("b", b), ("y", y)):
            result[key][cursor:cursor+k].copy_(src[keep][:k])
        cursor += k
        if cursor == n:
            break
    full = torch.cat(ledger)
    row, col = _indices(full,n)
    require(cursor == n and version == [p._version for p in net.parameters()], "Capture drift")
    result.update(_tokens(ids,docs,row,col,result["b"]))
    require(torch.isfinite(result["h"]).all() and (result["y"] >= 0).all(), "Nonfinite capture")
    _save(path, dict(result=result, ledger=full))
    save_json(meta,dict(split=split, pilot=pilot, n=n, layer=13, sha=digest(path),
                        samples=digest(root/"samples.json"), revision=model.REV,
                        skipped=int(row[-1]*32+col[-1]+1-n), sentinel=sentinel,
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
    return result
