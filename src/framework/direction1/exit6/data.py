"""One document per [33] token window, predicting 1..32 from 0..31."""
import hashlib
from pathlib import Path
import numpy as np
import torch

from ..artifacts import digest, read_json, save_json

SIZES = dict(TRAIN=8192, SELECT=2048, FIT=8192, TUNE=2048, SCREEN=2048, VAL=4096)
VOCAB = 49152
LEN = 32
REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(raw, model_dir, corpus_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    require(len(tokenizer) == VOCAB, "Tokenizer mismatch")
    with Path(corpus_path).open("rb") as f:
        data = f.read(4 << 20)
    docs, seen, windows = [], set(), set()
    for idx, part in enumerate(data.split(b"<|endoftext|>")[:-1]):
        text = part.decode().strip()
        key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        ids = tuple(tokenizer.encode(text, add_special_tokens=False)[:LEN+1])
        if (key in seen or len(ids)!=LEN+1 or ids in windows or
                set(ids).intersection(tokenizer.all_special_ids)):
            continue
        seen.add(key)
        windows.add(ids)
        docs.append(dict(index=idx, sha256=key, ids=ids))
        if len(docs) == sum(SIZES.values())//LEN:
            break
    require(len(docs)==sum(SIZES.values())//LEN, "Insufficient distinct documents")
    np.random.default_rng(606).shuffle(docs)
    roles = {}
    for role, n in SIZES.items():
        roles[role], docs = docs[:n//LEN], docs[n//LEN:]
    record = dict(corpus="roneneldan/TinyStories", revision=REV,
                  file="TinyStoriesV2-GPT4-train.txt", prefix_sha256=hashlib.sha256(data).hexdigest(),
                  roles=roles)
    path = Path(raw)/"documents.json"
    if path.exists():
        import json
        require(read_json(path)==json.loads(json.dumps(record)), "Split drift")
    else:
        save_json(path, record)
    return digest(path)


def tokens(raw):
    roles = read_json(Path(raw)/"documents.json")["roles"]
    out = {}
    for role,n in SIZES.items():
        rows = roles[role]
        require(len(rows)==n//LEN, "Count mismatch")
        ids = torch.tensor([row["ids"] for row in rows], dtype=torch.long)
        require(ids.shape==(len(rows),LEN+1) and 0<=ids.min() and ids.max()<VOCAB, "IDs")
        out[role] = ids
    require(len({tuple(r["ids"][:LEN]) for role in SIZES for r in roles[role]})==sum(SIZES.values())//LEN,"Repeated input")
    for k in ("index","sha256","ids"):
        values = [str(r[k]) for role in SIZES for r in roles[role]]
        require(len(values)==len(set(values)), "Repeated document or window")
    return out


def load(raw, layer):
    root = Path(raw)
    info = read_json(root/"reference.json")
    require(info["documents"]==digest(root/"documents.json"), "Split digest")
    filename = f"layer-{layer}.pt"
    for name in (filename,"predictions.pt"):
        require(info["files"][name]==digest(root/name), "Cache digest")
    packet = torch.load(root/filename, map_location="cpu", weights_only=True)
    predictions = torch.load(root/"predictions.pt",map_location="cpu",weights_only=True)
    require(packet["layer"]==layer and packet["documents"]==info["documents"], "Layer identity")
    out = {}
    for role, ids in tokens(root).items():
        x = packet[role]
        y = ids[:,1:].reshape(-1)
        require(x.shape==(len(y),576) and x.dtype==torch.float32 and torch.isfinite(x).all(),
                "Activation dimensions or precision")
        require(predictions[role].shape==y.shape, "Reference alignment")
        out[role] = (x,y,predictions[role])
    return out
