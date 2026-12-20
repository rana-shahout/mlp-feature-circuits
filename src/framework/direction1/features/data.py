"""6.1B. Verified 6.1A random prefixes and a disjoint, sealed validation draw."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..scaling import capture, samples
from ..scaling.samples import require

PARENT = "20261219t202316z-127ad51f-a748-45a6-bc3e-cf2a4a5fd5ab"
PLAN = Path("configs/framework/transformer-data-scaling.yaml")
PLAN_SHA = "11ea2a7012c0a32ac281e093225dc4d93c95882a100e2199bff9c52e92321410"
LEDGER = "087e9a3798255df633841520d43461d38f7ba4991a209e98ad96d51d4fa6b7b7"
SEED = 6201
VAL_FILE = "ordinary-VAL.pt"
VAL_META = "cache/random/VAL/0-100000/meta.json"


def _parent():
    return Path(os.environ["MLP_RUNS"])/"direction1/transformer-data-scaling"/PARENT


def _plan():
    require(digest(PLAN) == PLAN_SHA, "Changed parent configuration")
    return yaml.safe_load(PLAN.read_text())


def _assets():
    cfg = _plan()
    path = Path(os.environ["MLP_MODEL_WEIGHTS"])/cfg["model"]
    for name, sha in cfg["assets"].items():
        require(digest(path/name) == sha, name)
    return path


def projection():
    """CPU float32 final RMS weight, epsilon and tied output weight. No model forward."""
    from safetensors import safe_open
    path = _assets()
    cfg = read_json(path/"config.json")
    require(cfg["tie_word_embeddings"], "Untied output")
    with safe_open(str(path/"model.safetensors"), framework="pt", device="cpu") as src:
        norm = src.get_tensor("model.norm.weight").float()
        head = src.get_tensor("model.embed_tokens.weight").float()
    require(norm.shape == (576,) and head.shape == (49152,576), "Projection shape")
    return norm, float(cfg["rms_norm_eps"]), head


def _source():
    parent = _parent()
    require(digest(parent/"samples.json") == _plan()["samples_hash"] and
            digest(parent/"cache-ledger.json") == LEDGER, "Historical assets")
    return parent


def _draw(tokenizer, corpus, skip, excluded, hashes):
    rng = np.random.default_rng(SEED)
    special = set(tokenizer.all_special_ids)
    rows = []
    for i, text in enumerate(samples.documents(corpus)):
        if i < skip or i in excluded or not text:
            continue
        sha = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if sha in hashes:
            continue
        tokens = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False).ids
        if len(tokens) < 33 or special.intersection(tokens):
            continue
        hashes.add(sha)
        first = int(rng.integers(len(tokens)-32))
        rows.append((i, sha, len(tokens), first, tokens[first:first+33]))
        if len(rows) == 3125:
            break
    require(len(rows) == 3125, "Insufficient fresh documents")
    indices, keys, lengths, starts, ids = zip(*rows)
    return dict(index=torch.tensor(indices), sha256=list(keys), lengths=torch.tensor(lengths),
                ids=torch.tensor(ids, dtype=torch.int32),
                offsets=torch.tensor(starts)[:, None]+torch.arange(1,33))


def prepare(root):
    """Sample only. Do not run the transformer or score validation during the pilot."""
    from transformers import AutoTokenizer
    root = Path(root)
    cfg, parent = _plan(), _source()
    corpus = Path(os.environ["MLP_DATASETS"])/cfg["corpus"]
    prior = parent.parent.parent/"transformer-mlp-trees-v1"/cfg["prior"]/"documents.json"
    require(digest(corpus) == samples.CORPUS and digest(prior) == samples.PRIOR, "Source")
    old = [d for docs in read_json(prior)["roles"].values() for d in docs]
    excluded = {d["index"] for d in old}
    hashes = {d["sha256"] for d in old}
    inputs = read_json(parent/"samples.json")
    for name, sha in inputs["files"].items():
        require(digest(parent/name) == sha, "Changed split")
        packet = torch.load(parent/name, weights_only=True, mmap=True, map_location="cpu")
        excluded.update(packet["index"].tolist())
        hashes.update(packet["sha256"])
    tokenizer = AutoTokenizer.from_pretrained(_assets(), local_files_only=True)
    require(len(tokenizer) == samples.VOCAB, "Vocabulary")
    skip = inputs["coverage"]["scanned"]
    entry = _draw(tokenizer, corpus, skip, excluded, hashes)
    def write(tmp):
        with tmp.open("wb") as stream:
            torch.save(entry, stream)
    file = root/VAL_FILE
    if file.exists():
        stored = torch.load(file, weights_only=True, map_location="cpu")
        for k,v in entry.items():
            require(stored[k] == v if isinstance(v, list) else torch.equal(stored[k], v), "Draw drift")
    else:
        atomic(file, write)
    record = dict(parent=PARENT, parent_samples=cfg["samples_hash"], ledger=LEDGER,
                  corpus=samples.CORPUS, prior=samples.PRIOR, skip=skip, seed=SEED,
                  files={VAL_FILE:digest(file)})
    path = root/"samples.json"
    if path.exists():
        require(read_json(path) == record, "Selection drift")
    else:
        save_json(path, record)
    return digest(path)


def _locked(root):
    require((root/"lock.json").is_file(), "VAL sealed")
    sha = yaml.safe_load((root/"config.yaml").read_text())["samples_hash"]
    require(digest(root/"samples.json") == sha, "VAL selection drift")
    return digest(root/"lock.json")


def capture_val(root):
    root = Path(root)
    lock = _locked(root)
    capture.extract(root, _assets(), "random", "VAL", 0, 100000)
    path = root/"validation.json"
    seal = dict(lock=lock, meta=digest(root/VAL_META))
    if path.exists():
        require(read_json(path) == seal, "Changed validation")
    else:
        save_json(path, seal)
    return seal


def _checked(root, n, evaluation):
    require((evaluation == "SCREEN" and n in (8192,100000)) or
            (evaluation == "VAL" and n == 500000), "Invalid stage")
    if evaluation == "VAL":
        lock = _locked(root)
        require(read_json(root/"validation.json") == dict(lock=lock, meta=digest(root/VAL_META)),
                "Validation drift")
    parent = _source()
    ledger = read_json(parent/"cache-ledger.json")
    for role in ("TRAIN","FIT","SELECT","TUNE","SCREEN"):
        for p in (parent/"cache/random"/role).glob("*/meta.json"):
            require(ledger[str(p.relative_to(parent))] == digest(p), "Historical cache drift")
    return parent


def load(root, layer, n, evaluation):
    root = Path(root)
    parent = _checked(root, n, evaluation)
    require(layer in range(30), "Layer")
    return {role:capture.load(root if role == "VAL" else parent, "random", role, layer,
                              n if role in ("TRAIN","FIT") else None)
            for role in ("TRAIN","SELECT","FIT","TUNE",evaluation)}


def references(root, n, evaluation):
    root = Path(root)
    parent = _checked(root, n, evaluation)
    train, _ = samples.labels(parent,"random","TRAIN",0,n)
    source = root if evaluation == "VAL" else parent
    y, _ = samples.labels(source,"random",evaluation)
    full = capture._read(source,"random",evaluation,"pred.pt",len(y))
    token = int(torch.bincount(train,minlength=samples.VOCAB).argmax())
    out = dict(token=token)
    for name,pred in (("full",full),("unigram",token)):
        hits = (y == pred).double()
        out[name] = float(hits.mean())
        out[name+"_doc"] = hits.view(-1,32).mean(1).tolist()
    return out
