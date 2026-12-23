"""VR1. Read-only SD1.4 layer-13 bank, sealed pilot labels and matched RAW supplement."""
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn.functional import linear

from ..artifacts import digest, read_json
from ..scaling.samples import require
from ..sd12.worker import tie
from ..sd14 import data, generate, neural, scoring

RUN = "20261222t204318z-cb43b002-6aad-4669-bb5b-6d1925ec7d1d"
REVISION = "f84ff31bb14e3f44ace42f57bb15ada7e8f986fc"
SEEDS = (716221, 716227, 716231, 716237, 716241)
REPS = ("RANDOM", "TC", "JOINT")
ROOT_HASH = "b431f6d834bd632e0fe2c57af5648fea496e33360013b8945c3ebe69d1a7fe85"
SALT = "vr1-layer13-v1:"
PRONOUN = re.compile(r"\b(?:he|him|his|she|her|hers|it|its|they|them|their|theirs)\b")


def _root():
    return Path(os.environ["MLP_RUNS"]) / "direction1" / "sd14-layer-width-scoring" / RUN


def _hash(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def _sources(root):
    # Pin generator manifests, window/content records, capture manifests and the
    # exact encoder hashes. Loaders subsequently verify each consumed payload.
    files = ["manifest.json", "samples.json", "capture-FIT.json", "capture-TRAIN.json"]
    files += [f"lists/{seed}/manifest.json" for seed in SEEDS]
    pins = {name: digest(root / name) for name in files}
    for seed in SEEDS:
        for rep in REPS:
            name = f"models/{seed}/13/encoder-{rep}.pt"
            pins[name] = (root / name).with_suffix(".sha256").read_text()
    require(hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest() == ROOT_HASH,
            "SD1.4 provenance drift")
    meta = read_json(root / "manifest.json")
    require(meta["run_id"] == RUN and meta["git_commit"] == REVISION, "Wrong SD1.4 run")
    samples = read_json(root / "samples.json")
    require(samples["assets"] == data.parent._plan()["assets"]
            and samples["revision"] == data.model.REV, "Wrong frozen model")
    return pins, samples


def split(doc):
    """Eligible contiguous source documents, in salted hash order, overshoot by <17."""
    doc = np.asarray(doc)
    require(len(doc) > 100000, "FIT boundary missing")
    start, count = np.unique(doc[:100000], return_index=True, return_counts=True)[1:]
    require(np.all(count <= 17) and np.all(doc[start] == doc[start + count - 1]),
            "Non-contiguous or duplicated window")
    def key(i):
        d = int(doc[start[i]])
        return hashlib.sha256(f"{SALT}{d}".encode()).digest(), d
    order = iter(sorted((i for i in range(len(start)) if doc[start[i]] != doc[100000]), key=key))
    result = {}
    for name, target in (("fit", 32768), ("tune", 8192), ("eval", 16384)):
        rows = []
        while len(rows) < target:
            i = next(order)
            rows.extend(range(start[i], start[i] + count[i]))
        result[name] = np.array(sorted(rows), dtype=np.int64)
    return result


def preflight():
    """Public, label-free split lock. No evaluation outcomes are summarized here."""
    root = _root()
    pins, samples = _sources(root)
    docs, contents = set(), set()
    for role in ("TRAIN", "SELECT", "FIT"):
        path = root / f"windows-{role}.pt"
        require(digest(path) == samples["files"][path.name], "Source document drift")
        packet = torch.load(path, weights_only=True, map_location="cpu")
        idx, hashes = packet["index"], packet["sha256"]
        require(len(idx) == len(set(idx)) == len(hashes) == len(set(hashes))
                and docs.isdisjoint(idx) and contents.isdisjoint(hashes), "Document leakage")
        docs.update(idx)
        contents.update(hashes)
    # data.load verifies the full capture by streaming digest and mmap. Only
    # the FIT prefix and one boundary document identifier determine the roles.
    d = data.load(root, "FIT", site="13")["doc"][:100001].numpy()
    by_doc = dict(zip(idx, hashes))
    rows = split(d)
    splits = {}
    used = set()
    for role, ix in rows.items():
        ids = np.unique(d[ix])
        require(used.isdisjoint(ids), "Pilot role overlap")
        used.update(ids)
        text = "".join(by_doc[i] for i in ids)
        splits[role] = dict(n=len(ix), documents=len(ids), row_sha256=_hash(ix),
                            doc_sha256=_hash(ids), content_sha256=hashlib.sha256(text.encode()).hexdigest())
    return dict(source=RUN, revision=REVISION, pins=pins, assets=samples["assets"],
                model=samples["revision"], salt=SALT, splits=splits,
                row_ids={k: v.tolist() for k, v in rows.items()})


def reuse_labels(history, tokenizer):
    history = np.asarray(history)
    require(history.ndim == 2 and history.shape[1] == 16, "Expected 16 observed IDs")
    prev = history[:, :-1]
    repeat = np.any(prev == history[:, -1:], axis=1)
    words = tokenizer.batch_decode(prev.tolist(), skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
    pronoun = np.array([bool(PRONOUN.search(text.casefold())) for text in words])
    return dict(A=repeat, B=pronoun, X=repeat ^ pronoun)


def shared(rows, table, lists):
    """Same first candidate as SD1.4. No list expansion in the matched TRAIN path."""
    inputs = {k: rows[k] for k in ("history", "b")}
    view = scoring.inputs(inputs, table, *lists, None)
    x = view.context
    first = np.column_stack((x, np.zeros(len(x), dtype=np.float32), x[:, 1], table[view.ids[:, 0]]))
    require(first.shape == (len(x), 141), "Candidate fields")
    np.testing.assert_array_equal(first[:32], view.rows(slice(0, 32))[:, 0])
    return first


def native(z, b, embedding, state, candidates):
    """Full vocabulary probability at c. The known b only enters after encoding."""
    w = state["weights"]
    tail = [v[576:] for v in state["norm"]]
    values = []
    for i in range(0, len(z), 512):
        sl = slice(i, i + 512)
        hidden = torch.cat((z[sl], neural.standard(embedding[b[sl]], tail)), dim=1)
        logits = linear(hidden, w["head.weight"].float(), w["head.bias"].float())
        ids = torch.as_tensor(candidates[sl], dtype=torch.long)[:, None]
        p = logits.log_softmax(1).gather(1, ids).exp()
        if i == 0:
            torch.testing.assert_close(p[:8], logits[:8].softmax(1).gather(1, ids[:8]))
        values.append(p.flatten())
    return torch.cat(values).numpy()


def _matched(root, seed, table, moments, smoke, info):
    # This supplement is exclusively for pretraining the matched RAW binary heads.
    src = data.load(root, "TRAIN", site="13")
    proposals = generate.load(root, seed, "TRAIN")  # also checks recorded fold vector
    fold = generate.folds(src["doc"], seed)
    doc = src["doc"].numpy()
    require(set(np.unique(fold)) == {0, 1}
            and not np.intersect1d(doc[fold == 0], doc[fold == 1]).size, "Cross-fit leakage")
    info["train_fold_sha256"] = _hash(fold)
    n = 2048 if smoke else 500000
    raw = np.empty((n, 576), dtype=np.float32)
    fields = np.empty((n, 141), dtype=np.float32)
    for i in range(0, n, 8192):
        sl = slice(i, min(i + 8192, n))
        raw[sl] = neural.standard(src["h"][sl], moments).numpy()
        inputs = {k: src[k][sl] for k in ("history", "b")}
        fields[sl] = shared(inputs, table, tuple(a[sl] for a in proposals))
    return dict(RAW=raw, shared=fields, V=proposals[0][:n, 0] == src["y"][:n].numpy(),
                doc=doc[:n].copy(), row=np.arange(n))


def _representations(root, seed, source, proposal, roles, result, embedding, info):
    moments = None
    for rep in REPS:
        path = root / f"models/{seed}/13/encoder-{rep}.pt"
        state = neural._read(path)
        require((state["seed"], state["n"], state["method"]) == (seed, 500000, rep),
                "Wrong encoder identity")
        w = state["weights"]
        require(w["encoder.weight"].shape == (512, 576), "Unexpected encoder inputs")
        mu, inv = [v[:576] for v in state["norm"]]
        if moments is None:
            moments = (mu.clone(), inv.clone())
            info["h_normalization"] = [_hash(v.numpy()) for v in moments]
        else:
            require(torch.equal(mu, moments[0]) and torch.equal(inv, moments[1]),
                    "Inconsistent SD1.4 activation normalization")
        for name, ix in roles.items():
            h = source["h"][ix]
            dest = result[name]
            if "RAW" not in dest:
                dest["RAW"] = neural.standard(h, moments).numpy()
            z = neural.bank({"h": h}, state)
            check = torch.from_numpy(dest["RAW"][:32]) @ w["encoder.weight"].T + w["encoder.bias"]
            torch.testing.assert_close(z[:32], check.relu(), atol=2e-5, rtol=2e-5)
            dest[rep] = z.numpy()
            if rep != "RANDOM":
                dest["native_" + rep] = native(z, source["b"][ix], embedding, state, proposal[0][ix, 0])
        del w, state
    return moments


@torch.no_grad()
def build(seed, smoke=False):
    """Return one in-memory bank. Call result['unlock']() only after all heads freeze."""
    require(seed in SEEDS, "Unregistered seed")
    root = _root()
    info = preflight()
    roles = {k: np.asarray(v, dtype=np.int64) for k, v in info.pop("row_ids").items()}
    if smoke:
        roles = dict(fit=roles["fit"][:2048], tune=roles["tune"][:512])
    info.update(seed=seed, smoke=smoke, checks={})
    src = data.load(root, "FIT", site="13")
    proposal = generate.load(root, seed, "FIT")
    tokenizer = data.tokenizer()
    embedding = data.embedding(root)
    table = (embedding @ neural.token_projection()[:, :32]).numpy()
    info["projection_table"] = _hash(table)
    windows, _ = data._windows(root, "FIT")

    def labels(name):
        ix = roles[name]
        ids = proposal[0][ix]
        y = src["y"][ix].numpy()
        v = ids[:, 0] == y
        misses = ~(ids == y[:, None]).any(axis=1)
        position = src["index"][ix]
        divergent = src["b"][ix] != windows[position // 32, position % 32 + 1]
        require(not v[misses].any() and len(v) == len(ix), "Incorrect proposal target")
        info["checks"][name] = dict(divergent_b=int(divergent.sum()), misses=int(misses.sum()),
                                    n=len(ix), divergent_misses=int(misses[divergent.numpy()].sum()))
        return dict(V=v, **reuse_labels(src["history"][ix], tokenizer))

    result = {"provenance": info}
    for name, ix in roles.items():
        subset = {k: src[k][ix] for k in ("history", "b")}
        item = tuple(a[ix] for a in proposal)
        doc = src["doc"][ix].numpy()
        keys = tie(doc * 32 + src["index"][ix].numpy() % 32)
        require(len(np.unique(keys)) == len(ix), "Repeated prediction position")
        dest = dict(row=ix, doc=doc, last=subset["history"][:, -1].numpy(), tie=keys,
                    shared=shared(subset, table, item), confidence=item[1][:, 0].copy())
        if name != "eval":
            dest.update(labels(name))
        result[name] = dest
    moments = _representations(root, seed, src, proposal, roles, result, embedding, info)
    if smoke:
        result["eval"] = {k: a.copy() for k, a in result["tune"].items() if k not in ("V", "A", "B", "X")}
    else:
        result["unlock"] = lambda: labels("eval")
    result["train"] = _matched(root, seed, table, moments, smoke, info)
    info["fingerprints"] = {}
    for name in ("fit", "tune", "eval", "train"):
        hashes = {}
        for k, a in result[name].items():
            if a.dtype.kind == "f":
                for i in range(0, len(a), 8192):
                    require(np.isfinite(a[i:i + 8192]).all(), "Nonfinite " + k)
            hashes[k] = _hash(a)
        info["fingerprints"][name] = hashes
    return result
