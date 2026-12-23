"""Immutable SDV1 prompt split from TinyStories training stories.

A row is one natural 32-token span from one whole document. Only prompt IDs
go to the generators. Story continuations are never used as labels.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json
from ..exit6.data import REV, VOCAB, require
from ..features import data as features
from ..scaling import samples
from ..sd1.data import tokenizer
from ..sd14 import data as sd14


ROLES = ("smoke", "fit", "tune", "cal", "eval")
WIDTH = 32
SD14 = "20261222t204318z-cb43b002-6aad-4669-bb5b-6d1925ec7d1d"
SD14_DIGEST = "bb489ba308b3170381f34a0aa6bc25c0dd787ed3ea6a9a1f47210e01463c5c23"
START = "sdv1:start:"
SPLIT = "sdv1:split:"


def _counts(counts):
    require(set(counts) == set(ROLES) and all(type(n) is int and n > 0 for n in counts.values()),
            "Expected positive prompt counts for smoke, fit, tune, cal, eval")
    return {role: counts[role] for role in ROLES}


def _exclusions():
    """Verify the historical chain, reading sample metadata only, never predictions."""
    root = Path(os.environ["MLP_RUNS"]) / "direction1" / "sd14-layer-width-scoring" / SD14
    require(digest(root / "samples.json") == SD14_DIGEST, "Changed SD1.4 source")
    record = read_json(root / "samples.json")
    require(record["corpus"] == samples.CORPUS and record["assets"] == features._plan()["assets"],
            "Incompatible corpus or tokenizer")
    # SD1.4 verified the original reference, scaling, local and SD1–SD1.3
    # manifests. VR1 reused only SD1.4 documents, including its FIT pool.
    start, excluded, windows = sd14._exclusions()
    require(start == record["skip"], "Historical high-water mark drift")
    for name, expected in record["files"].items():
        path = root / name
        require(digest(path) == expected, "Changed SD1.4 sample file")
        packet = torch.load(path, weights_only=True, map_location="cpu")
        start = max(start, max(packet["index"]) + 1)
        excluded.update(packet["sha256"])
        windows.update(map(tuple, packet["ids"]))
    previous_prompts = {w[i:i+WIDTH] for w in windows for i in (0, 1)}
    return start, excluded, previous_prompts, record["exclusions"] + [SD14_DIGEST]


def _key(salt, sha):
    return hashlib.sha256((salt + sha).encode("ascii")).hexdigest()


def _select(documents, tok, counts, start, excluded, previous):
    """Hash-order the first eligible cohort, independently hashing span offsets."""
    special = set(tok.all_special_ids)
    total = sum(counts.values())
    rows = []
    for index, text in enumerate(documents):
        if index < start or not text:
            continue
        sha = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if sha in excluded:
            continue
        tokens = tok.backend_tokenizer.encode(text, add_special_tokens=False).ids
        if len(tokens) < WIDTH or special.intersection(tokens):
            continue
        offset = int(_key(START, sha), 16) % (len(tokens) - WIDTH + 1)
        ids = tuple(tokens[offset:offset+WIDTH])
        if ids in previous:
            continue
        previous.add(ids)
        excluded.add(sha)
        rows.append((_key(SPLIT, sha), index, sha, len(tokens), offset, ids))
        if len(rows) == total:
            break
    require(len(rows) == total, "Insufficient distinct fresh stories")
    rows.sort()
    arrays, records = {}, {}
    cursor = 0
    for role in ROLES:
        group = rows[cursor:cursor+counts[role]]
        cursor += counts[role]
        arrays[role + "_doc"] = np.asarray([r[1] for r in group], np.int64)
        arrays[role + "_prompt"] = np.asarray([r[-1] for r in group], np.int64)
        records[role] = [
            dict(doc=idx, sha256=sha, length=length, offset=offset, order=key)
            for key, idx, sha, length, offset, _ in group
        ]
    return arrays, records


def _validate(arrays, info):
    counts = _counts(info["counts"])
    require(set(arrays) == {r + s for r in ROLES for s in ("_doc", "_prompt")},
            "Unexpected prompt arrays")
    seen, content, prompts = set(), set(), set()
    previous = None
    for role, n in counts.items():
        docs, ids = arrays[role + "_doc"], arrays[role + "_prompt"]
        records = info["roles"][role]
        require(docs.shape == (n,) and ids.shape == (n, WIDTH) and len(records) == n
                and docs.dtype == ids.dtype == np.int64, "Prompt shape")
        require(ids.min() >= 0 and ids.max() < VOCAB and not np.isin(ids, info["special"]).any(),
                "Invalid token")
        for doc, prompt, row in zip(docs, ids, records):
            sha, length = row["sha256"], row["length"]
            require(doc == row["doc"] and doc >= info["start_index"] and doc not in seen
                    and sha not in content and tuple(prompt) not in prompts, "Document or prompt overlap")
            order = (_key(SPLIT, sha), int(doc))
            require(order[0] == row["order"] and (previous is None or order > previous)
                    and length >= WIDTH and row["offset"] == int(_key(START, sha), 16) % (length-WIDTH+1),
                    "Changed prompt ordering or offset")
            seen.add(doc)
            content.add(sha)
            prompts.add(tuple(prompt))
            previous = order


def prepare(raw, counts):
    """Verify sources and atomically create prompts, or compare a restart to a fresh draw."""
    root = Path(raw)
    counts = _counts(counts)
    plan = features._plan()
    corpus = Path(os.environ["MLP_DATASETS"]) / plan["corpus"]
    require(digest(corpus) == samples.CORPUS, "TinyStories training source drift")
    tok = tokenizer()
    start, excluded, previous, manifests = _exclusions()
    info = dict(corpus=samples.CORPUS, corpus_revision=REV, corpus_file=plan["corpus"],
                drafter_revision=plan["revision"], assets=plan["assets"], special=sorted(tok.all_special_ids),
                counts=counts, width=WIDTH, split_salt=SPLIT, offset_salt=START, start_index=start,
                exclusions=manifests, excluded_content=len(excluded), excluded_sd_prompts=len(previous))
    arrays, info["roles"] = _select(samples.documents(corpus), tok, counts, start, excluded, previous)
    _validate(arrays, info)
    path, manifest = root / "prompts.npz", root / "prompts.json"
    if manifest.exists():
        require(path.exists(), "Missing frozen prompts")
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            _validate(old, info)
            require(all(np.array_equal(old[k], a) for k, a in arrays.items()), "Prompt drift")
    else:
        def dump(temp):
            with temp.open("wb") as stream:
                np.savez(stream, **arrays)
        atomic(path, dump)
    info["sha256"] = digest(path)
    if manifest.exists():
        require(read_json(manifest) == info, "Changed prompt manifest")
    else:
        save_json(manifest, info)
    return info


def load(raw, role):
    """Return int64 [N] document indices and int64 [N,32] prompt tokens."""
    root = Path(raw)
    info = read_json(root / "prompts.json")
    path = root / "prompts.npz"
    require(role in ROLES and info["sha256"] == digest(path)
            and info["corpus"] == samples.CORPUS and info["corpus_revision"] == REV
            and info["exclusions"][-1] == SD14_DIGEST and info["assets"] == features._plan()["assets"],
            "Unverified SDV1 inputs")
    with np.load(path, allow_pickle=False) as arrays:
        _validate(arrays, info)
        return arrays[role + "_doc"], arrays[role + "_prompt"]
