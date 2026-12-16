"""Independent generators and a closed list of accessible development roles."""

import gzip
import hashlib
import os
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
import yaml
from ..artifacts import atomic, digest, read_json, save_json
from ..data import generate, labels
from ..dictionary.mnist import FILES
from ..recursive_majority.data import decode, oracle
from ...absolute_value import core

ROOT = Path(__file__).resolve().parents[4]
PLAN = ROOT / "configs/framework/minimal-teachers-v1.yaml"
OPEN = ("TRAIN", "TUNE", "WIDTH", "FIT", "SELECT", "STUDENT_VAL", "CHALLENGE_VAL")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def bits(x, cs):
    return np.stack([np.all(x[:, [j for j, v in c]] == [v for j, v in c], axis=1) for c in cs], 1)


def pairs(cs):
    shared = []
    bad = []
    for i, j in combinations(range(len(cs)), 2):
        a, b = map(dict, (cs[i], cs[j]))
        common = a.keys() & b.keys()
        if common:
            shared.append([i, j])
        if any(a[k] != b[k] for k in common):
            bad.append([i, j])
    return shared, bad


def sample(rng, cs, n):
    x = rng.integers(2, size=(n, 64), dtype=np.uint8)
    inject = rng.random(n) < 0.35
    which = rng.integers(12, size=n)
    for i, c in enumerate(cs):
        ids = np.flatnonzero(inject & (which == i))
        for j, v in c:
            x[ids, j] = v
    return x


def balance(x, cs):
    s = bits(x, cs).sum(1)
    return np.array([(s > 0).mean(), (s == 1).mean(), (s > 1).mean()])


def formulas(cfg):
    base = yaml.safe_load((ROOT / "configs/framework/direction1.yaml").read_text())["data"]
    require(base["formula_seed"] == 43 and base["clause_mixture"] == 0.35, "formula")
    cs, _ = generate(dict(base, sizes=[1, 1, 1]))
    rng = np.random.default_rng(cfg["data_seed"])

    def rates(c):
        return balance(sample(np.random.default_rng(cfg["data_seed"] + 1), c, cfg["calibration_rows"]), c)

    target = rates(cs)
    candidates = []
    for _ in range(cfg["formula_candidates"]):
        pool = rng.permutation(64)[: int(rng.integers(25, 37))]
        other = [
            sorted((int(j), int(rng.integers(2))) for j in rng.choice(pool, len(c), replace=False))
            for c in cs
        ]
        shared, bad = pairs(other)
        if (
            len(shared) < 20
            or len(bad) >= len(shared)
            or any(set(a) <= set(b) or set(b) <= set(a) for a, b in combinations(other, 2))
        ):
            continue
        candidates.append((float(abs(rates(other)[:2] - target[:2]).max()), other))
    high = min(candidates)[1]
    return dict(signed=cs, overlap=high), dict(
        candidates=len(candidates), baseline=target.tolist(), higher=rates(high).tolist()
    )


def packed(x):
    return np.packbits(x, axis=1).view("<u8").ravel()


def quartets(rng, cs, n):
    # Use identical backgrounds for each quartet. Force a private literal off for each inactive clause.
    blocks = []
    ids = []
    for i, j in combinations(range(12), 2):
        if [i, j] in pairs(cs)[1]:
            continue
        a, b = dict(cs[i]), dict(cs[j])
        if not a.keys() - b.keys() or not b.keys() - a.keys():
            continue
        x = rng.integers(2, size=(4096, 4, 64), dtype=np.uint8)
        x[:] = x[:, :1].copy()
        for k, v in (a | b).items():
            x[:, :, k] = v
        for d, e, off in ((a, b, [0, 2]), (b, a, [0, 1])):
            k = min(d.keys() - e.keys())
            x[:, off, k] = 1 - d[k]
        expect = np.zeros((4, 12), bool)
        expect[:, [i, j]] = [[0, 0], [1, 0], [0, 1], [1, 1]]
        good = np.all(bits(x.reshape(-1, 64), cs).reshape(-1, 4, 12) == expect, axis=(1, 2))
        if good.sum() < n:
            continue
        blocks.append(x[good][:n])
        ids.append([i, j])
    require(len(blocks) > 0, "No balanced pairs")
    return np.concatenate(blocks).reshape(-1, 64), ids


def controls(x, cs):
    w = np.zeros((64, 12), np.float32)
    for i, c in enumerate(cs):
        for j, v in c:
            w[j, i] = 2 * v - 1
    h = np.maximum(0, x @ w + 1 - (w > 0).sum(0))
    s = h.sum(1)
    require(np.array_equal(h, bits(x, cs)) and np.array_equal(s > 0.5, labels(x, cs)), "hinges")
    require(np.array_equal(np.maximum(s, 0) - 2 * np.maximum(s - 1, 0) > 0.5, s == 1), "count")
    return dict(
        zero_one_multiple=np.bincount(np.minimum(s.astype(int), 2), minlength=3).tolist(),
        positive=balance(x, cs).tolist(),
        cofire=(h.T @ h).astype(int).tolist(),
    )


def mnist(seed, hashes):
    files = {}
    arrays = []
    for name, md5 in FILES.items():
        p = Path(os.environ["MLP_DATASETS"]) / "mnist-official-v1" / name
        files[name] = dict(path=str(p), md5=md5, sha256=hashes[name])
        if name.startswith("train"):
            data = p.read_bytes()
            require(
                hashlib.md5(data).hexdigest() == md5 and hashlib.sha256(data).hexdigest() == hashes[name],
                "MNIST source",
            )
            arrays.append(
                np.frombuffer(gzip.decompress(data), np.uint8, offset=16 if "images" in name else 8)
            )
    x, y = arrays[0].reshape(60000, 784), arrays[1]
    groups = {}
    for i, row in enumerate(x):
        groups.setdefault(row.tobytes(), []).append(i)
    order = list(groups.values())
    np.random.default_rng(seed).shuffle(order)
    bins = [[] for _ in range(5)]
    for g in sorted(order, key=len, reverse=True):
        j = next(j for j, cap in enumerate([48000] + [3000] * 4) if len(bins[j]) + len(g) <= cap)
        bins[j].extend(g)
    return x, y, bins, files


def prepare(raw, cfg):
    root = raw / "data"
    root.mkdir(exist_ok=True)
    fs, cal = formulas(cfg)
    seed = cfg["data_seed"]
    meta = dict(
        seed=seed,
        calibration=cal,
        formulas={},
        splits={},
        preprocessing=dict(
            mnist="row-major uint8 /255", boolean="0/1 float32", absolute="signed float32; P(zero)=0.9"
        ),
    )

    def put(group, role, x, ids, y=None, **stats):
        path = root / f"{group}-{role}.npz"
        fields = dict(
            x=x,
            ids=np.asarray(ids, dtype=np.int64 if group != "signed" and group != "overlap" else np.uint64),
        )
        if y is not None:
            fields["y"] = y

        def write(t):
            with t.open("wb") as f:
                np.savez(f, **fields)

        atomic(path, write)
        path.chmod(0o444)
        meta["splits"].setdefault(group, {})[role] = dict(
            path=str(path),
            sha256=digest(path),
            rows=len(x),
            id_sha256=hashlib.sha256(fields["ids"].tobytes()).hexdigest(),
            **stats,
        )

    for offset, (group, cs) in enumerate(fs.items(), 2):
        rng = np.random.default_rng(seed + offset)
        shared, bad = pairs(cs)
        lits = [l for c in cs for l in c]
        require(set(v for j, v in lits) == {0, 1} and len(shared) > 0, "Polarity")
        info = meta["formulas"][group] = dict(
            clauses=cs,
            lengths=list(map(len, cs)),
            shared=shared,
            incompatible=bad,
            relevant=len(set(j for j, v in lits)),
            positive_literals=sum(v for j, v in lits),
            seed=seed + offset,
        )
        seen = []
        for role, n in zip(cfg["roles"], cfg["sizes"]["signed"]):
            x = sample(rng, cs, n)
            seen.append(packed(x))
            stats = controls(x, cs) if role != "TEST" else {}
            put(group, role, x, seen[-1], **stats)
        for role in ["CHALLENGE_VAL", "CHALLENGE_TEST"]:
            x, used = quartets(rng, cs, cfg["quartets_per_pair"])
            seen.append(packed(x))
            put(group, role, x, seen[-1], pairs=used)
        all_ids = np.concatenate(seen)
        require(len(np.unique(all_ids)) == len(all_ids), "Duplicate Boolean rows")
        require(min(meta["splits"][group]["TRAIN"]["zero_one_multiple"]) > 0, "Clause balance")
    rng = np.random.default_rng(seed + 4)
    ids = rng.choice(2**27, sum(cfg["sizes"]["majority"]), replace=False)
    for role, idx in zip(cfg["roles"], np.split(ids, np.cumsum(cfg["sizes"]["majority"])[:-1])):
        x = decode(idx)
        put(
            "majority", role, x, idx, **({} if role == "TEST" else dict(positive=float(oracle(x)[-1].mean())))
        )
    start = 0
    for i, (role, n) in enumerate(zip(cfg["roles"], cfg["sizes"]["absolute"])):
        x = core.generate(n, 64, 0.9, seed + 5 + i).signed
        if i == 0:
            with torch.no_grad():
                torch.testing.assert_close(core.exact_teacher(64)(x[:1024]), x[:1024].abs())
        put(
            "absolute",
            role,
            x.numpy(),
            np.arange(start, start + n),
            seed=seed + 5 + i,
            zero_rows=int((x == 0).all(1).sum()),
        )
        start += n
    x, y, bins, files = mnist(seed + 12, cfg["mnist_sha256"])
    for role, idx in zip(["TRAIN", "TUNE", "WIDTH", "SELECT", "STUDENT_VAL"], bins):
        put("mnist", role, x[idx], idx, y[idx], classes=np.bincount(y[idx]).tolist())
    m = meta["splits"]["mnist"]
    m["FIT"] = m["TRAIN"]
    m["TEST"] = dict(
        rows=10000,
        ids="t10k indices 0..9999",
        historically_exposed=True,
        files={k: v for k, v in files.items() if k.startswith("t10k")},
    )
    meta.update(
        mnist_files=files,
        majority_seed=seed + 4,
        mnist_seed=seed + 12,
        mixture=0.35,
        oracle_checks=dict(or_hinges=12, count_hinges=2, quartet_affine_ceiling=0.75, absolute_width=128),
    )
    save_json(raw / "data.json", meta)
    (raw / "data.json").chmod(0o444)


def split(meta, task, role, device="cpu"):
    require(role in OPEN, "Sealed or unknown split")
    group = meta["tasks"][task][0]
    rec = meta["data"]["splits"][group][role]
    path = Path(rec["path"])
    name = "TRAIN" if group == "mnist" and role == "FIT" else role
    require(path.name == f"{group}-{name}.npz" and digest(path) == rec["sha256"], "Split identity")
    with np.load(path, allow_pickle=False) as a:
        x = a["x"]
        ids = a["ids"]
        require(
            len(ids) == rec["rows"] and hashlib.sha256(ids.tobytes()).hexdigest() == rec["id_sha256"],
            "ID drift",
        )
        if group in ("signed", "overlap"):
            s = bits(x, meta["data"]["formulas"][group]["clauses"]).sum(1)
            y = (s == 1 if task.endswith("exactly-one") else s > 0).astype(np.int64)
        elif group == "majority":
            y = oracle(x)[-1].astype(np.int64)
        elif group == "mnist":
            y = a["y"].astype(np.int64)
            x = x.astype(np.float32) / 255
        else:
            y = np.abs(x)
    return torch.as_tensor(x, dtype=torch.float32, device=device), torch.as_tensor(y, device=device), ids
