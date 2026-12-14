"""Ordered uniform samples of recursive majority and the held-out data boundary."""

import numpy as np

from ..artifacts import atomic, digest, read_json, save_json


def reduce3(x):
    return (x.reshape(len(x), -1, 3).sum(2) >= 2).astype(np.uint8)


def oracle(x):
    a = reduce3(x)
    b = reduce3(a)
    return a, b, reduce3(b)[:, 0]


def decode(ids):
    return ((ids[:, None] >> np.arange(27)) & 1).astype(np.uint8)


def register(directory, plan):
    directory.mkdir()
    ids = np.random.default_rng(plan["data_seed"]).choice(2**27, sum(plan["splits"].values()), replace=False)
    splits = {}
    start = 0
    for name, size in plan["splits"].items():
        path = directory / f"{name}.npy"
        end = start+size
        atomic(path, lambda tmp: np.save(tmp.open("wb"), ids[start:end], allow_pickle=False))
        splits[name] = dict(sha256=digest(path), start=start, stop=end)
        start = end
    save_json(directory/"manifest.json", dict(seed=plan["data_seed"], numpy=np.__version__,
              generator="default_rng/PCG64 choice without replacement", mapping="x[j]=(id>>j)&1", splits=splits))


def audit(directory, plan):
    record = read_json(directory/"manifest.json")
    start = 0
    if record["seed"] != plan["data_seed"] or list(record["splits"]) != list(plan["splits"]):
        raise ValueError("Unexpected split declaration")
    arrays = []
    for name, size in plan["splits"].items():
        split = record["splits"][name]
        if (split["start"], split["stop"]) != (start, start+size):
            raise ValueError("Invalid split assignment")
        arrays.append(checked_ids(directory, name))
        start += size
    ids = np.concatenate(arrays)
    expected = np.random.default_rng(plan["data_seed"]).choice(2**27, len(ids), replace=False)
    if not np.array_equal(ids, expected) or len(np.unique(ids)) != len(ids):
        raise ValueError("Split identities differ from the ordered unique draw")


def checked_ids(directory, split):
    record = read_json(directory/"manifest.json")["splits"][split]
    path = directory/f"{split}.npy"
    if digest(path) != record["sha256"]:
        raise ValueError(f"Changed {split} IDs")
    ids = np.load(path, allow_pickle=False)
    if ids.shape != (record["stop"]-record["start"],) or ids.dtype != np.int64:
        raise ValueError(f"Unexpected {split} ID array")
    return ids


def examples(directory, split, *, locked_depth=None, vector_run=None):
    if split == "test" and vector_run is not None:
        from ..cart.vector_run import check_lock
        check_lock(vector_run, directory)
    elif split == "test":
        if locked_depth is None:
            raise ValueError("TEST requires a verified depth lock")
        from .evaluation import check_lock

        check_lock(directory.parent, locked_depth)
    ids = checked_ids(directory, split)
    inputs = decode(ids)
    # Only the final target crosses the optimization data boundary.
    labels = reduce3(reduce3(reduce3(inputs)))[:, 0].astype(np.int64)
    return ids, inputs.astype(np.float32), labels
