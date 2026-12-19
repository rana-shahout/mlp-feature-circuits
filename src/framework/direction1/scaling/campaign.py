"""Per-layer development selection and independent, resumable confirmation cells."""
import math
import os
from pathlib import Path
from statistics import mean

import yaml

from ..artifacts import digest, read_json, save_json
from .samples import CONDITIONS, require

PLAN = Path("configs/framework/transformer-data-scaling.yaml")
MAIN = ("RAW", "FIT", "TC", "DIRECT")
ALL = MAIN + ("SAE", "JOINT", "RANDOM")


def _plan(root):
    reg = read_json(root / "manifest.json")
    require(digest(PLAN) == digest(root / "config.yaml") == reg["config_sha256"], "Plan")
    cfg = yaml.safe_load(PLAN.read_text())
    require(digest(root / "samples.json") == cfg["samples_hash"], "Samples")
    return cfg, reg["git_commit"]


def _settings(cfg, development):
    anchor = cfg["anchor"]
    if development:
        for rate in cfg["rates"]:
            yield "random", anchor, False, cfg["dev"], rate
        return
    for condition in CONDITIONS:
        for n in (cfg["sizes"] if condition == "random" else [anchor]):
            for fixed in ((False, True) if condition == "random" else (False,)):
                for seed in cfg["seeds"]:
                    yield condition, n, fixed, seed, None


def _spec(root, cfg, commit, layer, setting, lock):
    condition, n, fixed, seed, rate = setting
    key = dict(layer=layer, condition=condition, n=n, fixed=fixed, seed=seed, commit=commit)
    anchor = n == cfg["anchor"]
    choices = ALL if condition == "random" and anchor else MAIN
    other = []
    if rate is not None:
        folder = root / "screen" / str(layer) / str(rate)
        rates = dict.fromkeys(ALL, rate)
        key.update(lock=None, evaluation="SCREEN")
    else:
        folder = root / "confirm" / str(layer) / str(seed) / f"{condition}-{n}-{int(fixed)}"
        rates = lock["rates"][str(layer)]
        key.update(lock=digest(root / "lock.json"), evaluation="VAL")
        if fixed:
            choices = ("RAW",)
        elif anchor and condition in ("opening", "random"):
            other = ["opening" if condition == "random" else "random"]
    key.update(other=other, rates={m: rates[m] for m in choices},
               epochs=cfg["epochs"][cfg["sizes"].index(n)], batch=cfg["batch"],
               retain=anchor and condition == "random" and not fixed and seed == cfg["seeds"][0])
    return folder / "metrics.json", key


def _read(path, key):
    require(digest(path) == path.with_suffix(".sha256").read_text(), str(path))
    cell = read_json(path)
    require(all(cell[k] == v for k, v in key.items()) and cell["job"], "Cell provenance")
    pairs = set()
    for method in key["rates"]:
        families = ["direct"] if method == "DIRECT" else ["affine", "mlp"]
        if method in ("TC", "JOINT"):
            families.append("native")
        pairs.update((method, f) for f in families)
    checked = set()
    for row in cell["rows"]:
        pairs.remove((row["method"], row["family"]))
        require(row["seed"] == key["seed"] and row["lr"] == key["rates"][row["method"]]
                and math.isfinite(row["ce"]) and set(row["other"]) == set(key["other"]), "Fit")
        for name, sha in (("encoder_path", "encoder_sha256"), ("checkpoint", "sha256")):
            p = row[name]
            if p and (p, row[sha]) not in checked:
                require(Path(p).parent.samefile(path.parent) and digest(p) == row[sha], "Weights")
                checked.add((p, row[sha]))
        require(bool(row["checkpoint"]) == key["retain"], "Retention")
    require(not pairs, "Missing classifier")
    return cell


def _select(root, cfg, commit):
    lock = dict(commit=commit, rates={}, screen={}, cache=digest(root / "cache-ledger.json"))
    for layer in range(cfg["layers"]):
        scores = {m: [] for m in ALL}
        for setting in _settings(cfg, True):
            path, key = _spec(root, cfg, commit, layer, setting, None)
            rows = _read(path, key)["rows"]
            lock["screen"][str(path.relative_to(root))] = digest(path)
            for method in ALL:
                loss = mean(x["ce"] for x in rows if x["method"] == method and x["family"] != "native")
                scores[method].append((loss, setting[-1]))
        lock["rates"][str(layer)] = {m: min(v)[1] for m, v in scores.items()}
    return lock


def cells(root):
    """Enumerate all expected confirmations, enforcing exact SCREEN selection."""
    cfg, commit = _plan(root)
    lock = read_json(root / "lock.json")
    require(lock == _select(root, cfg, commit), "Changed development selection")
    for layer in range(cfg["layers"]):
        for setting in _settings(cfg, False):
            path, key = _spec(root, cfg, commit, layer, setting, lock)
            yield path, _read(path, key)


def _fit(root, cfg, commit, layer, lock):
    from ..artifacts import atomic
    from . import capture, train

    cached = {}
    for setting in _settings(cfg, lock is None):
        path, key = _spec(root, cfg, commit, layer, setting, lock)
        if path.with_suffix(".sha256").exists():
            _read(path, key)
            continue
        condition, n, fixed, seed, _ = setting
        if condition not in cached:
            cached.clear()
            roles = ("TRAIN", "SELECT", "FIT", "TUNE", key["evaluation"])
            cached[condition] = {
                role: capture.load(root, condition, role, layer,
                                   n if lock is None and role in ("TRAIN", "FIT") else None)
                for role in roles
            }
        data = dict(cached[condition])
        for role in ("TRAIN", "FIT"):
            data[role] = tuple(a[:n] for a in data[role])
        for other in key["other"]:
            if other not in data:
                cached[condition][other] = data[other] = capture.load(root, other, "VAL", layer)
        rows = []
        for lr in sorted(set(key["rates"].values())):
            methods = [m for m, rate in key["rates"].items() if rate == lr]
            options = dict(lr=lr, methods=methods, batch=key["batch"], epochs=key["epochs"],
                           fixed=fixed, other=key["other"], retain=key["retain"])
            if fixed:
                options["steps"] = cfg["equal"]
            rows.extend(train.run(data, seed, options, path.parent, key["evaluation"]))
        save_json(path, dict(**key, job=os.environ["SLURM_JOB_ID"], rows=rows))
        atomic(path.with_suffix(".sha256"), lambda temp: temp.write_text(digest(path)))
        _read(path, key)
        print("verified", path, flush=True)


def execute(root, stage, index):
    cfg, commit = _plan(root)
    if stage == "capture":
        from . import shards
        shards.run(root, index)
    elif stage == "screen":
        require(index in range(10), "Screen shard")
        for layer in range(index, cfg["layers"], 10):
            _fit(root, cfg, commit, layer, None)
    elif stage == "lock":
        from . import shards
        cache = shards.verify(root)
        cache_path = root / "cache-ledger.json"
        if cache_path.exists():
            require(read_json(cache_path) == cache, "Changed captures")
        else:
            save_json(cache_path, cache)
        selected = _select(root, cfg, commit)
        path = root / "lock.json"
        if path.exists():
            require(selected == read_json(path), "Immutable selection")
        else:
            save_json(path, selected)
    elif stage == "confirm":
        require(index in range(cfg["layers"]), "Layer")
        lock = read_json(root / "lock.json")
        require(lock == _select(root, cfg, commit), "Development evidence")
        _fit(root, cfg, commit, index, lock)
    elif stage == "report":
        from .aggregate import collect
        collect(root, root, Path(read_json(root / "manifest.json")["bundle"]))
    else:
        raise ValueError(stage)
