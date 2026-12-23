"""SDV1 development round 1. Replayable block scaling on the locked shortlist."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import data, fit


def factors(d):
    """The first 36 columns are common. d includes those columns."""
    n = d - fit.COMMON
    fit._check(n in (0, 576, 17280), "Unknown SDV1 dimension")
    q = fit.COMMON / n if n else 1.
    return q, math.sqrt(d / (fit.COMMON + n * q * q))


def settings(config, d):
    _, g = factors(d)
    # Cancel the size-dependent factor applied inside fit._mlp.
    correction = g * min(1., math.sqrt(612 / d))
    return dict(config, C=[c / g**2 for c in config["C"]],
                lrs=[lr / correction for lr in config["lrs"]])


def transform(matrix, mean, scale):
    q, g = factors(matrix.shape[1])
    fit._standard(matrix, mean, scale)
    matrix[:, fit.COMMON:] *= q
    matrix *= g
    fit._check(np.isfinite(matrix).all(), "Invalid balanced inputs")
    return matrix


def prefer(original, alternative):
    """Strictly improve TUNE BCE within logistic convergence status."""
    if alternative is None:
        return False
    if original["family"] == "logistic" and original["converged"] != alternative["converged"]:
        return alternative["converged"]
    return alternative["tune_bce"] < original["tune_bce"]


def _source(raw):
    lock = data.read(raw/"lock.json")
    fit._verify(raw, lock)
    digest = fit._digest(raw/"lock.json")
    version = fit._digest(Path(__file__))
    identity = hashlib.sha256((digest + version).encode()).hexdigest()
    return lock, dict(lock=digest, inputs=identity, implementation=version, best=lock["best"],
                      screen=lock["screen"], smoke=lock["smoke"], settings=lock["settings"])


def _eligible(row):
    return row["rep"] in ("L13", "BEST", "FINAL", "H", "U") and row["family"] in ("mlp", "logistic")


def _selection(base, alt):
    if prefer(base, alt):
        return dict(alt, choice="alternative", checkpoint="balanced/" + alt["checkpoint"])
    return dict(base, choice="original")


def verify(raw):
    raw = Path(raw)
    base, header = _source(raw)
    result = data.read(raw/"balanced.json")
    fit._check(all(result[k] == v for k,v in header.items()), "Modified development identity")
    equivalents = {}
    for orig, record, winner in zip(base["models"], result["records"], result["models"], strict=True):
        alt = record["alternative"]
        fit._check(record["original"] == orig, "Changed baseline")
        fit._check(_eligible(orig) == (alt is not None), "Missing or unexpected alternative")
        if alt is not None:
            fit._check(alt["inputs"] == header["inputs"], "Changed alternative identity")
            for k in ("rep", "family", "size", "seed", "layer", "checkpoint", "dim"):
                fit._check(alt[k] == orig[k], "Changed matched setting")
            if orig.get("alias"):
                expected = dict(equivalents[orig["checkpoint"]], rep="BEST", alias="L13")
                fit._check(alt == expected, "Alias changed")
            else:
                fit._read(raw/"balanced", alt)
                equivalents[orig["checkpoint"]] = alt
        fit._check(winner == _selection(orig, alt) and record["choice"] == winner["choice"],
                   "Changed TUNE selection")
    return result


def _group(folder, original, header, train, tune, y, ty):
    rep = original[0]["rep"]
    layer = original[0]["layer"]
    x, tx = fit.design(train, rep, layer), fit.design(tune, rep, layer)
    config = settings(header["settings"], x.shape[1])
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x.std(0, dtype=np.float64), config["scale_floor"]).astype(np.float32)
    arrays = (transform(x, mean, std), y, transform(tx, mean, std), ty, mean, std)
    for row in original:
        yield fit._fit_one(folder, rep, layer, row["family"], row["size"], row["seed"],
                           arrays, header["inputs"], config)


def run(raw):
    """Never refit the dev screen, reuse a head as a new replicate, or open a held role."""
    raw = Path(raw)
    if (raw/"balanced.json").exists():
        return verify(raw)
    base, result = _source(raw)
    folder = raw/"balanced"
    (folder/"heads").mkdir(exist_ok=True, parents=True)
    train, tune = data.load(raw, "FIT"), data.load(raw, "TUNE")
    y, ty = fit._labels(train), fit._labels(tune)
    for role, rows in (("FIT", train), ("TUNE", tune)):
        for field, digest in base["sources"][role].items():
            fit._check(fit._hash(rows[field]) == digest, "Changed " + role + " " + field)
    cpus = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    torch.set_num_threads(min(8, cpus))
    alternatives = {}
    with threadpool_limits(limits=min(4, cpus), user_api="blas"):
        for rep in fit.REPS:
            group = [r for r in base["models"] if r["rep"] == rep and _eligible(r) and not r.get("alias")]
            if group:
                for row in _group(folder, group, result, train, tune, y, ty):
                    alternatives[row["checkpoint"]] = row
    result.update(records=[], models=[])
    for row in base["models"]:
        alt = alternatives.get(row["checkpoint"])
        if alt is not None and row.get("alias"):
            alt = dict(alt, rep="BEST", alias="L13")
        selected = _selection(row, alt)
        result["records"].append(dict(original=row, alternative=alt, choice=selected["choice"]))
        result["models"].append(selected)
    fit._check(fit._digest(raw/"lock.json") == result["lock"], "Changed original lock")
    fit._write(raw/"balanced.json", result)
    return verify(raw)


def predict(raw, inputs):
    fit._check("y" not in inputs, "Labels in predictor")
    raw = Path(raw)
    n = fit._validate(inputs)
    result = verify(raw)
    aliases = {}
    previous = None
    for record, model in zip(result["records"], result["models"], strict=True):
        rep = model["rep"]
        if rep in fit.BASIC:
            scores = inputs["confidence"].copy() if rep == "CONFIDENCE" else np.ones(n)
        elif model.get("alias"):
            scores = aliases[model["checkpoint"]].copy()
        else:
            choice = record["choice"]
            balanced = choice == "alternative"
            params = fit._read(raw/"balanced" if balanced else raw, record[choice])
            if (rep,choice) != previous:
                x = fit.design(inputs, rep, model["layer"])
                mean, scale = params["mean"], params["scale"]
                (transform if balanced else fit._standard)(x, mean, scale)
                previous = rep, choice
            else:
                fit._check(np.array_equal(mean, params["mean"]) and np.array_equal(scale, params["scale"]),
                           "Changed FIT moments")
            scores = fit._score(params, model["family"], x)
            if rep == "L13" and result["best"] == 13:
                aliases[model["checkpoint"]] = scores.copy()
        fit._check(scores.shape == (n,) and np.all((scores >= 0) & (scores <= 1)), "Invalid probability")
        yield model, scores
