"""Pinned Phase 2 inputs, resumable readouts and independent record replay."""
import csv
import os
import pickle
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..minimal_cart import metrics
from ..minimal_cart.worker import timed
from ..minimal_teachers.data import ROOT, require, split
from ..minimal_teachers.learn import load_manifest, restore
from ..training import predictions
from .controls import collisions, domain, features, proofs, verify_inputs
from .models import deep_width, fit, REGULARIZATION

PLAN = ROOT / "configs/framework/majority-controls.yaml"
CFG = yaml.safe_load(PLAN.read_text())
TASK = CFG["task"]


def source(raw):
    record = read_json(raw / "manifest.json")
    require(record["config_sha256"] == digest(PLAN) == digest(raw / "config.yaml"), "Plan drift")
    root = Path(os.environ["MLP_RUNS"]) / "direction1/minimal-teachers-v1"
    path = root / CFG["handoff"] / "teacher_manifest.json"
    pointer = read_json(root / "selected.json")
    require(pointer["run_id"] == CFG["handoff"] and pointer["sha256"] == CFG["manifest_sha256"]
            and Path(pointer["manifest_path"]).resolve() == path.resolve(), "Teacher handoff")
    meta = load_manifest(path, CFG["manifest_sha256"])
    cohort = meta["cohorts"][TASK]
    models = cohort["selected"]["models"]
    require(meta["source_run"] == CFG["source_run"] and TASK == "majority-t2" and cohort["qualified"]
            and [m["identity"]["seed"] for m in models] == CFG["seeds"] == meta["seeds"]["paired"]
            and [m["path"] for m in models] == record["checkpoint_paths"], "Teacher identity")
    return meta, models


def verify(raw, create=False):
    meta, models = source(raw)
    result = proofs()
    result["splits"] = verify_inputs(meta)
    require([r["seed"] for r in result["permutations"].values()] == CFG["permutation_seeds"]
            and tuple(CFG["regularization"]) == REGULARIZATION, "Grid mismatch")
    v, _, _ = split(meta, TASK, "STUDENT_VAL")
    a = features(v.numpy(), "l1")
    counts = np.bincount((a @ 2**np.arange(8, -1, -1)).astype(int), minlength=512)
    result["l1_sample_affine_upper"] = 1 - sum(int(min(counts[q])) for q in result["l1_quartets"])/len(v)
    train, _, _ = split(meta, TASK, "FIT")
    result["teachers"] = []
    result["targets"] = {}
    for rec in models:
        require(rec["architecture"] == [27,43,2] and rec["identity"]["task"] == TASK and
                CFG["source_run"] in Path(rec["path"]).parts, "T2 checkpoint")
        teacher = restore(rec)
        x = v[:256]
        weights = torch.load(rec["path"], weights_only=True, map_location="cpu")["weights"]
        hidden = (x @ weights["layers.0.weight"].T + weights["layers.0.bias"]).relu()
        torch.testing.assert_close(teacher(x), hidden @ weights["layers.1.weight"].T + weights["layers.1.bias"])
        require(rec["params"] == 1292 and rec["macs"] == 1247, "Teacher costs")
        result["teachers"].append(rec["sha256"])
        for role, matrix in (("FIT", train), ("STUDENT_VAL", v)):
            target = raw / f"{rec['identity']['seed']}-{role}.npy"
            logits = predictions(teacher, matrix).numpy()
            if create and not target.exists():
                def write(path):
                    with path.open("wb") as stream:
                        np.save(stream, logits, allow_pickle=False)
                atomic(target, write)
            frozen = np.load(target, allow_pickle=False)
            np.testing.assert_allclose(frozen, logits, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(frozen.argmax(1), logits.argmax(1))
            result["targets"][target.name] = digest(target)
    return result


def identity(index):
    require(0 <= index < 80, "Invalid index")
    pos, replica = divmod(index, 5)
    return dict(experiment=CFG["experiments"][pos//8], rep=CFG["representations"][pos%8],
                replica=replica, seed=CFG["seeds"][replica], split="STUDENT_VAL", index=index)


def grid(rep, experiment):
    yield "ridge", 0
    yield "logistic", 0
    for family in ("depth", "leaves", "rf"):
        for value in CFG[family]:
            yield family, value
    for w in range(1, max(CFG["grid"])+1):
        yield "mlp", w
    seen = {0}
    for w in CFG["grid"]:
        h = deep_width({"raw":27,"l2":3}.get(rep,9), w)
        if h not in seen:
            yield "deep", w
            seen.add(h)
    if rep == "l1" and experiment == "A":
        yield "rescue", 6


def evaluate(pred, rep, experiment, family, z, truth, teacher, fit_logits):
    scores = pred(z)
    q = metrics(scores, teacher, truth, fit_logits, truth)
    if experiment == "A" or family == "logistic":
        for key in ("nmse", "rmse", "strict"):
            q[key] = None
    reduced = domain(rep)
    q.update(exact=None, domain_accuracy=None)
    if reduced is not None:
        a, y = reduced
        acc = float((pred(a).argmax(1) == y).mean())
        q.update(domain_accuracy=acc, exact=acc == 1)
    return q


def inputs(raw, meta, rec, rep):
    net = restore(rec)
    x, y, _ = split(meta, TASK, "FIT")
    v, truth, _ = split(meta, TASK, "STUDENT_VAL")
    hashes = read_json(raw/"verified.json")["targets"]
    def bank(role):
        target = raw / f"{rec['identity']['seed']}-{role}.npy"
        require(digest(target) == hashes[target.name], "Changed teacher outputs")
        return np.load(target, allow_pickle=False)
    fy, t = bank("FIT"), bank("STUDENT_VAL")
    z, zv = features(x.numpy(), rep), features(v.numpy(), rep)
    return net, v, z, zv, y.numpy(), truth.numpy(), fy, t


def checked(path, keys):
    row = read_json(path)
    require(keys.items() <= row.items() and digest(path.with_suffix(".pkl")) == row["sha256"],
            f"Changed trial {path}")
    return row


def shard(raw, index):
    meta, models = source(raw)
    ident = identity(index)
    rep, exp = ident["rep"], ident["experiment"]
    rec = models[ident["replica"]]
    require(read_json(raw / "verified.json")["teachers"][ident["replica"]] == rec["sha256"], "Unverified")
    net, v, z, zv, labels, truth, fy, t = inputs(raw, meta, rec, rep)
    y, target = (np.eye(2, dtype="f")[labels], np.eye(2, dtype="f")[truth]) if exp == "A" else (fy,t)
    folder = raw / str(index)
    folder.mkdir(exist_ok=True)
    gates = {"raw":0, "l2":12}.get(rep, 9)
    a = v[:256].numpy()
    base = ident | collisions(zv, truth, t, fy) | dict(
        dimension=z.shape[1], majorities=gates, additions=2*gates, comparisons=gates,
        teacher_sha256=rec["sha256"], teacher_params=rec["params"], teacher_macs=rec["macs"],
        teacher_relu=43, teacher_us=timed(lambda: net(v[:256])),
        extract_us=timed(lambda: features(a, rep)), host=platform.node(), job=os.getenv("SLURM_JOB_ID"))
    for family, budget in grid(rep, exp):
        path = folder / f"{family}-{budget}.json"
        keys = ident | dict(family=family, budget=budget, teacher_sha256=rec["sha256"])
        if path.exists():
            checked(path, keys)
            continue
        pred, costs = fit(family, budget, z, y, zv, target, ident["seed"], experiment=exp)
        q = evaluate(pred, rep, exp, family, zv, truth, t, fy)
        np.testing.assert_allclose(pred(features(a,rep)), pred(zv[:256]), atol=1e-5)
        model = path.with_suffix(".pkl")
        atomic(model, lambda p:p.write_bytes(pickle.dumps(pred, protocol=5)))
        record = dict(cached_us=timed(lambda: pred(zv[:256])), full_us=timed(lambda: pred(features(a,rep))),
                      model=str(model), sha256=digest(model), model_bytes=model.stat().st_size)
        save_json(path, base | keys | costs | q | record)
        print(index, family, budget, q["accuracy"], q["agreement"], flush=True)


def collect(raw, dest):
    raw = raw.resolve()
    evidence = verify(raw)
    require(evidence == read_json(raw/"verified.json"), "Input evidence changed")
    save_json(dest/"controls.json", evidence)
    meta, models = source(raw)
    rows = []
    for i in range(80):
        ident = identity(i)
        rec = models[ident["replica"]]
        rep, exp = ident["rep"], ident["experiment"]
        _, _, _, zv, _, truth, fy, t = inputs(raw, meta, rec, rep)
        ceiling = collisions(zv, truth, t, fy)
        expected = set()
        for family, budget in grid(rep, exp):
            path = raw / str(i) / f"{family}-{budget}.json"
            expected.add(path)
            keys = ident | ceiling | dict(family=family, budget=budget, teacher_sha256=rec["sha256"])
            row = checked(path, keys)
            require(row["model_bytes"] == path.with_suffix(".pkl").stat().st_size and
                    row["teacher_macs"] == 1247 and row["teacher_params"] == 1292 and
                    row["full_us"] > 0 and row["cached_us"] > 0 and row["teacher_us"] > 0,
                    "Invalid deployment record")
            require(row["model"] == str(path.with_suffix(".pkl")), "Model path")
            with open(row["model"], "rb") as stream:
                pred = pickle.load(stream)
            q = evaluate(pred, rep, exp, family, zv, truth, t, fy)
            for k, v in q.items():
                require(row[k] == v or (v is not None and np.isclose(row[k], v, rtol=1e-6, atol=1e-9)),
                        f"Replay mismatch {path} {k}")
            require(row["accuracy"] <= row["accuracy_ceiling"] + 1e-12 and
                    row["agreement"] <= row["agreement_ceiling"] + 1e-12 and
                    (row["nmse"] is None or row["nmse"] + 1e-9 >= row["nmse_floor"]), "Collision bound")
            rows.append(row)
        require(set((raw/str(i)).glob("*.json")) == expected, "Unexpected cells")
        print("Replayed", i, flush=True)

    def write(path):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)
    atomic(dest/"metrics.csv", write)


if __name__ == "__main__":
    torch.set_num_threads(1)
    raw = Path(sys.argv[1]).resolve()
    stage = sys.argv[2]
    if stage == "verify":
        evidence = verify(raw, create=True)
        print(evidence["l1_uniform_affine_upper"], evidence["l1_sample_affine_upper"])
        save_json(raw/"verified.json", evidence)
    elif stage == "fit":
        shard(raw, int(sys.argv[3]))
    elif stage == "report":
        from .report import report
        collect(raw, raw)
        report(raw, Path(read_json(raw/"manifest.json")["bundle"]))
    else:
        raise ValueError(stage)
