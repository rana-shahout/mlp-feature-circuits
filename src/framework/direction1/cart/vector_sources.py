"""Ordered single-site data, contracts and dictionary fits for the two added tasks."""

import os
from pathlib import Path

import numpy as np
import torch

from src.framework.absolute_value.core import generate
from src.models import OriginalMLP

from ..artifacts import digest, read_json, save_json
from ..dictionary import batch_quality, optimization
from ..dictionary.diagnostics import readiness
from ..dictionary.evaluation import evaluate
from ..recursive_majority import data, teacher
from ..recursive_majority.plan import teacher_dir
from ..run import cuda, lock
from ..training import predictions, save_torch
from . import batchtopk_sources as src
from . import batchtopk_study as study
from .final_joint import preservation
from .site_sources import freeze, hidden, require, verify_export

AV, RM = "absolute-value", "recursive-majority"
NAME = "cart-vector-majority-v1"
BASE = ["raw", "sae", "tc", "oa"]
METHODS = {AV: [*BASE, "joint_vector"], RM: [*BASE, "joint_probs", "joint_logits"]}


def cells(plan):
    require(
        plan["protocol"] == NAME
        and plan["inventory"] == METHODS
        and plan["datasets"] == [AV, RM]
        and plan["sites"] == ["x", "h1"]
        and len(plan["cart_seeds"]) == 5,
        "Unexpected experiment",
    )
    return [
        (d, s, f, i)
        for d in plan["datasets"]
        for s in plan["sites"]
        for f in plan["inventory"][d]
        for i in range(5)
    ]


def label(plan, cell):
    d, site, f, i = cell
    seed = plan["dev_dictionary"] if i < 0 else plan["dictionary_seeds"][d][i]
    return {
        "dataset": d,
        "site": site,
        "objective": f,
        "replication": i,
        "id": f"{d}-{site}-{f}-r{i}",
        "seed": None if f == "raw" else seed,
        "tree_seed": plan["cart_seeds"][i] if i >= 0 else 4041,
        "teacher_seed": 50953 if d == AV else (plan["dev_teacher"] if i < 0 else plan["teachers"][i]),
        "output_type": "continuous_vector"
        if d == AV
        else ("probabilities" if f == "joint_probs" else "logits"),
    }


def origin(plan, key):
    return Path(os.environ["MLP_RUNS"]) / plan[key]


def folder(raw, e):
    return raw / "banks" / e["dataset"] / str(e["teacher_seed"])


def adapter(model):
    net = OriginalMLP(*model.dimensions)
    net.W1, net.W2 = model.layers
    return net.eval().requires_grad_(False)


def model_for(info):
    if info["dataset"] == AV:
        return src.frozen_teacher(AV, info["teacher"])
    return adapter(teacher.load(Path(info["teacher_path"]), info["teacher"], "cpu"))


def checked_contract(root, plan, seed):
    config = study.plan_for(root)
    manifest = read_json(root / "manifest.json")
    require(
        manifest["raw"] == str(root)
        and manifest["config_sha256"] == digest(root / "config.yaml")
        and manifest["split_manifest_sha256"] == digest(root / "data/manifest.json"),
        "Wrong majority source",
    )
    require(
        config["teachers"] == plan["teachers"]
        and config["dictionaries"] == plan["dictionary_seeds"][RM]
        and config["dev_teacher"] == plan["dev_teacher"]
        and config["dev_dictionary"] == plan["dev_dictionary"]
        and config["carts"] == plan["cart_seeds"]
        and config["data_seed"] == 27031,
        "Unpaired majority seeds",
    )
    path = teacher_dir(root, 2, seed)
    record = read_json(src.verified_file(path / "done.json", plan["t2"][seed]))
    expected = {
        "dataset_id": "recursive_majority_27_v1",
        "depth": 2,
        "dimensions": [27, 256, 2],
        "seed": seed,
        "version": 1,
        "revision": manifest["git_commit"],
        "config": manifest["config_sha256"],
        "data": manifest["split_manifest_sha256"],
    }
    require(
        record["contract"] == expected
        and len(record["history"]) == config["epochs"]
        and record["selected"]
        == min(record["history"], key=lambda x: (-x["val_accuracy"], x["val_loss"], x["epoch"])),
        "Unexpected T2 training",
    )
    return path, record


def abs_source(plan):
    meta, root = src.completed_source(Path(os.environ["MLP_POOL_ROOT"]) / "results" / plan["absolute"])
    require(root == origin(plan, "absolute"), "Absolute source drift")
    old = origin(plan, "archive")
    study.check_lock(old, AV)
    source = study.source_for(old, AV)
    bench = src.benchmark_identity(AV, meta, root)
    require(bench == source["teacher"], "Wrong regression teacher")
    cfg = study.plan_for(root)
    recipe = cfg["pilot"]
    require(
        recipe["evaluation_seeds"] == plan["dictionary_seeds"][AV]
        and cfg["splits"]
        == {
            name: {"rows": n, "seed": 30511 + i}
            for i, (name, n) in enumerate([("fit", 100000), ("select", 20000), ("test", 20000)])
        },
        "Wrong regression splits",
    )
    entries = {}
    recipes = {}
    fx = study.read_bank(source["banks"]["fit"])[0]
    for f in src.FAMILIES:
        name = "joint_vector" if f == "joint" else f
        selection = read_json(root / "quality" / f / "selection.json")
        require([x["width"] for x in selection if x["k"] == 16] == [256], "Unexpected selected width")
        settings = batch_quality.settings(
            recipe, "absolute_value", f, 0, len(fx), 16, recipe["passes"], width=256
        ) | {"calibration": "fit_global_margin_v1"}
        recipes[name] = settings
        for i, seed in enumerate(recipe["evaluation_seeds"]):
            matches = [e for e in source["entries"] if (e["objective"], e["seed"], e["k"]) == (f, seed, 16)]
            if not matches:
                continue
            (e,) = matches
            if any(not Path(e[k]).exists() for k in ("checkpoint", "encoder", "metrics_path")):
                continue
            require(
                e["settings"] == settings | {"seed": seed}
                and e["checkpoint_provenance"] == bench["provenance"]
                and e["replication"] == i
                and e["tree_seed"] == plan["cart_seeds"][i],
                "Wrong absolute recipe",
            )
            verify_export(e, fx, recipe["targets"])
            entries[label(plan, (AV, "x", name, i))["id"]] = e
    return {
        "dataset": AV,
        "teacher": bench,
        "teacher_sha256": bench["teacher_sha256"],
        "teacher_seed": 50953,
        "recipes": recipes,
        "targets": recipe["targets"],
        "reuse": entries,
        "source": source["banks"],
    }


@torch.no_grad()
def audit(raw, plan):
    for key, checksum in plan["pins"].items():
        src.verified_file(Path(os.environ["MLP_RUNS"]) / key, checksum)
    previous = origin(plan, "previous")
    pm, _ = src.completed_source(Path(os.environ["MLP_POOL_ROOT"]) / "results" / plan["previous"])
    require(pm["git_commit"] == "7aae4bec393ab167220d250262557b7f1d6cc2ae", "Wrong prior comparison")
    dnf = study.source_for(previous / "x", "dnf")
    recipes = {
        e["objective"]: e["settings"] | {"seed": 0}
        for e in dnf["entries"]
        if e["replication"] == 0 and e["objective"] != "raw"
    }
    require(
        recipes["joint_probs"] == recipes["joint_logits"]
        and all((s["width"], s["k"], s["fit_rows"]) == (512, 64, 100000) for s in recipes.values()),
        "Wrong DNF settings",
    )
    root = origin(plan, "majority")
    data.audit(root / "data", study.plan_for(root))
    absolute = abs_source(plan)
    for seed in [50953, plan["dev_teacher"], *plan["teachers"]]:
        if seed == 50953:
            info = absolute
            banks = {}
            for role, x, y, t in src.teacher_bank(AV, info["teacher"], "development"):
                truth = generate(len(x), 64, 0.9, 30511 if role == "fit" else 30512).signed.numpy()
                np.testing.assert_array_equal(x, truth)
                np.testing.assert_array_equal(t, abs(x))
                original = study.read_bank(info["source"][role])
                np.testing.assert_array_equal(x, original[0])
                np.testing.assert_allclose(y, original[1], atol=2e-5, rtol=2e-5)
                banks[role] = (x, original[1], t)
            banks["select"] = banks["validation"]
        else:
            path, record = checked_contract(root, plan, seed)
            info = {
                "dataset": RM,
                "teacher": record,
                "teacher_sha256": record["sha256"],
                "teacher_seed": seed,
                "teacher_path": str(path),
                "recipes": recipes,
                "targets": dnf["recipe"]["targets"],
                "reuse": {},
            }
        directory = folder(raw, info)
        directory.mkdir(parents=True, exist_ok=True)
        net = model_for(info)
        if seed != 50953:
            _, x, t = data.examples(root / "data", "teacher_val")
            score = float((predictions(net, torch.from_numpy(x)).argmax(1).numpy() == t).mean())
            require(
                score == record["selected"]["val_accuracy"] and record["qualified"] == (score >= 0.98),
                "T2 readiness mismatch",
            )
            info.update(readiness=score, qualified=score >= 0.98, threshold=0.98)
        prefix = directory / "prefix.pt"
        if not prefix.exists():
            save_torch(prefix, net.W1)
        torch.testing.assert_close(
            torch.load(prefix, map_location="cpu", weights_only=False).state_dict(),
            net.W1.state_dict(),
            rtol=0,
            atol=0,
        )
        info.update(
            prefix=str(prefix),
            prefix_sha256=digest(prefix),
            config=digest(raw / "config.yaml"),
            banks={},
            probabilities={},
        )
        for role in ("fit", "select", "validation"):
            if seed == 50953:
                x, y, t = banks[role]
                h = hidden(net, torch.from_numpy(x), torch.from_numpy(y.copy())).numpy()
            else:
                split = "tree_val" if role == "validation" else role
                ids, x, t = data.examples(root / "data", split)
                cache = teacher.bank(path, split)
                for v, k in [(ids, "ids"), (x, "x"), (t, "labels")]:
                    np.testing.assert_array_equal(v, cache[k])
                y = cache["y"].numpy()
                h = hidden(net, cache["x"], cache["y"]).numpy()
                np.testing.assert_allclose(h, cache["h1"], rtol=1e-4, atol=2e-5)
                # Retain the verified CPU prefix values for exact deployment replay.
                if role != "validation":
                    probs = directory / f"{role}-probabilities.pt"
                    expected = cache["y"].softmax(-1)
                    if not probs.exists():
                        save_torch(probs, expected)
                    torch.testing.assert_close(torch.load(probs, weights_only=True), expected)
                    info["probabilities"][role] = {"path": str(probs), "sha256": digest(probs)}
            if role == "fit":
                info["scaler"] = {"teacher": study.positive_variance(y)}
                if seed == 50953:
                    info["scaler"]["task"] = study.positive_variance(t)
                info["fit_mean"] = np.mean(y, axis=0, dtype=np.float64).tolist()
            if role == "select" and seed == 50953:
                score = study.quality_metrics(y, y, t, info["scaler"])["function_nmse"]
                require(score < 0.001, "Absolute teacher unready")
                info.update(readiness=score, qualified=True, threshold=0.001)
            info["banks"][role] = write_views(directory, role, x, h, y, t)
        freeze(directory / "development.json", info)
        print(seed, info["readiness"], len(info["reuse"]), flush=True)


def write_views(directory, role, x, h, y, t):
    bank = study.write_bank(directory, role, x, y, t)
    path = directory / f"{role}-h1.npy"
    study.atomic(path, lambda tmp: np.save(tmp.open("wb"), h))
    return {
        "x": bank,
        "h1": bank | {"x": {"path": str(path), "sha256": digest(path), "array_sha256": src.fingerprint(h)}},
    }


def source(raw, e):
    directory = folder(raw, e)
    dev = directory / "development.json"
    info = read_json(dev)
    require(
        info["config"] == digest(raw / "config.yaml")
        and info["teacher_seed"] == e["teacher_seed"]
        and info["dataset"] == e["dataset"],
        "Foreign bank",
    )
    return info, {"development": digest(dev), "teacher_sha256": info["teacher_sha256"], "protocol": NAME}


def train(raw, plan, cell, pilot=False):
    e = label(plan, cell)
    info, identity = source(raw, e)
    f, site = e["objective"], e["site"]
    if f == "raw" or (e["id"] in info["reuse"] and not pilot):
        return
    s = info["recipes"][f] | {"seed": e["seed"]}
    if pilot:
        s.update(steps=64, min_steps=64, lr_warmup=2, sparsity_warmup=4, eval_every=16)
        if s.get("alternate_every"):
            s["alternate_every"] = 32
    directory = raw / ("pilots" if pilot else "fits") / e["id"]
    directory.mkdir(parents=True, exist_ok=True)
    device = cuda()
    net = preservation(model_for(info), site, "joint_probs" if f == "joint_probs" else "joint_logits").to(
        device
    )
    bank = []
    for role in ("fit", "select"):
        x, y, _ = study.read_bank(info["banks"][role][site])
        target = torch.from_numpy(y.copy())
        if f == "joint_probs":
            ref = info["probabilities"][role]
            target = torch.load(src.verified_file(ref["path"], ref["sha256"]), weights_only=True)
        bank.extend((torch.from_numpy(x.copy()).to(device), target.to(device)))
    prov = e | identity | {"pilot": pilot, "git_commit": read_json(raw / "manifest.json")["git_commit"]}
    path = directory / "state.pt"
    with lock(directory / ".lock"):
        model, history, index, _ = optimization.fit(s, prov, info["targets"], net, *bank, path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        export = directory / "encoder.pt"
        if not export.exists():
            save_torch(export, model.encoder.export())
        chosen = history[index]
        q = {
            role: evaluate(model, net, x, y, s["batch"])
            for role, x, y in (("fit", *bank[:2]), ("select", *bank[2:]))
        }
        q["training"] = {"dead": chosen["dead"], "width": s["width"]}
        flags = readiness(s, q, chosen["stable"], s["k"], info["targets"], False)
        require(q["select"]["l0"] > 0, "Collapsed dictionary")
        row = (
            e
            | identity
            | {
                "checkpoint": str(path),
                "encoder": str(export),
                "checkpoint_sha256": digest(path),
                "encoder_sha256": digest(export),
                "settings": s,
                "k": s["k"],
                "width": s["width"],
                "selected_step": chosen["step"],
                "selected_index": index,
                "cutoff": float(model.encoder.cutoff),
                "checkpoint_provenance": prov,
                "lineage": [],
                "quality": q,
                "flags": flags,
                "stable": chosen["stable"],
                "selection": state["selection"]["reason"],
                "job": os.environ["SLURM_JOB_ID"],
                "gpu": torch.cuda.get_device_name(),
                "sampler": src.fingerprint(state["sampler"].numpy()),
            }
        )
        src.checked_encoder(row)
        if not (directory / "metrics.json").exists():
            save_json(directory / "metrics.json", row)


def inventory(raw, plan):
    entries = []
    for cell in cells(plan):
        e = label(plan, cell)
        info, ident = source(raw, e)
        if e["objective"] == "raw":
            row = e | {"k": None, "width": None}
        else:
            if e["id"] in info["reuse"]:
                old = info["reuse"][e["id"]]
                row = old | e | {"original_id": old["id"]}
            else:
                path = raw / "fits" / e["id"] / "metrics.json"
                row = read_json(path) | {"metrics_path": str(path), "metrics_sha256": digest(path)}
                require(
                    (ident | e).items() <= row.items() and not row["checkpoint_provenance"]["pilot"],
                    "Wrong checkpoint",
                )
            require(
                row["settings"] == info["recipes"][e["objective"]] | {"seed": e["seed"]}, "Recipe mismatch"
            )
            verify_export(row, study.read_bank(info["banks"]["fit"][e["site"]])[0], info["targets"])
        entries.append(row | ident)
    for e in entries:
        if e["objective"] == "joint_probs":
            other = next(v for v in entries if v["id"] == e["id"].replace("joint_probs", "joint_logits"))
            require(
                other["sampler"] == e["sampler"] and other["settings"] == e["settings"],
                "Different JOINT draws",
            )
    freeze(raw / "inventory.json", entries)
