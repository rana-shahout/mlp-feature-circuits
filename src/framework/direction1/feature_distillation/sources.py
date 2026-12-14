"""Provenance-bound inputs. Only the sealed evaluation stage may request TEST."""

import os
from pathlib import Path
import torch
from torch import nn
import numpy as np
from ..artifacts import digest, read_json, save_json
from ..training import save_torch
from ..cart import batchtopk_sources as src, batchtopk_study as study, joint_study
from ..cart.site_sources import require, verify_export, check_cache, freeze
from ..cart.decoder_check import parity
from ..recursive_majority import teacher, data
from ..dictionary import optimization, checkpoints
from ..dictionary.gates import Encoder
from ..dictionary.calibration import calibrate_deployment
from ..dictionary.selection import selection_indices
from .core import parts, layers, variance

RM = "recursive-majority"


def source(cfg):
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results" / cfg["parent"]
    meta, root = src.completed_source(bundle)
    require(
        meta.get("summary_validated_at_utc") and study.plan_for(root)["protocol"] == "cart-joint-final-v1",
        "wrong source",
    )
    return root, read_json(src.verified_file(bundle / "source-manifest.json", cfg["source_sha256"]))


def seeds(cfg, d, i):
    return (
        (cfg["majority_teachers"][i], cfg["majority_dictionaries"][i])
        if d == RM
        else (2043, cfg["dictionaries"][i])
    )


def teacher_for(cfg, d, i, manifest):
    seed, _ = seeds(cfg, d, i)
    if d == RM:
        base = Path(os.environ["MLP_RUNS"]) / cfg["majority"]
        plan = study.plan_for(base)
        m = read_json(base / "manifest.json")
        require(
            plan["data_seed"] == 27031
            and m["raw"] == str(base)
            and [plan["dev_teacher"], *plan["teachers"]] == cfg["majority_teachers"]
            and [plan["dev_dictionary"], *plan["dictionaries"]] == cfg["majority_dictionaries"],
            "wrong majority pairing",
        )
        folder = base / "t4/teachers" / str(seed)
        a = read_json(src.verified_file(folder / "done.json", cfg["teacher_hashes"][seed]))
        contract = dict(
            dataset_id=plan["dataset_id"],
            depth=4,
            dimensions=cfg["shapes"][d],
            seed=seed,
            version=1,
            revision=m["git_commit"],
            config=digest(base / "config.yaml"),
            data=digest(base / "data/manifest.json"),
        )
        require(
            contract == a["contract"]
            and len(a["history"]) == plan["epochs"]
            and a["selected"]
            == min(a["history"], key=lambda x: (-x["val_accuracy"], x["val_loss"], x["epoch"])),
            "teacher selection",
        )
        model = teacher.load(folder, a, "cpu")
        return model, dict(
            seed=seed,
            path=str(folder / "state.pt"),
            sha256=a["sha256"],
            contract=contract,
            preprocessing="uint27 least significant bit first",
            teacher_val=a["selected"]["val_accuracy"],
        )
    ident = manifest["x"][d]["teacher"]
    base = Path(ident["root"])
    plan = study.plan_for(base)
    require(
        plan["teacher" if d == "dnf" else "mnist_teacher"]["seed"] == seed
        and ident == manifest["h1"][d]["teacher"],
        "teacher seed",
    )
    return src.frozen_teacher(d, ident), dict(
        seed=seed,
        path=ident["teacher_path"],
        sha256=ident["teacher_sha256"],
        preprocessing=ident["preprocessing"],
        splits=ident["splits"],
    )


@torch.no_grad()
def compose(net, x):
    pre, post = parts(net, "h1")
    found = []
    h = layers(net)[1].register_forward_pre_hook(lambda m, args: found.append(args[0]))
    try:
        y = net(x)
    finally:
        h.remove()
    u = pre(x)
    require(torch.equal(found[0], u), "incorrect h1")
    torch.testing.assert_close(post(u), y, rtol=0, atol=0)
    return u, y


def fp(x):
    return src.fingerprint(x.detach().cpu().numpy())


def bankdir(raw, d, i):
    return raw / "banks" / d / str(i if d == RM else 0)


def check_seal(raw):
    seal = read_json(raw / "seal.json")
    require(digest(raw / "config.yaml") == seal["config"], "config changed")
    return read_json(src.verified_file(raw / "choices.json", seal["choices"]))


def prepare(raw, cfg, d, i, test=False):
    if test:
        check_seal(raw)
    root, manifest = source(cfg)
    net, identity = teacher_for(cfg, d, i, manifest)
    require(
        [layers(net)[0].in_features] + [l.out_features for l in layers(net)] == cfg["shapes"][d],
        "teacher shape",
    )
    folder = bankdir(raw, d, i)
    folder.mkdir(parents=True, exist_ok=True)
    if d == RM:
        base = Path(os.environ["MLP_RUNS"]) / cfg["majority"]
        directory = base / "data"
        data.audit(directory, study.plan_for(base))
        _, x, t = data.examples(directory, "teacher_val")
        acc = float((net(torch.from_numpy(x)).argmax(1) == torch.from_numpy(t)).double().mean())
        require(acc == identity["teacher_val"] and acc >= 0.98, "unqualified T4")
    else:
        for s in cfg["sites"]:
            joint_study.locked(root, s, d)
            require(manifest[s][d] == study.source_for(root / s, d), "source mismatch")
        ident = manifest["x"][d]["teacher"]
        ref = {k: (x, y, t) for k, x, y, t in src.teacher_bank(d, ident, "test" if test else "development")}
    out = {}
    seen = set()
    ids = set()
    for role in ["test"] if test else ["fit", "validation", "select"]:
        if d == RM:
            name = "tree_val" if role == "validation" else role
            index = data.checked_ids(directory, name)
            x = torch.from_numpy(data.decode(index).astype("float32"))
            t = torch.from_numpy(data.oracle(x.numpy())[2].astype("int64"))
            pairs = [compose(net, b) for b in x.split(2048)]
            h, y = [torch.cat(items) for items in zip(*pairs)]
            row_hash = src.fingerprint(index)
        else:

            def fetch(site):
                rec = manifest[site][d]["banks"].get(role)
                if test:
                    path = study.dataset_dir(root / site, d) / "test.json"
                    rec = read_json(src.verified_file(path, read_json(root / "test-banks.json")[site][d]))
                return tuple(torch.from_numpy(a.copy()) for a in study.read_bank(rec))

            x, y, t = fetch("x")
            h, yy, tt = fetch("h1")
            require(torch.equal(y, yy) and torch.equal(t, tt), "mismatched targets")
            if role in ref:
                np.testing.assert_array_equal(x, ref[role][0])
                np.testing.assert_array_equal(t, ref[role][2])
                np.testing.assert_allclose(y, ref[role][1], rtol=2e-4, atol=2e-4)
            if d == "mnist" and not test:
                name = ident["validation"] if role == "validation" else role
                with np.load(
                    src.verified_file(Path(ident["root"]) / f"mnist-{name}.npz", ident["splits"][name])
                ) as bank:
                    a = set(bank["source_ids"].tolist())
                    require(not ids.intersection(a) and len(a) == len(x), "reused MNIST IDs")
                    ids.update(a)
                    np.testing.assert_array_equal(bank["x"].astype("float32") / 255, x)
                    row_hash = src.fingerprint(bank["source_ids"])
            else:
                row_hash = fp(x)
            if not test and not (role == "select" and d == "dnf"):
                groups = set(map(bytes, x.byte().numpy() if d == "dnf" else (x * 255).byte().numpy()))
                require(seen.isdisjoint(groups), "duplicate groups split")
                seen.update(groups)
            for a, b, c in zip(x.split(2048), h.split(2048), y.split(2048)):
                hidden, logits = compose(net, a)
                torch.testing.assert_close(hidden, b, rtol=2e-5, atol=2e-5)
                torch.testing.assert_close(logits, c, rtol=2e-4, atol=2e-4)
        record = dict(x=x, h1=h, y=y, t=t.long())
        path = folder / (role + ".pt")
        if not path.exists():
            save_torch(path, record)
        else:
            old = torch.load(path, weights_only=True)
            require(all(torch.equal(v, old[k]) for k, v in record.items()), "stale banks")
        out[role] = dict(
            path=str(path),
            sha256=digest(path),
            ordered_ids=row_hash,
            arrays={k: fp(v) for k, v in record.items()},
            rows=len(x),
            accuracy=float((y.argmax(1) == t).double().mean()),
        )
    if d == "dnf" and not test:
        require(out["select"]["arrays"] == out["validation"]["arrays"], "DNF SELECT")
    freeze(
        folder / ("test.json" if test else "source.json"),
        dict(teacher=identity, banks=out, batch=2048, precision="float32", torch=str(torch.__version__)),
    )


def bank(raw, d, i, role):
    if role == "test":
        check_seal(raw)
    record = read_json(bankdir(raw, d, i) / ("test.json" if role == "test" else "source.json"))["banks"][
        role
    ]
    return torch.load(
        src.verified_file(record["path"], record["sha256"]), weights_only=True, map_location="cpu"
    )


def cellpath(raw, cell):
    return raw / "cells" / "-".join(map(str, cell))


def template(manifest, d, s, f, i):
    info = manifest[s]["dnf" if d == RM else d]
    (e,) = [x for x in info["entries"] if x["objective"] == f and x["replication"] == max(i - 1, 0)]
    return e, info


def new_fit(d, s, f, i):
    return f not in ("raw", "random") and (d == RM or (not i and (s == "h1" or f == "joint_probs")))


def dictionary(raw, cfg, cell, pilot=False):
    d, s, f, i = cell
    _, seed = seeds(cfg, d, i)
    _, manifest = source(cfg)
    net, teacher_id = teacher_for(cfg, d, i, manifest)
    e, info = template(manifest, d, s, f, i)
    settings = e["settings"] | dict(seed=seed)
    require(
        settings["k"] == 64
        and settings["width"] == (1024 if d == "mnist" else 512)
        and not settings.get("fixed_deployment_tuning"),
        "recipe",
    )
    if pilot:
        settings.update(steps=64, min_steps=64, eval_every=16, lr_warmup=2, sparsity_warmup=4)
        if settings.get("alternate_every"):
            settings["alternate_every"] = 32
    folder = cellpath(raw, cell)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "state.pt"
    suffix = parts(net, s)[1]
    if f == "joint_probs":
        suffix = nn.Sequential(suffix, nn.Softmax(-1))
    tensors = []
    for role in ("fit", "select"):
        b = bank(raw, d, i, role)
        tensors.extend([b[s], b["y"].softmax(-1) if f == "joint_probs" else b["y"]])
    provenance = dict(
        cell=list(cell),
        teacher=teacher_id["sha256"],
        banks=digest(bankdir(raw, d, i) / "source.json"),
        inputs=list(map(fp, tensors)),
        config=digest(raw / "config.yaml"),
        pilot=pilot,
    )
    model, hist, index, _ = optimization.fit(
        settings, provenance, info["targets"], suffix.cuda(), *(t.cuda() for t in tensors), path
    )
    export = folder / "encoder.pt"
    if not export.exists():
        save_torch(export, model.encoder.export())
    row = dict(
        settings=settings,
        checkpoint=str(path),
        encoder=str(export),
        checkpoint_sha256=digest(path),
        encoder_sha256=digest(export),
        selected_index=index,
        cutoff=float(model.encoder.cutoff),
        checkpoint_provenance=provenance,
        selected=hist[index],
        gpu=torch.cuda.get_device_name(),
        job=os.environ["SLURM_JOB_ID"],
    )
    src.checked_encoder(row)
    save_json(folder / "model.json", row)


def encoder(raw, cfg, cell, fit, manifest):
    d, s, f, i = cell
    _, seed = seeds(cfg, d, i)
    folder = cellpath(raw, cell)
    if f == "raw":
        return nn.Identity(), None, {}
    if f == "random":
        torch.manual_seed(seed + 100000)
        enc = Encoder(fit[s].shape[1], 1024 if d == "mnist" else 512, "batchtopk", 64, fit[s].mean(0), 0.5)
        calibrate_deployment(enc, fit[s][:8192], 256, "fit_global_quantile_v1")
        return (
            enc.export(),
            None,
            dict(
                seed=seed + 100000, cutoff=float(enc.cutoff), weights=teacher.tensor_hash(enc.state_dict())
            ),
        )
    e, info = template(manifest, d, s, f, i)
    if new_fit(*cell) or raw.name == "pilot":
        e = read_json(folder / "model.json")
        require(
            e["checkpoint_provenance"]["banks"] == digest(bankdir(raw, d, i) / "source.json"),
            "dictionary source",
        )
        enc = src.checked_encoder(e)
    elif i:
        enc = verify_export(e, fit[s].numpy(), info["targets"])
    else:
        path = (
            Path(e["checkpoint"]).parents[4]
            / "fits"
            / d
            / "development"
            / cfg["development_exports"][d][f]
            / "metrics.json"
        )
        a = read_json(path)
        state = torch.load(a["checkpoint"], map_location="cpu", weights_only=True)
        require(
            a["settings"] == e["settings"] | dict(seed=seed)
            and info["teacher"]["provenance"].items() <= a["provenance"].items()
            and a["selected"] == state["history"][state["best_index"]],
            "incompatible dev",
        )
        e = dict(
            checkpoint=a["checkpoint"],
            encoder=a["encoder"],
            checkpoint_sha256=digest(a["checkpoint"]),
            encoder_sha256=digest(a["encoder"]),
            settings=a["settings"],
            checkpoint_provenance=a["provenance"],
            selected_index=state["best_index"],
            cutoff=float(state["best"]["encoder.cutoff"]),
        )
        enc = src.checked_encoder(e)
    require(
        e["settings"]["seed"] == seed
        and enc.k == 64
        and enc.affine.out_features == (1024 if d == "mnist" else 512),
        "encoder pairing",
    )
    state = torch.load(e["checkpoint"], map_location="cpu", weights_only=True)
    require(
        selection_indices(state["history"], e["settings"], info["targets"]["relative_l0"])["selected"]
        == state["best_index"],
        "wrong best",
    )
    y = fit["y"].softmax(-1) if f == "joint_probs" else fit["y"]
    model = checkpoints.load_dictionary(e["checkpoint"], fit[s], y)
    require(
        model.settings["family"] == ("joint" if f in ("joint_logits", "joint_probs") else f)
        and np.isclose(float(model.variance[1]), variance(y) / y.shape[1], rtol=2e-4),
        "target mismatch",
    )
    return enc, model, e


@torch.no_grad()
def cache(raw, cfg, cell, test=False):
    d, s, f, i = cell
    folder = cellpath(raw, cell)
    folder.mkdir(parents=True, exist_ok=True)
    root, manifest = source(cfg)
    fit = bank(raw, d, i, "fit")
    enc, model, e = encoder(raw, cfg, cell, fit, manifest)
    result = {}
    for role in ["test"] if test else ["fit", "validation"]:
        b = fit if role == "fit" else bank(raw, d, i, role)
        features = None
        if i and d != RM and model is not None:
            info = manifest[s][d]
            view = info["banks"].get(role) or read_json(study.dataset_dir(root / s, d) / "test.json")
            check_cache(root / s, e, role, view, enc)
            features = torch.from_numpy(np.load(root / s / "features" / e["id"] / (role + ".npy")))
        chunks = []
        for j, x in enumerate(b[s].split(2048)):
            z = enc(x)
            if model is not None:
                z = parity(enc, model, x, z if features is None else features[j * 2048 : j * 2048 + len(x)])
            chunks.append(z)
        z = torch.cat(chunks)
        path = folder / (role + ".pt")
        if not path.exists():
            save_torch(path, z)
        else:
            require(torch.equal(torch.load(path, weights_only=True), z), "cache drift")
        result[role] = dict(
            sha256=digest(path),
            features=fp(z),
            l0=float((z != 0).sum(1).float().mean()),
            inactive=float((z == 0).all(0).float().mean()),
            historical=features is not None,
        )
    freeze(
        folder / ("test-cache.json" if test else "cache.json"),
        dict(
            cell=list(cell),
            banks=digest(bankdir(raw, d, i) / ("test.json" if test else "source.json")),
            encoder=e,
            splits=result,
            batch=2048,
            device="cpu",
            precision="float32",
            V=variance(fit["y"]),
        ),
    )
