"""Provenance, frozen development data and versioned JOINT inventories."""

import os
from pathlib import Path

import numpy as np
import torch

from ..artifacts import digest, read_json, save_json
from ..dictionary import batch_quality, named_joint, optimization
from ..dictionary.checkpoints import load_encoder
from ..run import cuda, lock
from ..training import save_torch
from . import batchtopk_sources as src
from . import batchtopk_study as study
from .site_sources import DATASETS, archive, freeze, hidden, require, verify_export

CONTROLS = ("raw", "sae", "tc", "oa")


FINAL = "cart-joint-final-v1"
OUTPUTS = ("joint_probs", "joint_logits")


def cells(plan, learned_only=False):
    if plan["protocol"] == FINAL:
        require(
            tuple(plan["datasets"]) == DATASETS
            and plan["inventory"] == {site: [*CONTROLS, *OUTPUTS] for site in ("x", "h1")}
            and len(plan["cart_seeds"]) == len(plan["dictionary_seeds"]) == 5,
            "Wrong final inventory",
        )
        return [
            (d, site, f, i)
            for d in DATASETS
            for site, methods in plan["inventory"].items()
            for f in methods
            if not learned_only or f in OUTPUTS
            for i in range(5)
        ]
    require(plan["protocol"] == "cart-joint-pre-vs-three-v1", "Unknown study")
    require(
        tuple(plan["datasets"]) == DATASETS
        and plan["weights"] == named_joint.WEIGHTS
        and plan["inventory"] == {site: [*CONTROLS, *heads] for site, heads in named_joint.WEIGHTS.items()},
        "Unexpected JOINT inventory",
    )
    return [
        (d, site, f, i)
        for d in DATASETS
        for site, families in plan["inventory"].items()
        for f in families
        if not learned_only or f not in CONTROLS
        for i in range(len(plan["cart_seeds"]))
    ]


def base(plan, d, site, f, i):
    return {
        "id": f"{d}-{site}-{f}-r{i}",
        "dataset": d,
        "site": site,
        "objective": f,
        "replication": i,
        "tree_seed": plan["cart_seeds"][i],
        "seed": None if f == "raw" else plan["dictionary_seeds"][i],
        "cohort": "main",
        "role": "baseline" if f == "raw" else "evaluation",
    }


def recipe(original, plan, site, f, seed, pilot=False):
    config = {
        k: v for k, v in original.items() if k not in ("alternate_every", "alternate_ridge", "alpha", "beta")
    }
    config.update(
        named_joint=plan["protocol"],
        site=site,
        family=f,
        seed=seed,
        weights=plan["weights"][site][f],
        normalization=plan["normalization"],
        scaled_unconstrained_init=False,
    )
    if pilot:
        config.update(
            steps=plan["pilot_steps"],
            min_steps=plan["pilot_steps"],
            eval_every=16,
            lr_warmup=2,
            sparsity_warmup=4,
        )
    return config


def audit(raw, plan, d):
    bundle = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    meta, v1 = src.completed_source(bundle / plan["reference"])
    require(
        v1 == Path(os.environ["MLP_RUNS"]) / plan["reference"]
        and meta["git_commit"] == plan["reference_code"],
        "Wrong v1 source",
    )
    src.verified_file(v1 / "config.yaml", plan["reference_config"])
    src.verified_file(v1 / "test-lock.json", plan["reference_lock"])
    reference = study.plan_for(v1)
    for k in (
        "depth_budgets",
        "leaf_budgets",
        "secondary_budgets",
        "secondary_depth_budgets",
        "secondary",
        "agreement_targets",
        "nmse_targets",
        "dictionary_seeds",
        "cart_seeds",
    ):
        require(plan[k] == reference[k], f"Changed {k}")
    old = archive(reference)
    original = {}
    for site, root in (("x", old), ("h1", v1)):
        study.check_lock(root, d)
        original[site] = study.source_for(root, d)
    xsrc, hsrc = original["x"], original["h1"]
    qmeta, q = src.completed_source(Path(xsrc["source_bundle"]))
    src.verified_file(q / "manifest.json", reference["quality_manifest_sha256"])
    src.verified_file(q / "config.yaml", reference["quality_sha256"])
    teacher = src.benchmark_identity(d, qmeta, q)
    require(teacher == xsrc["teacher"] == hsrc["teacher"], "Different teachers or splits")
    net, (fx, fy, sx, sy), _, quality = batch_quality.banks(q, d, "cpu")
    require(quality == hsrc["recipe"], "Different quality plan")
    chain = read_json(src.verified_file(v1 / "choices" / d / "joint.json", hsrc["chains"]["joint"]))["chain"]
    (schedule,) = chain
    require(
        schedule["fit_rows"] == len(fx)
        and schedule["width"] == quality[d]["width"]
        and schedule["k"] == 64
        and schedule["normalization"] in ("unit", "none"),
        "Unexpected schedule",
    )
    split_banks = {"x": {}, "h1": {}}
    for role, x, y, t in src.teacher_bank(d, teacher, "development"):
        h = hidden(net, torch.from_numpy(x), torch.from_numpy(y)).numpy()
        for site, u in (("x", x), ("h1", h)):
            # Archived float32 GEMM may differ by a few ulps across CPU types.
            bank = original[site]["banks"][role]
            obs, logits, labels = study.read_bank(bank)
            np.testing.assert_allclose(u, obs, atol=2e-5, rtol=2e-5)
            np.testing.assert_array_equal(logits, y)
            np.testing.assert_array_equal(labels, t)
            split_banks[site][role] = bank
    np.testing.assert_array_equal(fx, study.read_bank(split_banks["x"]["fit"])[0])
    np.testing.assert_array_equal(fy, study.read_bank(split_banks["x"]["fit"])[1])
    require(
        study.positive_variance(fy.numpy()) == xsrc["scaler"]["teacher"] == hsrc["scaler"]["teacher"],
        "Logit variance changed",
    )
    directory = study.dataset_dir(raw / "x", d)
    directory.mkdir(parents=True, exist_ok=True)
    if d == "mnist":
        path = src.verified_file(Path(teacher["root"]) / "mnist-select.npz", teacher["splits"]["select"])
        with np.load(path) as bank:
            np.testing.assert_array_equal(sx, bank["x"].astype(np.float32) / 255)
            split_banks["x"]["select"] = study.write_bank(
                directory, "select", sx.numpy(), sy.numpy(), bank["y"]
            )
    else:
        split_banks["x"]["select"] = split_banks["x"]["validation"]
    split_banks["h1"]["select"] = hsrc["banks"]["select"]
    for site, u in (("x", sx), ("h1", hidden(net, sx, sy))):
        features, y, _ = study.read_bank(split_banks[site]["select"])
        np.testing.assert_allclose(u, features, atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(sy, y)
    final = plan["protocol"] == FINAL
    if final:
        from .final_joint import historical, targets

        require(
            read_json(q / "choices" / d / "joint.json")["chain"] == chain,
            "Different original JOINT recipe",
        )
        require(
            schedule["family"] == "joint" and schedule["schema"] == 4 and schedule["gate"] == "batchtopk",
            "Wrong recipe",
        )
        hashes = {f: {} for f in OUTPUTS}
        probabilities = {}
        for role, logits in (("fit", fy), ("select", sy)):
            path = directory / f"{role}-probabilities.pt"
            expected = targets("joint_probs", logits)
            if not path.exists():
                save_torch(path, expected)
            stored = torch.load(path, map_location="cpu", weights_only=True)
            torch.testing.assert_close(stored, expected)
            probabilities[role] = {"path": str(path), "sha256": digest(path)}
            hashes["joint_probs"][role] = tensor_hash(stored)
            hashes["joint_logits"][role] = tensor_hash(logits)
    signed = {}
    for role, inputs in () if final else (("fit", fx), ("select", sx)):
        path = directory / f"{role}-pre.npy"
        pre = torch.cat([net.W1(chunk) for chunk in inputs.split(2048)]).detach().numpy()
        require(pre.min() < 0 < pre.max(), "Expected signed preactivations")
        if path.exists():
            np.testing.assert_array_equal(np.load(path), pre)
        else:
            study.atomic(path, lambda tmp, pre=pre: np.save(tmp.open("wb"), pre))
        signed[role] = {"path": str(path), "sha256": digest(path)}
    for site in plan["inventory"]:
        dest = study.dataset_dir(raw / site, d)
        dest.mkdir(parents=True, exist_ok=True)
        freeze(
            dest / "refinement.json",
            read_json(study.dataset_dir(v1, d) / "refinement.json"),
        )
        inputs = study.read_bank(split_banks[site]["fit"])[0]
        controls = []
        for e in original[site]["entries"]:
            f = e["objective"]
            if f not in CONTROLS:
                continue
            expected = base(plan, d, site, f, e["replication"])
            require(
                all(e[k] == v for k, v in expected.items() if k not in ("id", "site")),
                "Control seed mismatch",
            )
            if f != "raw":
                prov = e["checkpoint_provenance"]
                require(
                    all(prov[k] == v for k, v in teacher["provenance"].items())
                    and prov.get("site", "x") == site
                    and e["settings"]["family"] == f
                    and e["k"] == 64,
                    "Foreign control",
                )
                verify_export(e, inputs, quality["targets"])
            controls.append(e | expected | {"original_id": e["id"], "source_identity": study.identity(e)})
        require(len({e["id"] for e in controls}) == 20, "Incomplete controls")
        info = {
            "dataset": d,
            "site": site,
            "teacher": teacher,
            "banks": split_banks[site],
            "controls": controls,
            "schedule": schedule,
            "targets": quality["targets"],
            "scaler": xsrc["scaler"],
            "fit_mean": xsrc["fit_mean"],
            "reference_lock": plan["reference_lock"],
            "config": digest(raw / "config.yaml"),
        }
        if final:
            info.update(output_hashes=hashes, recipe=quality, probabilities=probabilities)
            info["logits"] = historical(original[site], info, plan, inputs, v1, q)
        elif site == "x":
            info["signed"] = signed
        if site == "h1":
            path = src.verified_file(study.dataset_dir(v1, d) / "prefix.pt", hsrc["prefix_sha256"])
            torch.testing.assert_close(
                torch.load(path, weights_only=False, map_location="cpu").state_dict(),
                net.W1.state_dict(),
                rtol=0,
                atol=0,
            )
            info.update(prefix=str(path), prefix_sha256=digest(path))
        freeze(dest / "development.json", info)
    print("Verified", d, teacher["teacher_sha256"], len(fx), len(sx), flush=True)


def tensor_hash(t):
    return src.fingerprint(t.detach().cpu().numpy())


def initial(u, targets, s):
    torch.manual_seed(s["seed"])
    encoder = named_joint.NamedJoint(u, targets, s).encoder
    return study.identity({k: tensor_hash(t) for k, t in encoder.state_dict().items()})


def train(raw, plan, cell, pilot=False):
    d, site, f, _i = cell
    label = base(plan, *cell)
    folder = raw / "fits" / d / ("pilot" if pilot else "evaluation") / label["id"]
    folder.mkdir(parents=True, exist_ok=True)
    dev = study.dataset_dir(raw / site, d) / "development.json"
    info = read_json(dev)
    s = recipe(info["schedule"], plan, site, f, label["seed"], pilot)
    device = cuda()
    net = src.frozen_teacher(d, info["teacher"])
    xbanks = read_json(study.dataset_dir(raw / "x", d) / "development.json")["banks"]
    data = []
    hashes = {}
    for role in ("fit", "select"):
        x, y, _ = study.read_bank(xbanks[role])
        u, targets = named_joint.banks(net, torch.from_numpy(x.copy()), torch.from_numpy(y.copy()), site, f)
        if site == "h1":
            stored, _, _ = study.read_bank(info["banks"][role])
            np.testing.assert_allclose(u, stored, atol=2e-5, rtol=2e-5)
            u = targets["h1"] = torch.from_numpy(stored.copy())
        else:
            signed = info["signed"][role]
            pre = torch.from_numpy(np.load(src.verified_file(signed["path"], signed["sha256"])))
            torch.testing.assert_close(targets["pre"], pre, rtol=2e-5, atol=2e-5)
            targets["pre"] = pre
            if "post" in targets:
                targets["post"] = pre.relu()
        hashes[role] = {k: tensor_hash(t) for k, t in targets.items()}
        data.extend((u.to(device), {k: t.to(device) for k, t in targets.items()}))
    fx, fy, sx, _sy = data
    init = initial(fx, fy, s)
    if site == "x" and f == "joint_three":
        pre = recipe(info["schedule"], plan, site, "joint_pre", label["seed"], pilot)
        require(
            init == initial(fx, {k: fy[k] for k in pre["weights"]}, pre),
            "Unmatched initialization",
        )
    prov = info["teacher"]["provenance"] | {
        "site": site,
        "targets_by_head": hashes,
        "initial_encoder": init,
        "git_commit": read_json(raw / "manifest.json")["git_commit"],
        "development": digest(dev),
        "pilot": pilot,
    }
    path = folder / "state.pt"
    export = folder / "encoder.pt"
    with lock(folder / ".lock"):
        if (folder / "metrics.json").exists():
            row = read_json(folder / "metrics.json")
            require(
                row["settings"] == s and row["checkpoint_provenance"] == prov,
                "Changed training identity",
            )
            src.checked_encoder(row)
            return row
        model, history, index, _ = optimization.fit(s, prov, info["targets"], net, *data, path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["finished"] and state["step"] == s["steps"], "Incomplete optimization")
        torch.testing.assert_close(model.norm_squared(), torch.ones_like(model.age, dtype=fx.dtype))
        save_torch(export, model.encoder.export())
        restored = load_encoder(export, device=device)
        torch.testing.assert_close(restored(sx[:64]), model.encoder(sx[:64]), rtol=0, atol=0)
        selected = history[index]
        val = selected["select"]
        flags = []
        if not selected["stable"]:
            flags.append("unconverged")
        if state["selection"]["feasible"] is None:
            flags.append("activity_fallback")
        if selected["dead"] / s["width"] > info["targets"]["dead_fraction"]:
            flags.append("dead_features")
        row = label | {
            "settings": s,
            "width": s["width"],
            "k": s["k"],
            "checkpoint": str(path),
            "encoder": str(export),
            "checkpoint_sha256": digest(path),
            "encoder_sha256": digest(export),
            "checkpoint_provenance": prov,
            "selected_index": index,
            "selected_step": selected["step"],
            "cutoff": float(model.encoder.cutoff),
            "lineage": [],
            "gpu": torch.cuda.get_device_name(),
            "job": os.environ["SLURM_JOB_ID"],
            "sampler_sha256": tensor_hash(state["sampler"]),
            "variance": dict(zip(model.weights, model.variance.tolist())),
            "quality": {
                "select": val,
                "fit": model.evaluate_named(fx, fy, s["batch"]),
                "stable": selected["stable"],
                "calibration": selected["calibration"],
                "dead": selected["dead"],
                "flags": flags,
                "selection": state["selection"]["reason"],
            },
        }
        src.checked_encoder(row)
        save_json(folder / "metrics.json", row)
        return row
