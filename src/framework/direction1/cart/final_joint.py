"""Final output targets for the original schema-4 two-head JOINT trainer."""

from pathlib import Path

import torch
from torch import nn

from ..artifacts import digest, read_json
from ..dictionary import batch_quality
from ..run import cuda
from . import batchtopk_sources as src
from . import batchtopk_study as study
from .joint_sources import FINAL, OUTPUTS, base, tensor_hash
from .site_sources import freeze, require, verify_export


def targets(method, logits):
    require(method in OUTPUTS, "Unknown output target")
    logits = logits.detach()
    return logits.softmax(-1) if method == "joint_probs" else logits


def preservation(net, site, method):
    require(site in ("x", "h1") and method in OUTPUTS, "Invalid preservation target")
    net.eval().requires_grad_(False)
    suffix = net if site == "x" else net.W2
    return nn.Sequential(suffix, nn.Softmax(dim=-1)).eval() if method == "joint_probs" else suffix


def binding(info, method):
    return {
        "protocol": FINAL,
        "site": info["site"],
        "method": method,
        "output_hashes": info["output_hashes"][method],
    }


def historical(source, info, plan, inputs, v1, quality):
    d, site = info["dataset"], info["site"]
    origin = v1 if site == "h1" else quality
    if site == "x" and d == "mnist":
        origin = Path(read_json(quality / "manifest.json")["reused_run"]["path"])
    commit = read_json(origin / "manifest.json")["git_commit"]
    records = {}
    for e in source["entries"]:
        if e["objective"] != "joint":
            continue
        i = e["replication"]
        label = base(plan, d, site, "joint_logits", i)
        settings = info["schedule"] | {"seed": label["seed"]}
        prov = e["checkpoint_provenance"]
        require(
            e["settings"] == settings
            and e["seed"] == label["seed"]
            and e["tree_seed"] == label["tree_seed"]
            and prov.get("site", "x") == site
            and info["teacher"]["provenance"].items() <= prov.items()
            and prov["git_commit"] == commit == e["source_revision"]
            and Path(e["checkpoint"]).is_relative_to(origin)
            and e["lineage"]
            == [
                {
                    "settings": settings,
                    "checkpoint": e["checkpoint"],
                    "sha256": e["checkpoint_sha256"],
                }
            ]
            and "parent" not in prov,
            "Unexpected historical JOINT identity",
        )
        if site == "h1":
            require(
                prov["chain_sha256"] == study.identity([info["schedule"]])
                and prov["audit_sha256"] == digest(study.dataset_dir(v1, d) / "audit.json"),
                "Changed h1 source",
            )
        if any(not Path(e[k]).exists() for k in ("checkpoint", "encoder", "metrics_path")):
            continue
        verify_export(e, inputs, info["targets"])
        row = read_json(e["metrics_path"])
        require(
            row["provenance"] == prov
            and row["settings"] == settings
            and row["selected"]["step"] == e["selected_step"],
            "Incorrect historical selection",
        )
        require(label["id"] not in records, "Repeated historical seed")
        records[label["id"]] = (
            e
            | label
            | {
                "original_id": e["id"],
                "source_identity": study.identity(e),
                "target": binding(info, "joint_logits"),
            }
        )
    return records


def train(raw, plan, cell, pilot=False):
    d, site, method, _ = cell
    label = base(plan, *cell)
    dev = study.dataset_dir(raw / site, d) / "development.json"
    info = read_json(dev)
    require(info["config"] == digest(raw / "config.yaml"), "Changed training plan")
    if not pilot and label["id"] in info["logits"]:
        return
    device = cuda()
    suffix = preservation(src.frozen_teacher(d, info["teacher"]), site, method).to(device)
    data = []
    for role in ("fit", "select"):
        u, y, _ = study.read_bank(info["banks"][role])
        if method == "joint_probs":
            record = info["probabilities"][role]
            target = torch.load(
                src.verified_file(record["path"], record["sha256"]), map_location="cpu", weights_only=True
            )
        else:
            target = targets(method, torch.from_numpy(y.copy()))
        require(
            tensor_hash(target) == info["output_hashes"][method][role],
            "Changed output bank",
        )
        data.extend((torch.from_numpy(u.copy()).to(device), target.to(device)))
    prov = (
        info["teacher"]["provenance"]
        | binding(info, method)
        | {
            "development": digest(dev),
            "pilot": pilot,
            "git_commit": read_json(raw / "manifest.json")["git_commit"],
        }
    )
    s = info["schedule"] | {"seed": label["seed"]}
    if pilot:
        s.update(
            steps=plan["pilot_steps"],
            min_steps=plan["pilot_steps"],
            lr_warmup=2,
            sparsity_warmup=4,
            eval_every=16,
        )
        if s.get("alternate_every"):
            s["alternate_every"] = 32
    row = batch_quality.run_fit(
        raw,
        d,
        "smoke" if pilot else "evaluation",
        label["id"],
        (suffix, tuple(data), prov, info["recipe"]),
        s,
    )
    require(row is not None and row["select"]["l0"] > 0, "Failed or collapsed JOINT")
    freeze(
        Path(row["encoder"]).with_suffix(".identity.json"),
        binding(info, method)
        | {
            "encoder": digest(row["encoder"]),
            "checkpoint": digest(row["checkpoint"]),
            "development": digest(dev),
        },
    )
    return row


def entry(raw, info, label, dev):
    method = label["objective"]
    if label["id"] in info["logits"]:
        require(method == "joint_logits", "Wrong reuse target")
        return info["logits"][label["id"]]
    path = raw / "fits" / label["dataset"] / "evaluation" / label["id"] / "metrics.json"
    row = read_json(path)
    target = binding(info, method)
    prov = (
        info["teacher"]["provenance"]
        | target
        | {
            "development": digest(dev),
            "pilot": False,
            "git_commit": read_json(raw / "manifest.json")["git_commit"],
        }
    )
    s = info["schedule"] | {"seed": label["seed"]}
    require(
        row["settings"] == s
        and row["provenance"] == prov
        and Path(row["checkpoint"]) == path.with_name("state.pt")
        and Path(row["encoder"]) == path.with_name("encoder.pt"),
        "Foreign training record",
    )
    state = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    require(
        read_json(path.with_name("encoder.identity.json"))
        == target
        | {
            "encoder": digest(row["encoder"]),
            "checkpoint": digest(row["checkpoint"]),
            "development": digest(dev),
        },
        "Wrong export binding",
    )
    idx = state["best_index"]
    require(row["selected"] == state["history"][idx], "Wrong selected checkpoint")
    val = row["select"]
    return label | {
        "settings": s,
        "target": target,
        "width": s["width"],
        "k": s["k"],
        "checkpoint": row["checkpoint"],
        "checkpoint_provenance": prov,
        "checkpoint_sha256": digest(row["checkpoint"]),
        "encoder": row["encoder"],
        "encoder_sha256": digest(row["encoder"]),
        "metrics_path": str(path),
        "metrics_sha256": digest(path),
        "lineage": [],
        "selected_index": idx,
        "selected_step": row["selected"]["step"],
        "cutoff": float(state["best"]["encoder.cutoff"]),
        "quality": {
            "l0": val["l0"],
            "input_nmse": val["lx"],
            "direct_nmse": val["ly"],
            "preservation_nmse": val["oa"],
            "train_dead": row["training"]["dead"],
            "flags": row["flags"],
            "stable": row["selected"]["stable"],
        },
    }


def execute(raw, plan, jobs, stage, i):
    if stage == "pilot":
        records = {}
        for cell in jobs:
            if cell[-1] == 0:
                row = train(raw, plan, cell, True)
                records[row["label"]] = {
                    "l0": row["select"]["l0"],
                    "loss": row["select"]["main"],
                    "job": row["job"],
                    "gpu": row["gpu"],
                }
        freeze(raw / "pilots.json", records)
    else:
        require(len(read_json(raw / "pilots.json")) == 8, "Missing pilots")
        for cell in jobs[i::2]:
            train(raw, plan, cell)
