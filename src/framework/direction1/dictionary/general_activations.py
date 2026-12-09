"""Identity-keyed aligned activation caches for frozen affine-ReLU-affine teachers."""

import hashlib
import json
import os
from pathlib import Path

import torch

from ..artifacts import digest, read_json, save_json
from ..run import lock
from ..training import cpu_state, predictions, save_torch
from .mnist import development_split
from .prepost import banks


DEFINITIONS = {
    "input": "frozen preprocessed x",
    "hidden_post_relu": "teacher.hidden(x)[1] = ReLU(W1(x))",
    "output": "teacher.W2(teacher.hidden(x)[1]) in original units",
}


@torch.no_grad()
def collect(teacher, x, sites):
    _, hidden = teacher.hidden(x)
    activations = dict(input=x, hidden_post_relu=hidden, output=teacher.W2(hidden))
    return {site: activations[site] for site in sites}


def cached_split(folder, identity, teacher, x, y, labels, ids, sites):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = folder / key
    folder.mkdir(parents=True, exist_ok=True)
    path, metadata = folder / "activations.pt", folder / "identity.json"
    with lock(folder / ".lock"):
        if metadata.exists():
            if read_json(metadata) != dict(identity=identity, sha256=digest(path)):
                raise ValueError("Activation cache fingerprint mismatch")
        else:
            chunks = [collect(teacher, chunk, sites) for chunk in x.split(4096)]
            payload = dict(ids=ids.cpu(), labels=labels.cpu(),
                           activations={site: torch.cat([chunk[site] for chunk in chunks]).cpu() for site in sites})
            save_torch(path, payload)
            save_json(metadata, dict(identity=identity, sha256=digest(path)))
        payload = torch.load(path, weights_only=True, map_location=x.device)
    torch.testing.assert_close(payload["ids"], ids.to(x.device), rtol=0, atol=0)
    torch.testing.assert_close(payload["labels"], labels, rtol=0, atol=0)
    if tuple(payload["activations"]) != tuple(sites) or any(len(a) != len(x) for a in payload["activations"].values()):
        raise ValueError("Cached site schema or row count changed")
    check = torch.linspace(0, len(x)-1, min(64, len(x)), device=x.device).long()
    fresh = collect(teacher, x[check], sites)
    for site, activations in payload["activations"].items():
        torch.testing.assert_close(activations[check], fresh[site], atol=2e-4, rtol=2e-4)
    if "output" in sites:
        torch.testing.assert_close(payload["activations"]["output"][check], y[check], atol=2e-4, rtol=2e-4)
    return payload, read_json(metadata) | {"path": str(path)}


def load_banks(raw, plan, dataset, device):
    root = Path(os.environ["MLP_RUNS"])
    teacher, bank, labels, identity = banks(root, plan, dataset, device)
    sites = plan["sites"]
    if not sites or len(set(sites)) != len(sites) or set(sites) - DEFINITIONS.keys():
        raise ValueError("Select unique supported observation sites")
    identity["sites"] = {site: DEFINITIONS[site] for site in sites}
    identity["site_order"] = sites
    identity["row_ids"] = "official MNIST training indices" if dataset == "mnist" else "row indices within hashed split"
    payloads = {}
    caches = {}
    for name, x, y, target in zip(("fit", "select"), bank[::2], bank[1::2], labels):
        ids = (torch.from_numpy(development_split(Path(identity["source"]), name)[2]).long()
               if dataset == "mnist" else torch.arange(len(x)))
        payloads[name], caches[name] = cached_split(
            raw / "activation-cache" / dataset, identity | {"split": name, "collector": 1},
            teacher, x, y, target, ids, sites)
    identity["caches"] = caches
    state = cpu_state(teacher)

    def verify():
        torch.testing.assert_close(cpu_state(teacher), state, rtol=0, atol=0)
        if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
            raise RuntimeError("Frozen teacher state changed")
        for x, y in zip(bank[::2], bank[1::2]):
            torch.testing.assert_close(predictions(teacher, x), y, rtol=0, atol=0)

    return payloads, identity, verify
