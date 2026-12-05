"""Registered CART study stages. Only the test stage opens TEST."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import torch
import yaml

from ..artifacts import atomic, digest, read_json, save_json
from ..dictionary.checkpoints import load_encoder
from ..dictionary.diagnostics import probe, readiness, relevant, utilization
from ..dictionary.optimization import fit as train_dictionary
from ..dictionary_v3.campaign import context as dictionary_context
from ..run import config_for, cuda, load_teacher, lock, split
from ..training import save_torch
from .core import fidelity, fit, grids, leaf_paths, measure, refine

PROVENANCE = ("teacher_hash", "target_hash", "split_hashes", "config_hash", "git_commit")


def inventory(source_run, raw, plan):
    provenance, dictionary_plan, _, _ = dictionary_context(source_run)
    entries, groups = [], {}
    for folder in (source_run / "candidates", source_run / "smoke"):
        for path in sorted(folder.glob("*/*/metrics.json")):
            row = read_json(path)
            settings = row["settings"]
            name = row["name"]
            encoder, state = path.with_name("encoder.pt"), path.with_name("state.pt")
            if not encoder.is_file() or not state.is_file():
                raise ValueError(f"Incomplete registered artifact {path}")
            primary = row["stage"] not in ("calibration", "smoke")
            config = {"stage": row["stage"], **{k: v for k, v in settings.items() if k != "seed"}}
            identity = json.dumps(config, sort_keys=True)
            group = hashlib.sha256(identity.encode()).hexdigest()[:16]
            if primary:
                keys = groups.setdefault(group, {})
                if settings["seed"] in keys:
                    raise ValueError(f"Duplicate dictionary replication {path}")
                keys[settings["seed"]] = settings
            entries.append(dict(id=f'{settings["family"]}--{name}', group=group,
                                primary=primary, stage=row["stage"], settings=settings,
                                encoder=str(encoder), checkpoint=str(state), metrics=str(path),
                                encoder_hash=digest(encoder), checkpoint_hash=digest(state)))
    for group, settings_by_seed in sorted(groups.items()):
        existing = next(e for e in entries if e["primary"] and e["group"] == group)
        base = next(iter(settings_by_seed.values()))
        for seed in plan["dictionary_seeds"]:
            if seed not in settings_by_seed:
                identifier = f"{group}--{seed}"
                folder = raw / "seeds" / identifier
                entries.append(dict(id=identifier, group=group, primary=True, stage=existing["stage"],
                                    settings=base | {"seed": seed}, encoder=str(folder / "encoder.pt"),
                                    checkpoint=str(folder / "state.pt"), metrics=str(folder / "metrics.json"),
                                    encoder_hash=None, checkpoint_hash=None))
    entries.insert(0, dict(id="raw", group="raw", primary=True, stage="raw", settings=None,
                           encoder=None, checkpoint=None, metrics=None))
    return entries, provenance, dictionary_plan


def context(raw):
    manifest = read_json(raw / "manifest.json")
    for name in ("config.yaml", "inventory.json"):
        if digest(raw / name) != manifest["hashes"][name]:
            raise ValueError(f"Registered {name} changed")
    return manifest, yaml.safe_load((raw / "config.yaml").read_text()), read_json(raw / "inventory.json")


def new_seed(raw, manifest, entry):
    directory = Path(entry["encoder"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    with lock(directory / ".lock"):
        if (directory / "certificate.json").exists():
            return
        provenance, dictionary_plan, source, data = dictionary_context(Path(manifest["dictionary_run"]))
        identity = {key: provenance[key] for key in PROVENANCE}
        if identity != manifest["dictionary_identity"]:
            raise ValueError("v3 provenance changed")
        device = cuda()
        teacher = load_teacher(source, config_for(source), device)
        cache = torch.load(source / "targets.pt", map_location="cpu", weights_only=True)
        fx, sx = [torch.from_numpy(split(source, data, label)[0]).to(device) for label in ("fit", "select")]
        fy, sy = [cache[label].to(device) for label in ("fit", "select")]
        settings = entry["settings"]
        targets = dictionary_plan["targets"]
        path = directory / "state.pt"
        review = min(settings["steps"], settings["review_steps"])
        continued = path.exists() and torch.load(path, map_location="cpu", weights_only=True)["step"] > review
        args = (settings, identity, targets, teacher, fx, fy, sx, sy, path)
        model, history, best, ever = train_dictionary(*args, stop=None if continued else review)
        extended = continued
        if not continued and review < settings["steps"] and history[-1]["step"] == review:
            before, last = history[-4], history[-1]
            improving = (last["select"]["main"] < .98 * before["select"]["main"] or
                         abs(last["select"]["l0"] - settings["k"]) <
                         .9 * abs(before["select"]["l0"] - settings["k"]))
            gap = max(last["select"][k] - last["fit"][k] for k in relevant(settings["family"]))
            if improving and gap <= targets["max_gap"] and not last["stable"]:
                model, history, best, ever = train_dictionary(*args)
                extended = True
        diag = utilization(model, fx, fy, sx, sy, teacher, settings["batch"], ever)
        details = probe(model, fx, fy, sx, sy, settings["batch"])
        save_torch(directory / "encoder.pt", model.encoder.export())
        save_json(directory / "metrics.json", dict(
            stage=entry["stage"], settings=settings, **diag, probe=details,
            converged=history[best]["stable"], selected_step=history[best]["step"],
            last_step=history[-1]["step"], history=history, extended_after_review=extended,
            readiness=readiness(settings["family"], diag, history[best]["stable"],
                                settings["k"], targets, settings.get("dense", False)),
            gpu=torch.cuda.get_device_name(), slurm_job=os.environ["SLURM_JOB_ID"],
        ))
        save_json(directory / "certificate.json", {
            key: digest(directory / filename) for key, filename in
            (("encoder_hash", "encoder.pt"), ("checkpoint_hash", "state.pt"))
        })


def encoder_for(entry, manifest):
    if entry["encoder"] is None:
        return None
    encoder_path, checkpoint = Path(entry["encoder"]), Path(entry["checkpoint"])
    hashes = entry if entry["encoder_hash"] else read_json(encoder_path.with_name("certificate.json"))
    if digest(encoder_path) != hashes["encoder_hash"] or digest(checkpoint) != hashes["checkpoint_hash"]:
        raise ValueError(f'Dictionary hash mismatch: {entry["id"]}')
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if (identity["version"] != 3 or identity["provenance"] != manifest["dictionary_identity"]
            or identity["settings"] != entry["settings"]
            or identity["targets"] != manifest["dictionary_targets"]):
        raise ValueError("Dictionary identity mismatch")
    encoder = load_encoder(encoder_path)
    expected = {k.removeprefix("encoder."): v for k, v in saved["best"].items()
                if k.startswith("encoder.")}
    for name, parameter in encoder.state_dict().items():
        torch.testing.assert_close(expected.pop(name), parameter, rtol=0, atol=0)
    settings = entry["settings"]
    if expected or encoder.mechanism != settings["gate"] or encoder.k != settings["k"] or encoder.bandwidth != saved["bandwidth"]:
        raise ValueError("Encoder settings mismatch")
    return encoder


def banks(raw, manifest, entry, directory, final=False):
    source = Path(manifest["source"])
    if final:
        seal = read_json(raw / "test-lock.json")
        if seal["inventory_hash"] != digest(raw / "inventory.json"):
            raise ValueError("Inventory differs from lock")
        if seal["config_hash"] != digest(raw / "config.yaml"):
            raise ValueError("Configuration differs from lock")
        names = ("test",)
        teacher = load_teacher(source, config_for(source), torch.device("cpu"))
    else:
        names = ("fit", "select")
        if digest(source / "targets.pt") != manifest["dictionary_identity"]["target_hash"]:
            raise ValueError("Development logits changed")
        logits = torch.load(source / "targets.pt", map_location="cpu", weights_only=True)
    encoder = encoder_for(entry, manifest)
    output = {}
    with torch.inference_mode():
        for name in names:
            x, labels = split(source, {"hashes": manifest["split_hashes"]}, name)
            y = (torch.cat([teacher(torch.from_numpy(t)) for t in np.array_split(x, max(1, len(x)//2048))])
                 if final else logits[name]).numpy()
            if encoder is None:
                z = np.asarray(x, order="F")
            else:
                path = directory / f"{name}.npy"
                if not path.exists():
                    def write(target):
                        cache = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32,
                                                         shape=(len(x), encoder.affine.out_features),
                                                         fortran_order=True)
                        for start in range(0, len(x), 2048):
                            cache[start:start + 2048] = encoder(torch.from_numpy(x[start:start + 2048])).numpy()
                        cache.flush()
                    atomic(path, write)
                z = np.load(path, mmap_mode="r")
            output[name] = z, y, labels
    dim = x.shape[1]
    selective = encoder is not None and (encoder.mechanism != "topk" or encoder.k == z.shape[1])
    return output, dict(input=dim, full_macs=dim * z.shape[1] if encoder is not None else 0,
                        selective=selective)


def fit_candidate(raw, manifest, plan, entry, phase):
    directory = raw / "trees" / entry["id"]
    directory.mkdir(parents=True, exist_ok=True)
    with lock(directory / ".lock"):
        finish = directory / f"{phase}-done.json"
        if finish.exists():
            return
        data, macs = banks(raw, manifest, entry, directory)
        x, logits, _ = data["fit"]
        variance = float(logits.var(0, dtype=np.float64).mean())
        macs["mean"] = logits.astype(np.float64).mean(axis=0)
        base = list(grids(plan, len(x), entry["primary"]))
        if phase == "primary":
            tasks = [t for t in base if t[0] != "secondary"]
        else:
            tasks = [("refined", k, {"max_leaf_nodes": k}) for k in read_json(raw / "refinement.json")
                     if k < len(x)]
            tasks += [t for t in base if t[0] == "secondary"]

        def one(item):
            study, budget, settings = item
            key = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:16]
            metrics_path = directory / f"{key}.json"
            if metrics_path.exists():
                return
            start = time.monotonic()
            model = fit(x, logits, settings, plan["tree_seed"], variance) if study != "constant" else None
            tree_path = directory / f"{key}.joblib"
            paths = leaf_paths(model) if model is not None else None
            features = paths[2] if paths else 0
            nodes = int(model.tree_.node_count) if model else 1
            row = dict(key=key, study=study, budget=budget, settings=settings,
                       tree_parameters=model.get_params() if model else None,
                       nodes=nodes, leaves=int(model.get_n_leaves()) if model else 1,
                       depth=int(model.get_depth()) if model else 0, features=features,
                       internal=nodes - (int(model.get_n_leaves()) if model else 1),
                       full_macs=macs["full_macs"],
                       static_macs=macs["input"] * features if macs["selective"] else None)
            if study == "depth" and budget is not None:
                assert row["depth"] <= budget and nodes <= 2**(budget + 1) - 1
            if model is not None:
                atomic(tree_path, lambda tmp: joblib.dump(model, tmp, compress=1))
                np.testing.assert_array_equal(joblib.load(tree_path).predict(x[:16]), model.predict(x[:16]))
                row["tree_sha256"] = digest(tree_path)
            row.update({name: measure(model, *bank, variance, macs, paths) for name, bank in data.items()})
            row["seconds"] = time.monotonic() - start
            row["job_id"] = os.environ.get("SLURM_JOB_ID")
            save_json(metrics_path, row)

        with ThreadPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
            list(pool.map(one, tasks))
        save_json(finish, {"fits": len(tasks), "job": os.environ.get("SLURM_JOB_ID")})


def fit_rows(raw, entry):
    path = raw / "trees" / entry["id"]
    return [read_json(p) for p in sorted(path.glob("*.json")) if not p.name.endswith("-done.json")]


def freeze(raw, manifest, plan, entries, final):
    rows = {}
    for entry in entries:
        path = raw / "trees" / entry["id"]
        if not (path / ("extra-done.json" if final else "primary-done.json")).exists():
            raise ValueError(f'Missing development fits for {entry["id"]}')
        rows[entry["id"]] = fit_rows(raw, entry)
    if not final:
        save_json(raw / "refinement.json", refine(rows.values(), plan))
        return
    digest_rows = {}
    for identifier, fits in rows.items():
        folder = raw / "trees" / identifier
        digest_rows[identifier] = {r["key"]: digest(folder / f'{r["key"]}.json') for r in fits}
    from .report import select_comparisons
    save_json(raw / "test-lock.json", dict(inventory_hash=manifest["hashes"]["inventory.json"],
              config_hash=manifest["hashes"]["config.yaml"], fits=digest_rows,
              refinement=read_json(raw / "refinement.json"),
              choices=select_comparisons(entries, rows)))


def test_candidate(raw, manifest, entry):
    directory = raw / "trees" / entry["id"]
    with lock(directory / ".lock"):
        output = directory / "test-done.json"
        if output.exists():
            return
        seal = read_json(raw / "test-lock.json")
        for key, fingerprint in seal["fits"][entry["id"]].items():
            if digest(directory / f"{key}.json") != fingerprint:
                raise ValueError("Locked fit changed")
        data, macs = banks(raw, manifest, entry, directory, final=True)
        source = Path(manifest["source"])
        if digest(source / "targets.pt") != manifest["dictionary_identity"]["target_hash"]:
            raise ValueError("Frozen development logits changed")
        fit_logits = torch.load(source / "targets.pt", map_location="cpu", weights_only=True)["fit"].numpy()
        macs["mean"] = fit_logits.astype(np.float64).mean(axis=0)
        variance = float(fit_logits.var(0, dtype=np.float64).mean())
        test = data["test"]
        measurements = {}
        for key in seal["fits"][entry["id"]]:
            tree_path = directory / f"{key}.joblib"
            registered = read_json(directory / f"{key}.json")
            if registered["study"] == "constant":
                model = None
            else:
                if not tree_path.exists() or digest(tree_path) != registered["tree_sha256"]:
                    raise ValueError(f"Missing or changed fitted tree {tree_path}")
                model = joblib.load(tree_path)
            measurements[key] = measure(model, *test, variance, macs, leaf_paths(model) if model else None)
        save_json(output, dict(trees=measurements, teacher=fidelity(test[1], test[1], test[2], variance)))


def smoke(raw, manifest, plan, entries):
    limited = plan | dict(leaf_budgets=[4, 128, 1024, 8192], depth_budgets=[1, 8, 20])
    elapsed = {}
    start = time.monotonic()
    for width in (128, 256, 512):
        entry = next(e for e in entries if e.get("encoder_hash") and e["settings"]["width"] == width
                     and e["stage"] in ("anchor", "dense"))
        fit_candidate(raw / "smoke", manifest, limited, entry, "primary")
        elapsed[entry["id"]] = time.monotonic() - start
    save_json(raw / "smoke-done.json", dict(seconds=time.monotonic()-start, elapsed=elapsed))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "seed", "primary", "refine", "extra", "lock", "test", "report"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--indices-file", type=Path)
    args = parser.parse_args()
    raw, stage = args.raw, args.stage
    manifest, plan, entries = context(raw)
    if stage == "smoke":
        smoke(raw, manifest, plan, entries)
    elif stage in ("refine", "lock"):
        freeze(raw, manifest, plan, entries, stage == "lock")
    elif stage in ("seed", "primary", "extra", "test"):
        indices = read_json(args.indices_file)[args.index] if args.indices_file else [args.index]
        if stage == "seed":
            entries = [e for e in entries if e.get("encoder") and not e["encoder_hash"]]
        for i in indices:
            if stage == "seed":
                new_seed(raw, manifest, entries[i])
            elif stage == "test":
                test_candidate(raw, manifest, entries[i])
            else:
                fit_candidate(raw, manifest, plan, entries[i], stage)
    else:
        from .report import report
        report(raw, manifest, plan, entries)


if __name__ == "__main__":
    main()
