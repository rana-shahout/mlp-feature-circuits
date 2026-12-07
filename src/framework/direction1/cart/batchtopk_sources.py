"""Explicit corrected-cohort provenance and full frozen regression banks."""

import gzip
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.framework.absolute_value.core import generate, teacher as absolute_teacher
from src.framework.absolute_value.run import load_data
from src.framework.direction1.artifacts import digest, read_json
from src.framework.direction1.dictionary.checkpoints import load_encoder
from src.framework.direction1.run import config_for, load_teacher, split
from src.framework.direction1.training import predictions
from src.models import OriginalMLP

FAMILIES = ("sae", "tc", "oa", "joint")
DATASETS = ("dnf", "mnist", "absolute-value")


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def verified_file(path, checksum):
    path = Path(path)
    if digest(path) != checksum:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return path


def completed_source(bundle):
    meta = read_json(bundle / "metadata.json")
    if meta["status"] != "completed":
        raise ValueError(f"Dictionary source has not completed: {bundle}")
    raw = Path(meta["raw"])
    if digest(raw / "config.yaml") != meta["config_sha256"]:
        raise ValueError("Source frozen config changed")
    return meta, raw


def benchmark_identity(dataset, source_meta, source_raw):
    if dataset == "absolute-value":
        record = read_json(source_raw / "teacher-256.json")
        data_root = source_raw / "s-0.9"
        data = read_json(data_root / "manifest.json")
        data_hash = digest(data_root / "manifest.json")
        if (not source_meta.get("direction1_quality") or record["width"] != 256 or data["sparsity"] != .9
                or not record["nmse"] < .001 or data_hash != record["provenance"]["manifest_sha256"]):
            raise ValueError("Expected the corrected standard absolute-value teacher")
        return dict(root=str(data_root), teacher_path=record["checkpoint"], teacher_sha256=record["sha256"],
                    splits={k: data["sha256"][f"{k}-standard.pt"] for k in ("fit", "select")},
                    reserved_test=data["splits"]["test"], preprocessing="standard signed float32",
                    validation="select", architecture=[64, 256, 64],
                    provenance=dict(teacher_sha256=record["sha256"], dataset_sha256=data_hash))

    source_manifest = read_json(source_raw / "manifest.json")
    if source_manifest["git_commit"] != source_meta["git_commit"]:
        raise ValueError("BatchTopK manifest revision differs")
    root = Path(source_manifest["sources"][dataset])
    identity = source_manifest["identities"][dataset]
    if dataset == "mnist":
        info = read_json(root / "mnist-teacher.json")
        data = read_json(root / "mnist-data.json")
        if (info["status"] != "ready" or info["architecture"] != [784, 256, 10]
                or identity != dict(teacher=info["teacher_hash"], targets=info["target_hash"],
                                    splits=info["identity"]["data"]) or data["hashes"] != identity["splits"]):
            raise ValueError("MNIST teacher or split identity differs")
        splits = data["hashes"] | {"test": {k: v for k, v in data["source_files"].items() if k.startswith("t10k-")}}
        return dict(root=str(root), teacher_path=str(root / "mnist-teacher.pt"), teacher_sha256=identity["teacher"],
                    target_path=str(root / "mnist-targets.pt"), target_sha256=identity["targets"], splits=splits,
                    preprocessing=data["preprocessing"], validation="tree-validation-reserved",
                    architecture=info["architecture"], provenance=identity)
    info = read_json(root / "teacher.json")
    data = read_json(root / "data.json")
    if (info["status"] != "ready" or info["checkpoint_hash"] != identity["teacher"]
            or info["target_hash"] != identity["targets"]
            or any(data["hashes"][k] != v or info["data_hashes"][k] != v for k, v in identity["splits"].items())):
        raise ValueError("DNF teacher or split identity differs")
    return dict(root=str(root), teacher_path=str(root / "teacher.pt"), teacher_sha256=identity["teacher"],
                target_path=str(root / "targets.pt"), target_sha256=identity["targets"], splits=data["hashes"],
                preprocessing="binary inputs cast to float32", validation="select",
                architecture=[64, 256, 2], provenance=identity)


def frozen_teacher(dataset, identity):
    checkpoint = verified_file(identity["teacher_path"], identity["teacher_sha256"])
    if dataset == "dnf":
        root = checkpoint.parent
        net = load_teacher(root, config_for(root), "cpu")
    else:
        d, h, o = identity["architecture"]
        net = absolute_teacher(d, h, 0) if dataset == "absolute-value" else OriginalMLP(d, h, o)
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    if [net.W1.in_features, net.W1.out_features, net.W2.out_features] != identity["architecture"]:
        raise ValueError("Unexpected teacher architecture")
    return net.eval().requires_grad_(False)


def teacher_bank(dataset, identity, stage):
    """Generate TEST only from the caller's post-lock stage."""
    root = Path(identity["root"])
    model = frozen_teacher(dataset, identity)
    targets = None
    if stage == "development" and "target_path" in identity:
        targets = torch.load(verified_file(identity["target_path"], identity["target_sha256"]),
                             map_location="cpu", weights_only=True)
    names = {"fit": "fit", "validation": identity["validation"]} if stage == "development" else {"test": "test"}
    for role, name in names.items():
        if dataset == "absolute-value":
            if role == "test":
                reserved = identity["reserved_test"]
                truth = generate(reserved["rows"], 64, .9, reserved["seed"]).signed
                x, labels = truth, truth.abs().numpy()
            else:
                x, exact = load_data(root, name, "standard", "cpu")
                labels = exact.numpy()
        elif dataset == "mnist":
            if role == "test":
                files = identity["splits"]["test"]
                image = files["t10k-images-idx3-ubyte.gz"]
                label = files["t10k-labels-idx1-ubyte.gz"]
                pixels = gzip.decompress(verified_file(image["path"], image["sha256"]).read_bytes())
                classes = gzip.decompress(verified_file(label["path"], label["sha256"]).read_bytes())
                x = torch.from_numpy(np.frombuffer(pixels, dtype=np.uint8, offset=16)
                                     .reshape(10000, 784).astype(np.float32) / 255)
                labels = np.frombuffer(classes, dtype=np.uint8, offset=8).copy()
            else:
                path = verified_file(root / f"mnist-{name}.npz", identity["splits"][name])
                with np.load(path, allow_pickle=False) as bank:
                    x = torch.from_numpy(bank["x"].astype(np.float32) / 255)
                    labels = bank["y"]
        else:
            obs, labels = split(root, {"hashes": identity["splits"]}, name)
            x = torch.from_numpy(obs)
        y = targets[name] if targets is not None and name in targets else predictions(model, x)
        if y.shape != (len(x), identity["architecture"][-1]):
            raise ValueError("Frozen teacher output shape mismatch")
        if targets is not None and name in targets:
            torch.testing.assert_close(predictions(model, x[:64]), y[:64], atol=2e-4, rtol=2e-4)
        yield role, x.numpy(), y.numpy(), labels


def checked_encoder(entry):
    path = verified_file(entry["checkpoint"], entry["checkpoint_sha256"])
    export = verified_file(entry["encoder"], entry["encoder_sha256"])
    saved = torch.load(path, weights_only=True, map_location="cpu")
    identity = saved["identity"]
    if (identity["version"] != 4 or identity["settings"] != entry["settings"]
            or identity["provenance"] != entry["checkpoint_provenance"]
            or not saved["finished"] or saved["best_index"] != entry["selected_index"]):
        raise ValueError("Selected BatchTopK checkpoint identity differs")
    encoder = load_encoder(export)
    settings = entry["settings"]
    if (encoder.mechanism != "batchtopk" or settings["gate"] != "batchtopk"
            or encoder.k != settings["k"] or encoder.affine.out_features != settings["width"]
            or not np.isfinite(float(encoder.cutoff)) or float(encoder.cutoff) < 0
            or float(encoder.cutoff) != entry["cutoff"]):
        raise ValueError("Invalid deployed BatchTopK gate")
    selected = {name.removeprefix("encoder."): tensor for name, tensor in saved["best"].items()
                if name.startswith("encoder.")}
    if set(selected) != set(encoder.state_dict()):
        raise ValueError("Exported encoder state keys differ")
    for name, tensor in encoder.state_dict().items():
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite deployed encoder state")
        torch.testing.assert_close(selected[name], tensor, rtol=0, atol=0)
    return encoder


def verify_invariance(encoder, x):
    sample = torch.from_numpy(x[:32].copy())
    with torch.inference_mode():
        full = encoder(sample)
        torch.testing.assert_close(full, torch.cat([encoder(row) for row in sample.split(1)]), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(full, encoder(sample.flip(0)).flip(0), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(full, encoder(torch.cat((torch.from_numpy(x[-32:].copy()), sample)))[-len(sample):],
                                   atol=2e-6, rtol=2e-5)
        columns = list(range(0, full.shape[1], 3))
        torch.testing.assert_close(full[:, columns], encoder.features(sample, columns), atol=2e-6, rtol=2e-5)


def source_records(dataset, meta, raw, benchmark):
    if dataset != "absolute-value":
        for path in sorted((raw / "fits" / dataset / "evaluation").glob("*/metrics.json")):
            row = read_json(path)
            settings = row["settings"]
            family = settings["family"]
            chain = read_json(raw / "choices" / dataset / f"{family}.json")["chain"]
            if row["group"] != "evaluation" or settings != (chain[-1] | {"seed": settings["seed"]}):
                raise ValueError(f"Recipe differs from frozen evaluation choice: {path}")
            provenance = row["provenance"]
            if any(provenance.get(k) != v for k, v in benchmark["provenance"].items()):
                raise ValueError("Evaluation teacher, targets or splits differ")
            source_revision = provenance["git_commit"]
            if source_revision == meta["git_commit"]:
                origin = meta["run_id"]
            else:
                previous = read_json(raw / "manifest.json")["reused_run"]
                if source_revision != previous["git_commit"] or not Path(row["checkpoint"]).is_relative_to(previous["path"]):
                    raise ValueError("Imported cohort does not match the approved source run")
                origin = Path(previous["path"]).name
            chain_path, lineage = row["checkpoint"], []
            for stage in reversed(chain):
                stage_row = read_json(Path(chain_path).with_name("metrics.json"))
                if stage_row["settings"] != (stage | {"seed": settings["seed"]}):
                    raise ValueError("Incorrect continuation lineage")
                lineage.append(dict(checkpoint=chain_path, sha256=digest(chain_path), settings=stage_row["settings"]))
                stage_prov = stage_row["provenance"]
                chain_path = stage_prov.get("parent")
                if chain_path:
                    verified_file(chain_path, stage_prov["parent_sha256"])
            fit, select = row["fit"], row["select"]
            quality = dict(l0=select["l0"], input_nmse=select["lx"], direct_nmse=select["ly"],
                           preservation_nmse=select["oa"], train_dead=row["training"]["dead"],
                           gaps={k: select[k]-fit[k] for k in ("lx", "ly", "oa") if select[k] is not None},
                           flags=row["flags"], stable=row["selected"]["stable"])
            yield path, row["checkpoint"], row["encoder"], settings, source_revision, origin, list(reversed(lineage)), quality
    else:
        for family in FAMILIES:
            location = raw / "quality" / family
            selected = {r["k"]: r["width"] for r in read_json(location / "selection.json")}
            for row in read_json(location / "trials.json"):
                if row["phase"] != "repeated":
                    continue
                if row["width"] != selected[row["k"]] or row["family"] != family:
                    raise ValueError("Absolute-value recipe does not match selection lock")
                path = Path(row["artifact"])
                if read_json(path)["provenance"] != benchmark["provenance"]:
                    raise ValueError("Absolute-value teacher or data mismatch")
                quality = dict(l0=row["l0"], input_nmse=row["reconstruction"], direct_nmse=row["direct_teacher"],
                               preservation_nmse=row["preserved_teacher"], train_dead=row["training_dead"],
                               gaps={k.removeprefix("gap_"): v for k, v in row.items() if k.startswith("gap_") and v is not None},
                               flags=[] if row["stable"] else ["unconverged"], stable=row["stable"])
                yield path, row["checkpoint"], row["encoder"], None, meta["git_commit"], meta["run_id"], [], quality


def cohort_inventory(dataset, meta, raw, benchmark, seeds, spec, x):
    entries, failures = [], []
    for path, checkpoint, export, settings, revision, origin, lineage, quality in source_records(dataset, meta, raw, benchmark):
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        identity = saved["identity"]
        if settings is not None and settings != identity["settings"]:
            raise ValueError("Checkpoint settings differ from completed source metrics")
        settings = identity["settings"]
        provenance = identity["provenance"]
        if any(provenance.get(k) != v for k, v in benchmark["provenance"].items()):
            raise ValueError("Checkpoint teacher or split differs")
        seed = settings["seed"]
        k = settings["k"]
        family = settings["family"]
        if family not in FAMILIES or seed not in seeds or k not in [spec["primary_k"], *spec.get("supplementary_k", [])]:
            raise ValueError("Unexpected evaluation replica")
        label = f"{dataset}-{family}-k{k}-s{seed}"
        cutoff = float(saved["best"]["encoder.cutoff"])
        quality["training_dead_fraction"] = quality["train_dead"] / settings["width"]
        quality["dead_window_draws"] = settings["dead_after"]
        if abs(quality["l0"] - k) > .1*k and "activity_mismatch" not in quality["flags"]:
            quality["flags"].append("activity_mismatch")
        if quality["training_dead_fraction"] > .05 and "dead_features" not in quality["flags"]:
            quality["flags"].append("dead_features")
        entry = dict(id=label, dataset=dataset, objective=family, seed=seed, replication=seeds.index(seed),
                     cohort="main" if k == spec["primary_k"] else f"supplementary-k{k}", role="evaluation",
                     width=settings["width"], k=k, settings=settings, lineage=lineage,
                     checkpoint=checkpoint, checkpoint_sha256=digest(checkpoint), encoder=export,
                     encoder_sha256=digest(export), metrics_path=str(path), metrics_sha256=digest(path),
                     source_run_id=origin, source_revision=revision, cutoff=cutoff,
                     checkpoint_provenance=provenance, selected_index=saved["best_index"],
                     selected_step=saved["history"][saved["best_index"]]["step"], quality=quality)
        try:
            verify_invariance(checked_encoder(entry), x)
            if quality["l0"] <= 0:
                raise ValueError("Collapsed encoder")
        except (ValueError, AssertionError) as error:
            failures.append(dict(id=label, reason=str(error)))
        else:
            entries.append(entry)
    ids = [e["id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate dictionary replica identity")
    expected = {(f, k, s) for f in FAMILIES for s in seeds
                for k in [spec["primary_k"], *spec.get("supplementary_k", [])]}
    for family, k, seed in sorted(expected - {(e["objective"], e["k"], e["seed"]) for e in entries}):
        failures.append(dict(id=f"{dataset}-{family}-k{k}-s{seed}", reason="No eligible completed evaluation artifact"))
    for family in FAMILIES:
        for k in {e["k"] for e in entries}:
            recipes = {(e["width"], str({name: val for name, val in e["settings"].items() if name != "seed"}))
                       for e in entries if e["objective"] == family and e["k"] == k}
            if len(recipes) > 1:
                raise ValueError("Cannot pool distinct replica recipes")
    return entries, failures
