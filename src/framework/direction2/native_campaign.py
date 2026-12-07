"""Source, development, continuation and quality-lock stages for native C CART."""

import argparse
import os
from pathlib import Path
import time

import torch

from ..direction1.artifacts import digest, read_json, save_json
from ..direction1.cart import batchtopk_study as cart
from ..direction1.cart.batchtopk_sources import (
    DATASETS, FAMILIES, checked_encoder, completed_source, frozen_teacher, verified_file,
    verify_invariance,
)
from ..direction1.dictionary.diagnostics import readiness, relevant, stable
from ..direction1.run import lock
from ..direction1.training import save_torch
from .native_training import continuation


def group_key(entry):
    return f"{entry['dataset']}-{entry['objective']}-k{entry['k']}"


def source_directory(raw, dataset):
    return cart.dataset_dir(raw, dataset) / "parent-source.json"


def inventory(raw, config, dataset):
    path = source_directory(raw, dataset)
    with lock(raw / f".source-{dataset}.lock"):
        if path.exists():
            return
        cart.inventory(raw, dataset, config)
        source = cart.source_for(raw, dataset)
        (path.parent / "source.json").rename(path)
        if len([e for e in source["entries"] if e["objective"] != "raw"]) == 0:
            print(f"No eligible source dictionaries for {dataset}", flush=True)


def parent_source(raw, dataset):
    return read_json(source_directory(raw, dataset))


def development_parents(raw, config, dataset):
    source = parent_source(raw, dataset)
    _, origin = completed_source(Path(source["source_bundle"]))
    specs = config["sources"][dataset]
    seed = config["development_seeds"][dataset]
    for family in FAMILIES:
        for k in (specs["primary_k"], *specs.get("supplementary_k", [])):
            label = f"{dataset}-{family}-k{k}"
            if dataset == "absolute-value":
                directory = origin / "quality" / family
                width = next(row["width"] for row in read_json(directory / "selection.json") if row["k"] == k)
                record = directory / f"w{width}-k{k}-seed{seed}" / "metrics.json"
                row = read_json(record)["summary"]
            else:
                recipe = read_json(origin / "choices" / dataset / f"{family}.json")["chain"][-1]
                candidates = []
                for record in sorted((origin / "fits" / dataset / "development").glob(f"{family}-*/metrics.json")):
                    row = read_json(record)
                    if row["settings"] == recipe and row["settings"]["k"] == k:
                        candidates.append(record)
                candidates = [p for p in candidates if p.parent.name == f"{family}-direct-{k}"] or candidates
                if len(candidates) != 1:
                    raise ValueError(f"Expected exactly one recipe-matched development source for {label}: {candidates}")
                record = candidates[0]
                row = read_json(record)
            path = Path(row["checkpoint"])
            saved = torch.load(path, weights_only=True, map_location="cpu")
            identity = saved["identity"]
            if identity["settings"]["seed"] != seed or any(
                identity["provenance"].get(key) != val for key, val in source["teacher"]["provenance"].items()
            ):
                raise ValueError(f"Development parent benchmark or seed differs for {label}")
            yield dict(id=label, dataset=dataset, objective=family, k=k, seed=seed, settings=identity["settings"],
                       checkpoint=str(path), checkpoint_sha256=digest(path), encoder=row["encoder"],
                       encoder_sha256=digest(row["encoder"]), metrics_path=str(record), metrics_sha256=digest(record),
                       checkpoint_provenance=identity["provenance"], selected_index=saved["best_index"],
                       cutoff=float(saved["best"]["encoder.cutoff"]))


def evaluation_parents(raw, dataset):
    return [x for x in parent_source(raw, dataset)["entries"] if x["objective"] != "raw"]


def quality_issues(model, history, limits):
    settings = model.settings
    history_for_d1 = [{"select": row["validation"]} for row in history]
    diagnostic = {"fit": history[-1]["fit"], "select": history[-1]["validation"],
                  "training": {"dead": int((model.age >= settings["dead_after"]).sum()), "width": settings["width"]}}
    issues = readiness(settings, diagnostic, stable(history_for_d1, settings, limits), settings["k"], limits)
    if diagnostic["select"]["split_inactive"] >= limits["dead_fraction"]:
        issues.append("validation_inactivity")
    return issues


def paired_issues(dense, sparse, settings, limits):
    issues = []
    for key in relevant(settings):
        baseline = dense[key]
        if sparse[key] > baseline + max(limits["paired_absolute_nmse_budget"],
                                       limits["paired_relative_nmse_budget"] * baseline):
            issues.append(f"paired_{key}")
    if abs(sparse["l0"] - dense["l0"]) > limits["paired_relative_l0"] * settings["k"]:
        issues.append("paired_activity")
    return issues


def summarize(model, audit, history, path, density, limits):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    support = audit["support"]
    fit = history[-1]["fit"]
    active = torch.tensor(
        fit["frequency"], device=support.device) > 0
    select = history[-1]["validation"]
    dense = audit["C"]
    return dict(
        fit=fit, validation=select, gaps={name: select[name] - fit[name] for name in ("lx", "ly", "oa", "pre")
                                          if select.get(name) is not None},
        issues=quality_issues(model, history, limits),
        requested_density=density, achieved_density=float(support.double().mean()),
        active_density=float(support[:, active].double().mean()) if active.any() else None,
        rank=saved["ranks"], blocked=saved["blocked"],
        decoder_dimension=model.constrained_head.out_features,
        decoder_column_norms=model.constrained_head.weight.detach().norm(dim=0).tolist(),
        effective_C_column_norms=dense.norm(dim=0).tolist(),
        structural_zero_rows=int((~support.any(1)).sum()), structural_zero_columns=int((~support.any(0)).sum()),
        max_forbidden=audit["max_forbidden"], max_forward_error=audit["max_forward_error"],
        C_minus_WD_max=0., interface="output-C" if model.input_head is None else "input-C",
        tc_rank=None if model.input_head is not None else model.output_head.rank,
        tc_condition=None if model.input_head is not None else model.output_head.condition,
        fit_native_export_nmse=audit["fit_export_nmse"],
        native_replacement_nmse=audit["validation_export_nmse"],
        native_replacement_pass=audit["validation_export_nmse"] < limits["output_nmse"],
        train_dead=int((model.age >= model.settings["dead_after"]).sum()), dead_window=model.settings["dead_after"],
        periodic_readout_updates=0, source_readout_every=model.settings.get("alternate_every", 0),
        checkpoint=str(path), checkpoint_sha256=digest(path),
    )


def export_for_cart(model, audit, summary, path, entry, stage, arm):
    encoder = model.encoder
    save_torch(path / "encoder.pt", encoder.export())
    save_torch(path / "native-c.pt", {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in audit.items()})
    native = verified_file(summary["checkpoint"], summary["checkpoint_sha256"])
    saved = torch.load(native, weights_only=True, map_location="cpu")
    provenance = dict(parent_sha256=entry["checkpoint_sha256"], native_checkpoint_sha256=digest(native),
                      native_export_sha256=digest(path / "native-c.pt"))
    adapter = path / "cart-checkpoint.pt"
    save_torch(adapter, dict(identity=dict(version=4, settings=entry["settings"], provenance=provenance),
                            best=saved["selected"], best_index=len(saved["history"]) - 1, finished=True))
    return entry | dict(id=f"{entry['id']}-{arm}-stage{stage}", arm=arm, stage=stage,
                        parent_checkpoint=entry["checkpoint"], native_checkpoint=str(native),
                        native_checkpoint_sha256=digest(native), checkpoint=str(adapter), checkpoint_sha256=digest(adapter),
                        checkpoint_provenance=provenance, selected_index=len(saved["history"]) - 1,
                        selected_step=saved["step"], cutoff=float(encoder.cutoff), encoder=str(path / "encoder.pt"),
                        encoder_sha256=digest(path / "encoder.pt"), quality=summary)


def run_pair(raw, config, dataset, index, mode):
    parents = list(development_parents(raw, config, dataset)) if mode == "development" else evaluation_parents(raw, dataset)
    entry = parents[index]
    location = raw / mode / entry["id"]
    location.mkdir(parents=True, exist_ok=True)
    with lock(location / ".run.lock"):
        result = location / "pair.json"
        if result.exists():
            return
        lock_record = (None if mode == "development" else
                       read_json(raw / "recipe-lock.json")["choices"][group_key(entry)])
        if mode == "evaluation" and lock_record is None:
            save_json(result, dict(parent=entry, stages=[], failure="No qualifying development density"))
            return
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        stages = []
        try:
            source = parent_source(raw, dataset)
            teacher = frozen_teacher(dataset, source["teacher"]).cuda()
            fit_np, val_np = [cart.read_bank(source["banks"][name]) for name in ("fit", "validation")]
            verified_file(entry["metrics_path"], entry["metrics_sha256"])
            verify_invariance(checked_encoder(entry), fit_np[0])
            parent_file = verified_file(entry["checkpoint"], entry["checkpoint_sha256"])
            parent = torch.load(parent_file, weights_only=True, map_location="cpu")["best"]
            fit, val = [tuple(torch.tensor(a, device="cuda") for a in bank[:2]) for bank in (fit_np, val_np)]
            from .native_training import NativeDictionary, configure
            from ..direction1.dictionary.evaluation import evaluate

            warm = NativeDictionary(*fit, entry["settings"])
            configure(warm, teacher, fit[0], parent, config["training"])
            warm_fit = evaluate(warm, teacher, *fit, entry["settings"]["batch"])
            warm_val = evaluate(warm, teacher, *val, entry["settings"]["batch"])
            warm_metrics = dict(fit=warm_fit, select=warm_val,
                                training=dict(dead=int((warm.age >= entry["settings"]["dead_after"]).sum()),
                                              width=entry["settings"]["width"]))
            warm_flags = readiness(entry["settings"], warm_metrics, True, entry["k"], config["quality"])
            save_json(location / "parent.json", dict(metrics=warm_metrics, issues=warm_flags))
            del warm
            if warm_flags and not config.get("diagnostic_completed_stages"):
                save_json(result, dict(parent=entry, stages=[], failure="Dense parent: " + ", ".join(warm_flags)))
                return
            previous = {}
            maximum_stage = len(config["densities"]) - 1 if mode == "development" else lock_record["stage"]
            for stage, density in enumerate(config["densities"][1:maximum_stage+1], 1):
                if mode == "evaluation" and config.get("prior_raw"):
                    from .native_depth import previous_stage

                    reused = previous_stage(Path(config["prior_raw"]), entry, stage, density)
                    if reused is not None:
                        stages.append(reused)
                        previous = {arm: Path(reused[arm]["checkpoint"]) for arm in ("dense", "sparse")}
                        continue
                outputs = {}
                row = dict(stage=stage, requested_density=density, accepted=False)
                stages.append(row)
                for arm in ("dense", "sparse"):
                    folder = location / f"stage-{stage}" / arm
                    folder.mkdir(parents=True, exist_ok=True)
                    checkpoint = folder / "state.pt"
                    prior = previous.get(arm)
                    identity = dict(source_sha256=entry["checkpoint_sha256"], benchmark=source["teacher"],
                                    previous_sha256=digest(prior) if prior else None,
                                    config_sha256=digest(raw / "config.yaml"), seed=entry["seed"],
                                    stage=stage, arm=arm)
                    model, audit, history = continuation(
                        teacher, fit, val, entry["settings"], config["training"], parent, checkpoint, identity,
                        density=density if arm == "sparse" else 1.,
                        previous=torch.load(prior, weights_only=True, map_location="cpu") if prior else None)
                    previous[arm] = checkpoint
                    verify_invariance(model.encoder.cpu(), val_np[0])
                    row[arm] = summarize(model, audit, history, checkpoint, density if arm == "sparse" else 1.,
                                         config["quality"])
                    outputs[arm] = export_for_cart(model, audit, row[arm], folder, entry, stage, arm)
                issues = paired_issues(row["dense"]["validation"], row["sparse"]["validation"],
                                       entry["settings"], config["quality"])
                if row["sparse"]["achieved_density"] >= 1.:
                    issues.append("no_structural_sparsity")
                if row["sparse"]["active_density"] is None or row["sparse"]["active_density"] >= 1.:
                    issues.append("no_active_structural_sparsity")
                if row["sparse"]["achieved_density"] > density + .5 / (entry["settings"]["width"] * audit["support"].shape[0]):
                    issues.append("requested_density_unattained")
                send_to_cart = mode == "evaluation" and (config.get("prior_raw") or
                    stage == maximum_stage or stage in lock_record["supplementary_stages"])
                if send_to_cart and stage != maximum_stage and not config.get("prior_raw"):
                    outputs = {arm: output | {"cohort": f"{entry['cohort']}-strength-stage{stage}",
                                              "arm": f"supplementary-{arm}"}
                               for arm, output in outputs.items()}
                row.update(issues=issues, accepted=not (issues or row["dense"]["issues"] or row["sparse"]["issues"]),
                           entries=list(outputs.values()) if send_to_cart else [])
                save_json(location / f"stage-{stage}.json", row)
                if row["sparse"]["blocked"] and "requested_density_unattained" in issues:
                    break
        except (ValueError, AssertionError, RuntimeError) as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            failure = f"{type(exc).__name__}: {exc}"
            save_json(result, dict(parent=entry, stages=stages, failure=failure,
                                  job=os.environ.get("SLURM_JOB_ID"), seconds=time.monotonic()-started))
            return
        save_json(result, dict(parent=entry, stages=stages, failure=None, job=os.environ.get("SLURM_JOB_ID"),
                              gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-started,
                              peak_gpu_bytes=torch.cuda.max_memory_allocated()))


def recipe_lock(raw, config):
    choices = {}
    for dataset in DATASETS:
        for entry in development_parents(raw, config, dataset):
            path = raw / "development" / entry["id"] / "pair.json"
            rows = read_json(path)["stages"]
            accepted = [r for r in rows if r["accepted"]]
            choices[group_key(entry)] = (dict(stage=accepted[-1]["stage"],
                                             density=accepted[-1]["requested_density"], evidence_sha256=digest(path),
                                             supplementary_stages=[1] if accepted[0]["stage"] == 1
                                             and accepted[-1]["stage"] != 1 else [])
                                         if accepted else None)
    path = raw / "recipe-lock.json"
    contents = dict(choices=choices, config_sha256=digest(raw / "config.yaml"))
    if path.exists() and read_json(path) != contents:
        raise ValueError("Development recipe lock changed")
    save_json(path, contents)


def qualify(raw, config):
    for dataset in DATASETS:
        source = parent_source(raw, dataset)
        entries = [entry for entry in source["entries"] if entry["objective"] == "raw"]
        failures = source["failures"]
        for parent in evaluation_parents(raw, dataset):
            result = read_json(raw / "evaluation" / parent["id"] / "pair.json")
            selected = [r for r in result["stages"] if r["accepted"] and r.get("entries")]
            primary = [r for r in selected if r["entries"][0]["arm"] == "dense"]
            if len(primary) != 1 or result["failure"]:
                failures.append(dict(id=parent["id"], reason=result["failure"] or "Locked pair failed quality"))
                continue
            for stage in selected:
                entries.extend(stage["entries"])
            entries.append(parent | {"arm": "source"})
        manifest = source | dict(entries=entries, failures=failures,
                                 recipe_sha256=digest(raw / "recipe-lock.json"))
        path = cart.dataset_dir(raw, dataset) / "source.json"
        if path.exists() and read_json(path) != manifest:
            raise ValueError("Certified CART manifest changed")
        save_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["source", "development", "lock", "evaluation", "quality", "base",
                                         "refinement", "extra", "seal", "prepare-test", "test", "report"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    args = parser.parse_args()
    raw = args.raw
    config = cart.plan_for(raw)
    stage = args.stage
    if stage == "source":
        inventory(raw, config, args.dataset)
    elif stage in ("development", "evaluation"):
        run_pair(raw, config, args.dataset, args.index, stage)
    elif stage == "lock":
        recipe_lock(raw, config)
    elif stage == "quality":
        qualify(raw, config)
    elif stage in ("base", "extra"):
        if args.index < len(cart.entries_for(raw)):
            cart.fit_stage(raw, config, args.index, stage)
    elif stage == "refinement":
        cart.refinement(raw, config)
    elif stage == "seal":
        from .native_report import validation_choices
        cart.seal(raw, config, select=validation_choices)
    elif stage == "prepare-test":
        cart.prepare_test(raw, args.dataset)
    elif stage == "test":
        if args.index < len(cart.entries_for(raw)):
            cart.test_stage(raw, args.index)
    elif stage == "report":
        from .native_report import publish
        publish(raw, config)


if __name__ == "__main__":
    main()
