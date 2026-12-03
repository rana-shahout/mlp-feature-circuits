"""Shared frozen-teacher benchmark entry point."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml

IDS = ("dnf8_nir_style_v1", "digits8x8_mlp_v1", "tiny_transformer_lookup_gelu_v1",
       "tiny_transformer_lookup_swiglu_v1")


def settings(path):
    config = yaml.safe_load(path.read_text())
    required = {"schema_version", "profile", "benchmark", "teacher_steps", "teacher_lr",
                "feature_steps", "refit_steps", "row_limit", "device", "seeds"}
    if not isinstance(config, dict) or set(config) != required or config["schema_version"] != 1:
        raise ValueError("Invalid framework schema or unknown keys")
    if config["benchmark"] not in IDS or config["device"] not in ("cpu", "cuda"):
        raise ValueError("Unsupported benchmark or device")
    if config["profile"] not in ("smoke", "pilot"):
        raise ValueError("Unsupported execution profile")
    if set(config["seeds"]) != {"data", "split", "teacher", "feature", "program"}:
        raise ValueError("Invalid seed keys")
    for key, cap in (("teacher_steps", 1500), ("feature_steps", 1000),
                     ("refit_steps", 300), ("row_limit", 24000)):
        if type(config[key]) is not int or not 0 < config[key] <= cap:
            raise ValueError(f"{key} must be an integer between 1 and {cap}")
    return config


def plan(config):
    depth_rows = [f"d1_{source}_{depth}" for source in ("raw", "sae", "transcoder") for depth in (2, 4, 8)]
    d2 = ["d2_up_ordinary", "d2_down_ordinary", "d2_up_warm", "d2_down_warm"]
    d2 += [f"d2_{site}_{kind}_{density}" for site, densities in (("up", (0.9, 0.75)), ("down", (0.75,)))
           for kind in ("exact", "matched", "pruned") for density in densities]
    width = dict(zip(IDS, (8, 96, 128, 128)))[config["benchmark"]]
    return {"config": config, "teacher_fits": 1, "feature_fits": ["input", "hidden", "transcoder"],
            "method_candidates": depth_rows + d2 + ["d3_native_compile", "d3_dense_bridge"] +
            [f"d3_bank_{size}" for size in sorted({0, min(16, width // 2), min(64, width)})],
            "unsupported": ["resume", "legacy import", "complete cost and interpretation reporting"]}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(config, run_id):
    import torch
    from torch.nn import functional as F
    from dataclasses import replace

    from src.framework.benchmarks import DNF, LookupTeacher, dnf_inputs, make_dataset, make_teacher
    from src.framework.fitting import (capture, choose_mask, fit_bridges, fit_dense_bridge, fit_features, fit_tree,
                                       induced, refit_dictionary, stacked_weights, train_teacher)
    from src.framework.methods import Affine, compile_native
    from src.framework.editing import edit_metrics, fit_edits

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Invalid run ID")
    if "SLURM_JOB_ID" not in os.environ:
        raise ValueError("Run inside a Slurm allocation")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA is unavailable")
    torch.set_num_threads(1)
    root = Path(os.environ["MLP_RUNS"]) / "framework"
    root.mkdir(parents=True, exist_ok=True)
    directory = root / run_id
    directory.mkdir()
    methods = directory / "methods"
    methods.mkdir()
    (directory / "config.yaml").write_text(yaml.safe_dump(config))
    write_json(directory / "resolved_plan.json", plan(config))
    seeds = config["seeds"]
    benchmark = config["benchmark"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {"status": "running", "git_commit": revision, "seeds": seeds,
                "slurm_job_ids": [os.environ["SLURM_JOB_ID"]], "device": config["device"],
                "partition": os.environ.get("SLURM_JOB_PARTITION") or os.environ.get("MLP_FRAMEWORK_PARTITION"),
                "gpu_type": torch.cuda.get_device_name() if config["device"] == "cuda" else None,
                "checkpoint_paths": []}
    write_json(directory / "metadata.json", metadata)
    started = time.monotonic()
    try:
        dataset = make_dataset(benchmark, seeds["split"], seeds["data"])
        write_json(directory / "data_lock.json", {name: {"ids": split.ids, "groups": split.groups}
                  for name, split in vars(dataset).items()})
        torch.manual_seed(seeds["teacher"])
        model = make_teacher(benchmark).to(config["device"])
        transformer = isinstance(model, LookupTeacher)

        def tensors(split):
            return split.inputs.to(config["device"]), split.labels.to(config["device"])

        fit, select = tensors(dataset.fit), tensors(dataset.select)
        if benchmark == DNF:
            fit_teacher = select_teacher = tuple(torch.from_numpy(a).to(config["device"]) for a in dnf_inputs())
        else:
            fit_teacher, select_teacher = fit, select
        train_teacher(model, fit_teacher, select_teacher, config["teacher_steps"], 128,
                      config["teacher_lr"], seeds["teacher"], adamw=transformer)
        checkpoint = directory / "teacher.pt"
        torch.save(model.state_dict(), checkpoint)
        teacher_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        metadata.update(teacher_hash=teacher_hash, checkpoint_paths=[str(checkpoint)],
                        teacher_exposure="full_cube" if benchmark == DNF else "FIT / SELECT")
        fit_cache = capture(model, fit[0], config["row_limit"])
        select_cache = capture(model, select[0], config["row_limit"])
        torch.save((fit_cache, select_cache), directory / "development_cache.pt")
        bank, down = model.operators()
        source = fit_features(fit_cache.inputs, select_cache.inputs, config["feature_steps"], seeds["feature"])
        hidden = fit_features(fit_cache.hidden, select_cache.hidden, config["feature_steps"], seeds["feature"])
        transcoder = fit_features(fit_cache.inputs, select_cache.inputs, config["feature_steps"], seeds["feature"],
                                  fit_target=fit_cache.outputs, select_target=select_cache.outputs)
        torch.save({"input": source, "hidden": hidden, "transcoder": transcoder}, directory / "features.pt")
        models = {}
        diagnostics = {}
        for name, dictionary in (("raw", None), ("sae", source), ("transcoder", transcoder)):
            for depth in (2, 4, 8):
                candidate = fit_tree(fit_cache, dictionary, depth, seeds["program"])
                models[f"d1_{name}_{depth}"] = candidate
                diagnostics[f"d1_{name}_{depth}"] = {"nodes": len(candidate.tree.left)}
        for site, ordinary, densities in (("up", source, (0.9, 0.75)), ("down", hidden, (0.75,))):
            kwargs = dict(bank=bank, down=down, site=site, steps=config["refit_steps"], seed=seeds["feature"])
            warm = refit_dictionary(fit_cache, select_cache, ordinary, **kwargs)
            models[f"d2_{site}_ordinary"] = induced(ordinary, bank, down, site)
            replacement = models[f"d2_{site}_warm"] = induced(warm, bank, down, site)
            weight = stacked_weights(bank) if site == "up" else down.weight
            matrix = weight @ warm.decoder.weight
            for density in densities:
                masked, remaining, proposals = choose_mask(weight, warm.decoder.weight, density, 1e-7)
                key = f"d2_{site}_exact_{density}"
                diagnostics[key] = {"requested_density": density, "proposals": proposals,
                                    "status": "infeasible_geometry" if remaining else "completed",
                                    "unmet_zeros": remaining}
                if not remaining:
                    exact = refit_dictionary(fit_cache, select_cache, warm, mask=masked, **kwargs)
                    residual = float((weight @ exact.decoder.weight)[masked].abs().max())
                    diagnostics[key]["constraint_residual"] = residual
                    models[key] = induced(exact, bank, down, site)
                    matched = refit_dictionary(fit_cache, select_cache, warm, **kwargs)
                    models[f"d2_{site}_matched_{density}"] = induced(matched, bank, down, site)
                else:
                    diagnostics[f"d2_{site}_matched_{density}"] = {"status": "no_feasible_pair"}
                zeros = matrix.numel() - round(matrix.numel() * density)
                pruned = matrix.clone()
                pruned.flatten()[matrix.abs().flatten().argsort(stable=True)[:zeros]] = 0
                if site == "up":
                    up, gate = replacement.bank.up, replacement.bank.gate
                    pruned_bank = replace(replacement.bank, up=Affine(pruned[:len(up.bias)], up.bias),
                                          gate=None if gate is None else Affine(pruned[len(up.bias):], gate.bias))
                    pruned_replacement = replace(replacement, bank=pruned_bank)
                else:
                    pruned_replacement = replace(replacement, down=Affine(pruned, replacement.down.bias))
                models[f"d2_{site}_pruned_{density}"] = pruned_replacement
        for size, evaluations, program in fit_bridges(fit_cache, source, hidden, bank, down):
            name = f"d3_bank_{size}"
            models[name] = program
            diagnostics[name] = {"bank_size": size, "candidate_scores": evaluations}
        models["d3_native_compile"] = compile_native(source, hidden, bank, down)
        models["d3_dense_bridge"] = fit_dense_bridge(
            fit_cache, select_cache, source, hidden, down, config["feature_steps"], seeds["program"])
        lock = {}
        with torch.no_grad():
            for name, model_program in models.items():
                torch.save(model_program, methods / f"{name}.pt")
                lock[name] = float(F.mse_loss(model_program(select_cache.inputs), select_cache.outputs))
        selected = {direction: min((name for name in lock if name.startswith(direction)), key=lock.get)
                    for direction in ("d1", "d2", "d3")}
        patches = []
        if benchmark == DNF:
            edits = directory / "edits"
            edits.mkdir()
            for name in selected.values():
                for patch, edited in fit_edits(model, models[name], fit[0], select[0], seeds["program"]):
                    path = edits / f'{name}-{patch["clause"]}-{patch["control"]}-{patch["budget"]}.pt'
                    torch.save(edited, path)
                    patches.append((name, patch | {"artifact": path.name,
                        "original_hash": hashlib.sha256((methods / f"{name}.pt").read_bytes()).hexdigest(),
                        "edited_hash": hashlib.sha256(path.read_bytes()).hexdigest()}, edited))
            write_json(edits / "selection_lock.json", [patch | {"method": name} for name, patch, _ in patches])
        write_json(directory / "selection_lock.json", {"select_mse": lock, "diagnostics": diagnostics,
                   "selected": selected})
        test_inputs, labels = tensors(dataset.test)
        test_cache = capture(model, test_inputs, config["row_limit"])
        baseline = torch.cat([model(x) for x in test_inputs.split(128)])
        metadata["teacher_accuracy"] = float((baseline.argmax(-1) == labels).float().mean())
        metadata["teacher_nll"] = float(F.cross_entropy(baseline, labels))
        with torch.no_grad():
            select_logits = torch.cat([model(x) for x in select[0].split(128)])
            metadata["teacher_select_accuracy"] = float((select_logits.argmax(-1) == select[1]).float().mean())
            if transformer:
                without_context = test_inputs.clone()
                without_context[:, 1:9] = 31
                ablated = torch.cat([model(x) for x in without_context.split(128)])
                metadata["query_only_accuracy"] = float((ablated.argmax(-1) == labels).float().mean())
                metadata["fit_value_frequency_accuracy"] = float((labels == fit[1].bincount().argmax()).float().mean())
                metadata["structural_only"] = metadata["teacher_select_accuracy"] < 0.8
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != teacher_hash:
            raise ValueError("Teacher checkpoint changed during comparison")
        variance = float(fit_cache.outputs.var(0, unbiased=False).mean())
        rows = []
        timing = []
        synchronize = torch.cuda.synchronize if config["device"] == "cuda" else lambda: None

        def time_local(name, operator):
            for size in (1, 32, 256):
                inputs = test_cache.inputs[torch.arange(size, device=config["device"]) % len(test_cache.inputs)]
                for _ in range(3):
                    operator(inputs)
                samples = []
                for _ in range(15):
                    synchronize()
                    tick = time.perf_counter_ns()
                    operator(inputs)
                    synchronize()
                    samples.append((time.perf_counter_ns() - tick) / 1000)
                timing.append({"method": name, "batch": size, "device": config["device"],
                               "latency_us": samples})

        with torch.no_grad():
            time_local("native", model.region)
            for name, score in lock.items():
                candidate = torch.load(methods / f"{name}.pt", weights_only=False)
                time_local(name, candidate)
                y = candidate(test_cache.inputs)
                mse = float(F.mse_loss(y, test_cache.outputs))
                predictions = []
                for inputs in test_inputs.split(128):
                    state = model.prefix(inputs)
                    u = model.norm_region(state) if transformer else state
                    predictions.append(model.suffix(state, candidate(u)))
                logits = torch.cat(predictions)
                d3 = {}
                if name.startswith("d3"):
                    true_score = hidden.encoder(test_cache.hidden - hidden.center)
                    true_code = hidden.encode(test_cache.hidden)
                    error = candidate.codes(test_cache.inputs) - true_code
                    reconstruction_error = down(hidden.decoder(true_code)) - test_cache.outputs
                    decoded_code_error = F.linear(error, candidate.readout.weight)
                    d3 = {
                        "pre_gate_mse": float(F.mse_loss(candidate.scores(test_cache.inputs), true_score)),
                        "code_mse": float(error.square().mean()),
                        "decoded_reconstruction_mse": float(reconstruction_error.square().mean()),
                        "decoded_code_mse": float(decoded_code_error.square().mean()),
                        "decoded_cross_term": float(2 * (decoded_code_error * reconstruction_error).mean()),
                        "input_reconstruction_mse": float(F.mse_loss(source.reconstruct(test_cache.inputs), test_cache.inputs)),
                    }
                rows.append({"method": name, "status": "completed", "select_mse": score,
                             "test_mse": mse, "test_nmse": mse / variance if variance else None,
                             "test_agreement": float((logits.argmax(-1) == baseline.argmax(-1)).float().mean()),
                             "test_accuracy": float((logits.argmax(-1) == labels).float().mean()),
                             "test_nll": float(F.cross_entropy(logits, labels)), **d3})
        for name, diag in diagnostics.items():
            if name not in lock:
                rows.append({"method": name, "status": diag["status"]})
        with (directory / "metrics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        if patches:
            edit_rows = [patch | {"method": name, "experiment_kind": "program_edit"}
                         | edit_metrics(model, models[name], edited, test_inputs, patch["clause"])
                         for name, patch, edited in patches]
            write_json(directory / "edits" / "metrics.json", edit_rows)
        write_json(directory / "timing.json", timing)
        metadata["status"] = "incomplete"
        metadata["missing_deliverables"] = plan(config)["unsupported"]
        metadata["candidate_count"] = len(rows)
        metadata["evaluated_count"] = len(lock)
        metadata["semantic_editing"] = "measured" if patches else "not_evaluated: no counterfactual oracle"
        write_json(directory / "metadata.json", metadata)
        report(directory)
    except BaseException:
        metadata["status"] = "failed"
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        write_json(directory / "metadata.json", metadata)


def report(directory):
    from statistics import median

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import NullFormatter

    with (directory / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    links = []
    for family in ("d1", "d2", "d3"):
        subset = [row for row in rows if row["method"].startswith(family) and row["test_nmse"]]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(8, max(3, len(subset) * 0.35)), layout="constrained")
        ax.barh([row["method"] for row in subset], [float(row["test_nmse"]) for row in subset])
        ax.set_xlabel("Held-out region NMSE (FIT variance)")
        for extension in ("png", "pdf"):
            fig.savefig(figures / f"{family}.{extension}", dpi=300)
        plt.close(fig)
        links.append(f"![{family.upper()} held-out region NMSE](figures/{family}.png)\n\n"
                     f"[PDF](figures/{family}.pdf) · [Source metrics](metrics.csv)")
    timing_path = directory / "timing.json"
    if timing_path.exists():
        timings = json.loads(timing_path.read_text())
        metrics = {row["method"]: row for row in rows}
        source = figures / "fidelity_vs_latency.csv"
        with source.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("method", "device", "batch", "median_us", "test_nmse"))
            for row in timings:
                name = row["method"]
                nmse = "0" if name == "native" else metrics[name]["test_nmse"]
                writer.writerow((name, row["device"], row["batch"], median(row["latency_us"]), nmse))
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained", sharey=True)
        for size, ax in zip((1, 32, 256), axes):
            for family in ("native", "d1", "d2", "d3"):
                subset = [row for row in timings if row["batch"] == size and row["method"].startswith(family)
                          and (row["method"] == "native" or metrics[row["method"]]["test_nmse"])]
                ax.scatter([median(row["latency_us"]) for row in subset],
                           [0 if row["method"] == "native" else float(metrics[row["method"]]["test_nmse"])
                            for row in subset], label=family)
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("Median local latency (µs)")
            ax.set_title(f"Batch {size}")
        axes[0].set_ylabel("Held-out region NMSE")
        axes[-1].legend()
        for extension in ("png", "pdf"):
            fig.savefig(figures / f"fidelity_vs_latency.{extension}", dpi=300)
        plt.close(fig)
        links.append("![Matched local latency and fidelity](figures/fidelity_vs_latency.png)\n\n"
                     "[PDF](figures/fidelity_vs_latency.pdf) · [Source CSV](figures/fidelity_vs_latency.csv)")
    edit_path = directory / "edits" / "metrics.json"
    if edit_path.exists():
        edit_rows = json.loads(edit_path.read_text())
        edit_source = figures / "edit_outcomes.csv"
        with edit_source.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(edit_rows[0]))
            writer.writeheader()
            writer.writerows(edit_rows)
        for metric, label in (("budget", "Allowed scalar changes"),
                              ("collateral_change", "Preservation prediction-change rate")):
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            for control in ("gradient", "random"):
                subset = [row for row in edit_rows if row["control"] == control
                          and row[metric] is not None and row["target_success"] is not None]
                ax.scatter([row[metric] for row in subset], [row["target_success"] for row in subset],
                           label=control, alpha=0.6)
            ax.set_xlabel(label)
            ax.set_ylabel("Held-out target success rate")
            ax.legend()
            for extension in ("png", "pdf"):
                fig.savefig(figures / f"edit_success_vs_{metric}.{extension}", dpi=300)
            plt.close(fig)
            links.append(f"[Edit success versus {label.lower()} (PDF)](figures/edit_success_vs_{metric}.pdf)"
                         " · [Source CSV](figures/edit_outcomes.csv)")
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for family in ("d1", "d2", "d3"):
        subset = [row for row in rows if row["method"].startswith(family) and row["test_nmse"]]
        ax.scatter([float(row["test_nmse"]) for row in subset],
                   [float(row["test_agreement"]) for row in subset], label=family.upper())
    ax.set_xlabel("Held-out region NMSE (FIT variance)")
    ax.set_ylabel("Held-out prediction agreement")
    ax.legend()
    for extension in ("png", "pdf"):
        fig.savefig(figures / f"local_vs_system_fidelity.{extension}", dpi=300)
    plt.close(fig)
    links.append("![Region error and system fidelity](figures/local_vs_system_fidelity.png)\n\n"
                 "[PDF](figures/local_vs_system_fidelity.pdf) · [Source metrics](metrics.csv)")
    metadata = json.loads((directory / "metadata.json").read_text())
    lock = json.loads((directory / "selection_lock.json").read_text())
    selected = [row for row in rows if row["method"] in lock["selected"].values()]
    findings = "\n".join(f'- `{row["method"]}`: NMSE {float(row["test_nmse"]):.3f}, '
                         f'agreement {float(row["test_agreement"]):.1%}.' for row in selected if row["test_nmse"])
    (directory / "SUMMARY.md").write_text("# Shared-teacher pilot measurements\n\n"
        "These results cover an incomplete pilot. See the run metadata and selection lock for coverage. "
        f"Teacher held-out task accuracy was {metadata['teacher_accuracy']:.1%}. "
        f"{len([row for row in rows if row['status'] == 'completed'])} of {len(rows)} candidates were evaluated. "
        "Fidelity is reported for one teacher seed. The following representatives were chosen on SELECT.\n\n"
        + findings + "\n\n" + "\n\n".join(links) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "plan", "run"):
        sub = subs.add_parser(name)
        sub.add_argument("--config", type=Path, required=True)
        if name == "run":
            sub.add_argument("--run-id", required=True)
    subs.add_parser("report").add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "report":
        report(args.run_dir)
        return
    config = settings(args.config)
    if args.command == "doctor":
        print(json.dumps({module: importlib.util.find_spec(module) is not None
                          for module in ("torch", "sklearn", "matplotlib", "yaml")}, indent=2))
    elif args.command == "plan":
        print(json.dumps(plan(config), indent=2))
    else:
        run(config, args.run_id)


if __name__ == "__main__":
    main()
