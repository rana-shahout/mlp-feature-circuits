"""FIT/SELECT execution for teachers and the bounded deployed BatchTopK pilot."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.batch_quality import settings
from src.framework.direction1.dictionary.checkpoints import load_encoder
from src.framework.direction1.dictionary.optimization import fit
from src.framework.direction1.training import cpu_state, predictions, save_torch
from src.framework.fitting import train_teacher

from .core import GroundTruth, exact_teacher, generate, observe, oracle, orthogonal, rotated_teacher, teacher
from .metrics import feature_quality, interference, regression, support_counts, variance


def dataset(folder, config, sparsity, q, *, reserve_test=False):
    folder.mkdir(exist_ok=True)
    files = {}
    for split, spec in config["splits"].items():
        if split == "test" and reserve_test:
            files[split] = dict(**spec, status="reserved")
            continue
        truth = generate(spec["rows"], config["dimension"], sparsity, spec["seed"])
        variants = [("standard", None)] if q is None else [("standard", None), ("mixed", q)]
        for variant, rotation in variants:
            data = observe(truth, rotation)
            save_torch(folder / f"{split}-{variant}.pt", dict(x=data.x, y=data.y))
        save_torch(folder / f"{split}-evaluation-only.pt", vars(truth))
        active = truth.signed.ne(0)
        unique_rows = torch.unique(truth.signed, dim=0).shape[0]
        files[split] = dict(**spec, zero_fraction=1 - float(active.double().mean()),
                            zero_rows=int((~active.any(1)).sum()),
                            duplicate_rows=len(active) - unique_rows,
                            coordinate_frequency=active.double().mean(0).tolist(),
                            positive_frequency=truth.positive.ne(0).double().mean(0).tolist(),
                            negative_frequency=truth.negative.ne(0).double().mean(0).tolist(),
                            active_count_histogram=active.sum(1).bincount(minlength=active.shape[1]+1).tolist())
    if q is not None:
        save_torch(folder / "rotation-evaluation-only.pt", q)
    save_json(folder / "manifest.json", dict(sparsity=sparsity, dimension=config["dimension"],
              expected_active=config["dimension"] * (1 - sparsity), rotation_seed=config["rotation_seed"],
              numpy_version=np.__version__, torch_version=str(torch.__version__),
              splits=files, sha256={p.name: digest(p) for p in sorted(folder.glob("*.pt"))}))


def data_path(root, sparsity):
    return root / f"s-{sparsity:g}"


def load_data(folder, split, variant, device):
    manifest = read_json(folder / "manifest.json")
    name = f"{split}-{variant}.pt"
    if digest(folder / name) != manifest["sha256"][name]:
        raise ValueError(f"Dataset checksum mismatch for {name}")
    payload = torch.load(folder / name, map_location=device, weights_only=True)
    return payload["x"], payload["y"]


def load_truth(folder, split):
    name = f"{split}-evaluation-only.pt"
    manifest = read_json(folder / "manifest.json")
    if digest(folder / name) != manifest["sha256"][name]:
        raise ValueError(f"Ground-truth checksum mismatch for {name}")
    return GroundTruth(**torch.load(folder / name, weights_only=True))


def verify_oracles(x, truth, q):
    control = oracle(x, q)
    torch.testing.assert_close(control["signed"], truth.signed, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(control["computational"], torch.cat((truth.positive, truth.negative), 1),
                               atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(control["reconstruction"], x, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(control["output"], truth.signed.abs(), atol=2e-6, rtol=2e-6)
    return dict(signed_feature_control="identity" if q is None else "inverse_rotation",
                computational_control="positive_negative_relu",
                max_reconstruction_error=float((control["reconstruction"] - x).abs().max()),
                max_output_error=float((control["output"] - truth.signed.abs()).abs().max()),
                dense_rotation_coefficients=0 if q is None else q.numel())


@torch.no_grad()
def save_teacher(folder, name, model, fit_y, select, truth, support, provenance, compressed=False):
    x, y = select
    pred = predictions(model, x).cpu()
    result = regression(pred, y.cpu(), variance(fit_y), truth.signed, support)
    path = folder / f"{name}.pt"
    save_torch(path, cpu_state(model))
    result.update(name=name, width=model.W1.out_features, checkpoint=str(path), sha256=digest(path),
                  provenance=provenance, plot_target=y[:512].cpu().tolist(), plot_prediction=pred[:512].tolist())
    if compressed:
        result["interference"] = interference(model)
    return result, pred


def teachers(root, config, device):
    d = config["dimension"]
    q = orthogonal(d, config["rotation_seed"])
    torch.testing.assert_close(q.T @ q, torch.eye(d), atol=2e-6, rtol=2e-6)
    summary = root / "teachers.json"
    all_results = read_json(summary) if summary.exists() else []
    finished = {entry["sparsity"] for entry in all_results}
    for s in config["sparsities"]:
        if s in finished:
            continue
        folder = data_path(root, s)
        if not (folder / "manifest.json").exists():
            dataset(folder, config, s, q)
        train = load_data(folder, "fit", "standard", device)
        select = load_data(folder, "select", "standard", device)
        mixed = load_data(folder, "select", "mixed", device)
        manifest = digest(folder / "manifest.json")
        truth = load_truth(folder, "select")
        support = support_counts(load_truth(folder, "fit").signed)
        fit_y = train[1]
        baselines = {}
        for label, pred in (("zero", torch.zeros_like(select[1])),
                            ("mean", fit_y.mean(0).expand_as(select[1]))):
            baselines[label] = regression(pred, select[1], variance(fit_y), truth.signed, support)
        controls = dict(standard=verify_oracles(select[0].cpu(), truth, None),
                        mixed=verify_oracles(mixed[0].cpu(), truth, q))
        results = []
        for width in [2*d, *config["compressed_widths"]]:
            opts = config["teacher"]
            seed = opts["initialization_seed"] + width
            name = "standard-trained" if width == 2*d else f"compressed-{width}"
            provenance = dict(manifest_sha256=manifest, initialization_seed=seed,
                              sampler_seed=opts["sampler_seed"], steps=opts["steps"],
                              batch_size=opts["batch_size"], lr=opts["lr"])
            trained = train_teacher(teacher(d, width, seed).to(device), train, select,
                                    opts["steps"], opts["batch_size"], opts["lr"],
                                    opts["sampler_seed"], regression=True)
            row, pred = save_teacher(folder, name, trained, fit_y, select, truth, support,
                                     provenance, width < 2*d)
            results.append(row)
            print(f"S={s} {name} SELECT NMSE={row['nmse']:.6g}", flush=True)
            if width == 2*d:
                rotated = rotated_teacher(trained, q)
                rotated_row, rotated_pred = save_teacher(folder, "mixed-trained", rotated, fit_y, mixed, truth,
                                                         support, provenance | {"source_sha256": row["sha256"]})
                torch.testing.assert_close(pred, rotated_pred, atol=3e-6, rtol=3e-6)
                rotated_row["max_rotation_error"] = float((pred - rotated_pred).abs().max())
                results.append(rotated_row)
        exact = exact_teacher(d).to(device)
        for name, net, observations in (("standard-exact", exact, select),
                                        ("mixed-exact", rotated_teacher(exact, q), mixed)):
            row, pred = save_teacher(folder, name, net, fit_y, observations, truth, support,
                                     dict(manifest_sha256=manifest, constructed=True))
            torch.testing.assert_close(pred, truth.signed.abs(), atol=2e-6, rtol=2e-6)
            results.append(row)
        all_results.append(dict(sparsity=s, baselines=baselines, oracles=controls, teachers=results))
        save_json(summary, all_results)


def dictionary_trial(run, plan, model, bank, provenance, family, width, k, seed):
    opts = settings(plan, "absolute_value", family, seed, len(bank[0]), k, plan["passes"], width=width)
    fitted, history, index, ever, _ = fit_trial(run, opts, plan["targets"], model, bank, provenance)
    return fitted, history[index], int((~ever).sum())


def fit_trial(run, opts, targets, model, bank, provenance):
    # Optimization receives observed inputs and frozen final teacher outputs only.
    run.mkdir(exist_ok=True, parents=True)
    sx = bank[2]
    opts = opts | {"calibration": "fit_global_margin_v1"}
    fitted, history, index, ever = fit(opts, provenance, targets, model, *bank, run / "state.pt")
    save_torch(run / "encoder.pt", fitted.encoder.export())
    restored = load_encoder(run / "encoder.pt", device=sx.device)
    sample = sx[:7]
    chosen = list(range(0, opts["width"], 3))
    with torch.no_grad():
        expected = fitted.encoder(sample)
        torch.testing.assert_close(expected, restored(sample))
        torch.testing.assert_close(expected[:, chosen], restored.features(sample, chosen), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(expected, torch.cat([restored(x) for x in sample.split(1)]),
                                   atol=2e-6, rtol=2e-6)
    return fitted, history, index, ever, {"rows": len(sample), "subset_columns": len(chosen)}


@torch.no_grad()
def dictionary_metrics(fitted, model, bank, math_target, fit_math, truths, support, thresholds):
    fx, fy, sx, sy = bank
    fit_codes = predictions(fitted.encoder, fx)
    select_codes = predictions(fitted.encoder, sx)
    reconstructed = predictions(fitted.input_head, select_codes) if fitted.input_head is not None else None
    native_reconstruction = reconstructed is not None
    prediction = (predictions(fitted.output_head, select_codes) if fitted.output_head is not None
                  else predictions(model, reconstructed))
    if not native_reconstruction:
        # An evaluation-only probe measures input information in TC codes.
        center = fit_codes.double().mean(0)
        design = fit_codes.double() - center
        bias = fx.double().mean(0)
        gram = design.T @ design / len(fx)
        gram.diagonal().add_(1e-4)
        coef = torch.linalg.solve(gram, design.T @ (fx.double() - bias) / len(fx))
        reconstructed = (select_codes.double() - center) @ coef + bias
    return dict(l0=float(select_codes.ne(0).sum(1).float().mean()),
                select_inactive=int((~select_codes.ne(0).any(0)).sum()),
                reconstruction_kind="trained_decoder" if native_reconstruction else "fit_input_probe",
                reconstruction=regression(reconstructed, sx, variance(fx)),
                teacher_error=regression(prediction, sy, variance(fy), truths[1].signed, support),
                function_error=regression(prediction, math_target, variance(fit_math), truths[1].signed, support),
                held_out_features=feature_quality(fit_codes.cpu(), select_codes.cpu(), *truths, thresholds))


def pilot(root, config, device, variant):
    d, s, plan = config["dimension"], config["pilot_sparsity"], config["pilot"]
    folder = data_path(root, s)
    compressed = variant.startswith("compressed-")
    geometry = "standard" if compressed else variant
    teacher_name = variant if compressed else f"{variant}-trained"
    fx, fit_math = load_data(folder, "fit", geometry, device)
    sx, math_target = load_data(folder, "select", geometry, device)
    teacher_manifest = root / "teachers.json"
    if "source" in config and digest(teacher_manifest) != config["source"]["teachers_sha256"]:
        raise ValueError("Source teacher manifest checksum mismatch")
    row = next(t for group in read_json(teacher_manifest) if group["sparsity"] == s
               for t in group["teachers"] if t["name"] == teacher_name)
    if digest(folder / "manifest.json") != row["provenance"]["manifest_sha256"]:
        raise ValueError("Dataset manifest differs from teacher training")
    model = teacher(d, row["width"], 0).to(device)
    if digest(Path(row["checkpoint"])) != row["sha256"]:
        raise ValueError("Teacher checkpoint checksum mismatch")
    model.load_state_dict(torch.load(row["checkpoint"], map_location=device, weights_only=True))
    model.eval().requires_grad_(False)
    bank = (fx, predictions(model, fx), sx, predictions(model, sx))
    provenance = dict(teacher_sha256=row["sha256"], dataset_sha256=digest(folder / "manifest.json"),
                      variant=variant)
    dev_seed = plan["development_seed"]
    runs = root / "dictionary" / variant
    summaries = []

    def trial(family, width, k, seed, phase):
        path = runs / family / f"w{width}-k{k}-seed{seed}"
        fitted, selected, dead = dictionary_trial(path, plan, model, bank, provenance,
                                                  family, width, k, seed)
        truths = load_truth(folder, "fit"), load_truth(folder, "select")
        support = support_counts(truths[0].signed)
        scores = dictionary_metrics(fitted, model, bank, math_target, fit_math, truths, support,
                                    config["correlation_thresholds"])
        save_json(path / "metrics.json", scores)
        summary = dict(variant=variant, family=family, width=width, k=k, seed=seed, phase=phase,
                       l0=scores["l0"], dead=dead, select_inactive=scores["select_inactive"],
                       reconstruction_kind=scores["reconstruction_kind"],
                       reconstruction_nmse=scores["reconstruction"]["nmse"],
                       teacher_nmse=scores["teacher_error"]["nmse"],
                       function_nmse=scores["function_error"]["nmse"],
                       fit_main=selected["fit"]["main"], select_main=selected["select"]["main"],
                       recovered=scores["held_out_features"]["computational"]["one_to_one_recovered"],
                       artifact=str(path / "metrics.json"))
        summaries.append(summary)
        save_json(runs / "trials.json", summaries)
        return summary

    choices = []
    for family in plan["families"]:
        for k in plan["budgets"]:
            grid = [trial(family, width, k, dev_seed, "development") for width in plan["widths"]]
            selected = min(grid, key=lambda row: (
                abs(row["l0"] - k) > k*plan["targets"]["relative_l0"],
                row["select_main"]))
            choices.append(dict(family=family, k=k, width=selected["width"]))
    save_json(runs / "selection.json", choices)
    for choice in choices:
        for seed in plan["evaluation_seeds"]:
            trial(**choice, seed=seed, phase="repeated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("teachers", "standard", "mixed", "compressed-64", "compressed-32",
                                        "teacher-256", "quality-sae", "quality-tc", "quality-oa", "quality-joint"))
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    args.run.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark execution requires a CUDA allocation")
    device = torch.device("cuda")
    config_hash = digest(args.config)
    teacher_stage = "teacher-256" if config.get("direction1_quality") else "teachers"
    teacher_runtime = args.run / f"runtime-{teacher_stage}.json"
    if teacher_runtime.exists() and read_json(teacher_runtime)["config_sha256"] != config_hash:
        raise ValueError("Frozen benchmark configuration changed")
    save_json(args.run / f"runtime-{args.phase}.json",
              dict(job=os.environ.get("SLURM_JOB_ID"), partition=os.environ.get("SLURM_JOB_PARTITION"),
                   gpu=torch.cuda.get_device_name(), config_sha256=config_hash))
    if config.get("direction1_quality"):
        from .quality import quality, train_standard
        if args.phase == "teacher-256":
            train_standard(args.run, config, device)
        elif args.phase.startswith("quality-"):
            quality(args.run, config, device, args.phase.removeprefix("quality-"))
        else:
            parser.error("Use a Direction 1 quality phase with this configuration")
    elif args.phase == "teachers":
        teachers(args.run, config, device)
    else:
        pilot(args.run, config, device, args.phase)


if __name__ == "__main__":
    main()
