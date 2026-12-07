"""Direction 1 absolute-value dictionary quality on a frozen regression teacher."""

from pathlib import Path

import torch

from src.framework.direction1.artifacts import digest, read_json, save_json
from src.framework.direction1.dictionary.batch_quality import settings
from src.framework.direction1.dictionary.calibration import rank
from src.framework.direction1.run import lock
from src.framework.direction1.training import predictions
from src.framework.fitting import train_teacher

from .core import exact_teacher, teacher
from .metrics import feature_quality, regression, support_counts, variance
from .run import data_path, dataset, fit_trial, load_data, load_truth, save_teacher


def train_standard(root, config, device):
    folder = data_path(root, config["sparsity"])
    if not (folder / "manifest.json").exists():
        dataset(folder, config, config["sparsity"], None, reserve_test=True)
    train = load_data(folder, "fit", "standard", device)
    select = load_data(folder, "select", "standard", device)
    opts = config["teacher"]
    dim, width = config["dimension"], opts["width"]
    net = train_teacher(teacher(dim, width, opts["initialization_seed"]).to(device), train, select,
                        opts["steps"], opts["batch_size"], opts["lr"], opts["sampler_seed"], regression=True)
    truth = load_truth(folder, "select")
    support = support_counts(load_truth(folder, "fit").signed)
    provenance = dict(manifest_sha256=digest(folder / "manifest.json"), **opts)
    row, _ = save_teacher(folder, "standard-trained", net, train[1], select, truth, support, provenance)
    torch.testing.assert_close(predictions(exact_teacher(dim).to(device), select[0]), select[1], atol=0, rtol=0)
    save_json(root / "teacher-256.json", row)
    print(f"Teacher SELECT NMSE={row['nmse']:.8g}", flush=True)
    if row["nmse"] >= opts["select_nmse_target"]:
        raise ValueError("Trained teacher missed the SELECT fidelity target")


@torch.no_grad()
def score_dictionary(model, teacher_net, bank, math_targets, truths, thresholds):
    fx, fy, sx, sy = bank
    fit_codes, select_codes = predictions(model.encoder, fx), predictions(model.encoder, sx)
    scales = [variance(fx), variance(fy), variance(math_targets[0])]
    metrics = {}
    counts = support_counts(truths[0].signed)
    for split, (x, y, codes, target, truth) in zip(
        ("fit", "select"), ((fx, fy, fit_codes, math_targets[0], truths[0]),
                            (sx, sy, select_codes, math_targets[1], truths[1]))
    ):
        decoded = predictions(model.input_head, codes) if model.input_head is not None else None
        direct = predictions(model.output_head, codes) if model.output_head is not None else None
        preserved = predictions(teacher_net, decoded) if decoded is not None else None
        inactive = int((~codes.ne(0).any(0)).sum())

        def output_metrics(prediction, reference, scale):
            return (None if prediction is None else
                    regression(prediction, reference, scale, truth.signed, counts))

        metrics[split] = dict(
            l0=float(codes.ne(0).sum(1).float().mean()), inactive=inactive,
            inactive_fraction=inactive / codes.shape[1],
            reconstruction=None if decoded is None else regression(decoded, x, scales[0]),
            direct_teacher=output_metrics(direct, y, scales[1]),
            preserved_teacher=output_metrics(preserved, y, scales[1]),
            direct_function=output_metrics(direct, target, scales[2]),
            preserved_function=output_metrics(preserved, target, scales[2]),
        )
    metrics["gaps"] = {
        key: metrics["select"][key]["nmse"] - metrics["fit"][key]["nmse"]
        for key in ("reconstruction", "direct_teacher", "preserved_teacher", "direct_function", "preserved_function")
        if metrics["select"][key] is not None
    }
    metrics["features"] = feature_quality(fit_codes.cpu(), select_codes.cpu(), *truths, thresholds)
    return metrics


def quality(root, config, device, family):
    plan = config["pilot"]
    d = config["dimension"]
    folder = data_path(root, config["sparsity"])
    identity = read_json(root / "teacher-256.json")
    if identity["nmse"] >= config["teacher"]["select_nmse_target"]:
        raise ValueError("Teacher did not meet the SELECT fidelity target")
    checkpoint = Path(identity["checkpoint"])
    manifest_hash = digest(folder / "manifest.json")
    if digest(checkpoint) != identity["sha256"] or manifest_hash != identity["provenance"]["manifest_sha256"]:
        raise ValueError("Teacher or dataset identity changed")
    model = teacher(d, config["teacher"]["width"], 0).to(device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model.eval().requires_grad_(False)
    fx, fit_math = load_data(folder, "fit", "standard", device)
    sx, select_math = load_data(folder, "select", "standard", device)
    bank = (fx, predictions(model, fx), sx, predictions(model, sx))
    provenance = dict(teacher_sha256=identity["sha256"], dataset_sha256=manifest_hash)
    directory = root / "quality" / family
    directory.mkdir(exist_ok=True, parents=True)

    def trial(width, k, seed, phase):
        path = directory / f"w{width}-k{k}-seed{seed}"
        path.mkdir(exist_ok=True)
        with lock(path / ".lock"):
            record = path / "metrics.json"
            if record.exists():
                return read_json(record)["summary"]
            opts = settings(plan, "absolute_value", family, seed, len(fx), k, plan["passes"], width=width)
            fitted, history, selected, ever, parity = fit_trial(path, opts, plan["targets"], model, bank, provenance)
            truths = load_truth(folder, "fit"), load_truth(folder, "select")
            metrics = score_dictionary(fitted, model, bank, (fit_math, select_math), truths,
                                       config["correlation_thresholds"])
            selection = history[selected]
            select = metrics["select"]
            row = dict(family=family, width=width, k=k, seed=seed, phase=phase,
                       l0=select["l0"], dead=select["inactive"], dead_fraction=select["inactive_fraction"],
                       training_dead=selection["dead"], never_active=int((~ever).sum()),
                       recovered=metrics["features"]["computational"]["one_to_one_recovered"],
                       stable=selection["stable"], selected_step=selection["step"], steps=history[-1]["step"],
                       select_main=selection["select"]["main"], checkpoint=str(path / "state.pt"),
                       encoder=str(path / "encoder.pt"), artifact=str(record))
            for key in ("reconstruction", "direct_teacher", "preserved_teacher", "direct_function", "preserved_function"):
                row[key] = select[key]["nmse"] if select[key] is not None else None
                row[f"gap_{key}"] = metrics["gaps"].get(key)
            save_json(record, dict(summary=row, metrics=metrics, selected=selected, history=history,
                                   parity=parity, provenance=provenance))
            return row

    rows, choices = [], []
    for k in plan["budgets"]:
        candidates = [trial(w, k, plan["development_seed"], "development") for w in plan["widths"]]
        rows.extend(candidates)
        chosen = min(candidates, key=lambda row: rank(
            {"select": {"main": row["select_main"], "l0": row["l0"]}}, k, plan["targets"]["relative_l0"]))
        choices.append(dict(width=chosen["width"], k=k))
        save_json(directory / "trials.json", rows)
    selection_file = directory / "selection.json"
    if selection_file.exists() and read_json(selection_file) != choices:
        raise ValueError("Development selection changed after locking")
    save_json(selection_file, choices)
    for choice in choices:
        for seed in plan["evaluation_seeds"]:
            rows.append(trial(**choice, seed=seed, phase="repeated"))
            save_json(directory / "trials.json", rows)
