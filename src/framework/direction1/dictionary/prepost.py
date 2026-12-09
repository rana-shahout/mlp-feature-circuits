"""Staged FIT/SELECT quality campaign for the pre/post MLP crosscoder."""

import argparse
import os
import time
from pathlib import Path

import torch
from itertools import chain
import yaml

from src.framework.absolute_value.core import Teacher
from src.framework.absolute_value.run import load_data
from src.models import OriginalMLP

from ..artifacts import digest, read_json, save_json
from ..run import config_for, cuda, load_teacher, lock, split
from ..training import cpu_state, predictions, save_torch
from .campaign import verified
from .checkpoints import load_encoder
from .diagnostics import codes, stable
from .evaluation import evaluate
from .mnist import development_split
from .objectives import PREPOST
from .optimization import fit


def banks(root, plan, dataset, device):
    source = root / plan["sources"][dataset]
    if dataset == "absolute_value":
        folder = source / "s-0.9"
        info = read_json(source / "teacher-256.json")
        manifest = read_json(folder / "manifest.json")
        checkpoint = Path(info["checkpoint"])
        manifest_hash = digest(folder / "manifest.json")
        if (info["name"] != "standard-trained" or not info["nmse"] < .001
                or manifest_hash != info["provenance"]["manifest_sha256"]
                or digest(checkpoint) != info["sha256"]):
            raise ValueError("Absolute-value frozen standard teacher identity mismatch")
        shape = (64, 256, 64)
        teacher = Teacher(*shape).to(device)
        teacher.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        pairs = [load_data(folder, name, "standard", device) for name in ("fit", "select")]
        identity = dict(teacher=info["sha256"], manifest=manifest_hash, preprocessing="standard frozen coordinates",
                        splits={name: manifest["sha256"][f"{name}-standard.pt"] for name in ("fit", "select")})
        cache = None
    else:
        prior = read_json(root / plan["prior_classification"] / "manifest.json")
        expected = prior["identities"][dataset]
        if source.resolve() != Path(prior["sources"][dataset]).resolve():
            raise ValueError("Classification source differs from approved campaign")
        if dataset == "dnf":
            info, data = verified(source)
            teacher = load_teacher(source, config_for(source), device)
            pairs = [tuple(map(torch.from_numpy, split(source, data, name))) for name in ("fit", "select")]
            identity = dict(teacher=info["checkpoint_hash"], targets=info["target_hash"], splits=data["hashes"])
            manifest_file = source / "data.json"
            preprocessing = read_json(manifest_file)["distribution"]
            cache_path = source / "targets.pt"
            shape = (64, 256, 2)
        else:
            info = read_json(source / "mnist-teacher.json")
            manifest_file = source / "mnist-data.json"
            manifest = read_json(manifest_file)
            preprocessing = manifest["preprocessing"]
            checkpoint = source / "mnist-teacher.pt"
            cache_path = source / "mnist-targets.pt"
            shape = (784, 256, 10)
            if (info["status"] != "ready" or tuple(info["architecture"]) != shape
                    or digest(checkpoint) != info["teacher_hash"] or digest(cache_path) != info["target_hash"]
                    or manifest["hashes"] != info["identity"]["data"]
                    or preprocessing != "flatten row-major uint8 / 255"):
                raise ValueError("MNIST frozen teacher or preprocessing mismatch")
            teacher = OriginalMLP(*shape).to(device)
            teacher.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            pairs = [development_split(source, name)[:2] for name in ("fit", "select")]
            identity = dict(teacher=info["teacher_hash"], targets=info["target_hash"], splits=manifest["hashes"])
        if identity != expected:
            raise ValueError(f"{dataset} identity differs from approved campaign")
        identity.update(preprocessing=preprocessing, manifest=digest(manifest_file))
        cache = torch.load(cache_path, weights_only=True, map_location="cpu")
    shape_seen = teacher.W1.in_features, teacher.W1.out_features, teacher.W2.out_features
    if type(teacher) not in (OriginalMLP, Teacher) or shape_seen != shape or teacher.W2.in_features != shape[1]:
        raise ValueError(f"{dataset} is not the expected affine-ReLU-affine teacher: {shape_seen}")
    teacher.eval().requires_grad_(False)
    inputs, labels, outputs = [], [], []
    for name, (x, target) in zip(("fit", "select"), pairs):
        x = x.to(device)
        y = predictions(teacher, x)
        if cache is not None:
            torch.testing.assert_close(y, cache[name].to(device), rtol=2e-4, atol=2e-4)
        inputs.append(x)
        labels.append(target.to(device))
        outputs.append(y)
    identity.update(architecture=list(shape), source=str(source), rows=list(map(len, inputs)))
    return teacher, tuple(chain.from_iterable(zip(inputs, outputs))), labels, identity


def settings(plan, rows, width, strength, seed, pilot=False):
    batch = plan["batch"]
    steps = plan["pilot_steps"] if pilot else plan["max_steps"]
    return dict(objective_variant=PREPOST, family="joint", gate="relu", k=None, width=width, seed=seed,
                batch=batch, alpha=1., beta=1., normalization="none", initialization="random",
                bandwidth=1., learned_center=False, score_scale=.08, aux=0., recycle_every=0,
                lr=plan["lr"], betas=[.9, .999], adam_eps=1e-8, weight_decay=0., clip=5.,
                schedule="cosine", steps=steps, min_steps=0, lr_warmup=min(steps//4, 200),
                sparsity_warmup=min(steps//2, plan["sparsity_warmup"]) if strength else 0,
                eval_every=min(steps//2, plan["evaluate_every"]), diagnostic_rows=rows, dead_after=rows,
                **{"lambda": strength})


@torch.no_grad()
def refit(model, bank, batch):
    fx, fy, sx, sy = bank
    # Use CPU float64 for the small linear algebra, independently of GPU FP64 throughput.
    z, s = (codes(model, x, batch).cpu().double() for x in (fx, sx))
    center = z.mean(0)
    scale = z.std(0, unbiased=False)
    used = scale > 1e-10
    z, s = ((v[:, used] - center[used]) / scale[used] for v in (z, s))
    target = torch.cat((fx, fy), dim=1).cpu().double()
    bias = target.mean(0)
    gram = z.T @ z / len(z)
    spectrum, vectors = torch.linalg.eigh(gram)
    rhs = vectors.T @ (z.T @ (target - bias) / len(z))
    select = torch.cat((sx, sy), dim=1).cpu().double()
    trials = []
    for ridge in (0., 1e-4):
        if ridge:
            inverse = (spectrum.clamp_min(0) + ridge).reciprocal()
        else:
            inverse = torch.where(spectrum > 1e-8, spectrum.reciprocal(), 0.)
        w = vectors @ (rhs * inverse[:, None])
        errors = (s @ w + bias - select).square().split((fx.shape[1], fy.shape[1]), dim=1)
        trials.append(dict(ridge=ridge, input_nmse=float(errors[0].mean()/model.variance[0].cpu()),
                           output_nmse=float(errors[1].mean()/model.variance[1].cpu())))
    return trials


@torch.no_grad()
def task_metrics(model, teacher, x, y, target, regression):
    pred = predictions(model.output_head, predictions(model.encoder, x))
    if regression:
        return dict(teacher_mse=float((y-target).square().mean()), head_mse=float((pred-target).square().mean()),
                    head_teacher_mse=float((pred-y).square().mean()))
    teacher_accuracy = float(y.argmax(1).eq(target).float().mean())
    head_accuracy = float(pred.argmax(1).eq(target).float().mean())
    return dict(teacher_accuracy=teacher_accuracy, head_accuracy=head_accuracy, accuracy_gap=head_accuracy-teacher_accuracy,
                agreement=float(pred.argmax(1).eq(y.argmax(1)).float().mean()))


def passing(row, targets):
    return (row["select"]["lx"] <= targets["input_nmse"] and row["select"]["ly"] <= targets["output_nmse"]
            and all(abs(row["gaps"][key]) <= targets["max_gap"] for key in ("lx", "ly")))


def trial(raw, dataset, phase, spec, seed, loaded, plan, identity, *, intermediate=False):
    width, strength = spec
    teacher, bank, labels, provenance = loaded
    path = raw / dataset / phase / f"w{width}-lambda{strength:g}-seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    with lock(path / ".lock"):
        output = path / "metrics.json"
        if output.exists():
            result = read_json(output)
            return result["history"][-1] if intermediate and "history" in result else result
        opts = settings(plan, len(bank[0]), width, strength, seed, phase == "pilot")
        targets = plan["targets"]
        checkpoint = path / "state.pt"
        start = time.monotonic()
        try:
            model, history, selected, ever = fit(
                opts, provenance | identity, targets, teacher, *bank, checkpoint,
                stop=plan["initial_steps"] if intermediate else None)
        except RuntimeError as error:
            if "non-finite" not in str(error) and "nonfinite" not in str(error):
                raise
            result = dict(dataset=dataset, phase=phase, width=width, coefficient=strength, seed=seed,
                          failure=str(error))
            save_json(output, result)
            return result
        if intermediate:
            return history[-1]
        model.eval()
        fx, fy, sx, sy = bank
        metrics = {}
        for name, x, y, target in zip(("fit", "select"), (fx, sx), (fy, sy), labels):
            metrics[name] = evaluate(model, teacher, x, y, opts["batch"])
            metrics[name]["task"] = task_metrics(model, teacher, x, y, target, dataset == "absolute_value")
        row = history[selected]
        assert row["step"] >= opts["sparsity_warmup"]
        save_torch(path / "encoder.pt", model.encoder.export())
        export = load_encoder(path / "encoder.pt", device=fx.device)
        torch.testing.assert_close(export(sx[:64]), model.encoder(sx[:64]))
        result = dict(dataset=dataset, phase=phase, width=width, coefficient=strength, seed=seed,
                      **metrics, gaps={key: metrics["select"][key]-metrics["fit"][key] for key in ("lx", "ly")},
                      selected_step=row["step"], final_step=history[-1]["step"], warmup=opts["sparsity_warmup"],
                      training_dead=row["dead"], dead_window=opts["dead_after"], never_active=int((~ever).sum()),
                      select_inactive=sum(f == 0 for f in metrics["select"]["frequency"]),
                      converged=stable([point for point in history if point["step"] >= opts["sparsity_warmup"]],
                                       "joint", targets),
                      history=history, checkpoint=str(checkpoint), sha256=digest(checkpoint),
                      optimizer_seconds=history[-1]["seconds"], job_id=os.environ.get("SLURM_JOB_ID"))
        if phase != "pilot":
            result["refit"] = refit(model, bank, opts["batch"])
        result["passes_fidelity"] = passing(result, targets)
        result["last_invocation_seconds"] = time.monotonic() - start
        save_json(output, result)
        return result


def choose(rows):
    rows = [row for row in rows if "select" in row]
    good = [row for row in rows if row["passes_fidelity"]]
    if not good:
        best = min(rows, key=lambda r: max(r["select"]["lx"]/.1, r["select"]["ly"]/.02))
        return [(best["width"], best["coefficient"])]
    fidelity = min(good, key=lambda r: r["select"]["main"])
    sparse = min(good, key=lambda r: r["select"]["l0"])
    midpoint = (fidelity["select"]["l0"] * sparse["select"]["l0"]) ** .5
    balanced = min(good, key=lambda r: abs(r["select"]["l0"] - midpoint))
    return list(dict.fromkeys((r["width"], r["coefficient"]) for r in (fidelity, balanced, sparse)))


def run(raw, dataset, phase):
    config = raw / "config.yaml"
    plan = yaml.safe_load(config.read_text())
    metadata = read_json(raw / "manifest.json")
    if digest(config) != metadata["config_sha256"]:
        raise ValueError("Frozen campaign config mismatch")
    start = time.monotonic()
    device = cuda() if phase != "audit" else torch.device("cpu")
    loaded = banks(Path(os.environ["MLP_RUNS"]), plan, dataset, device)
    teacher, bank, _, provenance = loaded
    save_json(raw / f"{dataset}-identity.json", provenance)
    if phase == "audit":
        return
    params = cpu_state(teacher)
    identity = dict(config_sha256=metadata["config_sha256"], git_commit=metadata["git_commit"])
    width = plan["widths"][dataset][-1]
    seed = plan["development_seed"]

    def train(group, spec, init=seed):
        return trial(raw, dataset, group, spec, init, loaded, plan, identity)

    if phase == "pilot":
        train("pilot", (width, .003))
        return
    trial(raw, dataset, "control", (width, 0.), seed, loaded, plan, identity, intermediate=True)
    control = train("control", (width, 0.))
    if not control.get("passes_fidelity"):
        save_json(raw / f"{dataset}-blocked.json", dict(reason="Control missed fidelity", control=control))
        return
    development = [control]
    for w in plan["widths"][dataset]:
        candidates = plan["lambdas"] if w == width else [0., .001, .01, .03]
        for strength in candidates:
            development.append(train("development", (w, strength)))
    choices = choose(development)
    path = raw / f"{dataset}-locked.json"
    if path.exists() and read_json(path) != [list(choice) for choice in choices]:
        raise ValueError("Locked confirmation settings changed")
    save_json(path, choices)
    for spec in choices:
        for init in plan["confirmation_seeds"]:
            train("confirmation", spec, init)
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(value.cpu(), params[key], rtol=0., atol=0.)
    if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("Frozen teacher state changed")
    for x, y in zip(bank[::2], bank[1::2]):
        torch.testing.assert_close(predictions(teacher, x), y, rtol=0., atol=0.)
    save_json(raw / f"{dataset}-done.json", dict(seconds=time.monotonic()-start, teacher_verified=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("dataset", choices=["dnf", "mnist", "absolute_value"])
    parser.add_argument("phase", choices=["audit", "pilot", "campaign"])
    args = parser.parse_args()
    run(args.raw, args.dataset, args.phase)
