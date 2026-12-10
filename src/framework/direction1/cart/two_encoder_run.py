"""Frozen data audit, GPU training and full-FIT development probes."""

import argparse
import os
from pathlib import Path

import torch
import yaml

from ..artifacts import digest, read_json, save_json
from ..dictionary.general_activations import load_banks
from ..dictionary.two_encoder import MODES, RECIPE, diagnose, export_encoder, optimize
from ..run import cuda, lock
from .batchtopk_sources import benchmark_identity, completed_source, frozen_teacher, teacher_bank
from .batchtopk_study import positive_variance, quality_metrics
from .core import fit


def plan_for(raw):
    path = raw / "config.yaml"
    manifest = read_json(raw / "manifest.json")
    if digest(path) != manifest["config_sha256"]:
        raise ValueError("Frozen experiment configuration changed")
    plan = yaml.safe_load(path.read_text())
    if (plan["recipe"], plan["sites"], plan["encoder_sites"], plan["decoder_targets"]) != (
            RECIPE, ["input","hidden_post_relu","output"], ["input","hidden_post_relu"], ["output"]):
        raise ValueError("Invalid feature/target contract")
    return plan, manifest


def audit(raw, dataset, plan):
    root = Path(os.environ["MLP_POOL_ROOT"])/"results"
    meta, source = completed_source(root / plan["cart_source"][dataset])
    benchmark = benchmark_identity(dataset, meta, source)
    banks, identity, verify = load_banks(raw, plan, dataset, torch.device("cpu"))
    if (identity["teacher"] != benchmark["teacher_sha256"] or identity["targets"] != benchmark["target_sha256"]
            or identity["rows"] != plan["expected_rows"][dataset] or Path(identity["source"]) != Path(benchmark["root"])
            or any(benchmark["splits"][k] != v for k,v in identity["splits"].items())):
        raise ValueError("Dictionary and CART frozen inputs differ")
    teacher = frozen_teacher(dataset, benchmark)
    example = banks["fit"]["activations"]["input"][:64]
    seen = []
    handle = teacher.W2.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].detach()))
    try:
        teacher(example)
    finally:
        handle.remove()
    torch.testing.assert_close(seen[0], banks["fit"]["activations"]["hidden_post_relu"][:64])
    for role, x, y, _ in teacher_bank(dataset, benchmark, "development"):
        if role == "fit":
            torch.testing.assert_close(torch.from_numpy(x), banks["fit"]["activations"]["input"], rtol=0, atol=0)
            torch.testing.assert_close(torch.from_numpy(y), banks["fit"]["activations"]["output"], atol=2e-4, rtol=2e-4)
    verify()
    save_json(raw / dataset / "audit.json", dict(benchmark=benchmark, activations=identity))


def trial(raw, dataset, plan, manifest, audit_record, banks, teacher, mode, coefficient, seed, phase):
    folder = raw / dataset / phase / f"{mode}-lambda{coefficient:g}-seed{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    metrics = folder / "metrics.json"
    with lock(folder / ".lock"):
        if metrics.exists():
            return read_json(metrics)
        pilot = phase == "pilot"
        steps = plan["pilot_steps"] if pilot else plan["max_steps"]
        warmup = round(plan["sparsity_warmup"]*steps/plan["max_steps"]) if pilot else plan["sparsity_warmup"]
        d,m,q = audit_record["benchmark"]["architecture"]
        spec = dict(recipe=RECIPE, mode=mode, width=plan["widths"][dataset], seed=seed, steps=steps,
                    warmup=warmup if coefficient else 0, evaluate=steps//3 if pilot else plan["evaluate_every"],
                    lr_warmup=max(1, round(200*steps/plan["max_steps"])) if pilot else 200,
                    revision=manifest["git_commit"], config=manifest["config_sha256"],
                    data=audit_record["activations"], **{"lambda": coefficient})
        inputs = []
        for name in ("fit","select"):
            payload = banks[name]
            a = payload["activations"]
            inputs.append((a["input"], a["hidden_post_relu"], a["output"], payload["labels"].long()))
        path = folder / "state.pt"
        base = dict(dataset=dataset, mode=mode, phase=phase, seed=seed, coefficient=coefficient, width=spec["width"])
        import time

        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            if not pilot and not path.exists():
                optimize(*inputs, spec, plan, path, stop=plan["initial_steps"])
            model, checkpoint, a,b = optimize(*inputs, spec, plan, path)
            result = diagnose(model, checkpoint, a,b)
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            row = base | {"failure": str(exc)}
            save_json(metrics, row)
            return row
        export = folder / "encoder.pt"
        contract = dict(mode=mode,d=d,m=m,width=spec["width"], seed=seed, coefficient=coefficient,
                        benchmark=audit_record["benchmark"]["teacher_sha256"],
                        sites=[site for site, used in zip(plan["encoder_sites"], MODES[mode]) if used])
        export_encoder(export, model, teacher, contract)
        row = base | result | dict(history=checkpoint["history"], checkpoint=str(path), sha256=digest(path),
                       export=str(export), export_sha256=digest(export), contract=contract,
                       seconds=time.monotonic()-start, peak_memory=torch.cuda.max_memory_allocated(),
                       job=os.environ["SLURM_JOB_ID"])
        save_json(metrics, row)
        return row


def train(raw,dataset,plan,manifest,stage):
    device = cuda()
    record = read_json(raw / dataset / "audit.json")
    data, identity, verify = load_banks(raw, plan, dataset, device)
    if identity != record["activations"]:
        raise ValueError("Frozen activation cache identity changed")
    teacher = frozen_teacher(dataset, record["benchmark"]).to(device)
    seed = plan["development_seed"]
    if stage == "pilot":
        rows = [trial(raw,dataset,plan,manifest,record,data,teacher,"mixed",.003,seed,stage)]
    elif stage == "development":
        rows = [trial(raw,dataset,plan,manifest,record,data,teacher,mode,value,seed,stage)
                for mode in MODES for value in plan["lambdas"]]
    else:
        choices = read_json(raw / dataset / "dictionary-lock.json")
        rows = [trial(raw,dataset,plan,manifest,record,data,teacher,mode,choices[mode],s,stage)
                for mode in MODES for s in plan["confirmation_seeds"]]
    verify()
    save_json(raw / dataset / f"{stage}-done.json", rows)


def probes(raw,dataset,plan,index=None):
    from .two_encoder_tree import features

    path = raw / dataset
    audit_record = read_json(path / "audit.json")
    datasets = {role:(x,y,labels) for role,x,y,labels in teacher_bank(dataset,audit_record["benchmark"],"development")}
    fx, fy, _ = datasets["fit"]
    sx, sy, targets = datasets["validation"]
    variance = positive_variance(fy)
    rows = read_json(path / "development-done.json")
    if index is not None:
        rows = [rows[index]]
    result = {}
    for row in rows:
        record = path / "probes" / f"{row['mode']}-{row['coefficient']:g}.json"
        record.parent.mkdir(exist_ok=True)
        if record.exists():
            item = read_json(record)
        elif "failure" in row or not row["select"]["l0"]:
            item = row | {"probe_failure":"Nonfinite or collapsed encoder"}
            save_json(record,item)
        else:
            f, s = (features(row["mode"], x, row, audit_record["benchmark"]) for x in (fx,sx))
            metrics = []
            for depth in plan["probe_depths"]:
                tree = fit(f, fy, {"max_depth":depth}, plan["probe_seed"], variance)
                metrics.append(dict(depth=depth, nodes=tree.tree_.node_count,
                                    **quality_metrics(tree.predict(s),sy,targets,{"teacher":variance})))
            item = row | {"probes":metrics}
            save_json(record,item)
        if "probes" in item:
            tests = item["probes"]
            rank = (sum(t["nmse"] for t in tests)/len(tests), sum(t["nodes"] for t in tests)/len(tests),
                    item["select"]["l0"], item["coefficient"])
            prior = result.get(item["mode"])
            if prior is None or rank < prior:
                result[item["mode"]] = rank
    if index is not None:
        return
    if set(result) != set(MODES):
        raise ValueError("No finite development probes for an encoder mode")
    selected = {mode:rank[-1] for mode,rank in result.items()}
    seal = path / "dictionary-lock.json"
    if seal.exists() and read_json(seal) != selected:
        raise ValueError("Locked dictionary choice changed")
    save_json(seal,selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("dataset")
    parser.add_argument("stage",choices=["audit","pilot","development","probes","confirmation"])
    parser.add_argument("probe_index", type=int, nargs="?")
    args = parser.parse_args()
    plan, manifest = plan_for(args.raw)
    (args.raw / args.dataset).mkdir(exist_ok=True)
    if args.stage == "audit":
        audit(args.raw,args.dataset,plan)
    elif args.stage == "probes":
        probes(args.raw,args.dataset,plan,args.probe_index)
    else:
        train(args.raw,args.dataset,plan,manifest,args.stage)


if __name__ == "__main__":
    main()
