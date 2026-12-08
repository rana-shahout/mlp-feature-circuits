"""FIT/SELECT training, sealed exports, and independent TEST reporting."""

import argparse
import itertools
import math
import os
from pathlib import Path
import time

import torch
import yaml

from ..direction1.artifacts import digest, read_json, save_json
from ..direction1.cart.batchtopk_sources import benchmark_identity, completed_source, frozen_teacher, teacher_bank
from ..direction1.dictionary.campaign import verified
from ..direction1.run import config_for, cuda, load_teacher, lock, split
from ..direction1.training import save_torch
from .local import activation_support, export, interfaces, native_support
from .train import fit


def layerwise_source(dataset, bundle):
    """Use the corrected benchmark's dictionary selection split."""
    metadata, raw = completed_source(bundle)
    return benchmark_identity(dataset, metadata, raw) | {"validation": "select"}


@torch.no_grad()
def layerwise_banks(dataset, identity, device, *, test=False):
    """Load original dictionary FIT/SELECT, or the separately authorized TEST bank."""
    teacher = frozen_teacher(dataset, identity).to(device)
    stage = "test" if test else "development"
    banks = {}
    for role, inputs, outputs, labels in teacher_bank(dataset, identity, stage):
        x, y, target = (torch.as_tensor(a, device=device) for a in (inputs, outputs, labels))
        local = interfaces(teacher, x)
        torch.testing.assert_close(local[1][1], y, atol=.0002, rtol=.0002)
        banks["select" if role == "validation" else role] = (local, y, target)
    return teacher, banks


def context(raw, dataset, device, *, include_test=False):
    manifest = read_json(raw / "manifest.json")
    if digest(raw / "config.yaml") != manifest["config_hash"]:
        raise ValueError("Frozen configuration changed")
    plan = yaml.safe_load((raw / "config.yaml").read_text())
    source = Path(manifest["sources"][dataset])
    info, data = verified(source)
    metadata = read_json(source / "data.json")
    identity = dict(teacher=info["checkpoint_hash"], targets=info["target_hash"],
                    splits=metadata["hashes"])
    if manifest["identity"][dataset] != identity or metadata["hashes"] != info["data_hashes"]:
        raise ValueError("Teacher or split provenance mismatch")
    teacher = load_teacher(source, config_for(source), device)
    classes = 2 if dataset == "dnf" else 10
    assert tuple(teacher.W1.weight.shape) == (256, 64)
    assert tuple(teacher.W2.weight.shape) == (classes, 256)
    assert all(not p.requires_grad for p in teacher.parameters())
    cache = torch.load(source / "targets.pt", map_location="cpu", weights_only=True)
    banks = {}
    with torch.no_grad():
        for name in (("fit", "select", "test") if include_test else ("fit", "select")):
            x, labels = split(source, metadata if name == "test" else data, name)
            inputs = torch.from_numpy(x).to(device)
            local = interfaces(teacher, inputs)
            logits = local[1][1]
            if name in cache and name != "test":
                torch.testing.assert_close(logits, cache[name].to(device), atol=.0002, rtol=.0002)
            banks[name] = (local, logits, torch.from_numpy(labels).to(device))
    return plan, manifest, teacher, banks


def tasks(plan):
    return list(itertools.product(plan["datasets"], plan["families"], plan["seeds"]))


def run_task(raw, dataset, family, seed, *, smoke=False, device=None):
    device = cuda() if device is None else device
    plan, manifest, teacher, banks = context(raw, dataset, device)
    if smoke:
        plan |= dict(warm_steps=12, refit_steps=8, evaluate_every=4,
                     calibration_rows=256, support_rows=256, densities=[1., .95, .75, .10])
    directory = raw / ("smoke" if smoke else "runs") / dataset / family / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    with lock(directory/".lock"):
        if (directory/"done.json").exists():
            return
        started = time.monotonic()
        for layer in (1, 2):
            out = directory / str(layer)
            out.mkdir(exist_ok=True)
            dev = []
            for name in ("fit", "select"):
                local, y, _ = banks[name]
                x, a = local[layer-1]
                cap = 512 if smoke else len(x)
                dev.append((x[:cap], a[:cap], y[:cap]))
            lineage = dict(config=manifest["config_hash"], git_commit=manifest["git_commit"],
                           **manifest["identity"][dataset], layer=layer, dataset=dataset,
                           objective_family=family, seed=seed, smoke=smoke)
            begin = time.monotonic()
            warm, warm_payload, history = fit(teacher, layer, *dev, family, plan, seed,
                                             out/"warm.pt", lineage | {"arm":"warm"})
            with torch.no_grad():
                x = dev[0][0][:plan["support_rows"]]
                z = warm.encoder(x)
                c, _ = warm.readout()
            warm_state = {k: v.detach().cpu().clone() for k,v in warm.state_dict().items()}
            save_torch(out/"warm-export.pt", warm_payload | {"lineage":lineage, "history":history})
            singular = torch.linalg.svdvals(warm.W.double())
            rank = int((singular > singular[0]*plan["rank_rtol"]).sum())
            audit = dict(shape=list(warm.W.shape),rank=rank,singular=singular.tolist(),
                         rank_rtol=plan["rank_rtol"],zero_tolerance=plan["zero_tolerance"],
                         warm_seconds=time.monotonic()-begin)
            save_json(out/"geometry.json",audit)
            for density in plan["densities"]:
                retain = math.floor(density*c.numel() + 1e-8)
                pruned = activation_support(c,z,retain)
                arms = ["adapted","frozen_pruning"] if density < 1 else ["dense_refit"]
                for arm in arms:
                    key = f"{arm}-{density:.3f}"
                    json_path = out / f"{key}.json"
                    if json_path.exists():
                        continue
                    start = time.monotonic()
                    row = lineage | dict(requested_density=density, requested_edges=retain,
                                         sparsification_arm=arm,
                                         readout_parameterization="native_induced" if warm.native else "learned",
                                         execution_contract="approximate_posthoc" if arm=="frozen_pruning" and warm.native
                                         else "local_affine")
                    try:
                        if arm == "frozen_pruning":
                            # Match the requested budget, including points where
                            # the exact native adaptation is geometrically infeasible.
                            payload = export(warm,plan["zero_tolerance"],posthoc=True,
                                             support=pruned,fit_codes=z)
                            payload |= {k:warm_payload[k] for k in ("variance","training_dead","rank")}
                            records = history
                        else:
                            support = pruned
                            if warm.native and density < 1:
                                support, ranks, missing = native_support(warm,x,z,teacher,c.numel()-retain,plan["rank_rtol"])
                                row.update(min_nullity=warm.W.shape[1]-int(ranks.max()),
                                           max_nullity=warm.W.shape[1]-int(ranks.min()),
                                           smallest_searched_edges=int(support.sum()))
                                if missing or int(ranks.max()) == warm.W.shape[1]:
                                    row.update(status="infeasible_geometry", reason="Balanced damage-guided support exhausted noncollapsed nullspaces")
                                    save_json(json_path,row)
                                    continue
                            _,payload,records = fit(teacher,layer,*dev,family,plan,seed,
                                                    out/f"{key}-state.pt",
                                                    lineage | {"arm":arm,"retain":retain},base=warm_state,support=support)
                        checkpoint = out/f"{key}-export.pt"
                        save_torch(checkpoint,payload | {"lineage":row,"history":records})
                        delta = (abs(records[-1]["select"]["main"]-records[-2]["select"]["main"]) /
                                 max(records[-2]["select"]["main"],1e-8)) if len(records)>1 else None
                        row.update(status="completed", checkpoint=str(checkpoint), sha256=digest(checkpoint),
                                   history=records, final_checkpoint_relative_change=delta)
                    except (ValueError,RuntimeError) as ex:
                        row.update(status="failed",reason=str(ex))
                    row.update(seconds=time.monotonic()-start, job_id=os.environ.get("SLURM_JOB_ID"),
                               gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
                    save_json(json_path,row)
        save_json(directory/"done.json", dict(seconds=time.monotonic()-started,job_id=os.environ.get("SLURM_JOB_ID")))


def seal(raw):
    plan = yaml.safe_load((raw/"config.yaml").read_text())
    rows = []
    for dataset,family,seed in tasks(plan):
        directory = raw/"runs"/dataset/family/str(seed)
        if not (directory/"done.json").exists():
            raise ValueError(f"Unfinished {directory}")
        for path in sorted(directory.glob("*/*.json")):
            if path.name != "geometry.json":
                rows.append(read_json(path))
    expected = len(tasks(plan))*2*(2*len(plan["densities"])-1)
    if len(rows)!=expected:
        raise ValueError(f"Expected {expected} outcomes, got {len(rows)}")
    save_json(raw/"evaluation-lock.json",dict(identity=digest(raw/"manifest.json"),points=rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("smoke","fit","seal","report"))
    parser.add_argument("raw",type=Path)
    parser.add_argument("--index",type=int,default=int(os.environ.get("SLURM_ARRAY_TASK_ID",0)))
    args=parser.parse_args()
    plan=yaml.safe_load((args.raw/"config.yaml").read_text())
    if args.stage=="smoke":
        device=cuda()
        for dataset,family in itertools.product(plan["datasets"],plan["families"]):
            run_task(args.raw,dataset,family,plan["seeds"][0],smoke=True,device=device)
        rows=[read_json(p) for p in (args.raw/"smoke").glob("*/*/*/*/*.json") if p.name!="geometry.json"]
        completed=[r for r in rows if r["status"]=="completed" and r["sparsification_arm"]=="adapted"]
        if (any(r["status"]=="failed" for r in rows) or
                len({(r["dataset"],r["objective_family"],r["layer"]) for r in completed})!=16):
            raise RuntimeError("Incomplete CUDA smoke coverage")
    elif args.stage=="fit":
        run_task(args.raw,*tasks(plan)[args.index])
    elif args.stage=="seal":
        seal(args.raw)
    else:
        from .report import report
        report(args.raw)


if __name__=="__main__":
    main()
