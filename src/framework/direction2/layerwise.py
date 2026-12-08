"""Resumable local trajectories for the three corrected frozen teachers."""

import itertools
import math
import os
from pathlib import Path
import time

import torch
import yaml

from ..direction1.artifacts import digest, read_json, save_json
from ..direction1.run import cuda, lock
from ..direction1.training import save_torch
from .campaign import layerwise_banks
from .train import fit, local_stage_support


def context(raw):
    manifest = read_json(raw / "manifest.json")
    config = raw / "config.yaml"
    if digest(config) != manifest["config_hash"]:
        raise ValueError("Frozen configuration changed")
    return yaml.safe_load(config.read_text()), manifest


def cells(plan):
    return list(itertools.product(plan["sources"], plan["families"], plan["seeds"], (1, 2)))


def inventory(percentages):
    yield "main", 0
    for percent in percentages[1:]:
        yield "main", percent
        yield "control", percent


def point_file(directory, arm, percent):
    return directory / f"{arm}-{percent:02d}.json"


def folder(raw, phase, dataset, family, seed, layer):
    return raw / phase / dataset / family / str(seed) / str(layer)


@torch.no_grad()
def mask_for(model, teacher, u, percent, plan):
    support, _, _, _, _ = local_stage_support(model, teacher, u, 1 - percent / 100, plan)
    requested = round(percent * support.numel() / 100)
    # If balanced removals exhaust a column's feasible directions, close the
    # lowest-energy whole columns that fit the remaining global entry budget.
    missing = requested - int((~support).sum())
    if missing > 0:
        c, _ = model.readout()
        energy = c.square().sum(0) * model.encoder(u).square().mean(0)
        for col in energy.argsort(stable=True).tolist():
            edges = int(support[:, col].sum())
            if 0 < edges <= missing:
                support[:, col] = False
                missing -= edges
            if not missing:
                break
    return support, requested, missing


def trajectory(raw, phase, cell, teacher, banks, settings, *, candidate=None):
    dataset, family, seed, layer = cell
    pilot = phase == "pilot"
    directory = folder(raw, phase, *cell)
    if pilot:
        directory /= str(candidate)
    directory.mkdir(parents=True, exist_ok=True)
    plan, manifest = context(raw)
    width, k = settings
    recipe = plan["training"] | dict(width=width, k=k)
    percentages = plan["zero_percent"]
    if pilot:
        p = plan["pilot"]
        recipe |= dict(warm_steps=p["warm_steps"], refit_steps=p["refit_steps"],
                       oa_warmup=p["warm_steps"] // 5, evaluate_every=p["refit_steps"])
        percentages = p["zero_percent"]
    dev = []
    for role in ("fit", "select"):
        local, y, _ = banks[role]
        cap = plan["pilot"][f"{role}_rows"] if pilot else len(y)
        u, a = local[layer - 1]
        dev.append((u[:cap], a[:cap], y[:cap]))
    lineage = dict(dataset=dataset, family=family, seed=seed, layer=layer, phase=phase,
                   width=width, target_l0=k, git_commit=manifest["git_commit"],
                   config_hash=manifest["config_hash"], cohort_hash=None if pilot else digest(raw / "cohort.json"))
    identity = lineage | {"source": manifest["identity"][dataset]}
    pending = list(inventory(percentages))
    device = dev[0][0].device
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with lock(directory / ".lock"):
        if (directory / "done.json").exists():
            return
        parents = {"main": None, "control": None}
        previous = None
        for arm, percent in pending:
            path = point_file(directory, arm, percent)
            checkpoint = path.with_suffix(".pt")
            row = lineage | dict(arm=arm, zero_percent=percent, job_id=os.environ["SLURM_JOB_ID"])
            parent = parents[arm]
            start = time.monotonic()
            if path.exists():
                row = read_json(path)
                if row["status"] == "completed":
                    if digest(Path(row["checkpoint"])) != row["sha256"]:
                        raise ValueError(f"Changed completed export {checkpoint}")
                    # Reconstruct the last sparse parent only when a stage needs it.
                    if arm == "main" or row.get("paired", True):
                        parents[arm] = row
                    if percent == 0:
                        parents["control"] = row
                continue
            try:
                if arm == "control":
                    sparse_row = point_file(directory, "main", percent)
                    row["paired"] = read_json(sparse_row)["status"] == "completed"
                if percent and parent is None:
                    raise ValueError("Dense anchor did not produce a valid export")
                support = None
                base = None
                if parent:
                    saved_parent = torch.load(parent["checkpoint"], map_location="cpu", weights_only=False)
                    base = saved_parent["state"]
                    row["parent_sha256"] = parent["sha256"]
                if arm == "main" and percent:
                    if previous is None:
                        from .local import NativeLocalDictionary
                        previous = NativeLocalDictionary(teacher, layer, *dev[0], family, recipe)
                        previous.load_state_dict(base)
                    mask_path = directory / f"mask-{percent:02d}.pt"
                    if mask_path.exists():
                        mask = torch.load(mask_path, map_location=device, weights_only=True)
                        if mask["parent"] != parent["sha256"]:
                            raise ValueError("Support parent changed")
                        support = mask["support"]
                        requested, missing = mask["requested"], mask["missing"]
                    else:
                        support, requested, missing = mask_for(
                            previous, teacher, dev[0][0][:plan["support_rows"]], percent, recipe)
                        save_torch(mask_path, dict(support=support.cpu(), parent=parent["sha256"],
                                                   requested=requested, missing=missing))
                    row.update(requested_removed=requested, unallocated_removals=missing,
                               candidate_removed=int((~support).sum()))
                    if missing:
                        save_json(path, row | dict(status="blocked", reason="Nested damage-guided path could not allocate requested removals"))
                        previous = None
                        continue
                state_path = directory / f"{arm}-{percent:02d}-state.pt"
                stage = percentages.index(percent)
                model, payload, history = fit(teacher, layer, *dev, family, recipe, seed, state_path,
                                               identity | {k: v for k, v in row.items() if k != "job_id"}, base=base, support=support,
                                               native_local=True, stage=stage)
                repaired = False
                if not pilot and percent == 0 and len(history) > 1:
                    last, before = (r["select"]["main"] for r in history[-2:][::-1])
                    if last < .95 * before:
                        repaired = True
                        extension = recipe | {"refit_steps": recipe["repair_steps"]}
                        model, payload, extra = fit(
                            teacher, layer, *dev, family, extension, seed, directory / "repair-state.pt",
                            identity | {"arm": "repair"}, base=model.state_dict(), native_local=True)
                        history += [r | {"repair": True} for r in extra]
                if not all(torch.isfinite(t).all() for t in (*model.state_dict().values(), payload["C"], payload["bias"])):
                    raise ValueError("Nonfinite dictionary")
                save_torch(checkpoint, payload | dict(state={k:v.cpu() for k,v in model.state_dict().items()}))
                row.update(status="completed", checkpoint=str(checkpoint), sha256=digest(checkpoint),
                           history=history, repaired=repaired)
                if arm == "main" or row.get("paired", True):
                    parents[arm] = row
                if percent == 0:
                    parents["control"] = row
                if arm == "main":
                    previous = model
            except (AssertionError, RuntimeError, ValueError) as error:
                previous = None
                row.update(status="failed", reason=str(error))
                print(cell, arm, percent, repr(error), flush=True)
            row["seconds"] = time.monotonic() - start
            save_json(path, row)
        save_json(directory / "done.json", dict(seconds=time.monotonic() - started,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(device), gpu=torch.cuda.get_device_name(device)))


def pilot_worker(raw, dataset):
    plan, manifest = context(raw)
    teacher, banks = layerwise_banks(dataset, manifest["identity"][dataset], cuda())
    for layer, key in enumerate(("first", "second"), 1):
        for candidate, settings in enumerate(plan["pilot_candidates"][dataset][key]):
            for family in plan["families"]:
                trajectory(raw, "pilot", (dataset, family, plan["pilot_seed"], layer),
                           teacher, banks, settings, candidate=candidate)


def choose(raw):
    plan, _ = context(raw)
    choices, observations = {}, []
    for dataset in plan["sources"]:
        choices[dataset] = {}
        for layer, key in enumerate(("first", "second"), 1):
            eligible = []
            for candidate, settings in enumerate(plan["pilot_candidates"][dataset][key]):
                losses = []
                for family in plan["families"]:
                    location = folder(raw, "pilot", dataset, family, plan["pilot_seed"], layer) / str(candidate)
                    record = read_json(location / "done.json")
                    rows = [read_json(point_file(location, arm, percent))
                            for arm, percent in inventory(plan["pilot"]["zero_percent"])]
                    observations.append(record | dict(dataset=dataset, layer=layer, family=family,
                                                      candidate=candidate, points=rows))
                    if all(r["status"] == "completed" for r in rows):
                        losses.append(min(r["select"]["main"] for r in rows[0]["history"]))
                if len(losses) == len(plan["families"]):
                    eligible.append((math.fsum(math.log(max(v, 1e-12)) for v in losses), candidate, settings))
            if not eligible:
                raise ValueError(f"No fully exercised pilot cohort for {dataset} layer {layer}")
            choices[dataset][str(layer)] = min(eligible)[2]
    save_json(raw / "pilot-observations.json", observations)
    save_json(raw / "cohort.json", choices)
    return choices


def training_worker(raw, shard, shards):
    plan, manifest = context(raw)
    selected = read_json(raw / "cohort.json")
    device = cuda()
    for dataset, group in itertools.groupby(cells(plan)[shard::shards], key=lambda cell: cell[0]):
        teacher, banks = layerwise_banks(dataset, manifest["identity"][dataset], device)
        for cell in group:
            trajectory(raw, "main", cell, teacher, banks, selected[dataset][str(cell[-1])])
        del teacher, banks


def seal(raw, pilot=False):
    plan, manifest = context(raw)
    selected = read_json(raw / "cohort.json")
    points = []
    for dataset, family, seed, layer in cells(plan):
        if pilot and seed != plan["seeds"][0]:
            continue
        phase = "pilot" if pilot else "main"
        settings = selected[dataset][str(layer)]
        seed = plan["pilot_seed"] if pilot else seed
        location = folder(raw, phase, dataset, family, seed, layer)
        if pilot:
            key = ("first", "second")[layer - 1]
            location /= str(plan["pilot_candidates"][dataset][key].index(settings))
        for arm, percent in inventory(plan["pilot"]["zero_percent"] if pilot else plan["zero_percent"]):
            path = point_file(location, arm, percent)
            points.append(read_json(path) if path.exists() else dict(
                dataset=dataset, family=family, seed=seed, layer=layer, arm=arm,
                zero_percent=percent, status="blocked", reason="Worker did not reach this stage"))
    target = raw / ("pilot-lock.json" if pilot else "evaluation-lock.json")
    save_json(target, dict(manifest=digest(raw / "manifest.json"), cohort=digest(raw / "cohort.json"),
                           points=points))
    return target
