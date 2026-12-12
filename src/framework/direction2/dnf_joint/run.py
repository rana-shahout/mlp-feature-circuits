"""Independent FIT, lock, and TEST stages for the corrected signed DNF."""

import argparse
from pathlib import Path
import os

import numpy as np
import torch
import yaml

from ...direction1.artifacts import digest, read_json, save_json
from ...direction1.dictionary.gates import Encoder
from ...direction1.run import config_for, load_teacher, split, cuda
from .fit import dictionary, deploy, fit_stage, hidden, load, logits, projected_supports, save, variance
from .metrics import clauses, clause_scores, faithfulness, match, packed, pairs
from .protocol import protocol_identity, require_identity, target_identity


FAMILIES = ("joint", "sae", "tc")


def inventory(plan):
    return [(family, seed, percent) for seed in plan["seeds"] for family in FAMILIES
            for percent in (plan["percentages"] if family != "tc" else [None])]


def endpoint(raw, family, seed, percent):
    return raw / f"{family}-{seed}" / (f"c-{percent}.pt" if percent is not None else "tc.pt")


def source(plan):
    root = Path(os.environ["MLP_RUNS"]) / plan["source_run"]
    meta = read_json(root / "teacher.json")
    if (digest(root / "data.json") != plan["manifest_sha256"]
            or meta["checkpoint_hash"] != plan["teacher_sha256"]
            or digest(root / "teacher.pt") != plan["teacher_sha256"]):
        raise ValueError("Frozen corrected DNF provenance mismatch")
    data = read_json(root / "data.json")
    config = config_for(root)
    if (meta["status"] != "ready" or meta["select_balanced_accuracy"] < .99
            or meta["data_hashes"] != data["hashes"] or config["data"] != data["settings"]
            or meta["lineage"] != {"data": config["data"], "teacher": config["teacher"]}):
        raise ValueError("Inconsistent teacher lineage or SELECT readiness")
    formula = data["clauses"]
    if (data["counts"] != dict(fit=100000, select=20000, test=20000)
            or len(formula) != 12 or not all(3 <= len(c) <= 5 for c in formula)
            or len({i for c in formula for i, _ in c}) != 36
            or not all(0 <= i < 64 and p in (0, 1) for c in formula for i, p in c)
            or {p for c in formula for _, p in c} != {0, 1}):
        raise ValueError("Unexpected signed-DNF definition")
    teacher = load_teacher(root, config, "cpu")
    if (teacher.W1.in_features, teacher.W1.out_features, teacher.W2.out_features) != (64, 256, 2):
        raise ValueError("Unexpected DNF teacher dimensions")
    return root, data, teacher


def checked_split(root, data, name):
    x, y = split(root, data, name)
    if (x.shape != (data["counts"][name], 64) or not np.isin(x, [0, 1]).all()
            or not np.array_equal(clauses(x, data["clauses"]).any(1), y)
            or len(set(packed(x))) != len(x)):
        raise ValueError(f"Invalid signed-DNF {name} preprocessing or labels")
    return x, y


def encoder(state, device):
    settings = state["settings"]
    center = state["encoder"]["center"].to(device)
    model = Encoder(len(center), settings["width"], "batchtopk", settings["k"], center, 1).to(device)
    model.load_state_dict(state["encoder"])
    return model.eval().requires_grad_(False)


@torch.no_grad()
def select_audit(state, calibration, select, teacher, hidden_variance):
    enc = encoder(state, select.device)
    z = enc(calibration)
    if state["relu"]:
        direct = teacher.W1(torch.nn.functional.linear(z, state["input_weight"], state["input_bias"]))
        deployed = torch.nn.functional.linear(z.double(), state["weight"], state["bias"])
        torch.testing.assert_close(deployed, direct.double(), atol=2e-5, rtol=2e-5)
    zs = enc(select)
    response = hidden(state, zs)
    native = teacher.hidden(select)[1]
    return dict(l0=float((zs != 0).sum(1).float().mean()),
                hidden_nmse=float((response - native).square().mean() / hidden_variance),
                teacher_agreement=float((logits(state, teacher, zs).argmax(1) ==
                                         teacher.W2(native).argmax(1)).float().mean()))


def cell_identity(plan, config, family, seed):
    return target_identity(plan, family) | dict(config=config, family=family, seed=seed)


def train_family(raw, family, seed, teacher, fit, select, plan, identity):
    cell = cell_identity(plan, identity, family, seed)
    folder = raw / f"{family}-{seed}"
    folder.mkdir(exist_ok=True)
    teacher = teacher.to(fit.device)
    with torch.no_grad():
        a, t = teacher.hidden(fit)
        teacher_logits = teacher.W2(t)
    hidden_variance = variance(t)
    target = t if family in ("joint", "tc") else teacher_logits
    order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(plan["calibration_seed"]))
    calibration = fit[order[:plan["calibration_rows"]].to(fit.device)]
    model = dictionary(family, seed, plan, fit, target)
    warm = folder / "warm.pt"
    fit_stage(model, fit, target, warm, cell | {"stage": "warm"}, seed, plan, plan["warm_steps"])
    warm_state = load(warm)["model"]
    parent = cell | {"warm_sha256": digest(warm)}
    model.encoder.calibrate(calibration, plan["batch"])
    mask_file = folder / "supports.pt"
    support_hash = None
    if family == "tc":
        supports = [(None, None, None, None, None)]
    else:
        if not mask_file.exists():
            masks = projected_supports(model, teacher, fit, a, teacher_logits, calibration, plan)
            save(mask_file, {"identity": parent, "supports": masks})
        payload = load(mask_file, fit.device)
        require_identity(payload, {"identity": parent}, "Support")
        supports = payload["supports"]
        support_hash = digest(mask_file)
    for percent, requested, support, basis, nullity in supports:
        dest = endpoint(raw, family, seed, percent)
        audit_path = dest.with_suffix(".json")
        trial = parent | dict(percent=percent, support_sha256=support_hash)
        checkpoint = folder / f"{dest.stem}-optimizer.pt"
        if audit_path.exists():
            existing = read_json(audit_path)
            require_identity(existing, trial, "Endpoint audit")
            infeasible = support is not None and (int((~support).sum()) != requested or int(nullity.min()) <= 0)
            if infeasible:
                require_identity(existing, {"status": "infeasible"}, "Endpoint audit")
            else:
                require_identity(existing, dict(status="fitted", checkpoint_sha256=digest(checkpoint)),
                                 "Endpoint audit")
                locked_deployment(dest, existing)
            continue
        achieved = int((~support).sum()) if support is not None else None
        audit = trial | dict(requested=requested, achieved=achieved,
                     min_nullity=int(nullity.min()) if nullity is not None else None,
                     support_file=str(mask_file) if support is not None else None)
        if support is not None and (achieved != requested or int(nullity.min()) <= 0):
            save_json(audit_path, audit | dict(status="infeasible", reason="Balanced nonzero nullspace quota unavailable"))
            continue
        model.load_state_dict(warm_state)
        fit_stage(model, fit, target, checkpoint, trial | {"stage": "refit"},
                  seed + 100000, plan, plan["refit_steps"], basis if achieved else None)
        calibration_info = model.encoder.calibrate(calibration, plan["batch"])
        state = deploy(model, teacher, calibration, support, plan) | {"identity": trial}
        before = select_audit(state, calibration, select, teacher, hidden_variance)
        save(dest, state)
        after = select_audit(load(dest, fit.device), calibration, select, teacher, hidden_variance)
        if before != after:
            raise ValueError("Export/reload changed SELECT diagnostics")
        cert = state.get("certificate")
        if cert is not None:
            audit.update(certified=achieved, total=support.numel(),
                         accidental_literal=int((cert["C"][support] == 0).sum()),
                         accidental_near=int((cert["C"][support].abs() <= plan["cert_atol"]).sum()),
                         max_forbidden=cert["max_forbidden"], max_forward_error=cert["max_forward_error"])
        save_json(audit_path, audit | dict(status="fitted", sha256=digest(dest), checkpoint=str(checkpoint),
                                           checkpoint_sha256=digest(checkpoint),
                                           calibration=calibration_info, select=after))


def lock_identity(raw, plan):
    return protocol_identity(plan) | dict(config=digest(raw / "config.yaml"), teacher=plan["teacher_sha256"])


def validate_records(records, plan, config):
    expected = inventory(plan)
    if len(records) != len(expected):
        raise ValueError("Endpoint inventory mismatch")
    for record, (family, seed, percent) in zip(records, expected):
        require_identity(record, cell_identity(plan, config, family, seed) | {"percent": percent},
                         "Endpoint record")


def locked_deployment(path, audit):
    if digest(path) != audit["sha256"]:
        raise ValueError(f"Changed deployment {path}")
    state = load(path)
    require_identity(state.get("identity", {}), {key: audit[key] for key in
                     ("protocol", "config", "family", "seed", "percent", "label", "prediction_target",
                      "warm_sha256", "support_sha256")}, "Deployment")
    require_identity(state, {key: audit[key] for key in ("protocol", "label", "prediction_target")}, "Export target")
    return state


def lock(raw, plan, select, formula):
    identity = lock_identity(raw, plan)
    records = []
    indicators = clauses(select, formula)
    for family, seed, percent in inventory(plan):
        path = endpoint(raw, family, seed, percent)
        audit = read_json(path.with_suffix(".json"))
        require_identity(audit, cell_identity(plan, identity["config"], family, seed) | {"percent": percent},
                         "Endpoint audit")
        if audit["status"] == "fitted":
            state = locked_deployment(path, audit)
            z = encoder(state, "cpu")(torch.from_numpy(select)).numpy()
            audit.update(matches=match(z, indicators), path=str(path))
        records.append(audit)
    save_json(raw / "test-lock.json", identity | {"records": records})


@torch.no_grad()
def evaluate(raw, plan, root, data, teacher, fit, select):
    frozen = read_json(raw / "test-lock.json")
    identity = lock_identity(raw, plan)
    require_identity(frozen, identity, "TEST lock")
    validate_records(frozen["records"], plan, identity["config"])
    for record in frozen["records"]:
        if record["status"] == "fitted":
            locked_deployment(record["path"], record)
    test, labels = checked_split(root, data, "test")
    excluded = set(packed(fit)) | set(packed(select))
    if excluded.intersection(packed(test)):
        raise ValueError("Development/TEST overlap")
    formula = data["clauses"]
    bank, coverage = pairs(test, formula, excluded, plan["pair_seed"], plan["pair_limit"])
    save_json(raw / "interventions.json", dict(bank=bank.tolist(), coverage=coverage))
    x = torch.from_numpy(test)
    rows = torch.from_numpy(bank[:, 0])
    base = x[rows]
    altered = base.repeat(2, 1)
    idx = torch.arange(len(altered))
    bits = torch.from_numpy(np.concatenate((bank[:, 1], bank[:, 2])))
    altered[idx, bits] = 1 - altered[idx, bits]
    truth = teacher(x).argmax(1).numpy()
    delta = (teacher.hidden(altered)[1] - teacher.hidden(base)[1].repeat(2, 1)).numpy()
    indicators = clauses(test, formula)
    scored = []
    for record in frozen["records"]:
        if record["status"] != "fitted":
            scored.append(record)
            continue
        state = load(record["path"])
        enc = encoder(state, "cpu")
        z = enc(x)
        prediction = logits(state, teacher, z).argmax(1).numpy()
        response = hidden(state, enc(altered)) - hidden(state, enc(base)).repeat(2, 1)
        score, energy, error = faithfulness(delta, response.numpy())
        per_clause = clause_scores(z.numpy(), indicators, record["matches"])
        scored.append(record | dict(interpretability=float(per_clause.mean()), per_clause=per_clause.tolist(),
                                    accuracy=100 * float((prediction == labels).mean()),
                                    teacher_agreement=float((prediction == truth).mean()),
                                    faithfulness=score, energy=energy, error=error))
    save_json(raw / "scores.json", identity | dict(records=scored, teacher_accuracy=100 * float((truth == labels).mean()),
                                      pair_count=len(bank), coverage=coverage, test_rows=len(test),
                                      lock_sha256=digest(raw / "test-lock.json")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "verify", "evaluate"])
    p.add_argument("raw", type=Path)
    p.add_argument("--index", type=int)
    args = p.parse_args()
    raw = args.raw.resolve()
    plan = yaml.safe_load((raw if args.stage == "verify" and raw.is_file() else raw / "config.yaml").read_text())
    protocol_identity(plan)
    if plan["percentages"] != sorted(set(plan["percentages"])) or plan["percentages"][0] != 0:
        raise ValueError("Expected increasing sparsity endpoints beginning with zero")
    root, data, teacher = source(plan)
    fit, _ = checked_split(root, data, "fit")
    select, _ = checked_split(root, data, "select")
    if set(packed(fit)).intersection(packed(select)):
        raise ValueError("FIT/SELECT overlap")
    if args.stage == "verify":
        actual = teacher(torch.from_numpy(select)).argmax(1).numpy()
        if (actual == clauses(select, data["clauses"]).any(1)).mean() < .99:
            raise ValueError("Teacher SELECT verification failed")
        print("Corrected DNF checkpoint, signed formula, FIT and SELECT verified.")
    elif args.stage == "fit":
        if (raw / "test-lock.json").exists():
            raise ValueError("Campaign is already TEST-locked")
        family, seed = [(f, s) for s in plan["seeds"] for f in FAMILIES][args.index]
        device = cuda()
        train_family(raw, family, seed, teacher, torch.from_numpy(fit).to(device),
                     torch.from_numpy(select).to(device), plan, digest(raw / "config.yaml"))
    else:
        if not (raw / "test-lock.json").exists():
            lock(raw, plan, select, data["clauses"])
        evaluate(raw, plan, root, data, teacher, fit, select)


if __name__ == "__main__":
    main()
