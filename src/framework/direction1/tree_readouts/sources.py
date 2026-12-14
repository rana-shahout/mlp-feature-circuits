"""Read-only replay of T2. T4 reuses finished dictionary exports, never trainer state in flight."""

import csv
import io
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from ..artifacts import digest, read_json
from ..cart import vector_sources as vs, decoder_check as dc, vector_tree as vt, batchtopk_study as study
from ..cart.batchtopk_sources import verified_file, checked_encoder, frozen_teacher, fingerprint
from ..cart.site_sources import freeze, require
from ..feature_distillation import sources as fs
from ..feature_distillation.core import parts
from ..recursive_majority import data
from .models import measure, cost

T4 = "majority-t4"
ROLES = ("fit", "validation", "test")


def parent(cfg):
    root = Path(os.environ["MLP_RUNS"]) / cfg["distillation"]
    verified_file(root / "config.yaml", cfg["distillation_sha256"])
    require(read_json(root / "manifest.json")["git_commit"] == cfg["source_commit"], "T4 revision")
    return root, study.plan_for(root)


def choices(cfg):
    origin = Path(os.environ["MLP_RUNS"]) / cfg["decoder"]
    return read_json(verified_file(origin / "choices.json", cfg["choices_sha256"]))


def historical_index(raw, cfg):
    root, _ = parent(cfg)
    hashes = {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.glob("cells/recursive-majority-*/cache.json"))
        if "-random-" not in str(p)
    }
    require(len(hashes) == 72 and study.identity(hashes) == cfg["t4_cache_manifest"], "T4 manifest drift")
    freeze(raw / "cache-pins.json", hashes)
    all_choices = choices(cfg)
    require(
        [(c["dataset"], c["site"], c["objective"]) for c in all_choices] == dc.cells(cfg)[:46], "inventory"
    )
    groups = {}
    for bundle in sorted(set(c["source"]["bundle"] for c in all_choices)):
        source = next(c["source"] for c in all_choices if c["source"]["bundle"] == bundle)
        with verified_file(Path(bundle) / "metrics.csv", source["metrics"]).open() as stream:
            for row in csv.DictReader(stream):
                groups.setdefault(row.get("entry", row.get("id")), []).append(row)
    require(len(groups) == 230, "archive scope")
    for entry, rows in groups.items():
        freeze(raw / (entry + ".json"), rows)


def inputs(source, role):
    bank = source["banks"][role]
    u, y, t = study.read_bank(bank["view"])
    if "cache_path" in bank:
        u = np.load(verified_file(bank["cache_path"], bank["cache_sha256"]), mmap_mode="r")
    require(fingerprint(u) == bank["features"] and len(u) == len(y) == len(t), "bank mismatch")
    return u, y, t


def scales(y, t):
    scale = dict(teacher=study.positive_variance(y))
    if t.ndim == 2:
        scale["task"] = study.positive_variance(t)
    else:
        scale["centered"] = study.positive_variance(y - y.mean(1, keepdims=True))
        scale["shift_share"] = float(y.astype("d").mean(1).var() / scale["teacher"])
    return scale


def check_pair(cfg, cell, i, e):
    d, s, f = cell
    require(
        (e["seed"], e["tree_seed"]) == (None if f == "raw" else cfg["seeds"][d][i], cfg["seeds"]["trees"][i]),
        "seed pairing",
    )
    if d in (fs.RM, T4):
        require(e["teacher_seed"] == cfg["seeds"]["majority"][i], "teacher pairing")


def verify_rows(cfg, src, info, d):
    if d == fs.RM:
        base = Path(os.environ["MLP_RUNS"]) / parent(cfg)[1]["majority"] / "data"
        for role in ROLES:
            ids = data.checked_ids(base, "tree_val" if role == "validation" else role)
            x, _, t = study.read_bank(src["banks"][role]["original"])
            np.testing.assert_array_equal(x, data.decode(ids))
            np.testing.assert_array_equal(t, data.oracle(x)[2])
            src["banks"][role]["ordered_ids"] = fingerprint(ids)
    else:
        for stage in ("development", "test"):
            for role, x, y, t in dc.src.teacher_bank(d, info["teacher"], stage):
                bank = src["banks"][role]
                a, b, c = study.read_bank(bank["original"])
                np.testing.assert_array_equal(a, x)
                np.testing.assert_array_equal(c, t)
                np.testing.assert_allclose(b, y, atol=2e-4, rtol=2e-4)
                if d == "mnist" and role != "test":
                    ident = info["teacher"]
                    split = ident["validation"] if role == "validation" else role
                    with np.load(
                        verified_file(Path(ident["root"]) / f"mnist-{split}.npz", ident["splits"][split])
                    ) as archive:
                        bank["ordered_ids"] = fingerprint(archive["source_ids"])
                else:
                    bank["ordered_ids"] = study.identity([role, len(x), fingerprint(x)])
    src["preprocessing"] = info["teacher"].get("preprocessing", "uint27 least significant bit first")


def replay(raw, cfg, j, i):
    choice = choices(cfg)[j]
    cell = dc.cells(cfg)[j]
    proof = dc.evaluate(choice, i)
    e = proof["entry"]
    check_pair(cfg, cell, i, e)
    root = Path(choice["source"]["raw"])
    vector = e["dataset"] in (vt.AV, fs.RM)
    base = root if vector else root / e["site"]
    info = vt.source(root, e)[0] if vector else study.source_for(base, e["dataset"])
    score = None
    qualified = True
    if e["dataset"] == fs.RM:
        score = info["teacher"]["selected"]["val_accuracy"]
        qualified = score >= 0.98
    if e["dataset"] == vt.AV:
        require(info["readiness"] < 0.001, "absolute teacher qualification")
    for role in ROLES:
        bank = proof["proof"][role]
        if "cache" in bank:
            path = base / "features" / e["id"] / (role + ".npy")
            ident = read_json(path.with_suffix(".identity.json"))["identity"]
            require(
                ident["feature_order"] == list(range(ident["shape"][1]))
                and ident["deployment"]["cutoff"] == e["cutoff"],
                "deployment order",
            )
            bank.update(cache_path=str(path), cache_sha256=digest(path))
    src = dict(
        entry=e,
        banks=proof["proof"],
        teacher_sha256=proof["rows"][0]["teacher_sha256"],
        teacher_val=score,
        qualified=qualified,
        reference=proof["rows"],
        origin=choice["source"],
        replay_host=proof["host"],
        job=proof["job"],
        historical_choice=choice["trees"]["selected"]["config"],
        readiness=info.get("readiness"),
        teacher_path=info.get("teacher_path") or info["teacher"]["teacher_path"],
    )
    verify_rows(cfg, src, info, e["dataset"])
    banks = {role: inputs(src, role) for role in ROLES}
    src["scale"] = scales(*banks["fit"][1:])
    for k, v in info["scaler"].items():
        np.testing.assert_allclose(src["scale"][k], v, rtol=1e-6)
    directory = study.model_location(base, e)
    if vector:
        sealed = dc.vector_run.check_lock(root)
        checked = read_json(verified_file(directory / "checked.json", sealed["checks"][e["id"]]))
        test = read_json(directory / "test.json")
        require(test["validation"] == study.identity(checked), "test association")
    else:
        checked = dc.joint_study.locked(root, *cell[1::-1])["validation_records"][e["id"]]
    archive = read_json(raw / (e["id"] + ".json"))
    lookup = {(r["study"], r["budget"], r["options"], int(r.get("trees", 1)), r["split"]): r for r in archive}
    result = []
    for name, sha in checked.items():
        rec = read_json(verified_file(directory / name, sha))
        model = joblib.load(verified_file(rec["artifact"], rec["artifact_sha256"]))
        require(model is None or model.random_state == e["tree_seed"], "tree seed drift")
        forest = rec["study"] == "forest"
        if model is not None:
            require(
                all(getattr(model, k) == v for k, v in rec["options"].items() if k != "pruning_factor"),
                "estimator settings drift",
            )
            buf = io.BytesIO()
            joblib.dump(model, buf)
            buf.seek(0)
            restored = joblib.load(buf)
            sample = banks["validation"][0][:128]
            np.testing.assert_array_equal(model.predict(sample), restored.predict(sample))
        if not vector:
            test = read_json(directory / name.replace(".fit.", ".test."))
            require(test["fit_record_sha256"] == sha, "test identity")
        for n in (sorted(map(int, rec["sizes"])) if vector else [1]):
            tree = vt.prefix_model(model, n) if forest else model
            opts = rec["options"] | (dict(n_estimators=n) if forest else {})
            binding = dict(family="forest" if forest else rec["study"], options=opts, budget=rec["budget"])
            key = study.identity(binding)
            details = (
                cost(tree)
                if tree is not None
                else dict(
                    nodes=1,
                    depth=0,
                    leaves=1,
                    leaf_parameters=len(info["fit_mean"]),
                    array_bytes=8 * len(info["fit_mean"]),
                )
            )
            for role, b in banks.items():
                saved = (test["scores"][name] if vector else test["test"]) if role == "test" else rec[role]
                if vector:
                    saved = saved[str(n)]
                original = lookup.pop((rec["study"], str(rec["budget"] or ""), str(rec["options"]), n, role))
                require(original["artifact_sha256"] == rec["artifact_sha256"], "archive digest")
                if tree is None:
                    scores = study.quality_metrics(
                        np.broadcast_to(info["fit_mean"], b[1].shape), *b[1:], info["scaler"]
                    ) | dict(comparisons_mean=0.0, comparisons_p95=0.0)
                else:
                    scores = measure(tree, b, info["scaler"])
                if not vector:
                    full = study.measurements(tree, *b, info["scaler"], info["fit_mean"])
                    for k in scores:
                        np.testing.assert_allclose(full[k], scores[k], rtol=1e-8, atol=1e-10)
                    scores = full
                elif tree is None and b[2].ndim == 2:
                    scores.update(
                        vt.scores(np.broadcast_to(info["fit_mean"], b[1].shape), *b[1:], info["scaler"])
                    )
                for k, v in (details | scores).items():
                    if k in saved and saved[k] is not None:
                        np.testing.assert_allclose(
                            [saved[k], float(original[k])],
                            v,
                            atol=1e-10,
                            rtol=1e-8,
                            err_msg=f"{name} {role} {k}",
                        )
                result.append(
                    binding
                    | details
                    | scores
                    | dict(
                        config=key,
                        replica=i,
                        split=role,
                        artifact=rec["artifact"],
                        sha256=rec["artifact_sha256"],
                        fit_job=original["fit_job"],
                        model_bytes=int(original["model_bytes"]),
                    )
                )
    require(not lookup and len(result) == len(archive), "incomplete replay")
    return src, result


def deployment(src, cfg):
    e = src["entry"]
    d, s = e["dataset"], e["site"]
    if d == T4:
        _, plan = parent(cfg)
        net, ident = fs.teacher_for(plan, fs.RM, e["replication"] + 1, None)
        require(ident["sha256"] == src["teacher_sha256"], "teacher changed")
    else:
        root = Path(src["origin"]["raw"])
        net = (
            vs.model_for(vt.source(root, e)[0])
            if d in (fs.RM, vt.AV)
            else frozen_teacher(d, study.source_for(root / s, d)["teacher"])
        )
    enc = nn.Identity() if e["objective"] == "raw" else checked_encoder(e)
    return net.eval(), parts(net, s)[0], enc.eval()


@torch.no_grad()
def t4(raw, cfg, j, i, folder, testing=False):
    root, plan = parent(cfg)
    _, s, f = dc.cells(cfg)[j]
    cell = (fs.RM, s, f, i + 1)
    directory = fs.bankdir(root, fs.RM, i + 1)
    net, teacher = fs.teacher_for(plan, fs.RM, i + 1, None)
    require(
        teacher == read_json(directory / "source.json")["teacher"] and teacher["teacher_val"] >= 0.98,
        "T4 identity",
    )
    base = Path(os.environ["MLP_RUNS"]) / plan["majority"]
    _, x, t = data.examples(base / "data", "teacher_val")
    require(
        float((net(torch.from_numpy(x)).argmax(1) == torch.from_numpy(t)).double().mean())
        == teacher["teacher_val"],
        "T4 qualification",
    )
    pre, suffix = parts(net, s)
    if s == "h1":
        require([type(l) for l in suffix] == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear], "T4 suffix")
    fit = fs.bank(root, fs.RM, i + 1, "fit")
    enc, model, e = fs.encoder(root, plan, cell, fit, fs.source(plan)[1])
    if e:
        expected = fs.template(fs.source(plan)[1], fs.RM, s, f, i + 1)[0]["settings"] | dict(
            seed=fs.seeds(plan, fs.RM, i + 1)[1]
        )
        require(e["settings"] == expected, "T4 recipe")
        prov = e["checkpoint_provenance"]
        require(
            prov["cell"] == list(cell)
            and prov["teacher"] == teacher["sha256"]
            and not prov["pilot"]
            and prov["config"] == cfg["distillation_sha256"],
            "T4 dictionary binding",
        )
    e = e | dict(
        dataset=T4,
        objective=f,
        site=s,
        replication=i,
        teacher_seed=teacher["seed"],
        seed=None if f == "raw" else fs.seeds(plan, fs.RM, i + 1)[1],
        tree_seed=4041 if i < 0 else cfg["seeds"]["trees"][i],
    )
    if i >= 0:
        check_pair(cfg, (T4, s, f), i, e)
    banks = {}
    references = []
    scale = scales(fit["y"].numpy(), fit["t"].numpy())
    scale[dc.PROB] = study.positive_variance(fit["y"].softmax(-1).numpy())
    for role in (["test"] if testing else ROLES[:2]):
        split = "tree_val" if role == "validation" else role
        ids = data.checked_ids(base / "data", split)
        x = torch.from_numpy(data.decode(ids).astype("f"))
        t = data.oracle(x.numpy())[2].astype("int64")
        h, y = map(torch.cat, zip(*(fs.compose(net, a) for a in x.split(2048))))
        u = h if s == "h1" else x
        if not testing:
            b = fs.bank(root, fs.RM, i + 1, role)
            for k, v in dict(x=x, h1=h, y=y, t=torch.from_numpy(t)).items():
                require(torch.equal(v, b[k]), "T4 ordered rows")
        z = torch.cat([dc.parity(enc, model, a, enc(a)) if model else a for a in u.split(2048)])
        require(torch.isfinite(z).all(), "nonfinite T4")
        if not testing:
            folder0 = fs.cellpath(root, cell)
            pins = read_json(raw / "cache-pins.json")
            require(study.identity(pins) == cfg["t4_cache_manifest"], "foreign cache pin")
            file = folder0 / "cache.json"
            cache = read_json(verified_file(file, pins[str(file.relative_to(root))]))
            require(
                cache["cell"] == list(cell)
                and cache["banks"] == digest(directory / "source.json")
                and cache["encoder"] == {k: e[k] for k in cache["encoder"]},
                "T4 cache identity",
            )
            rec = cache["splits"][role]
            cached = torch.load(verified_file(folder0 / (role + ".pt"), rec["sha256"]), weights_only=True)
            require(torch.equal(cached, z) and fs.fp(z) == rec["features"], "T4 cache parity")
        view = study.write_bank(folder, role, z.numpy(), y.numpy(), t)
        banks[role] = dict(view=view, features=fs.fp(z), ordered_ids=fingerprint(ids))
        predictions = dc.predictions(model, z, suffix) if model else {}
        for route, p in (predictions | {"teacher": y}).items():
            target = dc.PROB if f == "joint_probs" and route == dc.DIRECT else "logits"
            references.append(
                dict(split=role, route=route, target_space=target)
                | dc.score(p.numpy(), y.numpy(), t, scale, target)
            )
    return dict(
        entry=e,
        banks=banks,
        reference=references,
        teacher_val=teacher["teacher_val"],
        teacher_sha256=teacher["sha256"],
        teacher_path=teacher["path"],
        qualified=True,
        scale=scale,
        job=os.getenv("SLURM_JOB_ID"),
    )
