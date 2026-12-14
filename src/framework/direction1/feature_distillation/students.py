"""Independent fits, deterministic shortlists and validation-only locks."""

import time
import os
from pathlib import Path
import torch
from torch import nn
from ..artifacts import read_json, save_json, digest
from ..training import save_torch
from ..cart.site_sources import require, freeze
from ..cart import batchtopk_sources as src
from . import core as C, sources as S


def panels(cfg):
    return [(d, s) for d in cfg["shapes"] for s in cfg["sites"]]


def cells(cfg, dev=False):
    return [
        (d, s, f, i)
        for d, s in panels(cfg)
        for f in cfg["methods"] + ([] if dev else ["random"])
        for i in ([0] if dev else range(1, 6))
    ]


def grid(cfg, d, s):
    return cfg["grid"] + (cfg["extra_majority_x"] if d == S.RM and s == "x" else [])


def name(cell):
    return "-".join(map(str, cell[:3]))


def inputs(raw, cfg, cell, test=False):
    d, s, f, i = cell
    folder = S.cellpath(raw, cell)
    m = read_json(folder / "cache.json")
    _, manifest = S.source(cfg)
    net, identity = S.teacher_for(cfg, d, i, manifest)
    fit = S.bank(raw, d, i, "fit")
    enc, model, e = S.encoder(raw, cfg, cell, fit, manifest)
    require(
        m["cell"] == list(cell)
        and e == m["encoder"]
        and m["banks"] == digest(S.bankdir(raw, d, i) / "source.json")
        and identity == read_json(S.bankdir(raw, d, i) / "source.json")["teacher"],
        "cache identity",
    )
    splits = {}
    for role in ["test"] if test else ["fit", "validation"]:
        bank = fit if role == "fit" else S.bank(raw, d, i, role)
        meta = read_json(folder / "test-cache.json") if test else m
        require(meta["encoder"] == e, "changed encoder")
        z = torch.load(
            src.verified_file(folder / (role + ".pt"), meta["splits"][role]["sha256"]), weights_only=True
        )
        require(len(z) == len(bank["y"]) and S.fp(z) == meta["splits"][role]["features"], "wrong codes")
        splits[role] = bank | dict(z=z)
    return net, enc, model, splits, m["V"]


def routes(net, enc, model, s):
    pre, suf = C.parts(net, s)
    empty = nn.Identity()
    routes = {"teacher": (empty, empty, net), "suffix": (pre, empty, suf)}
    if model is not None:
        if model.input_head is not None:
            routes["reconstruction"] = (pre, enc, nn.Sequential(model.input_head, suf))
        if model.output_head is not None:
            routes["native"] = (pre, enc, model.output_head)
    return routes


@torch.no_grad()
def measure(cfg, cell, net, enc, model, splits, v, g=None, shape=None, extra=None):
    d, s, f, i = cell
    refs = routes(net, enc, model, s) if g is None else {"student": (C.parts(net, s)[0], enc, g)}
    for route, (prefix, e, head) in refs.items():
        probability = route == "native" and f == "joint_probs"
        cost = C.costs(prefix, e, head)
        if route != "student":
            cost["frozen"] = cost["total_params"]
        for split, b in splits.items():
            x = b["x"] if route == "teacher" else b[s] if route == "suffix" else b["z"]
            y = torch.cat([head(chunk) for chunk in x.split(2048)])
            scores = C.metrics(y, b["y"], b["t"], v, probability)
            if route in ("teacher", "suffix"):
                torch.testing.assert_close(y, b["y"], rtol=2e-4, atol=2e-4)
            yield dict(
                dataset=d,
                site=s,
                method=f,
                replica=i,
                student=cfg["students"][i],
                teacher_seed=S.seeds(cfg, d, i)[0],
                dictionary_seed=S.seeds(cfg, d, i)[1] if f != "raw" else None,
                route=route,
                space="probabilities" if probability else "logits",
                V=v,
                shape=shape,
                hidden_depth=sum(isinstance(m, nn.ReLU) for m in head.modules()),
                split=split,
                **scores,
                **cost,
                **(extra or {}),
            )


def fit(raw, cfg, cell, pilot=False):
    d, s, f, i = cell
    folder = S.cellpath(raw, cell)
    fit_path = folder / "fits.json"
    if fit_path.exists():
        checked(folder)
        return
    net, enc, model, splits, v = inputs(raw, cfg, cell)
    start = time.monotonic()
    records = list(measure(cfg, cell, net, enc, model, splits, v))
    x, y = splits["fit"]["z"], splits["fit"]["y"]
    xv, yv = splits["validation"]["z"], splits["validation"]["y"]
    seed = cfg["students"][i]
    manifest = digest(folder / "cache.json")
    if i:
        todo = read_json(raw / "shortlist.json")["plans"][name(cell)]
    else:
        todo = [
            dict(shape=shape, lr=lr)
            for shape in ([[16]] if pilot else grid(cfg, d, s))
            for lr in (cfg["learning_rates"][:1] if pilot else cfg["learning_rates"])
        ]
    trials = []

    def score(g, shape, trial):
        return list(measure(cfg, cell, net, enc, model, splits, v, g, shape, trial))

    def store(g, rows, key):
        path = folder / (key + ".pt")
        save_torch(path, g.state_dict())
        sha = digest(path)
        records.extend([a | dict(path=str(path), sha256=sha) for a in rows])

    options = []
    for lam, g in C.affine(x, y, cfg["ridge"]):
        rows = score(g, [], dict(ridge=lam, lr=None))
        if lam == 0:
            for a in records:
                if a["route"] == "native" and a["split"] == "fit" and "nmse" in a:
                    require(rows[0]["nmse"] <= a["nmse"] + 1e-6, "OLS worse than trained affine")
        options.append((rows[1]["nmse"], lam, g, rows))
        trials.extend(rows)
    _, _, g, rows = min(options, key=lambda x: x[:2])
    store(g, rows, "linear")
    for t in todo:
        shape = t["shape"]
        if not shape:
            continue
        lr = t["lr"]
        ident = dict(
            cache=manifest,
            student=seed,
            shape=shape,
            lr=lr,
            config=digest(raw / "config.yaml"),
            precision="fp32",
            shortlist=digest(raw / "shortlist.json") if i else None,
        )
        key = "g-" + "-".join(map(str, shape)) + "-" + str(lr)
        path = folder / (key + ".resume")
        g, hist, epoch = C.train(path, ident, cfg, x, y, xv, yv, v)
        store(
            g,
            score(g, shape, dict(lr=lr, ridge=None, epoch=epoch, steps=hist[-1]["steps"], curve=str(path))),
            key,
        )
    save_json(
        fit_path,
        dict(
            records=records,
            ridge_trials=trials,
            cache=manifest,
            job=os.environ.get("SLURM_JOB_ID"),
            seconds=time.monotonic() - start,
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
        ),
    )


def checked(folder):
    a = read_json(folder / "fits.json")
    require(a["cache"] == digest(folder / "cache.json"), "changed frozen features")
    for row in a["records"]:
        if row["route"] == "student" and row["split"] == "validation":
            src.verified_file(row["path"], row["sha256"])
    return a["records"]


def screen(raw, cfg):
    plans = {}
    budgets = []
    inputs = {}
    for d, s in panels(cfg):
        finalists = []
        for f in cfg["methods"]:
            cell = (d, s, f, 0)
            folder = S.cellpath(raw, cell)
            inputs[name(cell)] = digest(folder / "fits.json")
            rows = [a for a in checked(folder) if a["split"] == "validation" and a["route"] == "student"]
            require(len(rows) == 1 + 2 * len(grid(cfg, d, s)), "missing development grid")
            by_shape = {}
            for a in sorted(rows, key=lambda x: (x["nmse"], x["lr"] or 0)):
                by_shape.setdefault(tuple(a["shape"]), a)
            original = cfg["shapes"][d][1 if s == "x" else 2 : -1]
            selected = C.shortlist(list(by_shape.values()), original)
            plans[name(cell)] = [dict(shape=a["shape"], lr=a["lr"]) for a in selected]
            if f != "raw":
                finalists.extend(selected)
        dims = cfg["shapes"][d]
        p = 0 if s == "x" else dims[0] * dims[1]
        k = dims[int(s == "h1")] + dims[-1]
        random = plans[name((d, s, "random"))] = [dict(shape=[], lr=None)]
        raw_plan = plans[name((d, s, "raw"))]
        for t in ("behavior", "logit"):
            ok = [a for a in finalists if C.passes(a, t)]
            a = (
                min(ok, key=lambda r: (r["total_macs"], C.rank(r)))
                if ok
                else min(finalists, key=lambda r: (r["nmse"], C.rank(r)))
            )
            cap = a["total_macs"]
            width = (cap - p) // k
            require(width > 0, "raw budget")
            if [width] not in [r["shape"] for r in raw_plan]:
                raw_plan.append(dict(shape=[width], lr=0.003))
            if a["shape"] not in [r["shape"] for r in random]:
                random.append(dict(shape=a["shape"], lr=a["lr"]))
            budgets.append(
                dict(
                    dataset=d,
                    site=s,
                    target=t,
                    qualified=bool(ok),
                    method=a["method"],
                    shape=a["shape"],
                    cap=cap,
                    raw_width=width,
                    raw_macs=p + width * k,
                    relative_gap=(cap - p - width * k) / cap,
                )
            )
    freeze(raw / "shortlist.json", dict(plans=plans, budgets=budgets, development=inputs))


def lock(raw, cfg):
    short = read_json(raw / "shortlist.json")
    files = {}
    winners = {}
    for d, s in panels(cfg):
        for f in cfg["methods"] + ["random"]:
            key = name((d, s, f))
            plans = short["plans"][key]
            groups = [[] for _ in plans]
            for i in range(1, 6):
                folder = S.cellpath(raw, (d, s, f, i))
                files[folder.name] = digest(folder / "fits.json")
                rows = [
                    a for a in checked(folder) if a["route"] == "student" and a["split"] == "validation"
                ]
                require(len(rows) == len(plans), "missing candidates")
                for group, t in zip(groups, plans):
                    (row,) = [a for a in rows if a["shape"] == t["shape"] and a["lr"] == t["lr"]]
                    group.append(row)
            winners[key] = C.select(groups)
    freeze(
        raw / "choices.json", dict(winners=winners, files=files, shortlist=digest(raw / "shortlist.json"))
    )
    freeze(
        raw / "seal.json", dict(choices=digest(raw / "choices.json"), config=digest(raw / "config.yaml"))
    )
