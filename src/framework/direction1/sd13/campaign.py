"""SD1.3 common recipe selection, integrity checks and sealed confirmation."""
from pathlib import Path
from ..artifacts import digest, read_json, save_json
from . import worker as w

LEARNED = ("TC", "JOINT")


def forests(kind):
    return ({f"shared-{rep}-{kind}" for rep in (*LEARNED, "history", "RAW", "RANDOM")} |
            {f"masked-{rep}-{kind}" for rep in LEARNED})


def expected(kind):
    return forests(kind) | {"original", "confidence"} | {
        name for rep in LEARNED for name in (
            f"rank-{rep}", f"gate-{rep}", f"shared-{rep}-affine", f"shared-{rep}-mlp")}


def checked(root, seed, n, name, ids):
    folder = root/"models"/str(seed)
    rows = read_json(folder/(name+".json"))
    if len(rows) != len(ids) or {x["id"] for x in rows} != ids:
        raise ValueError("Incomplete fit grid")
    for x in rows:
        uid = x["id"]
        if (x["n"] != n or x["seed"] != seed or read_json(folder/(uid+".json")) != x or
                digest(folder/(uid+".npz")) != x["sha"] or
                (uid not in ("original","confidence") and
                 digest(folder/(uid+".joblib")) != x["diag"]["sha"])):
            raise ValueError("Fit drift: "+uid)
    return rows


def objective(rows, kind):
    by_id = {x["id"]: x for x in rows}
    pair = [by_id[f"shared-{rep}-{kind}"] for rep in LEARNED]
    values = [v for x in pair for v in (x["agreement"], x["50"]["precision"])]
    if not all(0 <= v <= 1 for v in values):
        raise ValueError("Bad development metric")
    return sum(values)/4


def development(root, cfg):
    rows = checked(root, cfg["dev"], cfg["dev_size"], "base", expected("rf"))
    scores = {"rf": objective(rows, "rf")}
    rounds = []
    if (root/"round1-plan.json").exists():
        plan = read_json(root/"round1-plan.json")
        if not all(plan.get(k) for k in ("weakness","hypothesis","change","baseline","budget","criterion")):
            raise ValueError("Missing rationale")
        rows += checked(root, cfg["dev"], cfg["dev_size"], "balanced", forests("balanced"))
        scores["balanced"] = objective(rows, "balanced")
        rounds.append(dict(plan, scores=scores))
    kind = max(scores, key=scores.get)
    return rows, dict(kind=kind, recipe=kind, scores=scores, rounds=rounds,
                      hashes={x["id"]:x["sha"] for x in rows}, config=digest(root/"config.yaml"))


def checkpoint(root, cfg):
    return development(root, cfg)[1]


def locked(root):
    if digest(root/"lock.json") != (root/"lock.sha256").read_text():
        raise ValueError("Changed decision")
    return read_json(root/"lock.json")


def records(root, cfg):
    lock = locked(root)
    dev, decision = development(root, cfg)
    if decision != lock:
        raise ValueError("Selection drift")
    full = [x for seed in cfg["seeds"] for x in checked(
        root, seed, 500000, "base", expected(lock["kind"]))]
    return dev, full

def execute(root,stage,index,cfg):
    reg=read_json(root/"manifest.json")
    if digest(root/"samples.json")!=cfg["samples_hash"] or reg["full_gate"]["sha"]!=reg["git_commit"]:
        raise ValueError("Missing gate or changed inputs")
    if stage in ("capture","heads") or stage.startswith("round"):
        if (root/"lock.json").exists() or (root/"capture-VAL.json").exists():
            raise ValueError("No development after lock")
    if stage=="capture":
        for role in w.data.PILOT:
            w.data.capture(root,role)
    elif stage=="heads":
        w.study(root,100000,cfg["dev"],cfg)
        print(checkpoint(root,cfg),flush=True)
    elif stage=="round1":
        if not (root/"round1-plan.json").exists():
            raise ValueError("Missing plan")
        w.study(root,100000,cfg["dev"],cfg,variant="balanced")
        print(checkpoint(root,cfg),flush=True)
    elif stage=="lock":
        state=checkpoint(root,cfg)
        if (root/"lock.json").exists() and read_json(root/"lock.json")!=state:
            raise ValueError("Immutable comparison")
        save_json(root/"lock.json",state)
        (root/"lock.sha256").write_text(digest(root/"lock.json"))
    elif stage=="validate":
        if checkpoint(root,cfg)!=locked(root):
            raise ValueError("Lock drift")
        w.data.capture(root,"VAL")
    elif stage=="train":
        seed=cfg["seeds"][index]
        plan=locked(root)
        w.study(root,500000,seed,cfg,lock=plan)
        checked(root,seed,500000,"base",expected(plan["kind"]))
    elif stage=="report":
        from .aggregate import collect
        collect(root,root,Path(reg["bundle"]))
    else:
        raise ValueError(stage)
