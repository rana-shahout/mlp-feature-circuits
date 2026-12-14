"""One cell per source and evaluation worker. Only validation may define choices."""

import os, sys, traceback, time, resource
from pathlib import Path

import numpy as np
import torch
import joblib
from ..artifacts import save_json, read_json, digest
from ..run import lock
from ..cart.site_sources import freeze, require
from ..cart.batchtopk_study import identity, verified_file, plan_for, quality_metrics
from ..cart.decoder_check import cells
from ..feature_distillation.online import timing
from ..feature_distillation.core import costs
from . import sources as S, models as M
from .controls import controls

DIAG = ("centered", "classifier")


def folder(raw, j, i):
    return raw / f"cell-{j}" / str(i)


def audit(raw, cfg, j):
    checks = {}
    for i in range(-1 if j >= 46 else 0, 5):
        root = folder(raw, j, i)
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "source.json").exists():
            if j < 46:
                src, rows = S.replay(raw, cfg, j, i)
                save_json(root / "history.json", rows)
                src["history"] = digest(root / "history.json")
            else:
                src = S.t4(raw, cfg, j, i, root)
            save_json(root / "source.json", src)
        checks[str(i)] = digest(root / "source.json")
        print(j, i, checks[str(i)], flush=True)
    freeze(raw / f"audit-{j}.json", checks)


def source(raw, j, i):
    key = read_json(raw / f"audit-{j}.json")[str(i)]
    return read_json(verified_file(folder(raw, j, i) / "source.json", key))


def candidates(cfg):
    return {identity([f, o]): (f, o) for f, opts in cfg["grid"].items() for o in opts}


def pilot(raw, cfg):
    profiles = []
    for j, (d, s, f) in enumerate(cells(cfg)):
        if f not in ("raw", "oa"):
            continue
        src = source(raw, j, -1 if j >= 46 else 0)
        x, y, _ = S.inputs(src, "fit")
        for family, opts in cfg["grid"].items():
            start = time.monotonic()
            model = M.train(family, opts[0], 4041, x[:2048], y[:2048])
            require(M.predict(model, x[:32]).shape == y[:32].shape, "pilot output")
            profiles.append(
                dict(
                    cell=j,
                    family=family,
                    seconds=time.monotonic() - start,
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
    require(max(r["rss_kib"] for r in profiles) < 7000000, "pilot memory")
    save_json(raw / "pilot.json", profiles)


def config(family, opts, seed, src, cfg):
    return dict(family=family, options=opts, seed=seed, source=identity(src), plan=identity(cfg))


def fit(raw, cfg, j, i, dev=False):
    src = source(raw, j, i)
    root = folder(raw, j, i)
    seed = src["entry"]["tree_seed"]
    banks = {r: S.inputs(src, r) for r in S.ROLES[:2]}
    x, y, t = banks["fit"]
    configs = candidates(cfg)
    rows = []
    keys = list(configs) if dev else read_json(raw / f"screen-{j}.json")["finalists"]
    for key in keys:
        f, opts = configs[key]
        model, rec = M.checkpoint(root / (key + ".joblib"), config(f, opts, seed, src, cfg), x, y)
        common = dict(replica=max(i, 0), family=f, config=key, options=opts, checkpoint=rec) | M.cost(model)
        for split, b in banks.items():
            rows.append(common | dict(split=split) | M.measure(model, b, src["scale"]))
        print("screen" if dev else "fit", j, i, f, key, rec["seconds"], flush=True)
    if dev:
        selected = [k for f in cfg["grid"] for k in M.finalists([r for r in rows if r["family"] == f])]
        require(len(set(selected)) == len(selected), "duplicate finalists")
        freeze(raw / f"screen-{j}.json", dict(finalists=selected, development=rows, source=identity(src)))
    else:
        freeze(root / "validation.json", rows)


def selection(raw, cfg, j):
    screen = read_json(raw / f"screen-{j}.json")
    grid = candidates(cfg)
    rows = []
    hashes = {}
    for i in range(5):
        src = source(raw, j, i)
        path = folder(raw, j, i) / "validation.json"
        records = read_json(path)
        require(
            [(r["config"], r["split"]) for r in records]
            == [(k, s) for k in screen["finalists"] for s in S.ROLES[:2]],
            "missing finalists",
        )
        for r in records:
            family, opts = grid[r["config"]]
            require(
                r["replica"] == i
                and r["family"] == family
                and r["options"] == opts
                and r["checkpoint"]["binding"] == config(family, opts, src["entry"]["tree_seed"], src, cfg),
                "invalid trial",
            )
        rows += records
        hashes[str(i)] = digest(path)
    selected = {f: M.choose([r for r in rows if r["family"] == f], 5) for f in cfg["grid"]}
    return dict(
        choices=selected,
        overall=M.choose(rows, 5),
        options={k: list(grid[k]) for k in screen["finalists"]},
        validation=hashes,
        screen=identity(screen),
        audit=digest(raw / f"audit-{j}.json"),
        config=digest(raw / "config.yaml"),
    )


def hardware():
    return next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )


def storage(module):
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


@torch.inference_mode()
def benchmark(net, pre, enc, x, z, models):
    result = {}
    require(torch.get_num_threads() == 1, "threads")
    for n in (1, 256):
        a = x[:n]
        h = pre(a)
        code = enc(h).numpy()
        flips = int(np.count_nonzero((code != 0) != (z[:n] != 0)))
        shared = dict(
            teacher_us=timing(net, a)["us"],
            prefix_us=timing(pre, a)["us"],
            encoder_us=timing(enc, h)["us"],
            flips=flips,
        )
        for k, m in models.items():

            def read(b):
                return M.predict(m, b)

            def full(b):
                return read(enc(pre(b)).numpy())

            error = np.max(np.abs(full(a) - read(z[:n])))
            valid = not flips and np.allclose(code, z[:n], rtol=2e-5, atol=2e-5) and error <= 2e-4
            result.setdefault(k, {})[str(n)] = shared | dict(
                readout_us=timing(read, code)["us"],
                complete_us=timing(full, a)["us"],
                qualified=bool(valid),
                max_error=float(error),
            )
    return result


def evaluate(raw, cfg, j, i, seal):
    root = folder(raw, j, i)
    src = source(raw, j, i)
    testfile = root / "evaluated.json"
    if testfile.exists():
        require(read_json(testfile)["seal"] == identity(seal), "stale evaluation")
        return
    if j >= 46:
        extra = S.t4(raw, cfg, j, i, root, True)
        require(
            extra["entry"] == src["entry"] and extra["teacher_sha256"] == src["teacher_sha256"],
            "T4 TEST pairing",
        )
        evalsrc = extra
        ids = S.data.checked_ids(Path(os.environ["MLP_RUNS"]) / S.parent(cfg)[1]["majority"] / "data", "test")
        x = torch.from_numpy(S.data.decode(ids[:256]).astype("f"))
    else:
        evalsrc = src
        x = torch.from_numpy(S.study.read_bank(src["banks"]["test"]["original"])[0][:256].copy())
    test = S.inputs(evalsrc, "test")
    net, pre, enc = S.deployment(src, cfg)
    size = costs(pre, enc, net) | dict(
        prefix_bytes=storage(pre), encoder_bytes=storage(enc), teacher_bytes=storage(net)
    )
    size = {k: v for k, v in size.items() if not k.startswith("total_")}
    size = {k.replace("g_", "teacher_", 1) if k.startswith("g_") else k: v for k, v in size.items()}
    rows = []
    models = {}
    val = read_json(verified_file(root / "validation.json", seal["validation"][str(i)]))
    for r in val:
        if r["split"] != "validation":
            continue
        rec = r["checkpoint"]
        model = joblib.load(verified_file(rec["path"], rec["sha256"]))
        models[r["config"]] = model
        rows.append(r | dict(split="test") | M.measure(model, test, src["scale"]))
    banks = {r: S.inputs(src, r) for r in S.ROLES[:2]} | dict(test=test)
    X, y, t = banks["fit"]
    if t.ndim == 1:
        for key in sorted(set(seal["choices"]["cart"].values())):
            _, opts = candidates(cfg)[key]
            for f in DIAG:
                binding = config(f, opts, src["entry"]["tree_seed"], src, cfg)
                k = identity([f, opts])
                model, rec = M.checkpoint(root / (k + ".joblib"), binding, X, y)
                for role, b in banks.items():
                    rows.append(
                        dict(
                            family=f,
                            options=opts,
                            config=k,
                            control=key,
                            replica=i,
                            split=role,
                            checkpoint=rec,
                        )
                        | M.cost(model)
                        | M.measure(model, b, src["scale"], f)
                    )
    times = benchmark(net, pre, enc, x, test[0], models)
    constants = {
        role: quality_metrics(np.broadcast_to(y.mean(0, dtype="d"), b[1].shape), *b[1:], src["scale"])
        for role, b in banks.items()
    }
    save_json(
        testfile,
        dict(
            rows=rows,
            seal=identity(seal),
            size=size,
            timing=times,
            constant=constants,
            cpu=hardware(),
            host=os.uname().nodename,
            job=os.environ["SLURM_JOB_ID"],
            test_source=evalsrc if j >= 46 else None,
        ),
    )


def worker(raw, cfg, stage, j):
    if stage == "index":
        S.historical_index(raw, cfg)
        freeze(raw / "controls.json", controls())
    elif stage == "audit":
        audit(raw, cfg, j)
    elif stage == "pilot":
        pilot(raw, cfg)
    elif stage == "screen":
        require(len(read_json(raw / "pilot.json")) == 100, "pilot")
        fit(raw, cfg, j, -1 if j >= 46 else 0, True)
    elif stage == "fit":
        for i in range(5):
            fit(raw, cfg, j, i)
    elif stage == "test":
        seal = selection(raw, cfg, j)
        freeze(raw / f"choices-{j}.json", seal)
        for i in range(5):
            evaluate(raw, cfg, j, i, seal)
    elif stage == "report":
        from .report import report

        report(raw, cfg, Path(read_json(raw / "manifest.json")["bundle"]))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    stage = sys.argv[1]
    raw = Path(sys.argv[2])
    torch.set_num_threads(1)
    j = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    verified_file(raw / "config.yaml", read_json(raw / "manifest.json")["config_sha256"])
    with lock(raw / f"{stage}-{j}.lock"):
        try:
            worker(raw, plan_for(raw), stage, j)
        except Exception:
            save_json(
                raw / f'failure-{stage}-{j}-{os.environ["SLURM_JOB_ID"]}.json',
                dict(trace=traceback.format_exc(), stage=stage, index=j),
            )
            raise
