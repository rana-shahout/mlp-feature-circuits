"""Single-thread synchronous CPU timing with qualification at the measured batch size."""

from time import perf_counter_ns
import platform
from statistics import median
import torch
from torch import nn
from ..artifacts import digest, save_json
from ..cart.site_sources import require
from ..cart.batchtopk_sources import verified_file
from . import core as C, sources as S, students as G


def timing(model, x):
    for _ in range(10):
        model(x)
    times = []
    for _ in range(51):
        start = perf_counter_ns()
        model(x)
        times.append((perf_counter_ns() - start) / 1000)
    return dict(us=median(times), samples=times)


@torch.inference_mode()
def benchmark(net, pre, enc, g, b):
    require(torch.get_num_threads() == 1, "thread mismatch")
    full = nn.Sequential(pre, enc, g)
    rows = []
    for batch in (1, 256):
        flips = 0
        value = error = 0.0
        boundary = 0.0
        ok = True
        for x, z in zip(b["x"][:4096].split(batch), b["z"][:4096].split(batch)):
            u = pre(x)
            actual = enc(u)
            mask = (actual != 0) != (z != 0)
            flips += int(mask.sum())
            if mask.any() and hasattr(enc, "scores"):
                boundary = max(boundary, float((enc.scores(u)[mask] - enc.cutoff).abs().max()))
            value = max(value, float((actual - z).abs().max()))
            y = g(z)
            out = full(x)
            error = max(error, float((out - y).abs().max()))
            ok = (
                ok
                and torch.allclose(actual, z, atol=2e-5, rtol=2e-5)
                and torch.allclose(out, y, atol=2e-4, rtol=2e-4)
                and torch.equal(out.argmax(1), y.argmax(1))
            )
        qualified = ok and flips == 0
        x = b["x"][:batch]
        entry = dict(
            batch=batch,
            host=platform.node(),
            cpu=next(
                line.split(":")[1].strip()
                for line in open("/proc/cpuinfo")
                if line.startswith("model name")
            ),
            qualified=qualified,
            flips=flips,
            margin=boundary,
            feature_error=value,
            logit_error=error,
            teacher=timing(net, x),
        )
        if qualified:
            entry.update(g=timing(g, b["z"][:batch]), online=timing(full, x))
        rows.append(entry)
    return rows


def evaluate(raw, cfg, cell):
    lock = S.check_seal(raw)
    d, s, f, i = cell
    folder = S.cellpath(raw, cell)
    verified_file(folder / "fits.json", lock["files"][folder.name])
    verified_file(raw / "shortlist.json", lock["shortlist"])
    picks = lock["winners"][G.name(cell)]
    rows = G.checked(folder)
    S.cache(raw, cfg, cell, True)
    net, enc, model, splits, v = G.inputs(raw, cfg, cell, True)
    observed = list(G.measure(cfg, cell, net, enc, model, splits, v))
    profile = []
    for a in rows:
        if a["split"] != "validation" or a["route"] != "student":
            continue
        b = splits["test"]
        g = C.mlp(b["z"].size(1), a["shape"], b["y"].size(1))
        g.load_state_dict(torch.load(a["path"], weights_only=True, map_location="cpu"))
        g.eval().requires_grad_(False)
        observed.extend(
            G.measure(
                cfg,
                cell,
                net,
                enc,
                model,
                splits,
                v,
                g,
                a["shape"],
                {k: a[k] for k in ("path", "sha256", "lr", "ridge")},
            )
        )
        if (
            not a["shape"]
            or any(p["shape"] == a["shape"] for p in picks.values())
            or a
            == min(
                (r for r in rows if r["route"] == "student" and r["split"] == "validation"),
                key=lambda r: r["nmse"],
            )
        ):
            profile.extend(
                [
                    dict(cell=list(cell), shape=a["shape"], **r)
                    for r in benchmark(net, C.parts(net, s)[0], enc, g, b)
                ]
            )
    save_json(
        folder / "test-results.json",
        dict(
            rows=observed,
            timing=profile,
            lock=digest(raw / "seal.json"),
            test=digest(folder / "test-cache.json"),
        ),
    )
