"""Prespecified development, independent confirmation and deletion paths."""

from fractions import Fraction
from statistics import mean, stdev
from .artifacts_local import compact
from ..artifacts import save_json


def score(rows, role="width"):
    return mean(r["measurements"][role]["score"] for r in rows)


def meets(value, target, reg):
    # Classification rates have integer numerators. One example is at least
    # 1/25000 here. Round away sub-picopoint arithmetic noise only.
    return value <= target if reg else round(value - target, 12) >= 0


def cutoff(reference, floor, gap, rows, replicas):
    total = rows * replicas
    return float(max(Fraction(str(floor)), Fraction(round(reference * total), total) - Fraction(str(gap))))


def passes(rows, target, reg):
    return sum(meets(r["measurements"]["width"]["score"], target, reg) for r in rows)


def refine(widths, success):
    for w in widths:
        success(w)
    for a, b in zip(widths, widths[1:]):
        if b - a > 1:
            success((a + b) // 2)

    def first():
        return min((w for w in sorted(seen) if success(w)), default=None)

    seen = set(widths) | {(a + b) // 2 for a, b in zip(widths, widths[1:])}
    while (hi := first()) is not None:
        lo = max((n for n in seen if n < hi), default=-1)
        if hi - lo > 1:
            mid = (hi + lo) // 2
            success(mid)
            seen.add(mid)
        else:
            for w in range(max(0, hi - 3), min(max(widths), hi + 3) + 1):
                success(w)
                seen.add(w)
            if first() == hi:
                break
    return first()


def search(st):
    cfg = st.cfg
    seeds = cfg["seeds"]
    reg = st.reg
    sign = -1 if reg else 1

    def screen(w, rate):
        return [st.fit(w, s, rate) for s in seeds["screen"]]

    wide = {lr: [screen(w, lr) for w in cfg["wide"]] for lr in st.rates}
    lr = max(st.rates, key=lambda a: (sign * mean(score(g, "tune") for g in wide[a]), -a))
    ref = max(cfg["wide"], key=lambda w: (sign * score(screen(w, lr)), -w))
    wide_score = score(screen(ref, lr))
    threshold = lambda gap: (
        st.floor if reg else cutoff(wide_score, st.floor, gap, len(st.width[0]), len(seeds["screen"]))
    )
    target = threshold(cfg["gap"])
    feasible = meets(wide_score, st.floor, reg)
    dev = {}

    def ok(w):
        if w not in dev:
            dev[w] = screen(w, lr)
        return meets(score(dev[w]), target, reg)

    start = refine(cfg["widths"], ok)
    trend = sorted(dev)
    dips = [[a, b] for a, b in zip(trend, trend[1:]) if sign * (score(dev[b]) - score(dev[a])) < 0]
    confirmed = {}

    def confirm(w):
        if w not in confirmed:
            confirmed[w] = [st.fit(w, s, lr, "confirm") for s in seeds["paired"]]
        return confirmed[w]

    def count(rows):
        return passes(rows, target, reg)

    def reliable(rows):
        return count(rows) >= cfg["reliable"]

    confirm(ref)
    w = start if start is not None and feasible else ref

    def around(w):
        for j in [w, max(0, w - 1), w + 1]:
            confirm(j)

    around(w)
    resolved = False
    if feasible:
        for _ in range(cfg["max_boundary_moves"]):
            around(w)
            if not reliable(confirm(w)):
                w += 1
            elif w and reliable(confirm(w - 1)):
                w -= 1
            else:
                resolved = True
                break
        if not resolved:
            w = min((n for n, g in confirmed.items() if reliable(g)), default=ref)
            around(w)
    scratch = w
    development = st.fit(w, seeds["development"], lr, "development")
    chosen = confirm(w)
    route = "scratch"
    steps = []
    for step in range(cfg["max_compression_steps"]):
        if w == 0 or (w == 1 and st.depth == 4):
            break

        def shrink(parent, layer):
            return st.fit(
                w - 1, parent["identity"]["seed"], lr * 0.25, f"delete{step}-{layer}", parent, layer
            )

        options = {}
        for layer in ([0, 1, 2, None] if st.depth == 4 else [None]):
            group = [shrink(p, layer) for p in chosen]
            options[str(layer)] = group
        confirm(w - 1)
        steps.append(
            dict(
                parent_width=w,
                options={k: compact(g) for k, g in options.items()},
                passes={k: count(g) for k, g in options.items()},
            )
        )
        if not feasible or not reliable(options["None"]):
            break
        development = shrink(development, None)
        chosen = options["None"]
        w -= 1
        route = "compression"
        around(w)
    imperfect = None
    if st.task == "mnist":
        a, b = cfg["imperfect_band"]
        choices = sorted((n for n in dev if n < w and all(r["converged"] for r in dev[n])), reverse=True)

        def distance(gap):
            return max(0, a - gap, gap - b)

        for n in choices:
            rows = confirm(n)
            if not all(r["converged"] for r in rows):
                continue
            gap = wide_score - score(rows)
            if imperfect is None or distance(gap) < distance(imperfect["gap"]):
                imperfect = dict(width=n, gap=gap, matched=a <= gap <= b)
            if a <= gap <= b:
                break

    def pack(g):
        return dict(
            passes=count(g),
            mean=score(g),
            sd=stdev(r["measurements"]["width"]["score"] for r in g),
            models=compact(g),
        )

    info = dict(
        task=st.task,
        cohort_ids={
            key: f"{st.raw.name}/{st.task}/{key}"
            for key in ["development", "wide", "selected", "scratch"] + (["imperfect"] if imperfect else [])
        },
        reference_width=ref,
        reference_mean=wide_score,
        target=target,
        rate=lr,
        sensitivity={
            str(g): dict(
                target=threshold(g),
                selected_passes=passes(chosen, threshold(g), reg),
                eligible=sorted(
                    n for n, rows in confirmed.items() if passes(rows, threshold(g), reg) >= cfg["reliable"]
                ),
            )
            for g in cfg["sensitivity"]
        },
        wide_floor_pass=feasible,
        wide_convergence={
            str(rate): [[r["converged"] for r in group] for group in groups] for rate, groups in wide.items()
        },
        selected_width=w,
        scratch_width=scratch,
        scratch_resolved=resolved,
        route=route,
        qualified=feasible and reliable(chosen),
        constant=st.constant,
        scale=st.scale,
        compression=steps,
        compression_capped=len(steps) == cfg["max_compression_steps"] and steps[-1]["parent_width"] > w,
        screen_start=start,
        nonmonotonic=dips,
        screen={str(n): score(dev[n]) for n in trend},
        confirmations={str(n): pack(g) for n, g in sorted(confirmed.items())},
        development=compact([development])[0],
        wide=pack(confirm(ref)),
        selected=pack(chosen),
        imperfect=imperfect,
    )
    if imperfect:
        imperfect.update(pack(confirm(imperfect["width"])))
    save_json(st.root / "lock.json", info)
    return info
