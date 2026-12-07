"""Version 4 development checkpoint policy and equivalent-pass scheduling."""

import math


def schedule_for_rows(settings, epochs, rows):
    """Sample with replacement, converting each requested pass to draws."""
    batch = settings["batch"]
    conversions = {
        "steps": "maximum", "min_steps": "minimum", "lr_warmup": "lr_warmup",
        "sparsity_warmup": "sparsity_warmup", "eval_every": "evaluate",
        "patience_steps": "patience", "dead_after": "dead_window",
        "recycle_every": "recycle_every",
    }
    converted = {}
    for key, setting in conversions.items():
        draws = math.ceil(epochs[setting] * rows)
        converted[key] = draws if key == "dead_after" else math.ceil(draws / batch)
    if min(converted["steps"], converted["eval_every"], converted["patience_steps"]) < 1:
        raise ValueError("Training, evaluation and patience budgets must be positive")
    if not 0 <= converted["min_steps"] <= converted["steps"]:
        raise ValueError("Invalid training minimum")
    return settings | converted | {"schema": 4, "fit_rows": rows, "epoch_plan": epochs}


def selection_indices(history, settings, tolerance):
    """Track feasible fidelity, unconstrained fidelity and closest fallback."""
    start = max(settings["lr_warmup"], settings.get("selection_warmup", settings["sparsity_warmup"]))
    eligible = [i for i, h in enumerate(history) if h["step"] >= start]
    if not eligible:
        return {"selected": None, "unconstrained": None, "feasible": None,
                "fallback": None, "reason": "warmup"}
    loss = lambda i: history[i]["select"]["main"]
    gap = lambda i: abs(history[i]["select"]["l0"] - settings["k"])
    feasible = [i for i in eligible if settings.get("dense") or gap(i) <= tolerance * settings["k"]]
    unconstrained = min(eligible, key=loss)
    fallback = min(eligible, key=lambda i: (gap(i), loss(i)))
    best = min(feasible, key=loss) if feasible else None
    return {"selected": best if best is not None else fallback,
            "unconstrained": unconstrained, "feasible": best, "fallback": fallback,
            "reason": "feasible_fidelity" if best is not None else "activity_fallback"}
