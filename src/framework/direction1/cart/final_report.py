"""Post-lock, read-only historical comparison and paired final-output tables."""

import ast
import csv
import os
from pathlib import Path

from .batchtopk_sources import verified_file
from .joint_report import CAPTION
from .report import write_csv
from .site_sources import require


def parity(rows, previous):
    def key(r):
        return tuple(
            str(r[k]) if r[k] is not None else ""
            for k in (
                "dataset",
                "site",
                "replication",
                "seed",
                "tree_seed",
                "study",
                "budget",
                "min_samples_leaf",
                "split",
            )
        )

    archive = {key(r): r for r in previous if r["objective"] == "joint"}
    result = []
    for r in rows:
        if r["objective"] != "joint_logits":
            continue
        old = archive.pop(key(r))
        require(
            ast.literal_eval(old["options"]) == r["options"],
            "Historical options differ",
        )
        result.append(
            {
                k: r[k]
                for k in (
                    "dataset",
                    "site",
                    "replication",
                    "seed",
                    "tree_seed",
                    "study",
                    "budget",
                    "options",
                    "split",
                )
            }
            | {
                k: r[k] - float(old[k])
                for k in (
                    "accuracy",
                    "agreement",
                    "nmse",
                    "depth",
                    "nodes",
                    "leaves",
                    "mse",
                )
            }
        )
    require(result and not archive, "Partial parity comparison")
    return result


def publish(bundle, plan, rows, paired, figures):
    reference = Path(os.environ["MLP_POOL_ROOT"]) / "results" / plan["reference"] / "metrics.csv"
    with verified_file(reference, plan["reference_metrics"]).open() as f:
        checks = parity(rows, csv.DictReader(f))
    write_csv(bundle / "historical-parity.csv", checks)
    lines = [
        "# Final-output supervision for CART",
        "",
        CAPTION,
        "",
        (
            "Both dictionaries reconstruct the chosen site and regress the full final output with independent affine heads on one code. "
            "The probability decoder has no softmax. NMSE uses each training target’s FIT population variance. "
            "All trees predict teacher logits. Accuracy compares against labels and agreement compares against the teacher. "
            "A common per-example logit shift leaves probabilities unchanged."
        ),
        "",
        (
            "This exploratory study uses previously assessed TEST splits. Validation choices were locked before TEST. "
            "Five paired replicas share one teacher per dataset. Differences subtract JOINT_logits from JOINT within seed and show mean ± sample SD."
        ),
        "",
    ]
    for d in plan["datasets"]:
        for site in plan["inventory"]:
            lines.extend(
                [
                    f"## {d.upper()} · {site}",
                    "",
                    "| Sweep | Cap | Pairs | Δ accuracy (pp) | Δ logit NMSE | Δ realized depth | Δ nodes |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for sweep, budgets in (
                ("depth", (4, 8, 12, 16)),
                ("leaf", (16, 64, 256, 1024)),
            ):
                for budget in budgets:
                    (r,) = [
                        r
                        for r in paired
                        if (
                            r["dataset"],
                            r["site"],
                            r["split"],
                            r["study"],
                            r["budget"],
                        )
                        == (d, site, "test", sweep, budget)
                    ]
                    values = [
                        f"{r[k]:+.4g} ± {r[k + '_sd']:.3g}" for k in ("accuracy_pp", "nmse", "depth", "nodes")
                    ]
                    lines.append(f"| {sweep} | {budget} | {r['n']} | " + " | ".join(values) + " |")
            lines.append("")
    lines.extend(
        [
            "[All paired budgets](paired-aggregates.csv) · [Per-seed differences](paired-deltas.csv) · [TC comparisons](tc-aggregates.csv) · [Operating points](validation-selected.csv) · [Historical parity](historical-parity.csv) · [Dictionary diagnostics](dictionary-quality.csv)",
            "",
        ]
    )
    for name in figures:
        lines.extend([f"![{name}](figures/{name}.png)", f"[Vector PDF](figures/{name}.pdf)", ""])
    (bundle / "SUMMARY.md").write_text("\n".join(lines))
