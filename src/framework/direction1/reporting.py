"""Publish two figures and one comparison table from locked measurements."""

import csv
from datetime import datetime, timezone
import re
import shutil
from pathlib import Path

from src.framework.direction1.artifacts import atomic, read_json, save_json
from src.framework.direction1.run import lock

NAMES = {"teacher": "Teacher", "raw": "Raw tree", "sae": "SAE", "tc": "TC",
         "output_aware_sae": "Output-aware SAE", "joint": "Joint SAE + TC"}


def report(run, config):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    metadata = read_json(run / "run.json")
    bundle = Path(metadata["bundle"]) if metadata["bundle"] else run / "report"
    bundle.mkdir(exist_ok=True)
    with lock(bundle / ".report.lock"):
        if (bundle / "SUMMARY.md").exists():
            return
        if not (run / "evaluation.json").exists():
            raise ValueError("Final locked evaluation is missing")
        figures = bundle / "figures"
        figures.mkdir(exist_ok=True)
        rows = list(csv.DictReader((run / "metrics.csv").open()))
        batches = config["timing"]["batches"]
        colors = dict(zip(NAMES, ("#222222", "#777777", "#1b77aa", "#dd8215", "#228257", "#994b93")))

        def draw(axes, value, label, include_teacher):
            for family, name in NAMES.items():
                if family == "teacher" and not include_teacher:
                    continue
                group = [row for row in rows if row["family"] == family]
                axes.scatter([float(row[value]) for row in group], [float(row["test_nmse"]) for row in group],
                             color=colors[family], label=name, marker="D" if family == "teacher" else "o",
                             alpha=0.82)
            axes.set_xscale("log")
            axes.set_xlabel(label)
            axes.grid(alpha=0.2)

        def save(fig, name):
            for suffix in ("png", "pdf"):
                atomic(figures / f"{name}.{suffix}",
                       lambda target: fig.savefig(target, format=suffix, dpi=300))
            plt.close(fig)

        figure, axes = plt.subplots(figsize=(7, 4.3), layout="constrained")
        draw(axes, "nodes", "Total tree nodes (internal + leaves)", False)
        axes.set_ylabel("Held-out final-logit NMSE")
        axes.legend(fontsize=8)
        save(figure, "error-vs-nodes")
        figure, axes = plt.subplots(1, len(batches), figsize=(4.9 * len(batches), 4.3),
                                    layout="constrained", sharey=True, squeeze=False)
        for index, (size, ax) in enumerate(zip(batches, axes[0])):
            draw(ax, f"latency_us_{size}", "Median full-pipeline latency (µs)", True)
            ax.set_title(f"CPU batch {size}")
            if index == 0:
                ax.set_ylabel("Held-out final-logit NMSE")
                ax.legend(fontsize=8)
        save(figure, "error-vs-latency")

        for name in ("config.yaml", "data.json", "teacher.json", "selection_lock.json",
                     "trials.csv", "metrics.csv", "timing.json", "evaluation.json"):
            shutil.copyfile(run / name, bundle / name) if bundle != run else None
        teacher = read_json(run / "teacher.json")
        eval_meta = read_json(run / "evaluation.json")
        selection = read_json(run / "selection_lock.json")
        labels = selection["candidates"]
        matched = selection["matched_candidates"]
        representatives = {"teacher": "teacher", **matched}
        by_id = {row["candidate"]: row for row in rows}
        min_nodes = min(int(by_id[path]["nodes"]) for path in matched.values())
        smallest = ", ".join(NAMES[family] for family, path in matched.items()
                             if int(by_id[path]["nodes"]) == min_nodes)
        replacements = [by_id[path] for path in matched.values()]
        speed_counts = {size: sum(float(row[f"speedup_{size}"]) > 1 for row in replacements)
                        for size in batches}
        faster = ", ".join(f"{count}/{len(replacements)} at batch {size}" for size, count in speed_counts.items())
        batch_titles = " | ".join(f"Latency ×{size} (µs) / speedup" for size in batches)
        table = [f"| Method | Encoder width / TopK | TEST NMSE / MSE | Nodes | {batch_titles} |",
                 "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in batches) + " |"]
        for family, artifact in representatives.items():
            row = next(r for r in rows if r["candidate"] == artifact)
            settings = next((r["feature"] for r in labels if r["artifact"] == artifact), None)
            features = f"{settings['width']} / {settings['k'] or 'untruncated'}" if settings else "—"
            latency = " | ".join(f"{float(row[f'latency_us_{size}']):.1f} / {float(row[f'speedup_{size}']):.2f}×"
                                 for size in batches)
            table.append(f"| {NAMES[family]} | {features} | {float(row['test_nmse']):.4f} / "
                         f"{float(row['test_mse']):.4g} | {row['nodes'] if family != 'teacher' else '—'} | {latency} |")
        data = read_json(run / "data.json")
        sizes = data["counts"]
        settings = config["data"]
        text = (
            "# Direction 1 — two-layer teacher\n\n"
            f"Signed DNF with {settings['input_dim']} inputs, {settings['clauses']} clauses and "
            f"{settings['relevant']} relevant variables. The {settings['input_dim']} → "
            f"{config['teacher']['hidden']} → 2 teacher uses one hidden ReLU and final logits. "
            f"FIT / SELECT / TEST contain {sizes['fit']:,} / {sizes['select']:,} / {sizes['test']:,} "
            f"unique inputs. Teacher SELECT balanced accuracy was {teacher['select_balanced_accuracy']:.2%}; "
            f"TEST accuracy was {eval_meta['teacher_test_accuracy']:.2%}.\n\n"
            f"The table compares the smallest tree from each family at a shared SELECT NMSE ceiling "
            f"of {selection['matched_select_nmse']:.4f}. {smallest} reached the minimum of {min_nodes} nodes at that "
            f"ceiling. The measured full pipeline beat native CPU latency for {faster}. "
            "The figures include the locked validation frontier and feature-seed repeats. These repeats share one teacher. "
            "The deployment path uses only the encoder and optimized CART predictor.\n\n"
            + "\n".join(table) + "\n\n"
            "![Final output error versus total tree size](figures/error-vs-nodes.png)\n\n"
            "![Final output error versus complete CPU inference latency](figures/error-vs-latency.png)\n\n"
            "[Figure 1 PDF](figures/error-vs-nodes.pdf) · [Figure 2 PDF](figures/error-vs-latency.pdf) · "
            "[Locked TEST metrics and operation counts](metrics.csv) · [All trials](trials.csv) · "
            "[Timing repetitions and percentiles](timing.json) · [Selection lock](selection_lock.json) · "
            "[Frozen configuration](config.yaml) · [Formula and split hashes](data.json) · "
            "[Teacher training](teacher.json)\n\n"
            "Operation counts distinguish dense MACs, centering, ReLU, scores processed by stable TopK "
            "sorting, average path comparisons, and worst-case path comparisons. CPU latency includes "
            "tensor/array conversion and tree prediction from a common contiguous float32 input. "
            "The full teacher uses Torch, and CART uses sklearn's compiled predictor. "
            "The measurement covers neither GPU inference nor data generation.\n\n"
            f"Raw artifacts and selected replacement paths are rooted at `{run}`.\n"
        )
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if not (bundle / link).is_file():
                raise ValueError(f"Missing report link {link}")
        atomic(bundle / "SUMMARY.md", lambda target: target.write_text(text))
        save_json(bundle / "report_status.json", {"status": "generated",
                  "utc": datetime.now(timezone.utc).isoformat()})
