"""Render the Phase 4 supplement from locked confirmations on ORCD."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("direction1/paired-readouts")
RUN = "20261218t135123z-d3cebbde-916f-4fb0-8a66-dda882cbffe3"
BUNDLE = ROOT / "results" / STUDY / RUN
OUT = ROOT / "figures" / STUDY / "matched-mlp-width"
PANELS = [(9, 7), (11, 8), (23, 17)]
METHODS = ["RAW", "L1", "Random", "SAE", "TC", "JOINT"]
COLORS = ["#252525", "#048472", "#747b8f", "#1976ba", "#c95a00", "#76349b"]


def load(path):
    return json.loads(path.read_bytes())


def verified_data():
    meta = load(BUNDLE / "metadata.json")
    assert meta["status"] == "completed" and meta["run_id"] == RUN
    config = (BUNDLE / "config.yaml").read_bytes()
    assert hashlib.sha256(config).hexdigest() == meta["config_sha256"]
    cfg = yaml.safe_load(config)
    pairs = list(zip(cfg["seeds"], cfg["readout"], strict=True))
    assert len(set(pairs)) == 5
    raw = Path(meta["raw"])
    ledger = load(raw / "ledger.json")["files"]
    keys = {("RAW", 27, 0), ("L1", 9, 0)}
    keys.update((m, w, k) for w, k in PANELS for m in METHODS[2:])
    values = {key: {} for key in keys}
    for row in load(raw / "records.json"):
        key = row["method"], row["width"], row["k"]
        if key not in keys:
            continue
        pair = row["seed"], row["readout_seed"]
        name = f'{row["index"]}/train-{pairs.index(pair)}.json'
        data = (raw / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == ledger[name][1]
        rec = json.loads(data)
        assert tuple(rec["key"]) == key and (rec["encoder_seed"], rec["seed"]) == pair
        assert rec["hashes"]["STUDENT_VAL"] == row["hashes"]["STUDENT_VAL"]
        locked = load(raw / str(row["index"]) / "lock.json")
        assert [v["width"] for v in rec["results"]] == sorted(set(locked)) == locked
        scores = {v["width"]: v["accuracy"] for v in rec["results"]}
        assert scores == {v["width"]: v["accuracy"] for v in row["results"]
                          if v["family"] == "mlp"}
        for width, score in scores.items():
            group = values[key].setdefault(width, {})
            assert pair not in group and 0 <= score <= 1
            group[pair] = score
    widths = sorted(set.intersection(*(set(v) for v in values.values())))
    assert set(cfg["common"]) <= set(widths)
    points = {}
    for key, groups in values.items():
        for width in widths:
            scores = np.array([groups[width][p] for p in pairs]) * 100
            points[key, width] = (scores.mean(), scores.std(ddof=1), *scores)
    checked = set()
    with (BUNDLE / "metrics.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["family"] != "mlp":
                continue
            key = r["method"], int(r["width"]), int(r["k"])
            point = key, int(r["setting"])
            if point not in points:
                continue
            j = pairs.index((int(r["seed"]), int(r["readout_seed"])))
            mean, sd, *scores = points[point]
            expected = [float(r[f]) * 100 for f in ("mean", "sd", "readout_accuracy")]
            np.testing.assert_allclose([mean, sd, scores[j]], expected, atol=1e-10, rtol=0)
            assert (point, j) not in checked
            checked.add((point, j))
    assert len(checked) == 5 * len(points)
    print(len(checked), "verified confirmations at widths", widths)
    return pairs, widths, points


def render():
    pairs, widths, points = verified_data()
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(19, 7))
    fig.subplots_adjust(left=.07, right=.99, bottom=.19, top=.78, wspace=.09)
    with (OUT / "accuracy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["panel", "panel_encoder_width", "panel_k", "method",
                         "mlp_hidden_width", "mean_pct", "sample_sd_pp",
                         *[f"accuracy_pct_{a}_{b}" for a, b in pairs]])
        for letter, ax, (w, k) in zip("abc", axes, PANELS, strict=True):
            ax.set_title(f"({letter})   Width {w}, K = {k}")
            ax.set_xscale("log", base=2)
            ax.set_xticks(widths, widths, fontsize=16)
            ax.axhline(99, ls="--", color="#424242", lw=1.6)
            for i, method in enumerate(METHODS):
                key = {"RAW": ("RAW", 27, 0), "L1": ("L1", 9, 0)}.get(method, (method, w, k))
                label = "Oracle L1" if method == "L1" else method
                rows = [points[key, x] for x in widths]
                for x, row in zip(widths, rows):
                    writer.writerow([letter, w, k, label, x, *[f"{v:.12g}" for v in row]])
                mean, sd = np.array(rows).T[:2]
                ax.errorbar(widths, mean, yerr=sd, color=COLORS[i], label=label,
                            marker="oDs^vP"[i], mec="white" if i else COLORS[i],
                            mfc=COLORS[i] if i else "none", mew=.8 if i else 1.6,
                            ms=[15, 11, 9, 9, 8, 10][i],
                            elinewidth=1.5, capsize=4)
    axes[0].set_ylabel("Ground-truth validation accuracy (%)")
    fig.supxlabel("Downstream MLP hidden width (log₂ scale)", y=.065, fontsize=22)
    fig.text(.53, .008, "Mean ± sample SD across five paired seeds     •     Dashed line at 99%",
             ha="center", fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"accuracy.{ext}", metadata={"CreationDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    with plt.style.context(ROOT / ".agents/skills/research-figures/assets/research.mplstyle"):
        render()
