"""Audit existing dictionaries and report locked validation-campaign measurements."""

from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import statistics
import subprocess

import joblib
import numpy as np
import torch

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.evaluation import timer
from src.framework.direction1.models import FeatureLearner
from src.framework.direction1.run import config_for, csv_write, load_teacher, lock, split
from src.framework.direction1.trees import costs

from .campaign import FAMILIES, GATES, context


def index_row(bundle, meta):
    root = Path(os.environ["MLP_POOL_ROOT"])/"results"
    index = root/"INDEX.md"
    title = "## Direction 1 — Dictionary Learning v2"
    relative = bundle.relative_to(root)
    with (root/".index.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        text = index.read_text()
        if title not in text:
            header, body = text.split("\n\n",1)
            text = f"{header}\n\n{title}\n\n| Dataset / run | Status | Report |\n| --- | --- | --- |\n\n{body}"
        lines = [line for line in text.splitlines(keepends=True) if f"/{bundle.name}/metadata.json)" not in line]
        point = lines.index("| --- | --- | --- |\n", lines.index(title+"\n"))+1
        link = f"[Summary]({relative}/SUMMARY.md) · [Tree figures]({relative}/figures/trees.pdf)" if (bundle/"SUMMARY.md").exists() else "—"
        lines.insert(point,f'| [{meta["dataset"]} / {bundle.name}]({relative}/metadata.json) | {meta["status"]} | {link} |\n')
        atomic(index,lambda target:target.write_text("".join(lines)))


@torch.inference_mode()
def audit(root):
    meta, _, source, info, data = context(root)
    x = torch.from_numpy(split(source,data,"select")[0])
    y = torch.load(source/"targets.pt", weights_only=True)["select"]
    fit_inputs = torch.from_numpy(split(source,data,"fit")[0])
    vx = float(fit_inputs.var(0,unbiased=False).mean())
    teacher = load_teacher(source,config_for(source),"cpu")
    rows = []
    for family in ("sae","tc","output_aware_sae","joint"):
        for path in sorted((source/family).glob("*/fit-state.pt")):
            encoder_path = path.parent/"encoder.pt"
            if not encoder_path.is_file():
                continue
            encoder = torch.load(encoder_path,weights_only=False)
            state = torch.load(path,weights_only=True,map_location="cpu")
            model = FeatureLearner(x.shape[1],encoder.affine.out_features,encoder.k,encoder.center,
                                   family,y.shape[1])
            model.load_state_dict(state["best"])
            code = model.encoder(x)
            reconstruction = model.reconstruction(code) if model.reconstruction is not None else None
            prediction = model.prediction(code) if model.prediction is not None else None
            rows.append(dict(family=family, checkpoint=str(path), checkpoint_sha=digest(path),
                        width=code.shape[1], k=encoder.k, active=float((code!=0).sum(1).float().mean()),
                        select_inactive=float((~(code!=0).any(0)).float().mean()),
                        input_nmse=None if reconstruction is None else float((reconstruction-x).square().mean()/vx),
                        direct_nmse=None if prediction is None else float((prediction-y).square().mean()/info["fit_logit_variance"]),
                        preservation_nmse=None if reconstruction is None else float((teacher(reconstruction)-y).square().mean()/info["fit_logit_variance"]),
                        input_norms=None if reconstruction is None else model.reconstruction.weight.norm(dim=0).tolist(),
                        output_norms=None if prediction is None else model.prediction.weight.norm(dim=0).tolist(),
                        epochs=state["epoch"], history=state["history"], split="SELECT"))
    save_json(root/"legacy-audit.json", rows)


def anchor_tree(row, family, gate):
    """Select the three anchor seeds, excluding gate ablations."""
    settings = row["settings"]
    return (settings is not None and settings["family"] == family and settings["gate"] == gate
            and row["id"] == f'{family}-{gate}-{settings["seed"]}')


def figures(bundle, metrics, dictionaries, native):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    labels = dict(sae="SAE", tc="TC", oa="Output-aware SAE", joint="Joint")
    colors = dict(zip(GATES, ("#286393","#cc791e","#2a855d","#92458e")))
    folder = bundle/"figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        for ext in ("png","pdf"):
            fig.savefig(folder/f"{name}.{ext}",dpi=300)
        plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for ax, (metric, text) in zip(axes,(("lx","Input NMSE"),("ly","Direct prediction NMSE"),("oa","Teacher-through-reconstruction NMSE"))):
        for gate,color in colors.items():
            for marker, family in zip(("o","s","^","D"), FAMILIES):
                group = [r["select"] for r in dictionaries if r["settings"]["gate"] == gate
                         and r["settings"]["family"] == family and r["select"][metric] is not None]
                if group:
                    ax.scatter([r["l0"] for r in group],[r[metric] for r in group],
                               color=color,marker=marker,alpha=.7,label=f"{labels[family]} / {gate}")
        ax.set(xlabel="Mean deployment L0 (SELECT)",ylabel=text)
        ax.legend(fontsize=6)
    save(fig,"dictionary-quality")

    fig, axes = plt.subplots(2,4,figsize=(14,6.5),layout="constrained",sharex=True)
    for i,family in enumerate(FAMILIES):
        for gate,color in colors.items():
            group = [r for r in dictionaries if r["settings"]["family"]==family and r["settings"]["gate"]==gate]
            for j,row in enumerate(group):
                history = row["history"]
                components = {"sae":(("lx","input"),), "tc":(("ly","direct"),),
                              "oa":(("lx","input"),("oa","preservation")),
                              "joint":(("lx","input"),("ly","direct"))}
                updates = [h["step"] for h in history]
                for (key, label), style in zip(components[family], ("-", "--")):
                    axes[0,i].plot(updates, [h["select"][key] for h in history], color=color,
                                   linestyle=style, alpha=.6, label=f"{gate} {label}" if j==0 else None)
                axes[1,i].plot(updates,[h["train_dead"] for h in history],color=color,alpha=.6)
        axes[0,i].set(title=labels[family],ylabel="SELECT NMSE")
        axes[1,i].set(xlabel="Optimizer updates",ylabel="Training dead fraction")
        axes[0,i].legend(fontsize=7)
    save(fig,"convergence")

    fig, axes = plt.subplots(2,2,figsize=(9,7),layout="constrained",sharex=True,sharey=True)
    raw = [r for r in metrics if r["id"]=="raw"]
    budget_key = lambda r: r["budget"] if r["budget"] is not None else float("inf")
    for ax,family in zip(axes.flat,FAMILIES):
        for gate,color in colors.items():
            groups = {}
            for row in metrics:
                if anchor_tree(row, family, gate):
                    groups.setdefault(row["budget"],[]).append(row)
            points = sorted(groups.values(),key=lambda group:budget_key(group[0]))
            ax.errorbar([statistics.mean(r["nodes"] for r in g) for g in points],
                        [statistics.mean(r["accuracy"] for r in g) for g in points],
                        yerr=[statistics.stdev(r["accuracy"] for r in g) if len(g)>1 else 0 for g in points],
                        color=color,marker="o",markersize=3,label=gate)
        ax.plot([r["nodes"] for r in raw],[r["accuracy"] for r in raw],"--",color="#444444",label="Raw")
        ax.axhline(native["accuracy"],color="#777777",ls=":",label="Teacher")
        ax.set(title=labels[family],xscale="log",xlabel="Mean realized nodes",ylabel="TEST task accuracy")
        ax.legend(fontsize=7)
    save(fig,"trees")

    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    for ax,batch in zip(axes,(1,256)):
        key = f"latency_{batch}_us"
        for gate,color in colors.items():
            rows = [r for r in metrics if r["settings"] and r["settings"]["gate"]==gate]
            ax.scatter([r[key] for r in rows],[r["nmse"] for r in rows],color=color,alpha=.4,s=10,label=gate)
        ax.scatter([r[key] for r in raw],[r["nmse"] for r in raw],c="#555555",label="Raw")
        ax.scatter(native[key],0,c="black",marker="D",label="Teacher")
        ax.set(xscale="log",xlabel=f"Complete CPU latency (µs), batch {batch}",ylabel="TEST logit NMSE")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=7)
    save(fig,"latency")


def report(root):
    meta,plan,source,info,data = context(root)
    bundle = Path(meta["bundle"])
    with lock(root/".report.lock"):
        if (bundle/"SUMMARY.md").exists():
            return
        locked = read_json(root/"trees"/"selection.json")
        save_json(bundle/"selection-lock.json",locked)
        torch.set_num_threads(2)
        x, labels = split(source,data,"test")
        teacher = load_teacher(source,config_for(source),"cpu")

        @torch.inference_mode()
        def native(x):
            return teacher(torch.from_numpy(x)).numpy()

        def timing(fn):
            result = {}
            for batch in (1,256):
                sample = x[np.arange(batch)%len(x)]
                values = timer(lambda:fn(sample),5,15)
                result[f"latency_{batch}_us"] = statistics.median(values)
                result[f"timing_{batch}_samples_us"] = values
            return result

        y = native(x)
        reference = dict(accuracy=float((y.argmax(1)==labels).mean())) | timing(native) | costs(teacher,None,x)
        rows = []
        for configuration in locked:
            path = Path(configuration["path"])
            if digest(path) != configuration["sha256"]:
                raise ValueError("Tree checkpoint changed")
            replacement = joblib.load(path)
            pred = replacement.predict(x)
            rows.append(configuration | dict(accuracy=float((pred.argmax(1)==labels).mean()),
                        agreement=float((pred.argmax(1)==y.argmax(1)).mean()),
                        nmse=float(np.square(pred-y).mean()/info["fit_logit_variance"]))
                        | timing(replacement.predict) | costs(teacher,replacement,x))
        csv_write(bundle/"metrics.csv",rows)
        save_json(bundle/"teacher.json",reference)
        all_metrics = [read_json(p) | {"id":p.parent.name} for p in
                       sorted((root/"dictionaries").glob("*/*/metrics.json"))]
        dictionaries = [r for r in all_metrics if any(r["id"]==f'{gate}-{r["settings"]["seed"]}' for gate in GATES)]
        save_json(bundle/"dictionary-metrics.json",all_metrics)
        save_json(bundle/"legacy-audit.json",read_json(root/"legacy-audit.json"))
        calibration = {f"{p.parent.name}/{p.stem}":read_json(p)
                       for p in (root/"dictionaries").glob("*/calibration-*.json")}
        save_json(bundle/"calibration.json",calibration)
        figures(bundle,rows,dictionaries,reference)
        matched = sum(row["matched"] for row in dictionaries)
        converged = sum(row["converged"] for row in dictionaries)
        text = (f"# Direction 1 — Dictionary Learning v2 ({meta['dataset']})\n\n"
                f"Frozen teacher TEST accuracy {reference['accuracy']:.2%}. "
                f"{matched}/{len(dictionaries)} anchor dictionaries reached the SELECT L0 band "
                f"{plan['target_l0']} ± {plan['match_tolerance']}. "
                f"{converged}/{len(dictionaries)} satisfied the bounded convergence criterion. "
                "Every primary setting uses three feature seeds on one teacher and partition. "
                "The existing TEST split has prior exposure.\n\n")
        labels = {"sae":"SAE","tc":"TC","oa":"Output-aware SAE","joint":"Joint"}
        text += "| Objective | Gate | Mean SELECT L0 | Matched / 3 | Converged / 3 | Recovery events per fit |\n"
        text += "| --- | --- | ---: | ---: | ---: | ---: |\n"
        for family in FAMILIES:
            for gate in GATES:
                group = [r for r in dictionaries if r["settings"]["family"]==family and r["settings"]["gate"]==gate]
                activity = statistics.mean(r["select"]["l0"] for r in group)
                recovered = statistics.mean(r["history"][-1]["recovered"] for r in group)
                text += (f"| {labels[family]} | {gate} | {activity:.1f} | "
                         f"{sum(r['matched'] for r in group)} | {sum(r['converged'] for r in group)} | {recovered:.1f} |\n")
        text += "\n"
        text += "Output-aware TopK ablation at a common 128-leaf budget. Values average the three seeds.\n\n"
        text += "| Recipe | TEST accuracy | TEST logit NMSE | Realized nodes | Final dead fraction | Recovery events |\n"
        text += "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        for recipe in ("legacy-recipe","random-unit","aligned-unit","topk"):
            group = [r for r in all_metrics if r["settings"]["family"]=="oa"
                     and r["id"]==f'{recipe}-{r["settings"]["seed"]}']
            trees = [r for r in rows if r["budget"]==128 and any(r["id"]=="oa-"+d["id"] for d in group)]
            if not trees:
                continue
            mean = lambda key: statistics.mean(r[key] for r in trees)
            dead = statistics.mean(r["history"][-1]["train_dead"] for r in group)
            recovery = statistics.mean(r["history"][-1]["recovered"] for r in group)
            text += (f"| {recipe} | {mean('accuracy'):.2%} | {mean('nmse'):.4f} | "
                     f"{mean('nodes'):.0f} | {dead:.1%} | {recovery:.1f} |\n")
        text += "\nRecovery counts transitions, so a feature can contribute more than one event.\n\n"
        for name,label in (("dictionary-quality","Dictionary fidelity by achieved L0"),("convergence","Convergence and training dead features"),
                           ("trees","Accuracy versus realized tree size (mean ± sample SD)"),("latency","Logit NMSE versus complete CPU latency")):
            text += f"![{label}](figures/{name}.png)\n\n[PDF](figures/{name}.pdf)\n\n"
        text += ("[Per-seed TEST metrics](metrics.csv) · [Dictionary metrics and ablations](dictionary-metrics.json) · "
                 "[Legacy SELECT audit](legacy-audit.json) · [SELECT calibration](calibration.json) · "
                 "[Selection lock](selection-lock.json) · [Teacher timing](teacher.json)\n\n"
                 "The legacy audit recovers selected training heads and checkpoint histories. "
                 "Held-out inactive features do not identify historically dead training features. "
                 "Unmatched sparsity and unfinished convergence are flagged per dictionary. "
                 "No semantic interpretation follows from dictionary activity or tree size.\n")
        for reference_path in re.findall(r"\]\(([^)]+)\)",text):
            if not (bundle/reference_path).is_file():
                raise ValueError(f"Missing report artifact {reference_path}")
        atomic(bundle/"SUMMARY.md",lambda p:p.write_text(text))
        status = read_json(bundle/"metadata.json")
        jobs = ",".join(map(str,status["slurm_job_ids"]))
        accounting = subprocess.check_output(["sacct","-j",jobs,"-n","-P","-o","JobID,Partition,State,ExitCode,ElapsedRaw"],text=True)
        status.update(status="completed",finished_at_utc=datetime.now(timezone.utc).isoformat(),
                      slurm_accounting=accounting.splitlines(),gpu_type=sorted({r["gpu"] for r in all_metrics}),
                      dictionary_counts={"matched":matched,"converged":converged,"anchor":len(dictionaries)},
                      visual_review="pending interactive preview")
        save_json(bundle/"metadata.json",status)
        index_row(bundle,status)
