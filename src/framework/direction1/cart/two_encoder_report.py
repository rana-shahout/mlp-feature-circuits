"""Publish validation-selected operating points and locked TEST curves."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np

from ..artifacts import atomic, digest, read_json, save_json
from ..dictionary.prepost_report import job_accounting, moments, update_latest
from ..dictionary.repair_report import index
from .report import write_csv
from .two_encoder_run import plan_for
from .two_encoder_tree import ALL_MODES, checked_lock, entries, folder_for, points


HEADING = "## Direction 1 two-encoder CART"


def charts(bundle, rows, dictionaries, plan):
    from matplotlib import pyplot as plt

    names = defaultdict(list)
    directory = bundle/"figures"
    directory.mkdir(exist_ok=True)
    colors = dict(zip(ALL_MODES,plt.get_cmap("tab10").colors))
    def export(fig,dataset,title):
        name = f"{dataset}-{title}"
        for ext in ("png","pdf"):
            fig.savefig(directory/f"{name}.{ext}",dpi=300)
        plt.close(fig)
        names[dataset].append(name)

    for dataset in plan["sources"]:
        subset = [r for r in rows if r["dataset"]==dataset and r["split"]=="test"]
        for sweep,x in (("depth","depth"),("depth","requested"),("leaf","nodes")):
            finite = [r for r in subset if r["sweep"] in (sweep,"constant") and r["budget"] is not None]
            if not finite:
                continue
            fig, axes = plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
            for ax,key in zip(axes,("accuracy","agreement","nmse")):
                for mode in ALL_MODES:
                    budgets = defaultdict(list)
                    for r in finite:
                        if r["mode"]==mode:
                            budgets[r["point"]].append(r)
                    if not budgets:
                        continue
                    def coords(group):
                        return moments(float(r[x] if x!="requested" else (0 if r["sweep"]=="constant" else r["budget"]))
                                       for r in group)
                    grouped = sorted(budgets.values(),key=lambda v:coords(v)[0])
                    xp = [coords(v)[0] for v in grouped]
                    stats = [moments(float(r[key]) for r in v) for v in grouped]
                    sizes = sorted({len(v) for v in grouped})
                    ax.errorbar(xp,[v[0] for v in stats],yerr=[v[1] or 0. for v in stats],
                                fmt=".-",ms=3,lw=.9,label=f"{mode} (n={','.join(map(str,sizes))})",color=colors[mode])
                ax.set(xlabel={"requested":"Requested depth cap","depth":"Mean realized depth","nodes":"Mean realized nodes"}[x],
                       ylabel={"accuracy":"Task accuracy","agreement":"Teacher agreement","nmse":"Logit NMSE"}[key])
                if key=="nmse":
                    ax.set_yscale("symlog",linthresh=1e-5)
            axes[-1].legend(fontsize=7)
            export(fig,dataset,f"{sweep}-{x}")
        fits = [r for r in dictionaries if r["dataset"]==dataset and "l0" in r]
        if fits:
            fig,ax = plt.subplots(figsize=(6,4),layout="constrained")
            for mode in ALL_MODES:
                v = [r for r in fits if r["mode"]==mode]
                if v:
                    ax.scatter([r["l0"] for r in v],[r["nmse"] for r in v],label=mode,color=colors[mode],s=16)
            ax.set(xlabel="Observed SELECT L0",ylabel="Direct logit NMSE",yscale="log")
            ax.legend()
            export(fig,dataset,"dictionary")
        timing = [r for r in subset if r["sweep"]=="depth" and r["budget"]==8 and "median_us" in r]
        if timing:
            fig,axes = plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
            for mode in ALL_MODES:
                rs = [r for r in timing if r["mode"]==mode]
                if rs:
                    xs = [1,32,256]
                    axes[0].plot(xs,[np.mean([r["median_us"][str(n)] for r in rs]) for n in xs],".-",
                                 label=mode,color=colors[mode])
                    axes[1].scatter(np.mean([r["nmse"] for r in rs]),np.mean([r["eager_macs"] for r in rs]),
                                    label=mode,color=colors[mode])
            native = [next((r["teacher_us"][str(n)] for r in timing if "teacher_us" in r),np.nan)
                      for n in (1,32,256)]
            axes[0].plot([1,32,256],native,"k.--",label="Frozen teacher")
            axes[1].scatter(0,timing[0]["teacher_macs"],color="black",marker="x",label="Frozen teacher")
            axes[0].set(xscale="log",yscale="log",xlabel="Batch size",ylabel="Eager latency (µs per batch)")
            axes[1].set(xlabel="Locked TEST logit NMSE",ylabel="Affine MACs per example")
            axes[1].set_yscale("symlog",linthresh=1)
            axes[0].legend(fontsize=7)
            export(fig,dataset,"cost-depth-8")
    return names


def publish(raw):
    plan, manifest = plan_for(raw)
    bundle = Path(manifest["bundle"])
    meta = read_json(bundle/"metadata.json")
    if meta["status"]=="completed":
        return
    all_rows, dictionaries, timing, checkpoints, ablations, probes = [], [], [], [], [], []
    for dataset in plan["sources"]:
        for path in (raw/dataset).glob("*/*/metrics.json"):
            record = read_json(path)
            row = {k:record[k] for k in ("dataset","mode","seed","coefficient","width","phase")}
            if "failure" in record:
                dictionaries.append(row|{"failure":record["failure"]})
                continue
            values = record["select"]
            dictionaries.append(row|dict(nmse=values["nmse"]["output"],l0=values["l0"],agreement=values["agreement"],
                                         fidelity=record["fidelity"],stable=not record["stability_reasons"]))
            checkpoints.append(row|{k:record[k] for k in ("step","checkpoint","sha256","export","export_sha256")}
                               | {"metrics":str(path),"contract":record["contract"]})
            for omitted, scores in record.get("ablation",{}).items():
                ablations.append(row|dict(omitted=omitted,nmse=scores["nmse"]["output"],agreement=scores["agreement"],
                                          code_mse=scores["code_mse"],gate_changes=scores["gate_changes_per_example"]))
        for path in sorted((raw/dataset/"probes").glob("*.json")):
            r = read_json(path)
            for probe in r.get("probes",[]):
                probes.append({k:r[k] for k in ("dataset","mode","coefficient","seed","width")} | probe)
    for d,mode,i in entries(plan):
        folder = folder_for(raw,d,mode,i)
        for name,_,_,_ in points(plan):
            for split,suffix in (("validation",".json"),("test",".test.json")):
                path = folder/f"{name}{suffix}"
                if not path.exists():
                    continue
                rec = read_json(path)
                row = {k:rec[k] for k in ("dataset","mode","replica","cart_seed","sweep","budget","seconds","bytes","tree","sha256")}
                row |= rec[split] | {"split":split,"point":name}
                for key in ("eager_macs","indexed_macs","teacher_macs","indexed_disagreements","indexed_checked_rows"):
                    if key in rec:
                        row[key] = rec[key]
                if "timing" in rec:
                    row["median_us"] = {str(t["batch"]):t["median_us"] for t in rec["timing"] if t["path"]=="eager"}
                    row["teacher_us"] = {str(t["batch"]):t["median_us"] for t in rec["timing"] if t["path"]=="teacher"}
                    timing.extend({**{k:row[k] for k in ("dataset","mode","replica","point")},**t}
                                  for t in rec["timing"])
                all_rows.append(row)
    if all_rows:
        write_csv(bundle/"metrics.csv",all_rows)
    if timing:
        write_csv(bundle/"timings.csv",timing)
    if dictionaries:
        write_csv(bundle/"dictionaries.csv",dictionaries)
    if probes:
        write_csv(bundle/"development-probes.csv",probes)
    if ablations:
        write_csv(bundle/"branch-ablation.csv",ablations)
    save_json(bundle/"checkpoints.json",checkpoints)
    lock_path = raw/"selection-lock.json"
    selected = []
    groups = defaultdict(list)
    for row in all_rows:
        groups[row["dataset"],row["mode"],row["split"],row["point"]].append(row)
    if groups:
        aggregates = []
        for (dataset,mode,split,point), observations in groups.items():
            table_row = dict(dataset=dataset,mode=mode,split=split,point=point,seeds=len(observations))
            for metric in ("accuracy","agreement","nmse","depth","nodes","eager_macs","indexed_macs"):
                values = [r[metric] for r in observations if metric in r]
                if values:
                    table_row[metric], table_row[metric+"_sd"] = moments(values)
            aggregates.append(table_row)
        write_csv(bundle/"curves.csv",aggregates)
    if lock_path.exists():
        locked = checked_lock(raw,plan)
        (bundle/"selection-lock.json").write_bytes(lock_path.read_bytes())
        for choice in locked["choices"]:
            rows = groups[choice["dataset"],choice["mode"],"test",choice["point"]]
            metric = {}
            for key in ("depth","nodes","nmse","agreement","accuracy","eager_macs","indexed_macs"):
                if rows:
                    metric[key],metric[key+"_sd"] = moments(r[key] for r in rows)
            selected.append(choice|metric|{"seeds":len(rows)})
        write_csv(bundle/"operating-points.csv",selected)
    count = sum(r["split"]=="test" for r in all_rows)
    expected = len(entries(plan))*len(points(plan))
    accounting = job_accounting(meta)
    jobs = [j for j in meta["jobs"] if j["name"]=="test"]
    complete = count==expected and bool(jobs) and all(
        (folder_for(raw,d,mode,i)/"test-done.json").exists() for d,mode,i in entries(plan))
    status = "completed" if complete else "incomplete"
    lines = ["# Direction 1 two-encoder CART","",
             f"Status **{status}**. TEST points {count:,}/{expected:,}.","",
             "CART fits full teacher logits using raw views or a frozen output-supervised code.",
             "Mixed features require the frozen W1 and teacher ReLU. The tree bypasses W2 and the training head.",
             "Indexed MACs are modeled costs. Eager latency includes the full feature path.","",
             "[Frozen configuration](config.yaml) · [Run metadata](metadata.json) · [Checkpoint paths and hashes](checkpoints.json)"]
    if all_rows:
        lines += ["","[Per-replica CART metrics and tree artifacts](metrics.csv)"]
    if timing:
        lines += ["","[CPU timings by batch and path](timings.csv)"]
    if groups:
        lines += ["","[Requested-point means, sample SDs and coverage](curves.csv)"]
    if probes:
        lines += ["","[All development probe scores](development-probes.csv)"]
    if ablations:
        lines += ["","[Fixed mixed-encoder branch omission diagnostics](branch-ablation.csv)"]
    if dictionaries:
        lines += ["","[Dictionary quality](dictionaries.csv)"]
    if selected:
        lines += ["","[Validation-selected operating points](operating-points.csv) · [Pre-TEST lock](selection-lock.json)"]
    names = charts(bundle,all_rows,dictionaries,plan)
    for d in plan["sources"]:
        lines += ["",f"## {d.upper()}","",plan["test_exposure"][d],""]
        lines += ["| Representation | Depth at ≥99% agreement | TEST agreement | TEST NMSE | Eager MACs |",
                  "|---|---:|---:|---:|---:|"]
        for r in selected:
            if (r["dataset"],r["sweep"],r["metric"],r["target"])!=(d,"depth","agreement",.99):
                continue
            values = [f"{r[k]:.4g}" for k in ("depth","agreement","nmse","eager_macs")] if r["seeds"] else ["—"]*4
            lines.append("| "+" | ".join([r["mode"],*values])+" |")
        choices_path = raw/d/"dictionary-lock.json"
        if choices_path.exists():
            choices = read_json(choices_path)
            lines += ["","Locked coefficients " + ", ".join(f"{mode} {value:g}" for mode,value in choices.items()) + "."]
        if any(groups[d,mode,"test","depth-None"] for mode in ALL_MODES):
            lines += ["","### Unrestricted endpoints","",
                      "| Representation | Seed count | Mean depth | Mean nodes | Mean TEST NMSE |",
                      "|---|---:|---:|---:|---:|"]
            for mode in ALL_MODES:
                endpoint = groups[d,mode,"test","depth-None"]
                if endpoint:
                    means = [np.mean([r[k] for r in endpoint]) for k in ("depth","nodes","nmse")]
                    lines.append(f"| {mode} | {len(endpoint)} | {means[0]:.3g} | {means[1]:.4g} | {means[2]:.4g} |")
        for name in names[d]:
            lines += ["",f"![{name}](figures/{name}.png)",f"[PDF](figures/{name}.pdf)"]
    summary = "\n".join(lines)+"\n"
    atomic(bundle/"SUMMARY.md",lambda p:p.write_text(summary))
    for rel in re.findall(r"\]\(([^)]+)\)",summary):
        if not (bundle/rel).is_file():
            raise ValueError(f"Missing report artifact {rel}")
    meta.update(status=status,accounting=accounting,checkpoint_paths=[r["checkpoint"] for r in checkpoints])
    if complete:
        now=datetime.now(timezone.utc).isoformat()
        meta.update(completed_at_utc=now,summary_validated_at_utc=now)
    save_json(bundle/"metadata.json",meta)
    index(bundle,status,heading=HEADING)
    if complete:
        update_latest(bundle,now)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    publish(parser.parse_args().raw)
