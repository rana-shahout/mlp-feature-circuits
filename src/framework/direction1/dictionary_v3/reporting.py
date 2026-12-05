"""Per-dataset development reports and a recoverable v2 diagnostic audit."""

from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import statistics
import subprocess

import numpy as np

from src.framework.direction1.artifacts import atomic, read_json, save_json
from src.framework.direction1.run import csv_write, lock

from .campaign import FAMILIES, GATES, context
from ..dictionary.diagnostics import relevant

NAMES = {"sae":"SAE","tc":"TC","oa":"Output-aware SAE","joint":"Joint SAE + TC"}
COLORS = dict(zip(GATES,("#26709a","#c2651b","#217958","#964389")))
MARKS = {64:"v",128:"o",256:"s",512:"D"}


def index_row(bundle,meta):
    root = Path(os.environ["MLP_POOL_ROOT"])/"results"
    index = root/"INDEX.md"
    title = "## Direction 1 — Dictionary Learning v3"
    rel = bundle.relative_to(root)
    with (root/".index.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        text=index.read_text()
        if title not in text:
            head,tail=text.split("\n\n",1)
            text=f"{head}\n\n{title}\n\n| Dataset / run | Status | Report |\n| --- | --- | --- |\n\n{tail}"
        rows=[line for line in text.splitlines(keepends=True) if f"/{bundle.name}/metadata.json)" not in line]
        where=rows.index("| --- | --- | --- |\n",rows.index(title+"\n"))+1
        report=f"[Summary]({rel}/SUMMARY.md)" if (bundle/"SUMMARY.md").exists() else "Pending"
        rows.insert(where,f'| [{meta["dataset"]} / {bundle.name}]({rel}/metadata.json) | {meta["status"]} | {report} |\n')
        atomic(index,lambda path:path.write_text("".join(rows)))


def audit(raw):
    meta,_,_,_=context(raw)
    dataset=meta["dataset"]
    root=Path(os.environ["MLP_POOL_ROOT"])/"results"/"direction1"
    runs=list((root/f"dictionary-v2-{dataset}").glob("*/dictionary-metrics.json"))
    if len(runs)!=1:
        raise ValueError("Expected one v2 metric source for the audit")
    all_rows=read_json(runs[0])
    rows=[]
    for row in all_rows:
        p=row["settings"]
        history=row["history"]
        selected=min([h for h in history if h["eligible"]] or history,key=lambda h:h["objective"])
        keys=relevant(p["family"])
        rows.append(dict(id=row["id"],family=p["family"],gate=p["gate"],seed=p["seed"],
                         anchor=row["id"]==f'{p["gate"]}-{p["seed"]}',
                         activity=row["select"]["l0"], matched=row["matched"],converged=row["converged"],
                         dead_at_selection=selected["train_dead"],end_step=history[-1]["step"],
                         fit_select_gap={key:selected["select"][key]-selected["fit"][key] for key in keys},
                         initial_l0=history[0]["select"]["l0"],end_l0=history[-1]["select"]["l0"],
                         initial_thresholds=history[0]["select"]["thresholds"],
                         selected_thresholds=row["select"]["thresholds"],
                         selected_fidelity={key:row["select"][key] for key in keys}))
    anchors=[r for r in rows if r["anchor"]]
    table=[]
    for family in FAMILIES:
        for gate in GATES:
            group=[r for r in anchors if (r["family"],r["gate"])==(family,gate)]
            candidates=[r for r in all_rows if r["settings"]["family"]==family and r["settings"]["gate"]==gate
                        and r["id"].startswith("calibrate-")]
            chosen=next((r["settings"]["lambda"] for r in all_rows if
                         r["id"]==f"{gate}-3043" and r["settings"]["family"]==family),None)
            match=next((r for r in candidates if r["settings"]["lambda"]==chosen),None)
            table.append(dict(family=family,gate=gate,matched=sum(r["matched"] for r in group),
                              converged=sum(r["converged"] for r in group),
                              calibration_end_l0=None if match is None else match["history"][-1]["select"]["l0"],
                              final_mean_l0=statistics.mean(r["activity"] for r in group),
                              selected_mean_dead=statistics.mean(r["dead_at_selection"] for r in group),
                              mean_gaps={key:statistics.mean(r["fit_select_gap"][key] for r in group)
                                         for key in relevant(family)}))
    bundle=Path(meta["bundle"])
    save_json(bundle/"v2-audit.json",dict(source=str(runs[0]),candidates=rows,groups=table,
              matched_and_stable=sum(r["matched"] and r["converged"] for r in anchors),
              note="Archived FIT diagnostics used a subset and the BatchTopK training gate, unlike deployment-mode SELECT."))


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        settings=row["settings"]
        comparable=tuple(sorted((key,str(value)) for key,value in settings.items() if key!="seed"))
        groups[(row["stage"],comparable)].append(row)
    result=[]
    for group in groups.values():
        p=group[0]["settings"]
        result.append(dict(family=p["family"],gate=p["gate"],width=p["width"],target=p["k"],stage=group[0]["stage"],
                           parameter_identity={k:v for k,v in p.items() if k!="seed"},n=len(group),
                           all_ready=len(group)==3 and all(not row["readiness"] for row in group),
                           values={key:[statistics.mean(values),statistics.stdev(values) if len(values)>1 else None]
                                   for key,values in (
                               ("l0",[r["select"]["l0"] for r in group]),("lx",[r["select"]["lx"] for r in group]),
                               ("ly",[r["select"]["ly"] for r in group]),("oa",[r["select"]["oa"] for r in group]),
                               ("dead",[r["training"]["dead"]/p["width"] for r in group]),
                               ("probe",[r["probe"]["select"]["nmse"] for r in group])) if values[0] is not None},
                           members=[r["name"] for r in group]))
    return result


def figures(bundle,groups,rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    folder=bundle/"figures"
    folder.mkdir(exist_ok=True)

    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(folder/f"{name}.{ext}",dpi=300)
        plt.close(fig)

    for stem,keys,label in (
        ("input",("lx",),"SELECT input NMSE"),
        ("output",("ly","oa"),"SELECT output NMSE"),
        ("dead",("dead",),"Training-dead fraction")):
        fig,axes=plt.subplots(2,2,figsize=(10,7.4),layout="constrained")
        for ax,family in zip(axes.flat,FAMILIES):
            ax.set(title=NAMES[family],xlabel="SELECT deployment mean L0",ylabel=label)
            ax.grid(alpha=.2)
            for group in groups:
                if group["family"]!=family or group["stage"] not in ("anchor","edge","dense"):
                    continue
                x,xsd=group["values"]["l0"]
                for key in keys:
                    if key not in group["values"]:
                        continue
                    y,ysd=group["values"][key]
                    color=COLORS[group["gate"]]
                    ax.errorbar(x,y,xerr=xsd or 0,yerr=ysd or 0,fmt=MARKS[group["width"]],color=color,
                                markerfacecolor="white" if key=="oa" or group["stage"]=="dense" else color,
                                capsize=2,markersize=5,alpha=.85)
            if not any(key in group["values"] for group in groups if group["family"]==family for key in keys):
                ax.text(.5,.5,"Not applicable",ha="center",transform=ax.transAxes)
        legend=[Line2D([],[],color=c,marker="o",ls="",label=k) for k,c in COLORS.items()]
        legend += [Line2D([],[],color="#555",marker=m,ls="",label=str(w)) for w,m in MARKS.items()]
        if stem=="output":
            legend += [Line2D([],[],color="#555",marker="o",ls="",label="Direct"),
                       Line2D([],[],color="#555",marker="o",markerfacecolor="white",ls="",label="Through teacher")]
        fig.legend(handles=legend,loc="outside lower center",ncol=5,fontsize=8)
        save(fig,stem)

    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained",sharex=True)
    for ax,family in zip(axes.flat,FAMILIES):
        anchors=[r for r in rows if r["stage"]=="anchor" and r["settings"]["family"]==family
                 and r["settings"]["width"]==128]
        for gate in GATES:
            series=[r["history"] for r in anchors if r["settings"]["gate"]==gate]
            for split_name,style in (("fit","--"),("select","-")):
                by_step=defaultdict(list)
                for history in series:
                    for update in history:
                        by_step[update["step"]].append(update[split_name]["main"])
                # Plot only the updates reached by every seed.
                steps=sorted(step for step,values in by_step.items() if len(values)==len(series))
                ax.plot(steps,[statistics.mean(by_step[step]) for step in steps],style,
                        color=COLORS[gate],label=gate if split_name=="select" else None)
        ax.set(title=NAMES[family],xlabel="Updates",ylabel="Objective fidelity loss")
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Width 128, target L0 16 · mean FIT (dashed) and SELECT (solid)")
    save(fig,"convergence")


def report(raw):
    meta,plan,_,_=context(raw)
    bundle=Path(meta["bundle"])
    with lock(raw/".report.lock"):
        if (bundle/"SUMMARY.md").exists():
            return
        for family in FAMILIES:
            if not (raw/"candidates"/family/"complete.json").exists():
                raise ValueError(f"Incomplete objective {family}")
        rows=[read_json(path) for path in sorted((raw/"candidates").glob("*/*/metrics.json"))]
        groups=summarize([r for r in rows if r["stage"]!="calibration"])
        save_json(bundle/"dictionary-metrics.json",rows)
        save_json(bundle/"aggregates.json",groups)
        save_json(bundle/"calibration.json",{str(p.relative_to(raw)):read_json(p)
                  for p in sorted((raw/"candidates").glob("*/calibration-*.json"))})
        table=[]
        for row in rows:
            p=row["settings"]
            table.append(dict(stage=row["stage"],family=p["family"],gate=p["gate"],width=p["width"],
                              target_l0=p["k"],seed=p["seed"],name=row["name"],selected_step=row["selected_step"],
                              last_step=row["last_step"],converged=row["converged"],failures=row["readiness"],
                              dead=row["training"]["dead"],probe_nmse=row["probe"]["select"]["nmse"],
                              checkpoint=row["checkpoint"],job_id=row["slurm_job"],
                              **{f"{split}_{k}":row[split][k] for split in ("fit","select")
                                 for k in ("l0","lx","ly","oa","inactive","rare","correlated_features")}))
        csv_write(bundle/"metrics.csv",table)
        figures(bundle,groups,rows)
        ready=[g for g in groups if g["all_ready"]]
        dense=[r for r in rows if r["stage"]=="dense"]
        audit=read_json(bundle/"v2-audit.json")
        text=(f"# Dictionary Learning v3 — {meta['dataset']}\n\n"
              f"FIT and SELECT only. The frozen teacher and its original development targets were reused. "
              f"The v2 audit recovered {len(audit['candidates'])} candidates, with "
              f"{audit['matched_and_stable']}/48 anchors passing both old criteria. "
              f"V3 measured {len(rows)} candidates, including calibration and unsuccessful runs. "
              f"{len(ready)} three-seed configurations met all predeclared v3 readiness criteria.\n\n"
              "| Objective | Dense SELECT input NMSE | Dense SELECT direct / preservation NMSE | Ready three-seed groups |\n"
              "| --- | ---: | ---: | ---: |\n")

        def value(number):
            return "—" if number is None else f"{number:.4f}"

        for family in FAMILIES:
            d=next(r["select"] for r in dense if r["settings"]["family"]==family)
            text += f"| {NAMES[family]} | {value(d['lx'])} | {value(d['ly'])} / {value(d['oa'])} | {sum(g['family']==family for g in ready)} |\n"
        text += "\nReadiness requires all three seeds of an identical setting to pass. The dense controls use one seed each. "
        if ready:
            text += "Ready groups: " + "; ".join(f"{g['family']} {g['stage']} {g['gate']} {g['width']}/{g['target']}" for g in ready) + ". "
        text += ("Dead features are training-inactive at the selected checkpoint. "
                 "Split-inactive, rare, and highly correlated features are recorded separately. "
                 "The ridge probe uses a fixed FIT-only fit. Error bars are sample SD between identical settings. "
                 "Open output markers indicate teacher-through-reconstruction. The dense ReLU controls are also open.\n\n")
        for stem,caption in (("input","Input reconstruction"),("output","Output fidelity"),
                             ("dead","Dead features"),("convergence","Training convergence")):
            text+=f"![{caption}](figures/{stem}.png)\n\n[PDF](figures/{stem}.pdf)\n\n"
        text += ("[Per-fit metrics](metrics.csv) · [Three-seed aggregates](aggregates.json) · "
                 "[Full diagnostics and histories](dictionary-metrics.json) · [Coefficient search](calibration.json) · "
                 "[V2 diagnosis](v2-audit.json) · [Frozen configuration](config.yaml)\n")
        for target in re.findall(r"\]\(([^)]+)\)",text):
            if not (bundle/target).is_file():
                raise ValueError(f"Broken link: {target}")
        atomic(bundle/"SUMMARY.md",lambda path:path.write_text(text))
        status=read_json(bundle/"metadata.json")
        jobs=",".join(map(str,status["slurm_job_ids"]))
        status.update(status="completed",generated_utc=datetime.now(timezone.utc).isoformat(),
                      candidates=len(rows),ready_groups=ready,gpu_type=sorted({r["gpu"] for r in rows}),
                      visual_review="pending",
                      slurm_accounting=subprocess.check_output(["sacct","-j",jobs,"-n","-P",
                          "-o","JobID,Partition,State,ExitCode,ElapsedRaw"],text=True).splitlines())
        save_json(bundle/"metadata.json",status)
        index_row(bundle,status)
