"""Publish BatchTopK quality results from finished FIT/SELECT jobs."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import statistics
import subprocess

from ..artifacts import read_json, save_json
from ..cart.report import write_csv
from .repair import context
from .repair_report import COLORS, NAMES, index as shared_index


def index(bundle, status):
    shared_index(bundle, status, heading="## BatchTopK — Dictionary Quality Recovery")


def aggregate(values):
    present=[v for v in values if v is not None]
    return (statistics.mean(present),statistics.stdev(present) if len(present)>1 else None) if present else (None,None)


def show(values):
    mean, sd=aggregate(values)
    return "—" if mean is None else f"{mean:.4g}" + (f" ± {sd:.2g}" if sd is not None else "")


def figures(bundle, dataset, rows, raw, historical):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    files=bundle/"figures"
    files.mkdir(exist_ok=True)
    development=[r for r in rows if r["group"]=="development"]
    finals=[r for r in rows if r["group"]=="evaluation"]
    keys=("lx","ly","oa")
    names=("Input reconstruction","Direct teacher logits","Teacher through reconstruction")
    plots=[]
    for kind in ("fidelity","continuation","utilization","readouts","convergence"):
        labels=(names if kind in ("fidelity","continuation") else
                ("Actual vs target L0","Training dead","Feature frequency") if kind=="utilization" else
                ("TC","Joint") if kind=="readouts" else ("FIT and SELECT main loss","Deployment activity","Training dead"))
        fig,axes=plt.subplots(1,len(labels),figsize=(4.35*len(labels),4.3),layout="constrained")
        handles=[Line2D([],[],color=COLORS[f],label=NAMES[f]) for f in COLORS]
        if kind=="convergence":
            handles.extend([Line2D([],[],color="black",ls="--",label="FIT"),
                            Line2D([],[],color="black",ls="-",label="SELECT"),
                            Line2D([],[],color="black",marker="x",ls="",label="Selected"),
                            Line2D([],[],color="black",ls=":",label="Stage transition")])
        else:
            handles.extend([Line2D([],[],color="black",marker=m,ls="",label=name) for m,name in
                            (("o","Direct (development)"),("s","Continuation (development)"),("D","Five-seed mean ± SD"))])
            if kind=="readouts":
                handles.append(Line2D([],[],color="black",marker="+",ls="",label="Historical v4"))
        for j,(ax,title) in enumerate(zip(axes,labels)):
            ax.set_title(title)
            ax.grid(alpha=.25)
            if kind in ("fidelity","continuation"):
                key=keys[j]
                for family,color in COLORS.items():
                    for arm,mark in (("direct","o"),("progressive","s")):
                        a=sorted((r for r in development if f"-{arm}-" in r["label"] and
                                  r["settings"]["family"]==family and r["select"][key] is not None),
                                 key=lambda r:r["select"]["l0"])
                        if a:
                            ax.plot([r["select"]["l0"] for r in a],[r["select"][key] for r in a],
                                    marker=mark,color=color,ls="-" if kind=="continuation" else "")
                    subset=[r for r in finals if r["settings"]["family"]==family and r["select"][key] is not None]
                    if subset:
                        x,dx=aggregate([r["select"]["l0"] for r in subset])
                        y,dy=aggregate([r["select"][key] for r in subset])
                        ax.errorbar(x,y,xerr=dx,yerr=dy,color=color,marker="D",capsize=3)
                ax.set(xlabel="Actual deployment L0",ylabel="SELECT NMSE",yscale="log")
            elif kind=="utilization":
                for family,color in COLORS.items():
                    subset=[r for r in finals if r["settings"]["family"]==family]
                    if not subset:
                        continue
                    n=subset[0]["settings"]["k"]
                    x,dx=aggregate([r["select"]["l0"] for r in subset])
                    y,dy=aggregate([r["training"]["dead"]/r["settings"]["width"] for r in subset])
                    if j==0:
                        ax.errorbar(n,x,yerr=dx,marker="D",color=color,capsize=3)
                        ax.plot([0,n],[0,n],color="gray",ls=":")
                    elif j==1:
                        ax.errorbar(x,y,xerr=dx,yerr=dy,marker="D",color=color,capsize=3)
                    else:
                        grid=sorted({0.,.0001,.001,.01,.05,.1,.25,.5,1.})
                        curves=[[sum(f<=v for f in r["select"]["frequency"])/len(r["select"]["frequency"])
                                 for v in grid] for r in subset]
                        mean, sd=zip(*(aggregate(list(v)) for v in zip(*curves)))
                        ax.plot(grid,mean,color=color,marker=".",label=NAMES[family])
                        if len(curves)>1:
                            ax.fill_between(grid,[m-s for m,s in zip(mean,sd)],[m+s for m,s in zip(mean,sd)],color=color,alpha=.12)
                ax.set_xlabel(("Target L0","Actual deployment L0","SELECT activation frequency")[j])
                ax.set_ylabel(("Actual deployment L0","Training-dead fraction","Cumulative feature fraction")[j])
                if j==2:
                    ax.set_xscale("symlog",linthresh=.0001)
            elif kind=="readouts":
                family=("tc","joint")[j]
                color=COLORS[family]
                for r in development:
                    if r["settings"]["family"]==family and "-pilot-" in r["label"]:
                        ax.scatter(r["select"]["ly"],r["probe"]["selected"]["select"]["nmse"],color=color,alpha=.7)
                for r in historical:
                    if r["settings"]["family"]==family:
                        ax.scatter(r["select"]["ly"],r["probe"]["selected"]["select"]["nmse"],color="gray",marker="+")
                subset=[r for r in finals if r["settings"]["family"]==family]
                if subset:
                    x,dx=aggregate([r["select"]["ly"] for r in subset])
                    y,dy=aggregate([r["probe"]["selected"]["select"]["nmse"] for r in subset])
                    ax.errorbar(x,y,xerr=dx,yerr=dy,marker="D",color=color,capsize=3)
                high=max(ax.get_xlim()[1],ax.get_ylim()[1])
                ax.plot([0,high],[0,high],ls=":",color="gray")
                ax.set(xlabel="Trained head SELECT NMSE",ylabel="Probe SELECT NMSE")
            else:
                for family,color in COLORS.items():
                    candidates=[r for r in finals if r["settings"]["family"]==family]
                    if not candidates:
                        continue
                    r=min(candidates,key=lambda v:v["settings"]["seed"])
                    lineage=[r]
                    while r["provenance"].get("parent"):
                        r=read_json(Path(r["provenance"]["parent"]).with_name("metrics.json"))
                        lineage.insert(0,r)
                    offset=0.
                    for n,r in enumerate(lineage):
                        h=__import__("torch").load(r["checkpoint"],weights_only=True,map_location="cpu")["history"]
                        if n:
                            ax.axvline(offset,color=color,alpha=.6,ls=":")
                        if j==0:
                            ax.plot([offset+t["passes"] for t in h],[t["fit"]["main"] for t in h],color=color,ls="--")
                        measure=lambda t:(t["select"]["main"],t["select"]["l0"],t["dead"]/r["settings"]["width"])[j]
                        ax.plot([offset+t["passes"] for t in h],[measure(t) for t in h],color=color)
                        ax.scatter(offset+r["selected"]["passes"],measure(r["selected"]),color=color,marker="x")
                        offset+=r["last"]["passes"]
                ax.set(xlabel="Cumulative equivalent FIT passes",ylabel=("Weighted NMSE","SELECT L0","Training-dead fraction")[j])
        fig.legend(handles=handles,loc="outside lower center",ncol=4,fontsize=8)
        prefix=f"{dataset}-{kind}"
        for ext in ("png","pdf"):
            fig.savefig(files/f"{prefix}.{ext}",dpi=300)
        plt.close(fig)
        plots.append((kind,prefix))
    return plots


def report(raw):
    manifest,plan=context(raw)
    bundle=Path(manifest["bundle"])
    rows=[read_json(p) for p in sorted((raw/"fits").glob("*/*/*/metrics.json"))]
    failures=[read_json(p) for p in sorted((raw/"fits").glob("*/*/*/failure.json"))]
    save_json(bundle/"failed-fits.json",failures)
    audit=read_json(raw/"historical-audit.json") if (raw/"historical-audit.json").exists() else []
    save_json(bundle/"historical-audit.json",audit)
    save_json(bundle/"dictionary-details.json",rows)
    choices={str(p.relative_to(raw)):read_json(p) for p in (raw/"choices").glob("*/*.json")}
    save_json(bundle/"frozen-final-choices.json",choices)
    table=[]
    for r in rows:
        s=r["settings"]
        table.append(dict(dataset=r["dataset"],stage=r["group"],label=r["label"],family=s["family"],
            seed=s["seed"],width=s["width"],target_l0=s["k"],flags=r["flags"],gap=r["gaps"],dead=r["training"]["dead"],
            threshold=r["score_audit"]["select"]["threshold"],selected_passes=r["selected"]["passes"],
            total_passes=r["last"]["passes"],runtime_seconds=r["runtime"],job=r["job"],checkpoint=r["checkpoint"],
            **{f"{b}_{key}":r[b][key] for b in ("fit","select") for key in ("lx","ly","oa","l0","agreement","inactive")},
            **{f"{b}_batch_l0":r["competitive"][b]["l0"] for b in ("fit","select")},
            **{f"{b}_probe":r["probe"]["selected"][b]["nmse"] for b in ("fit","select")}))
    if table:
        write_csv(bundle/"metrics.csv",table)
    text=["# BatchTopK — Dictionary Quality Recovery",
          "All metric selection used FIT and SELECT. Fixed-threshold deployment and competitive training metrics are separate. "
          "Uncertainty is sample SD across paired dictionary-training seed IDs on a fixed teacher and split.",
          "[Frozen plan](config.yaml) · [Development choices](frozen-final-choices.json) · "
          "[Per-seed metrics](metrics.csv) · [Historical score audit](historical-audit.json) · "
          "[Dictionary diagnostics and exports](dictionary-details.json) · [Failed fits](failed-fits.json) · [Execution record](metadata.json)"]
    for dataset in ("mnist","dnf","digits8x8"):
        data=[r for r in rows if r["dataset"]==dataset]
        final=[r for r in data if r["group"]=="evaluation"]
        text.append(f"## {dataset}\n\nCompleted {len(final)}/20 evaluation fits.")
        if not data:
            continue
        compact=["| Objective | Width | Target L0 | Actual L0 | Dead features | Input NMSE | Direct / preservation NMSE | Teacher agreement | FIT–SELECT gap | Ready seeds |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |"]
        for f in plan["families"]:
            a=[r for r in final if r["settings"]["family"]==f]
            if not a:
                continue
            def metric(key):
                return show([r["select"][key] for r in a])
            s=a[0]["settings"]
            agreement=show([r["select"]["agreement"].get("direct",r["select"]["agreement"].get("preservation")) for r in a])
            gaps=", ".join(k+" "+show([r["gaps"].get(k) for r in a]) for k in a[0]["gaps"])
            compact.append(f"| {NAMES[f]} | {s['width']} | {s['k']} | {metric('l0')} | "
                f"{show([r['training']['dead'] for r in a])} | {metric('lx')} | {metric('ly')} / {metric('oa')} | "
                f"{agreement} | {gaps} | {sum(not r['flags'] for r in a)}/{len(a)} |")
        text.append("\n".join(compact))
        old=[]
        if dataset=="mnist":
            prior=Path(manifest["sources"]["mnist"])
            old=[read_json(p) for p in sorted((prior/"fits/mnist/evaluation").glob("*-batchtopk-*/metrics.json"))]
        if (raw/f"{dataset}-pca.json").exists():
            save_json(bundle/f"{dataset}-pca.json",read_json(raw/f"{dataset}-pca.json"))
            text.append(f"[FIT PCA reference]({dataset}-pca.json)")
        for kind,prefix in figures(bundle,dataset,data,raw,old):
            text.append(f"![{kind}](figures/{prefix}.png)\n\n[PDF](figures/{prefix}.pdf)")
    (bundle/"SUMMARY.md").write_text("\n\n".join(text)+"\n")
    meta=read_json(bundle/"metadata.json")
    count=sum(r["group"]=="evaluation" for r in rows)
    meta.update(status="completed" if count==60 else "incomplete",
                completed_utc=datetime.now(timezone.utc).isoformat(),checkpoint_paths=[r["checkpoint"] for r in rows],
                slurm_accounting=subprocess.check_output(["sacct","-X","-Pn","-j",",".join(map(str,meta["slurm_job_ids"])),
                    "-o","JobID,Partition,State,ExitCode,Elapsed"],text=True).splitlines())
    save_json(bundle/"metadata.json",meta)
    index(bundle,meta["status"])
