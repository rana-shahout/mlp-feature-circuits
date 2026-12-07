"""Development-only report and historical checkpoint-selection replay."""

from collections import defaultdict
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import statistics as stats
import subprocess

import torch

from ..artifacts import atomic, read_json, save_json
from ..cart.report import write_csv
from .checkpoints import load_dictionary
from .diagnostics import development_probe, probe, readiness, stable
from .evaluation import evaluate
from .repair import context, development
from .selection import selection_indices

NAMES={"sae":"SAE","tc":"TC","oa":"Output-aware SAE","joint":"Joint"}
COLORS=dict(zip(NAMES,("#2878b5","#db7720","#259563","#a44791")))
OBJECTIVES={"lx":"Input reconstruction","ly":"Direct logits","oa":"Preservation through teacher"}


def index(bundle, status, heading="## Direction 1 — Digits dictionary repair"):
    root=bundle.parents[2]
    path=root/"INDEX.md"
    h=heading
    with (root/".index.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        lines=path.read_text().splitlines()
        if h not in lines:
            lines[2:2]=[h,"","| Run | Status | Report |","| --- | --- | --- |",""]
        rel=bundle.relative_to(root)
        lines=[s for s in lines if f"/{bundle.name}/metadata.json)" not in s]
        link=f"[Summary]({rel}/SUMMARY.md)" if (bundle/"SUMMARY.md").exists() else "Pending"
        lines.insert(lines.index(h)+4,f"| [{bundle.name}]({rel}/metadata.json) | {status} | {link} |")
        atomic(path,lambda p:p.write_text("\n".join(lines)+"\n"))


def audit(raw,plan,manifest):
    historical=Path(manifest["historical_run"])
    rows=[]
    for p in sorted(historical.glob("candidates/*/*/metrics.json")):
        row=read_json(p)
        s=row["settings"]|{"schema":4}
        hs=row["history"]
        idx=selection_indices(hs,s,plan["targets"]["relative_l0"])["selected"]
        saved=next(j for j,h in enumerate(hs) if h["step"]==row["selected_step"])
        converged=(hs[saved]["step"]>=max(s[k] for k in ("min_steps","lr_warmup","sparsity_warmup"))
                   and stable(hs[:saved+1],s,plan["targets"]))
        flags=readiness(s,row,converged,s["k"],plan["targets"],s.get("dense",False))
        rows.append(dict(label=row["name"],stage=row["stage"],family=s["family"],gate=s["gate"],
                         original_step=row["selected_step"],replayed_step=None if idx is None else hs[idx]["step"],
                         original_main=hs[saved]["select"]["main"],
                         replayed_main=None if idx is None else hs[idx]["select"]["main"],
                         original_flags=row["readiness"],assessment_only_flags=flags,
                         alternate_retained=idx in (saved,len(hs)-1)))
    dense=read_json(next((historical/"candidates"/"tc").glob("dense-*/metrics.json")))
    teacher,bank,_,_=development(raw,"digits8x8",torch.device("cpu"))
    model=load_dictionary(Path(dense["checkpoint"]),*bank[:2])
    batch=dense["settings"]["batch"]
    return rows,dict(checkpoint=dense["checkpoint"],recorded_head=dense["select"]["ly"],
                     recorded_probe=dense["probe"]["select"]["nmse"],
                     fit_head=evaluate(model,teacher,*bank[:2],batch)["ly"],
                     select_head=evaluate(model,teacher,*bank[2:],batch)["ly"],
                     ridge_replay=probe(model,*bank,batch),standardized=development_probe(
                         model,*bank,batch,plan["ridge_strengths"]))


def moments(vs):
    return stats.mean(vs),stats.stdev(vs) if len(vs)>1 else None


def figures(bundle, rows):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    output=bundle/"figures"
    output.mkdir(exist_ok=True)
    for kind in ("learning","activity","head-probe","data-size"):
        labels=("ly",) if kind=="head-probe" else ("lx","ly") if kind=="data-size" else tuple(OBJECTIVES)
        datasets=("mnist",) if kind=="data-size" else ("digits8x8","mnist")
        fig, axes=plt.subplots(len(datasets),len(labels),figsize=(4*len(labels),3.8*len(datasets)),
                                 squeeze=False,layout="constrained")
        for i,d in enumerate(datasets):
            samples=[r for r in rows if r["dataset"]==d and
                     (r["stage"]=="evaluation" or (kind=="data-size" and r["stage"]=="size"))]
            groups=defaultdict(list)
            for r in samples:
                s=r["settings"]
                groups[s["family"],s["gate"],r["unique_fit"]].append(r)
            for j,k in enumerate(labels):
                ax=axes[i,j]
                for (family,gate,count),group in sorted(groups.items()):
                    if group[0]["select"][k] is None:
                        continue
                    color=COLORS[family]
                    style="-" if gate=="jump" else "--"
                    mark="o" if gate=="jump" else "s"
                    if kind=="learning":
                        aligned=set.intersection(*(set(h["passes"] for h in r["history"]) for r in group))
                        times=sorted(aligned)
                        for split in ("fit","select"):
                            lookup=[{h["passes"]:h[split][k] for h in r["history"]} for r in group]
                            y,dy=zip(*(moments([r[t] for r in lookup]) for t in times))
                            ax.plot(times,y,ls=style,color=color,alpha=1 if split=="select" else .38)
                            if len(group)>1:
                                ax.fill_between(times,[m-s for m,s in zip(y,dy)],[m+s for m,s in zip(y,dy)],
                                                color=color,alpha=.05)
                    elif kind=="head-probe":
                        x,dx=moments([r["select"]["ly"] for r in group])
                        y,dy=moments([r["probe"]["selected"]["select"]["nmse"] for r in group])
                        ax.errorbar(x,y,xerr=dx,yerr=dy,color=color,marker=mark,capsize=2)
                    else:
                        if kind=="data-size" and (family,gate)!=(("sae","batchtopk") if k=="lx" else ("tc","jump")):
                            continue
                        x,dx=(count,None) if kind=="data-size" else moments([r["select"]["l0"] for r in group])
                        y,dy=moments([r["select"][k] for r in group])
                        ax.errorbar(x,y,xerr=dx,yerr=dy,color=color,marker=mark,capsize=2)
                if kind=="head-probe":
                    high=max(ax.get_xlim()[1],ax.get_ylim()[1])
                    ax.plot([0,high],[0,high],ls=":",color="#777")
                if kind=="data-size":
                    ax.set_xscale("log")
                ax.set(title=f"{d} · {OBJECTIVES[k]}",
                       xlabel={"learning":"Equivalent FIT passes","activity":"SELECT mean L0",
                               "head-probe":"Original head SELECT NMSE","data-size":"Unique FIT images"}[kind],
                       ylabel="Probe SELECT NMSE" if kind=="head-probe" else "NMSE")
                ax.grid(alpha=.2)
        handles=[Line2D([],[],color=c,label=NAMES[f]) for f,c in COLORS.items()]
        handles += [Line2D([],[],color="#555",ls=ls,marker=m,label=l) for ls,m,l in
                    (("-","o","JumpReLU"),("--","s","BatchTopK"))]
        if kind=="learning":
            handles.extend([Line2D([],[],color="#555",alpha=.38,label="FIT"),
                            Line2D([],[],color="#555",label="SELECT")])
        fig.legend(handles=handles,loc="outside lower center",ncol=4,fontsize=8)
        for ext in ("png","pdf"):
            fig.savefig(output/f"{kind}.{ext}",dpi=300)
        plt.close(fig)


def report(raw):
    torch.set_num_threads(1)
    manifest,plan=context(raw)
    bundle=Path(manifest["bundle"])
    rows=[read_json(p) for p in sorted((raw/"fits").glob("*/*/*/metrics.json"))]
    final=[r for r in rows if r["stage"]=="evaluation"]
    older,head=audit(raw,plan,manifest)
    save_json(bundle/"dictionary-details.json",rows)
    save_json(bundle/"historical-dense-tc.json",head)
    write_csv(bundle/"historical-selection-audit.csv",older)
    compact=[]
    for r in rows:
        s=r["settings"]
        compact.append(dict(dataset=r["dataset"],stage=r["stage"],label=r["label"],
                            **{k:s[k] for k in ("family","gate","width","k","seed")},
                            unique_fit=r["unique_fit"],selected_step=r["selected"]["step"],
                            selected_passes=r["selected"]["passes"],last_step=r["last"]["step"],
                            last_passes=r["last"]["passes"],examples=r["last"]["examples"],
                            stopping_reason=r["last"]["stopping_reason"],
                            selection=r["last"]["selection"]["reason"],flags=r["flags"],
                            dead=r["training"]["dead"],dead_fraction=r["training"]["dead"]/s["width"],
                            fit_probe_nmse=r["probe"]["selected"]["fit"]["nmse"],
                            select_probe_nmse=r["probe"]["selected"]["select"]["nmse"],checkpoint=r["state"])
                       | {f"{b}_{k}":r[b][k] for b in ("fit","select") for k in (
                           "lx","ly","oa","l0","inactive","agreement")}
                       | {f"gap_{k}":v for k,v in r["gaps"].items()})
    if compact:
        write_csv(bundle/"metrics.csv",compact)
    delta=sum(r["replayed_step"] not in (None,r["original_step"]) for r in older)
    changed=sum(bool(r["original_flags"])!=bool(r["assessment_only_flags"]) for r in older)
    text=("# Digits dictionary quality after the v4 repair\n\n"
          f"{len(final)}/80 evaluation-seed runs complete. Only FIT and SELECT entered model evaluation.\n\n"
          f"Historical replay chooses a different logged step in {delta}/{len(older)} histories. "
          f"Assessment alone changes pass/fail on {changed} saved selections. Historical checkpoints retain selected "
          "and latest weights, so other logged steps cannot be recovered. "
          f"The archived dense TC replay gave FIT head NMSE {head['fit_head']:.4g}, SELECT head NMSE "
          f"{head['select_head']:.4g}, and SELECT ridge NMSE {head['ridge_replay']['select']['nmse']:.4g}.\n\n")
    if (raw/"mnist-teacher.json").exists():
        m=read_json(raw/"mnist-teacher.json")
        text+=f"MNIST teacher SELECT balanced accuracy {m['balanced_accuracy']:.2%}. Readiness status {m['status']}.\n\n"
    for name in ("mnist-teacher.json","mnist-data.json"):
        if (raw/name).exists(): save_json(bundle/name,read_json(raw/name))
    text+=("| Dataset | Objective / gate | Width / target | n | SELECT L0 | SELECT input / direct / preservation NMSE | Ready |\n"
           "| --- | --- | ---: | ---: | ---: | --- | ---: |\n")
    for d in ("digits8x8","mnist"):
        for f in plan["families"]:
            for g in plan["gates"]:
                group=[r for r in final if r["dataset"]==d and r["settings"]["family"]==f and r["settings"]["gate"]==g]
                def display(k):
                    if not group or group[0]["select"][k] is None: return "—"
                    mean,sd=moments([r["select"][k] for r in group])
                    return f"{mean:.4g}"+(f" ± {sd:.2g}" if sd is not None else "")
                label=f"{plan[d]['width']} / {plan[d]['k']}"
                text+=f"| {d} | {NAMES[f]} / {g} | {label} | {len(group)} | {display('l0')} | {display('lx')} / {display('ly')} / {display('oa')} | {sum(not r['flags'] for r in group)}/{len(group)} |\n"
    if final:
        figures(bundle,rows)
        text+="\n"
        for stem in ("learning","activity","head-probe","data-size"):
            text+=f"![{stem}](figures/{stem}.png)\n\n[PDF](figures/{stem}.pdf)\n\n"
    text+=("\n[Detailed histories](dictionary-details.json) · [Historical audit](historical-selection-audit.csv) · "
           "[Dense TC replay](historical-dense-tc.json) · [Plan](config.yaml) · [Logs](logs/)\n")
    if compact: text+="\n[Per-seed metrics](metrics.csv)\n"
    atomic(bundle/"SUMMARY.md",lambda p:p.write_text(text))
    meta=read_json(bundle/"metadata.json")
    complete=len(final)==80 and sum(r["stage"]=="size" for r in rows)==20
    meta.update(status="completed" if complete else "incomplete",
                completed_utc=datetime.now(timezone.utc).isoformat(),checkpoint_paths=[r["state"] for r in rows],
                slurm_accounting=subprocess.check_output(["sacct","-X","-Pn","-j",",".join(map(str,meta["slurm_job_ids"])),
                                                    "-o","JobID,Partition,State,ExitCode,Elapsed"],text=True).splitlines())
    save_json(bundle/"metadata.json",meta)
    index(bundle,meta["status"])
