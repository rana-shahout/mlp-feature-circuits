"""Publish paired fidelity, concept and inference-cost results."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np

from ..artifacts import atomic, digest, read_json, save_json
from ..cart.report import write_csv
from ..dictionary.prepost_report import job_accounting, moments, update_latest
from ..dictionary.repair_report import index
from .evaluation import check_lock, grid, verify
from .plan import cart_dir, dictionary_dir, entries, teacher_dir


HEADING = "## Direction 1 Recursive Majority-3 on 27 bits"
PRIMARY = ("raw-h2","raw-x-h1-h2","code-h2","code-x-h1-h2","code-x-h1-h2-matched")


def figures(bundle, rows, concept, paired, timings):
    from matplotlib import pyplot as plt

    folder = bundle/"figures"
    folder.mkdir(exist_ok=True)
    output = []

    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(folder/f"{name}.{ext}",dpi=300)
        plt.close(fig)
        output.append(name)

    test = [r for r in rows if r["split"]=="test" and r["cap"] is not None]
    for depth in (4,2):
        available = [r for r in test if r["teacher_depth"]==depth]
        if not available:
            continue
        groups = [("primary-h2",list(PRIMARY))] if depth==4 else []
        remainder = [m for m in dict.fromkeys(r["mode"] for r in available) if m not in PRIMARY]
        for cut in dict.fromkeys(m.split("-")[-1] for m in remainder):
            groups.append((f"t{depth}-{cut}",[m for m in remainder if m.endswith("-"+cut)]))
        for title, modes in groups:
            for axis,sweep in (("cap","depth"),("depth","depth"),("nodes","leaf")):
                fig,axes = plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
                for ax,metric in zip(axes,("nmse","accuracy","agreement")):
                    for mode in modes:
                        buckets = defaultdict(list)
                        for row in available:
                            if row["mode"]==mode and row["sweep"]==sweep:
                                buckets[row["cap"]].append(row)
                        points = list(buckets.values())
                        if points:
                            means = [moments(r[metric] for r in point) for point in points]
                            ns = sorted({len(point) for point in points})
                            ax.errorbar([np.mean([r[axis] for r in point]) for point in points],
                                        [a for a,_ in means],yerr=[s or 0 for _,s in means],lw=1,
                                        marker=".",label=f"{mode} (n={','.join(map(str,ns))})")
                    ax.set(xlabel={"cap":"Requested depth","depth":"Realized depth","nodes":"Realized nodes"}[axis],
                           ylabel={"nmse":"Logit NMSE","accuracy":"Task accuracy","agreement":"Teacher agreement"}[metric])
                    if metric=="nmse":
                        ax.set_yscale("symlog",linthresh=1e-5)
                    if axis=="nodes":
                        ax.set_xscale("log")
                axes[-1].legend(fontsize=7)
                save(fig,title+"-"+axis)
    if paired:
        fig,ax = plt.subplots(figsize=(6,3.6),layout="constrained")
        tags = list(dict.fromkeys(r["point"] for r in paired))
        for i,tag in enumerate(tags):
            vals = [r["delta"] for r in paired if r["point"]==tag]
            mean,sd = moments(vals)
            ax.scatter(np.full(len(vals),i),vals,s=14)
            ax.errorbar(i,mean,yerr=sd,fmt="kx",capsize=4)
        ax.axhline(0,color="0.5",lw=1)
        ax.set_xticks(range(len(tags)),tags)
        ax.set(xlabel="Requested depth or per-replica mean",ylabel="TEST NMSE mixed − single")
        save(fig,"primary-paired")
    if concept:
        displayed = [r for r in concept if r["teacher_depth"]==4 and r["control"]=="actual"]
        labels = list(dict.fromkeys(r["mode"] for r in displayed))
        if labels:
            gate_names = [f"a{i}" for i in range(1,10)]+[f"b{i}" for i in range(1,4)]
            matrix = np.array([[np.mean([r["balanced_accuracy"] for r in displayed if r["mode"]==m and r["gate"]==g])
                                for g in gate_names] for m in labels])
            fig,ax = plt.subplots(figsize=(8,5.2),layout="constrained")
            graphic = ax.imshow(matrix,vmin=.5,vmax=1,cmap="viridis",aspect="auto")
            ax.set_xticks(range(12),gate_names)
            ax.set_yticks(range(len(labels)),labels)
            ax.set(xlabel="Oracle intermediate gate",ylabel="T4 representation")
            fig.colorbar(graphic,ax=ax,label="TEST balanced accuracy")
            save(fig,"concept-t4")
    relevant = [r for r in timings if r["teacher_depth"]==4 and r["mode"] in PRIMARY and r["point"]=="depth-8"]
    if relevant:
        fig,axes = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
        for mode in PRIMARY:
            vals = [r for r in relevant if r["mode"]==mode]
            if not vals:
                continue
            for key,style in (("eager","-"),("tree_only","--")):
                means = [np.mean([r["median_us"] for r in vals if r["path"]==key and r["batch"]==n]) for n in (1,32,256)]
                axes[0].plot([1,32,256],means,style,marker=".",label=f"{mode} {key}")
            picked = [r for r in test if r["teacher_depth"]==4 and r["mode"]==mode and r["sweep"]=="depth" and r["cap"]==8]
            if picked:
                axes[1].scatter(np.mean([r["nmse"] for r in picked]),np.mean([r["eager_macs"] for r in picked]),label=mode)
        native = [np.mean([r["median_us"] for r in relevant if r["path"]=="teacher" and r["batch"]==n]) for n in (1,32,256)]
        axes[0].plot([1,32,256],native,"k.-",label="Native teacher")
        axes[0].set(xscale="log",yscale="log",xlabel="Batch size",ylabel="CPU latency (µs per batch)")
        axes[1].set(xlabel="TEST logit NMSE",ylabel="Eager affine MACs per example")
        for ax in axes:
            ax.legend(fontsize=6)
        save(fig,"primary-cost")
    return output


def publish(raw,plan,manifest):
    bundle = Path(manifest["bundle"])
    meta_file = bundle/"metadata.json"
    meta = read_json(meta_file)
    if meta["status"]=="completed":
        return
    rows, concepts, paired, timings, ablations, teachers, dictionaries, probes, endpoints = [],[],[],[],[],[],[],[],[]
    checkpoints = []
    completed = 0
    for depth in plan["architectures"]:
        root = raw/f"t{depth}"
        cohort = check_lock(raw,depth) if (root/"test-lock.json").exists() else None
        if cohort:
            atomic(bundle/f"t{depth}-test-lock.json",lambda tmp:tmp.write_bytes((root/"test-lock.json").read_bytes()))
        for seed in entries(plan,depth,"teacher"):
            td = teacher_dir(raw,depth,seed)
            if (td/"done.json").exists():
                r = read_json(td/"done.json")
                verify(td/"state.pt",r["sha256"])
                checkpoints.append(str(td/"state.pt"))
                teachers.append(dict(teacher_depth=depth,seed=seed,development=seed==plan["dev_teacher"],
                                     qualified=r["qualified"],parameters=r["parameters"],**r["selected"]))
        for phase in ("development","confirmation"):
            for m,value,i in entries(plan,depth,phase):
                folder = dictionary_dir(raw,depth,m,i,value)
                if not (folder/"metrics.json").exists():
                    continue
                record = read_json(folder/"metrics.json")
                base = dict(teacher_depth=depth,mode=m["name"],replica=i,width=m["width"],phase=phase)
                if "failure" in record:
                    dictionaries.append(base|dict(coefficient=value,failure=record["failure"]))
                    continue
                checkpoints.append(str(verify(folder/"state.pt",record["checkpoint_sha256"])))
                verify(folder/"encoder.pt",record["export_sha256"])
                base |= dict(coefficient=record["contract"]["coefficient"],seed=record["contract"]["seed"])
                dictionaries.append(base|dict(l0=record["select"]["l0"],nmse=record["select"]["nmse"]["output"],
                     qualified=record["qualified"],stable=not record["stability_reasons"],dead=record["dead"],
                     never=record["never"],parameters=record["parameters"],prefix_parameters=record["prefix_parameters"],
                     checkpoint=str(folder/"state.pt"),metrics=str(folder/"metrics.json")))
                for site,metrics in record["ablations"].items():
                    ablations.append(base|dict(site=site,split="select",**metrics))
                if (folder/"probes.json").exists():
                    result = read_json(folder/"probes.json")
                    probes.extend(base|point for point in result.get("points",[dict(failure=result.get("excluded"))]))
        run_rows = {}
        for m,_,i in entries(plan,depth,"cart"):
            folder = cart_dir(raw,depth,m,i)
            base = dict(teacher_depth=depth,mode=m["name"],replica=i,width=m["width"],
                        teacher_seed=plan["teachers"][i],cart_seed=plan["carts"][i])
            if not (folder/"test.json").exists():
                if (folder/"done.json").exists():
                    done = read_json(folder/"done.json")
                    rows.extend(base|read_json(verify(*link))|dict(split="tree_val",point=n)
                                for n,link in done["points"].items())
                continue
            assert cohort is not None
            value = read_json(folder/"test.json")
            if len(value["points"])!=len(grid(plan)):
                raise ValueError("Incomplete TEST curve")
            completed += 1
            run_rows[m["name"],i] = value["points"]
            for p,r in value["points"].items():
                for split,key in (("tree_val","validation"),("test","test")):
                    rows.append(base|r[key]|dict(split=split,point=p,cap=r["validation"]["cap"],
                                sweep=r["validation"]["sweep"],eager_macs=r["eager_macs"],indexed_macs=r["indexed_macs"],
                                indexed_disagreements=r.get("indexed_disagreements"),indexed_checked=r.get("indexed_checked"),
                                tree=r["tree"][0],tree_sha256=r["tree"][1]))
                timings.extend(base|dict(point=p,**t) for t in r.get("timing",[]))
            rows.append(base|value["teacher"]|dict(split="test",point="native",cap=None,sweep="native"))
            for key in ("concept","control"):
                concepts.extend(base|r|dict(control="actual" if key=="concept" else "shuffled",reference=ref)
                                for r,ref in zip(value[key],value["reference"]))
            diag = read_json(folder/"diagnostics.json")
            ablations.extend(base|dict(site=site,split="tree_val",**r) for site,r in diag["tree_val_ablation"].items())
        if cohort:
            for choice in cohort["choices"]:
                scored = [rs[choice["point"]] for (m,_),rs in run_rows.items() if m==choice["mode"] and choice["point"] in rs]
                result = dict(teacher_depth=depth,**choice,n=len(scored))
                for split in ("validation","test"):
                    for metric in ("nmse","agreement","accuracy","depth","nodes"):
                        if scored:
                            result[f"{split}_{metric}"],result[f"{split}_{metric}_sd"] = moments(r[split][metric] for r in scored)
                endpoints.append(result)
        if depth==4:
            for i in range(len(plan["teachers"])):
                if any((mode,i) not in run_rows for mode in ("code-h2","code-x-h1-h2")):
                    continue
                single,mixed = (run_rows[mode,i] for mode in ("code-h2","code-x-h1-h2"))
                vals = [(f"depth-{cap}",mixed[f"depth-{cap}"]["test"]["nmse"]-single[f"depth-{cap}"]["test"]["nmse"])
                        for cap in plan["probe_depths"]]
                paired.extend(dict(replica=i,teacher_seed=plan["teachers"][i],point=p,delta=float(v))
                              for p,v in [*vals,("mean",np.mean([v for _,v in vals]))])
    for name,items in (("metrics",rows),("concepts",concepts),("paired",paired),("timings",timings),
                       ("ablation",ablations),("teachers",teachers),("dictionaries",dictionaries),("probes",probes),
                       ("operating-points",endpoints)):
        if items:
            write_csv(bundle/f"{name}.csv",items)
    expected = sum(len(entries(plan,d,"cart")) for d in plan["architectures"])
    status = "completed" if completed==expected else "incomplete"
    lines = ["# Recursive Majority-3 on 27 bits","",f"Status **{status}**. Held-out replicas {completed}/{expected}.",
             "", "CART predicts frozen teacher logits. The primary T4 pair shares the prefix through h2.",
             "Single-coordinate probes measure decodability. The exported predictors use only the declared prefix.", ""]
    if teachers:
        lines += ["| Teacher | Confirmations above 98% validation accuracy | Mean validation accuracy |",
                  "|---|---:|---:|"]
        for depth in plan["architectures"]:
            cohort = [r for r in teachers if r["teacher_depth"]==depth and not r["development"]]
            if cohort:
                lines.append(f"| T{depth} | {sum(r['qualified'] for r in cohort)}/{len(cohort)} | "
                             f"{np.mean([r['val_accuracy'] for r in cohort]):.4f} |")
    if paired:
        mean,sd = moments(r["delta"] for r in paired if r["point"]=="mean")
        lines += ["",f"Primary four-depth TEST delta, mixed minus single, was {mean:.5g} "
                      f"± {sd if sd is not None else 'unavailable'} (sample SD, n={len(paired)//5})."]
    lines += [""] + [f"[{p.stem}]({p.name})" for p in sorted(bundle.glob("*.csv"))]
    lines += ["", "[Frozen configuration](config.yaml) · [Slurm and checkpoint records](metadata.json)"]
    for name in figures(bundle,rows,concepts,paired,timings):
        lines += ["",f"![{name}](figures/{name}.png)",f"[PDF](figures/{name}.pdf)"]
    summary = "\n".join(lines)+"\n"
    if any(not (bundle/rel).is_file() for rel in re.findall(r"\]\(([^)]+)\)",summary)):
        raise ValueError("Missing linked report artifact")
    atomic(bundle/"SUMMARY.md",lambda tmp:tmp.write_text(summary))
    accounting = job_accounting(meta)
    meta.update(status=status,checkpoint_paths=checkpoints,accounting=accounting,coverage=dict(completed=completed,expected=expected))
    if status=="completed":
        now = datetime.now(timezone.utc).isoformat()
        meta.update(completed_at_utc=now,summary_validated_at_utc=now)
    save_json(meta_file,meta)
    index(bundle,status,heading=HEADING)
    if status=="completed":
        update_latest(bundle,now)
