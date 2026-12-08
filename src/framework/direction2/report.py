"""Evaluate locked local and composed exports, then publish a compact report."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import io
import math
from pathlib import Path
import re
import statistics
import subprocess
import time

import torch
from torch.nn import functional as F

from ..direction1.artifacts import atomic, digest, read_json, save_json
from .campaign import context
from .local import Deployment, compose, variance


MODES = ("layer1", "layer2", "both")
NAMES = {"sae":"SAE · native","tc":"TC · learned","oa":"Output-aware SAE · native","joint":"Joint SAE+TC · learned"}
COLORS = dict(zip(NAMES,("#2878b5","#db7720","#259563","#a44791")))


def index(bundle, status):
    root = bundle.parents[2]
    path = root/"INDEX.md"
    title = "## Direction 2 — Sparse local affine replacement"
    with (root/".index.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        old = path.read_text()
        if title not in old:
            first, rest = old.split("\n", 1)
            old = f"{first}\n\n{title}\n\n| Run | Status | Report |\n| --- | --- | --- |\n{rest}"
        rows = [line for line in old.splitlines() if f'/{bundle.name}/metadata.json)' not in line]
        at = rows.index("| --- | --- | --- |", rows.index(title)) + 1
        rel = bundle.relative_to(root)
        summary = f"[Summary]({rel}/SUMMARY.md)" if (bundle/"SUMMARY.md").exists() else "Pending"
        rows.insert(at,f"| [{bundle.name}]({rel}/metadata.json) | {status} | {summary} |")
        atomic(path,lambda p:p.write_text("\n".join(rows)+"\n"))


def quality(pred, target, labels, scale):
    cls = pred.argmax(1)
    correct = cls.eq(labels)
    return dict(output_nmse=float(F.mse_loss(pred,target)/scale), accuracy=float(correct.float().mean()),
                agreement=float(cls.eq(target.argmax(1)).float().mean()),
                balanced_accuracy=statistics.mean(float(correct[labels==k].float().mean()) for k in labels.unique()))


def timing(fn, x, repetitions):
    result = {}
    synchronize = (lambda: torch.cuda.synchronize(x.device)) if x.is_cuda else (lambda: None)
    for n in (1,256):
        sample = x[:n]
        for _ in range(4):
            fn(sample)
        synchronize()
        values = []
        for _ in range(repetitions):
            begin = time.perf_counter_ns()
            for _ in range(5):
                fn(sample)
            synchronize()
            values.append((time.perf_counter_ns()-begin)/5000)
        result[f"latency_us_{n}"] = statistics.median(values)
        result[f"latency_sd_us_{n}"] = statistics.stdev(values)
    return result


def layer_cost(payload):
    c, enc = payload["C"],payload["encoder"]
    q,m = c.shape
    d = enc.affine.in_features
    active = int(c.ne(0).any(0).sum())
    nnz = int(c.count_nonzero())
    return dict(encoder_full=d*m,encoder_static=d*active, gate_full=m,gate_static=active,
                centering_subtractions=d,encoder_bias_full=m,encoder_bias_static=active,
                readout_dense=q*m,readout_sparse=nnz,bias=q, structural_edges=int(payload["support"].sum()),
                numerical_edges=int((c.abs()>payload["residual_limit"]).sum()), possible_edges=q*m,
                used_columns=active,row_fan_in=c.ne(0).sum(1).tolist(),
                collapsed_atoms=0 if payload["decoder"] is None else int(
                    (payload["decoder"]["weight"].norm(dim=0)<1e-8).sum()))


@torch.inference_mode()
def evaluate(raw):
    seal = read_json(raw/"evaluation-lock.json")
    if seal["identity"] != digest(raw/"manifest.json"):
        raise ValueError("Evaluation lock mismatch")
    rows = seal["points"]
    local, pipeline, baseline = [], [], {}
    for dataset in sorted({r["dataset"] for r in rows}):
        plan, _, teacher, banks = context(raw,dataset,torch.device("cpu"),include_test=True)
        scale = variance(banks["fit"][1])
        classes = teacher.W2.out_features
        native = [64*256,256*classes]
        total = sum(native)
        baseline[dataset] = {}
        for name,(pairs,y,labels) in banks.items():
            baseline[dataset][name] = quality(y,y,labels,scale)
        x = banks["test"][0][0][0]
        baseline[dataset]["timing"] = timing(teacher,x,plan["latency_repetitions"])
        pairs = defaultdict(dict)
        for row in rows:
            if row["dataset"] != dataset or row["status"] != "completed":
                continue
            path = Path(row["checkpoint"])
            if digest(path)!=row["sha256"]:
                raise ValueError(f"Changed export {path}")
            payload = torch.load(path,map_location="cpu",weights_only=False)
            eager = Deployment(payload)
            static = Deployment(payload,static=True,sparse=True)
            sparse = Deployment(payload,sparse=True)
            layer = row["layer"]
            cost = layer_cost(payload)
            cost["readout_executed_full"] = cost["readout_sparse"] if sparse.c.layout==torch.sparse_csr else sparse.c.numel()
            cost["readout_executed_static"] = cost["readout_sparse"] if static.c.layout==torch.sparse_csr else static.c.numel()
            params = {k:v for k,v in row.items() if k not in ("history",)}
            params.update(cost,retained_density=cost["structural_edges"]/cost["possible_edges"],
                          training_dead=payload["training_dead"],fit_variances=payload["variance"],
                          residual=payload["residual"],residual_limit=payload["residual_limit"])
            for name,(actual,target,labels) in banks.items():
                u,a = actual[layer-1]
                z = payload["encoder"](u)
                pred = eager(u)
                torch.testing.assert_close(sparse(u[:256]),pred[:256],atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(static(u[:256]),pred[:256],atol=2e-5,rtol=2e-5)
                if payload["decoder"] is not None and params["readout_parameterization"]=="native_induced" and params["execution_contract"]=="local_affine":
                    head = teacher.W1 if layer==1 else teacher.W2
                    decoded = F.linear(z[:256],**payload["decoder"])
                    torch.testing.assert_close(pred[:256],head(decoded),atol=3e-5,rtol=3e-5)
                reconstruct = None if payload["decoder"] is None else float(
                    F.mse_loss(F.linear(z,**payload["decoder"]),u)/payload["variance"][0])
                logits = teacher.W2(pred.relu()) if layer==1 else pred
                edges = z.ne(0).float() @ payload["C"].ne(0).sum(0).float()
                local.append(params|quality(logits,target,labels,payload["variance"][2])|dict(
                    split=name,rec_nmse=reconstruct,pre_nmse=float(F.mse_loss(pred,a)/payload["variance"][1]),
                    l0=float(z.ne(0).sum(1).float().mean()),split_inactive=int(z.ne(0).sum(0).eq(0).sum()),
                    active_edges_analytical=float(edges.mean())))
            key = (row["objective_family"],row["seed"],row["requested_density"],row["sparsification_arm"])
            pairs[key][layer] = (eager,sparse,static,params)
        for (family,seed,density,arm),layers in pairs.items():
            for mode,required in zip(MODES,((1,),(2,),(1,2))):
                if not all(i in layers for i in required):
                    continue
                chosen = {i:layers[i] for i in required}
                params = [v[3] for v in chosen.values()]
                unchanged = sum(native[i-1] for i in (1,2) if i not in chosen)
                edges = sum(p["structural_edges"] for p in params)
                def run(a, index=2):
                    first = chosen[1][index] if 1 in chosen else None
                    second = chosen[2][index] if 2 in chosen else None
                    return compose(teacher,a,first,second)
                cost = dict(
                    macs_full_dense=unchanged+sum(p["encoder_full"]+p["readout_dense"] for p in params),
                    macs_full_sparse=unchanged+sum(p["encoder_full"]+p["readout_executed_full"] for p in params),
                    macs_static=unchanged+sum(p["encoder_static"]+p["readout_executed_static"] for p in params),
                    native_macs=total,unchanged_affine_macs=unchanged,hidden_relu=256,
                    unchanged_bias_additions=sum((256,classes)[i-1] for i in (1,2) if i not in chosen),
                    gate_full=sum(p["gate_full"] for p in params),gate_static=sum(p["gate_static"] for p in params),
                    centering_subtractions=sum(p["centering_subtractions"] for p in params),
                    bias=sum(p["bias"] for p in params),
                    encoder_bias_full=sum(p["encoder_bias_full"] for p in params),
                    encoder_bias_static=sum(p["encoder_bias_static"] for p in params))
                lat = {}
                if arm!="frozen_pruning":
                    for backend,index in (("dense_full",0),("csr_full",1),("csr_static",2)):
                        lat |= {backend+"_"+k:v for k,v in timing(
                            lambda a:run(a,index=index),x,plan["latency_repetitions"]).items()}
                for name,(actual,target,labels) in banks.items():
                    inputs = actual[0][0]
                    pred = run(inputs)
                    torch.testing.assert_close(pred[:256],run(inputs[:256],index=0),atol=.0001,rtol=.0001)
                    pipeline.append(dict(dataset=dataset,objective_family=family,seed=seed,
                                         sparsification_arm=arm,readout_parameterization=params[0]["readout_parameterization"],
                                         mode=mode,requested_density=density,
                                         retained_density=edges/sum(p["possible_edges"] for p in params),
                                         layer1_density=layers[1][3]["retained_density"] if 1 in chosen else None,
                                         layer2_density=layers[2][3]["retained_density"] if 2 in chosen else None,split=name)
                                    |cost|quality(pred,target,labels,scale)|(lat if name=="test" else {}))
    return rows, local, pipeline, baseline


def csvfile(path, rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,lambda p:p.write_text(stream.getvalue()))


def plots(bundle, points, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out=bundle/"figures"
    out.mkdir(exist_ok=True)
    test=[r for r in points if r["split"]=="test"]
    def mean_sd(x):
        return statistics.mean(x),statistics.stdev(x) if len(x)>1 else None

    def draw(stem,xkey,ykey,xlabel,ylabel,control=False):
        fig, axes=plt.subplots(2,3,figsize=(12,6.2),layout="constrained")
        for (dataset,row) in zip(sorted(baseline),axes):
            for mode, ax in zip(MODES,row):
                for family,color in COLORS.items():
                    arms=("adapted","dense_refit","frozen_pruning") if control else ("adapted","dense_refit")
                    for arm in (("adapted","dense_refit"),("frozen_pruning",)) if control else (arms,):
                        groups=defaultdict(list)
                        for r in test:
                            if (r["dataset"],r["mode"],r["objective_family"])==(dataset,mode,family) and r["sparsification_arm"] in arm:
                                groups[r["requested_density"]].append(r)
                        ordered=[g for _,g in sorted(groups.items())]
                        if not ordered:
                            continue
                        x,dx=zip(*(mean_sd([r[xkey] if xkey!="relative_macs" else r["macs_static"]/r["native_macs"]
                                            for r in g]) for g in ordered))
                        y,dy=zip(*(mean_sd([r[ykey] for r in g]) for g in ordered))
                        ax.errorbar(x,y,xerr=[v or 0 for v in dx],yerr=[v or 0 for v in dy],fmt="o-",
                                    linestyle="--" if arm==("frozen_pruning",) else "-",
                                    markersize=3,capsize=2,color=color,lw=1)
                        for xx, yy, group in zip(x,y,ordered):
                            if len(group)!=5:
                                ax.annotate(f"n={len(group)}",(xx,yy),fontsize=6,color=color)
                ax.axhline(baseline[dataset]["test"][ykey],color="#666",lw=.9,ls=":")
                if xkey=="relative_macs":
                    ax.axvline(1,color="#666",lw=.9,ls=":")
                    ax.set_xscale("log")
                ax.set(title=f"{dataset} · {mode}",xlabel=xlabel,ylabel=ylabel)
                ax.grid(alpha=.18)
        legend=[Line2D([],[],color=c,marker="o",label=NAMES[f]) for f,c in COLORS.items()]
        if control: legend.append(Line2D([],[],color="#666",ls="--",label="Frozen pruning"))
        fig.legend(handles=legend,loc="outside lower center",ncol=len(legend))
        for ext in ("png","pdf"):
            fig.savefig(out/f"{stem}.{ext}",dpi=300)
        plt.close(fig)

    draw("nmse-density","retained_density","output_nmse","Structural C density","TEST logit NMSE")
    draw("accuracy-density","retained_density","accuracy","Structural C density","TEST task accuracy")
    draw("nmse-cost","relative_macs","output_nmse","Static sparse MACs / teacher MACs","TEST logit NMSE")
    draw("pruning-control","retained_density","output_nmse","Structural C density","TEST logit NMSE",True)


def report(raw):
    torch.set_num_threads(1)
    manifest=read_json(raw/"manifest.json")
    bundle=Path(manifest["bundle"])
    rows,local,pipelines,baseline=evaluate(raw)
    csvfile(bundle/"metrics.csv",pipelines)
    csvfile(bundle/"local-metrics.csv",local)
    csvfile(bundle/"training-outcomes.csv",[{k:v for k,v in r.items() if k!="history"} for r in rows])
    save_json(bundle/"training-details.json",rows)
    save_json(bundle/"teacher.json",baseline)
    plots(bundle,pipelines,baseline)
    done=sum(r["status"]=="completed" for r in rows)
    infeasible=sum(r["status"]=="infeasible_geometry" for r in rows)
    failed=len(rows)-done-infeasible
    text=("# Direction 2 — Sparse local affine replacement\n\n"
          f"{done} completed exports, {infeasible} geometric outcomes and {failed} failed fits. "
          "TEST is exploratory because the frozen benchmark partitions have prior exposure. "
          "Solid curves report matched dense-refit and sparse adaptation. Points use dictionary-seed "
          "means and sample SD conditional on each teacher. Sparse execution uses CPU PyTorch CSR "
          "where the selected matrix has structural zeros. Active-edge counts are analytical.\n\n")
    test=[r for r in pipelines if r["split"]=="test"]
    for dataset in sorted(baseline):
        for mode in MODES:
            selected=[r for r in test if (r["dataset"],r["mode"],r["sparsification_arm"])==(dataset,mode,"adapted")]
            key=lambda r:(r["objective_family"],r["seed"],r["requested_density"])
            comparison={key(r):r for r in test if r["dataset"]==dataset and r["mode"]==mode and r["sparsification_arm"]=="frozen_pruning"}
            differences=[r["output_nmse"]-comparison[key(r)]["output_nmse"] for r in selected if key(r) in comparison]
            if differences:
                text+=f"- {dataset} {mode} had lower adaptation NMSE in {sum(v<0 for v in differences)}/{len(differences)} same-budget pairs.\n"
    text+="\nCPU timing uses one PyTorch thread, preloaded float32 tensors, four warmups and repeated five-call blocks at batch sizes 1 and 256. Median and sample SD are in the metrics.\n\n"
    for stem in ("nmse-density","accuracy-density","nmse-cost","pruning-control"):
        text+=f"![{stem}](figures/{stem}.png)\n\n[PDF](figures/{stem}.pdf)\n\n"
    text+=("[Pipeline metrics](metrics.csv) · [Local diagnostics](local-metrics.csv) · "
           "[Training outcomes](training-outcomes.csv) · [Histories and provenance](training-details.json) · "
           "[Teacher metrics](teacher.json) · [Frozen config](config.yaml)\n")
    for target in re.findall(r"\]\(([^)]+)\)",text):
        if not (bundle/target).is_file():
            raise ValueError(f"Broken report link {target}")
    atomic(bundle/"SUMMARY.md",lambda p:p.write_text(text))
    meta=read_json(bundle/"metadata.json")
    meta.update(status="completed", completed_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint_paths=[r["checkpoint"] for r in rows if "checkpoint" in r],
                slurm_accounting=subprocess.check_output(["sacct","-X","-Pn","-j",",".join(map(str,meta["slurm_job_ids"])),
                                                         "-o","JobID,Partition,State,ExitCode,Elapsed"],text=True).splitlines())
    save_json(bundle/"metadata.json",meta)
    index(bundle,"completed")
