"""Version 4 digits development campaign, deliberately without evaluation splits."""

import argparse
import itertools
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from src.models import OriginalMLP
from ..artifacts import digest, read_json, save_json
from ..run import config_for, cuda, load_teacher, lock, split
from ..training import save_torch
from . import mnist
from .campaign import FAMILIES, GATES, verified
from .diagnostics import development_probe, fidelity_gaps, readiness, utilization
from .optimization import fit
from .selection import schedule_for_rows


def context(raw):
    m=read_json(raw/"manifest.json")
    path=raw/"config.yaml"
    if digest(path)!=m["config_sha256"]:
        raise ValueError("Frozen repair configuration changed")
    return m,yaml.safe_load(path.read_text())


def development(raw, dataset, device):
    manifest,plan=context(raw)
    if dataset=="digits8x8":
        source=Path(manifest["digits_source"])
        info,data=verified(source)
        provenance=dict(teacher=info["checkpoint_hash"],targets=info["target_hash"],splits=data["hashes"])
        if provenance!=manifest["digits_identity"]:
            raise ValueError("Digits provenance mismatch")
        teacher=load_teacher(source,config_for(source),device)
        cache=torch.load(source/"targets.pt",weights_only=True,map_location="cpu")
        x,s=[torch.from_numpy(split(source,data,n)[0]) for n in ("fit","select")]
        banks=(x,cache["fit"],s,cache["select"])
    elif dataset=="mnist":
        info=read_json(raw/"mnist-teacher.json")
        if info["status"]!="ready":
            raise RuntimeError("MNIST teacher has not passed readiness")
        if info["teacher_hash"]!=digest(raw/"mnist-teacher.pt") or info["target_hash"]!=digest(raw/"mnist-targets.pt"):
            raise ValueError("MNIST teacher artifact changed")
        x,_,_=mnist.development_split(raw,"fit")
        s,_,_=mnist.development_split(raw,"select")
        teacher=OriginalMLP(*info["architecture"]).to(device)
        teacher.load_state_dict(torch.load(raw/"mnist-teacher.pt",weights_only=True,map_location="cpu"))
        cache=torch.load(raw/"mnist-targets.pt",weights_only=True,map_location="cpu")
        banks=(x,cache["fit"],s,cache["select"])
        provenance=dict(teacher=info["teacher_hash"],targets=info["target_hash"],
                        splits=info["identity"]["data"])
    else:
        raise ValueError("Only registered development benchmarks are supported")
    teacher.eval().requires_grad_(False)
    with torch.no_grad():
        torch.testing.assert_close(teacher(banks[0][:64].to(device)),banks[1][:64].to(device),
                                   rtol=2e-4,atol=2e-4)
    return teacher,tuple(t.to(device) for t in banks),provenance|{"git_commit":manifest["git_commit"]},plan


def settings_for(plan,dataset,family,gate,seed,rows,**overrides):
    spec=plan[dataset]
    s=plan["training"]|dict(family=family,gate=gate,seed=seed,width=spec["width"],k=spec["k"],batch=spec["batch"])
    s|={"lambda":0.,"calibration":"fit_global_quantile_v1"}|overrides
    if gate not in ("topk","batchtopk"): s["aux"]=0.
    return schedule_for_rows(s,spec["epochs"],rows)


def one(raw,dataset,label,stage,teacher,bank,provenance,plan,settings):
    path=raw/"fits"/dataset/stage/label
    path.mkdir(parents=True,exist_ok=True)
    with lock(path/".lock"):
        if (path/"metrics.json").exists():
            return read_json(path/"metrics.json")
        model,history,selected,ever=fit(settings,provenance,plan["targets"],teacher,*bank,path/"state.pt")
        fx,fy,sx,sy=bank
        diag=utilization(model,*bank,teacher,settings["batch"],ever)
        diagnostic=development_probe(model,*bank,settings["batch"],plan["ridge_strengths"])
        flags=readiness(settings,diag,history[selected]["stable"],settings["k"],
                        plan["targets"],settings.get("dense",False))
        info=dict(dataset=dataset,stage=stage,label=label,settings=settings,
                  provenance=provenance,fit_rows=len(fx),unique_fit=(read_json(raw/"mnist-data.json")["splits"]["fit"]["unique"]
                              if dataset=="mnist" and stage!="size" else len(fx)),
                  state=str(path/"state.pt"),gate_threshold=float(model.encoder.cutoff),
                  history=history,selected=history[selected],last=history[-1],
                  flags=flags,gaps=fidelity_gaps(settings,diag),probe=diagnostic,**diag,
                  job_id=os.environ.get("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name())
        save_torch(path/"encoder.pt",model.encoder.export())
        save_json(path/"metrics.json",info)
        return info


def controls(raw,dataset,device):
    teacher,bank,prov,plan=development(raw,dataset,device)
    for family in (*plan["families"],"tc-unconstrained"):
        family_name=family.removesuffix("-unconstrained")
        settings=settings_for(plan,dataset,family_name,"relu",plan["calibration_seed"],len(bank[0]),
                              dense=True,width=plan[dataset]["dense_width"],
                              normalization="none" if family!=family_name else "unit")
        one(raw,dataset,family,"dense-control",teacher,bank,prov,plan,settings)


def calibrate(raw,dataset,family,gate,device):
    teacher,bank,prov,plan=development(raw,dataset,device)
    options=plan["jump_candidates"] if gate=="jump" else plan["batch_candidates"]
    rows=[]
    for i,changes in enumerate(options):
        s=settings_for(plan,dataset,family,gate,plan["calibration_seed"],len(bank[0]),**changes)
        rows.append(one(raw,dataset,f"{family}-{gate}-{i}","calibration",teacher,bank,prov,plan,s))
    selected=min(rows,key=lambda r:(r["selected"]["selection"]["feasible"] is None,
                                    abs(r["select"]["l0"]-r["settings"]["k"]) if
                                    r["selected"]["selection"]["feasible"] is None else 0,
                                    r["select"]["main"]))
    if dataset=="mnist":
        # One factor at a time, with the selected anchor hyperparameters.
        s=selected["settings"].copy()
        s.update({"width":512} if gate=="batchtopk" else {"k":32})
        one(raw,dataset,f"{family}-{gate}","capacity-or-activity",teacher,bank,prov,plan,s)
    folder=raw/"choices"/dataset
    folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/f"{family}-{gate}.json",dict(settings=selected["settings"],candidate=selected["label"],
                 teacher=prov["teacher"],targets=prov["targets"]))


def train_final(raw,dataset,family,gate,seed,device):
    teacher,bank,prov,plan=development(raw,dataset,device)
    choice=read_json(raw/"choices"/dataset/f"{family}-{gate}.json")
    if choice["teacher"]!=prov["teacher"] or choice["targets"]!=prov["targets"]:
        raise ValueError("Calibration and evaluation teacher differ")
    s=choice["settings"]|{"seed":seed}
    one(raw,dataset,f"{family}-{gate}-{seed}","evaluation",teacher,bank,prov,plan,s)
    if dataset=="mnist" and (family,gate) in (("sae","batchtopk"),("tc","jump")):
        raw_images,_,ids=mnist.development_split(raw,"fit")
        _, first=np.unique(raw_images.numpy(),axis=0,return_index=True)
        sequence=np.random.default_rng(661).permutation(np.sort(first))
        for size in plan["mnist"]["subset_sizes"]:
            selected=sequence[:size]
            # Match optimization draws to the full-size anchor. Record the
            # actual number of passes through each smaller unique bank.
            subset=(bank[0][selected],bank[1][selected],*bank[2:])
            metadata=prov|{"nested_mnist_source_rows":ids[selected].tolist()}
            one(raw,dataset,f"{family}-{gate}-{seed}-{size}","size",teacher,subset,metadata,plan,
                s|{"fit_rows":size,"size_matched_draw_schedule":True})


def smoke(raw,device):
    _,plan=context(raw)
    torch.manual_seed(17)
    x=torch.randn(192,8,device=device)
    teacher=OriginalMLP(8,16,3).to(device).eval().requires_grad_(False)
    y=teacher(x)
    for family,gate in itertools.product(FAMILIES,GATES):
        settings=settings_for(plan,"digits8x8",family,gate,43,128,width=24,k=6,batch=32)
        settings.update(steps=64,min_steps=32,eval_every=8,lr_warmup=2,sparsity_warmup=4,
                        lr=.01,dense=True)
        result=one(raw,"fixture",f"{family}-{gate}","smoke",teacher,
                   (x[:128],y[:128],x[128:],y[128:]),{"fixture":17},plan,settings)
        if gate=="relu" and result["select"]["main"] >= .8*result["history"][0]["select"]["main"]:
            raise RuntimeError(f"Learnability guard failed for {family}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","smoke","teacher","controls","calibrate","evaluation","report"))
    p.add_argument("raw",type=Path)
    p.add_argument("--dataset",choices=("digits8x8","mnist"))
    args=p.parse_args()
    raw=args.raw
    _,plan=context(raw)
    if args.stage=="prepare":
        if not (raw/"mnist-data.json").exists():
            mnist.prepare(raw,Path(os.environ["MLP_DATASETS"])/"mnist-official-v1",1043)
    elif args.stage=="report":
        from .repair_report import report
        report(raw)
    else:
        device=cuda()
        task=int(os.environ.get("SLURM_ARRAY_TASK_ID",0))
        if args.stage=="smoke":
            smoke(raw,device)
        elif args.stage=="teacher":
            mnist.train_teacher(raw,plan["mnist_teacher"],device)
        elif args.stage=="controls":
            controls(raw,args.dataset,device)
        elif args.stage=="calibrate":
            calibrate(raw,args.dataset,*list(itertools.product(plan["families"],plan["gates"]))[task],device)
        else:
            family,gate=list(itertools.product(plan["families"],plan["gates"]))[task]
            for seed in plan["evaluation_seeds"]:
                train_final(raw,args.dataset,family,gate,seed,device)


if __name__=="__main__":
    main()
