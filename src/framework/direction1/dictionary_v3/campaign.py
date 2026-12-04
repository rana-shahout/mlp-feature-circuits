"""Dictionary-only registered development campaign using FIT and SELECT."""

import argparse
import shutil
import os
from pathlib import Path
import subprocess

import torch
import yaml

from src.framework.direction1.artifacts import atomic, digest, read_json, save_json
from src.framework.direction1.run import config_for, cuda, load_teacher, lock, split
from src.framework.direction1.training import save_torch
from src.framework.direction1.dictionary_v2.objectives import Dictionary

from .diagnostics import probe, rank, readiness, relevant, utilization
from .optimization import fit

FAMILIES = ("sae","tc","oa","joint")
GATES = ("relu","topk","batchtopk","jump")


def verified(source):
    teacher = read_json(source/"teacher.json")
    if teacher["status"] != "ready" or digest(source/"teacher.pt") != teacher["checkpoint_hash"]:
        raise ValueError("Frozen teacher mismatch")
    if digest(source/"targets.pt") != teacher["target_hash"]:
        raise ValueError("Frozen development targets mismatch")
    data = read_json(source/"data.json")
    hashes = {name: data["hashes"][name] for name in ("fit","select")}
    for split_name, fingerprint in hashes.items():
        if fingerprint != teacher["data_hashes"][split_name] or digest(source/f"{split_name}.npz") != fingerprint:
            raise ValueError(f"Frozen {split_name} mismatch")
    return teacher, {"hashes": hashes}


def register(config, dataset, run_id):
    plan = yaml.safe_load(config.read_text())
    if plan["schema"] != 3 or len(set(plan["seeds"])) != 3:
        raise ValueError("Expected v3 with three independent seeds")
    source = Path(os.environ["MLP_RUNS"])/"direction1"/plan["datasets"][dataset]
    teacher, data = verified(source)
    raw = Path(os.environ["MLP_RUNS"])/"direction1"/"dictionary-v3"/dataset/run_id
    bundle = Path(os.environ["MLP_POOL_ROOT"])/"results"/"direction1"/"dictionary-v3"/dataset/run_id
    for directory in (raw,bundle):
        directory.parent.mkdir(parents=True,exist_ok=True)
        directory.mkdir()
        (directory/"config.yaml").write_bytes(config.read_bytes())
    (bundle/"logs").mkdir()
    metadata = dict(run_id=run_id,dataset=dataset,status="planned",raw=str(raw),bundle=str(bundle),source=str(source),
                    git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    config_hash=digest(raw/"config.yaml"),teacher_hash=teacher["checkpoint_hash"],
                    target_hash=teacher["target_hash"],split_hashes=data["hashes"],seeds=plan["seeds"],
                    slurm_job_ids=[],gpu_type=None,checkpoint_paths=[str(source/"teacher.pt")])
    save_json(raw/"run.json",metadata)
    save_json(bundle/"metadata.json",metadata)
    return raw,bundle,metadata


def context(raw):
    meta=read_json(raw/"run.json")
    source=Path(meta["source"])
    teacher,data=verified(source)
    config=raw/"config.yaml"
    if (digest(config)!=meta["config_hash"] or teacher["checkpoint_hash"]!=meta["teacher_hash"]
            or teacher["target_hash"]!=meta["target_hash"] or data["hashes"]!=meta["split_hashes"]):
        raise ValueError("Registered development identity differs")
    return meta,yaml.safe_load(config.read_text()),source,data


def parameters(plan,family,gate,width,k,seed,**overrides):
    settings=plan["training"]|dict(family=family,gate=gate,width=width,k=k,seed=seed)|{"lambda":0.}
    if gate not in ("topk","batchtopk"):
        settings["aux"]=0.
    return settings|overrides


@torch.no_grad()
def exact_controls(teacher,x,y,plan):
    dim=x.shape[1]
    reconstruction=Dictionary(x,y,parameters(plan,"sae","relu",2*dim,dim,3043,normalization="none"))
    identity=torch.eye(dim,device=x.device,dtype=x.dtype)
    reconstruction.encoder.affine.weight.copy_(torch.cat((identity,-identity)))
    reconstruction.encoder.affine.bias.zero_()
    reconstruction.input_head.weight.copy_(torch.cat((identity,-identity),dim=1))
    reconstruction.input_head.bias.copy_(reconstruction.encoder.center)
    # On coordinates shifted by the FIT mean, adjust the native bias exactly.
    tc=Dictionary(x,y,parameters(plan,"tc","relu",teacher.W1.out_features,dim,3043,normalization="none"))
    tc.encoder.affine.weight.copy_(teacher.W1.weight)
    tc.encoder.affine.bias.copy_(teacher.W1.bias+teacher.W1.weight@tc.encoder.center)
    tc.output_head.load_state_dict(teacher.W2.state_dict())
    error_x=float((reconstruction.input_head(reconstruction.encoder(x))-x).square().mean())
    error_y=float((tc.output_head(tc.encoder(x))-teacher(x)).square().mean())
    torch.testing.assert_close(reconstruction.input_head(reconstruction.encoder(x)),x,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(tc.output_head(tc.encoder(x)),teacher(x),atol=2e-5,rtol=2e-5)
    return dict(input_mse=error_x,native_tc_mse=error_y)


def refine(trials,target):
    """Propose geometric interpolation or one-sided expansion in coefficient space."""
    points=sorted((r["coefficient"],r["l0"]) for r in trials)
    brackets=[(a,b) for a,b in zip(points,points[1:]) if (a[1]-target)*(b[1]-target)<0]
    if brackets:
        a,b=min(brackets,key=lambda ab: abs(ab[0][1]-target)+abs(ab[1][1]-target))
        return (a[0]*b[0])**.5
    best=min(range(len(points)), key=lambda i:abs(points[i][1]-target))
    if best==0 and points[0][1]<target:
        return points[0][0]/5
    if best==len(points)-1 and points[-1][1]>target:
        return points[-1][0]*5
    neighbors=[i for i in (best-1,best+1) if 0<=i<len(points)]
    i=min(neighbors,key=lambda i:abs(points[i][1]-target))
    return (points[i][0]*points[best][0])**.5


def run_family(raw,family,smoke=False):
    meta,plan,source,data=context(raw)
    device=cuda()
    teacher=load_teacher(source,config_for(source),device)
    target=torch.load(source/"targets.pt",map_location="cpu",weights_only=True)
    fx,sx=[torch.from_numpy(split(source,data,label)[0]).to(device) for label in ("fit","select")]
    fy,sy=[target[label].to(device) for label in ("fit","select")]
    root=raw/("smoke" if smoke else "candidates")/family
    root.mkdir(parents=True,exist_ok=True)
    provenance={key:meta[key] for key in ("teacher_hash","target_hash","split_hashes","config_hash","git_commit")}
    if smoke:
        fx,fy,sx,sy=fx[:64],fy[:64],sx[:32],sy[:32]
    controls=exact_controls(teacher,fx[:128],fy[:128],plan)
    save_json(root/"exact-controls.json",controls)

    def one(name,settings,stage,stop=None,resume_from=None):
        directory=root/name
        directory.mkdir(exist_ok=True)
        with lock(directory/".lock"):
            output=directory/"metrics.json"
            if output.exists():
                return read_json(output)
            checkpoint=directory/"state.pt"
            if resume_from is not None and not checkpoint.exists():
                atomic(checkpoint,lambda target:shutil.copyfile(resume_from,target))
            review=min(settings["steps"],settings["review_steps"]) if stop is None else stop
            continued = checkpoint.exists() and torch.load(checkpoint,map_location="cpu",weights_only=True)["step"] > review
            model,history,best,ever=fit(settings,provenance,plan["targets"],teacher,fx,fy,sx,sy,
                                        checkpoint,stop=None if continued else review)
            extended=continued
            if stop is None and review<settings["steps"] and history[-1]["step"]==review:
                before,last=history[-4],history[-1]
                improving=(last["select"]["main"] < .98*before["select"]["main"] or
                    abs(last["select"]["l0"]-settings["k"]) < .9*abs(before["select"]["l0"]-settings["k"]))
                gap=max(last["select"][key]-last["fit"][key] for key in relevant(family))
                extended=bool(improving and gap <= plan["targets"]["max_gap"] and not last["stable"])
                if extended:
                    model,history,best,ever=fit(settings,provenance,plan["targets"],teacher,fx,fy,sx,sy,checkpoint)
            diag=utilization(model,fx,fy,sx,sy,teacher,settings["batch"],ever)
            details=probe(model,fx,fy,sx,sy,settings["batch"])
            row=dict(stage=stage,name=name,settings=settings,fit=diag["fit"],select=diag["select"],
                     training=diag["training"],probe=details,converged=history[best]["stable"],
                     selected_step=history[best]["step"],last_step=history[-1]["step"],history=history,
                     readiness=readiness(family,diag,history[best]["stable"],settings["k"],
                                         plan["targets"],settings.get("dense",False)),
                     gpu=torch.cuda.get_device_name(),slurm_job=os.environ["SLURM_JOB_ID"],
                     checkpoint=str(checkpoint), resumed_from=str(resume_from) if resume_from else None,
                     extended_after_review=extended)
            save_torch(directory/"encoder.pt",model.encoder.export())
            save_json(output,row)
            return row

    if smoke:
        for gate in GATES:
            overrides={"lambda":.01 if gate in ("relu","jump") else 0}
            one(gate,parameters(plan,family,gate,16,4,3043,steps=3,batch=16,min_steps=0,
                                eval_every=1,lr_warmup=0,sparsity_warmup=0,**overrides),"smoke")
        return
    with lock(root/".family.lock"):
        for seed in plan["search"]["dense_seeds"]:
            one(f"dense-{seed}",parameters(plan,family,"relu",plan["search"]["dense_width"],16,seed,dense=True),"dense")
        coefficients={}
        chosen_paths={}
        complete=[]
        base_seed=plan["seeds"][0]

        def calibration(width,k,gate):
            key=width,k,gate
            if key in coefficients:
                return coefficients[key]
            if gate not in ("relu","jump"):
                return 0.
            options=list(plan["search"]["coefficients"][gate])
            trials=[]
            for index in range(len(options)+plan["search"]["refine"]):
                coefficient=options[index] if index<len(options) else refine(trials,k)
                params=parameters(plan,family,gate,width,k,base_seed,**{"lambda":coefficient})
                row=one(f"cal-{width}-{k}-{gate}-{index}",params,"calibration",plan["search"]["calibration_steps"])
                # Use activity at the end of the 6k run, not a transient best.
                last=row["history"][-1]["select"]
                trials.append(dict(coefficient=coefficient,l0=last["l0"],main=last["main"],checkpoint=row["checkpoint"]))
            chosen=min(trials,key=lambda r:rank({"select":r},k,plan["targets"]["relative_l0"]))
            coefficients[key]=chosen["coefficient"]
            chosen_paths[key]=Path(chosen["checkpoint"])
            save_json(root/f"calibration-{width}-{k}-{gate}.json",dict(trials=trials,chosen=chosen))
            return coefficients[key]

        def seeds(label,stage,width,k,gate,coefficient=0.,**changes):
            return [one(f"{label}-{seed}",parameters(plan,family,gate,width,k,seed,
                            **({"lambda":coefficient}|changes)),stage,
                        resume_from=chosen_paths.get((width,k,gate)) if stage=="anchor" and seed==base_seed else None)
                    for seed in plan["seeds"]]

        for width,k in plan["search"]["anchors"]:
            for gate in GATES:
                value=calibration(width,k,gate)
                complete.extend(seeds(f"anchor-{width}-{k}-{gate}","anchor",width,k,gate,value))
        # Edge capacity arms use the best fixed hard gate on the 256/32
        # SELECT slice, avoiding a width × L0 × mechanism grid.
        comparison=[r for r in complete if r["settings"]["width"]==256 and r["settings"]["gate"] in ("topk","batchtopk")]
        gate=min(comparison,key=lambda r:rank(r,32,plan["targets"]["relative_l0"]))["settings"]["gate"]
        for width,k in plan["search"]["edge_cases"]:
            seeds(f"edge-{width}-{k}-{gate}","edge",width,k,gate)

        for penalty in ("relu","jump"):
            value=calibration(128,16,penalty)
            # Controller is separately labeled and operates on SELECT only.
            seeds(f"adaptive-{penalty}","adaptive",128,16,penalty,value,adaptive=True)
        if family=="tc":
            value=calibration(128,16,"jump")
            for label,change in (("threshold-lr",{"threshold_lr_ratio":.05}),("bandwidth",{"bandwidth":1.}),
                                 ("warmup",{"sparsity_warmup":5000}),("resample",{"recycle_every":1000})):
                seeds(label,"diagnostic",128,16,"jump",value,**change)
        if family=="oa":
            seeds("aux-budget","diagnostic",128,16,"topk",aux_k=16)
            seeds("aux-coefficient","diagnostic",128,16,"batchtopk",aux=.01)
            seeds("random-init","diagnostic",128,16,"topk",initialization="random")
            seeds("unconstrained","diagnostic",128,16,"topk",normalization="none")
        if family in ("oa","joint"):
            seeds("output-weight","diagnostic",128,16,"topk",beta=3.)
        if family=="sae":
            seeds("constant-lr","diagnostic",128,16,"topk",schedule="constant",lr=.001)
        if meta["dataset"]=="digits8x8":
            seeds("regularized","regularization",128,16,"topk",weight_decay=.01)
        save_json(root/"complete.json",dict(family=family))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("smoke","fit","report","audit"))
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--family",choices=FAMILIES)
    args=p.parse_args()
    if args.stage=="smoke":
        for family in FAMILIES:
            run_family(args.run_dir,family,smoke=True)
    elif args.stage=="fit":
        run_family(args.run_dir,args.family or FAMILIES[int(os.environ["SLURM_ARRAY_TASK_ID"])])
    else:
        from .reporting import audit, report
        (audit if args.stage=="audit" else report)(args.run_dir)


if __name__=="__main__":
    main()
