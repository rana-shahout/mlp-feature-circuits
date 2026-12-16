"""Shard workers and hash-checked collection for minimal-teachers-cart-v1."""
import csv
import os
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from . import CFG, PLAN, budgets, encode, fit_tree, lazy, locks, metrics, targets
from ..artifacts import atomic, digest, read_json, save_json
from ..dictionary.batch_quality import settings
from ..dictionary.calibration import calibrate_deployment
from ..dictionary.checkpoints import load_dictionary, load_encoder
from ..dictionary.gates import Encoder
from ..dictionary.optimization import fit
from ..dictionary.selection import selection_indices
from ..minimal_teachers.audit import ridge
from ..minimal_teachers.data import ROOT, bits, require, split
from ..minimal_teachers.learn import restore, load_manifest, evaluate
from ..minimal_teachers.search import passes
from ..training import predictions, save_torch, freeze


def manifest(raw):
    require(digest(raw/"config.yaml") == digest(PLAN), "Plan drift")
    root = Path(os.environ["MLP_RUNS"])/"direction1/minimal-teachers-v1"
    path = root/CFG["handoff"]/"teacher_manifest.json"
    meta = load_manifest(path, CFG["manifest_sha256"])
    require(meta["source_run"] == "20261216t154540z-55eff577-d209-4d2a-8279-8bd77d3fd59d",
            "Unexpected training ancestry")
    return meta


def verify(raw, meta):
    pointer = read_json(Path(os.environ["MLP_RUNS"])/"direction1/minimal-teachers-v1/selected.json")
    require(pointer["run_id"] == CFG["handoff"] and pointer["sha256"] == CFG["manifest_sha256"]
            and digest(pointer["manifest_path"]) == pointer["sha256"], "Handoff changed")
    for task in CFG["tasks"]:
        c = meta["cohorts"][task]
        models = c["selected"]["models"]
        n = passes(models, c["target"], task=="absolute")
        require(n == c["selected"]["passes"] and
                c["qualified"] == (c["wide_floor_pass"] and n>=4) == ("exactly-one" not in task),
                "Qualification drift")
        require([m["identity"]["seed"] for m in models] == meta["seeds"]["paired"], "Pairing")
        probes = [split(meta, task, role)[0][:256] for role in ("FIT","SELECT","STUDENT_VAL")]
        width = split(meta, task, "WIDTH")[:2]
        for m in models:
            require(m["identity"]["task"] == task and meta["source_run"] in Path(m["path"]).parts,
                    "Wrong teacher")
            teacher = restore(m)
            weights = torch.load(m["path"],map_location="cpu",weights_only=True)["weights"]
            require(count(teacher)==m["params"] and
                    sum(layer.weight.numel() for layer in teacher.layers)==m["macs"], "Teacher costs")
            for probe in probes:
                manual = probe
                for j in range(len(teacher.layers)):
                    manual = manual @ weights[f"layers.{j}.weight"].T + weights[f"layers.{j}.bias"]
                    if j+1 < len(teacher.layers):
                        manual = manual.relu()
                torch.testing.assert_close(manual,teacher(probe),rtol=1e-4,atol=1e-4)
            score = evaluate(teacher, width, c["scale"])["score"]
            require(abs(score-m["measurements"]["width"]["score"]) < 1e-4, "WIDTH drift")
        print(task, n, c["qualified"], flush=True)
    save_json(raw/"verified.json", pointer)


def methods(task):
    yield from ("raw","random","sae","oa","tc","joint")
    if task != "absolute":
        yield "joint_logits"
    if task.endswith(("-one","or")):
        yield "oracle"


def artifact(p):
    return dict(path=str(p),sha256=digest(p))


def checked(a):
    require(digest(a["path"]) == a["sha256"], "Artifact drift")
    return Path(a["path"])


def seal(path, obj):
    if path.exists():
        require(read_json(path)==obj, f"Immutable {path}")
    else:
        save_json(path,obj)


def train(folder, task, rep, meta, rec):
    teacher = restore(rec,"cuda")
    x = split(meta,task,"FIT","cuda")[0]
    v = split(meta,task,"SELECT","cuda")[0]
    y,t = predictions(teacher,x), predictions(teacher,v)
    opt = meta["audit_recipe"]
    base = yaml.safe_load((ROOT/"configs/framework/batchtopk-quality-v1.yaml").read_text())
    width,k,batch,epochs = opt.get(task,opt["boolean"])
    base["custom"] = dict(width=width,batch=batch,evaluate=2,dead_window=1)
    base["training"]["lr"] = opt["lr"]
    seed = CFG["dictionary_seeds"][rep]
    for method in methods(task):
        out = folder/f"{method}.json"
        if out.exists():
            info = read_json(out)
            require(info["teacher"]==rec["sha256"] and info["seed"]==seed, "Stale dictionary")
            for key in ("encoder","dictionary"):
                if key in info:
                    checked(info[key])
            continue
        info = dict(task=task, replica=rep, seed=seed, teacher=rec["sha256"], method=method,
                    manifest=CFG["manifest_sha256"], site="x", job=os.getenv("SLURM_JOB_ID"),
                    gpu=torch.cuda.get_device_name(), partition=os.getenv("SLURM_JOB_PARTITION"))
        if method in ("raw","oracle"):
            seal(out, info)
            continue
        if method=="random":
            torch.manual_seed(seed)
            enc = Encoder(x.shape[1],width,"batchtopk",k,x.mean(0),.5).to(x)
            calibrate_deployment(enc,x[:base["training"]["calibration_rows"]],batch,opt["calibration"])
            info.update(settings=dict(init="torch.Linear", calibration=opt["calibration"],
                                      calibration_rows=base["training"]["calibration_rows"]))
        else:
            family = "joint" if method.startswith("joint") else method
            s = settings(base,"custom",family,seed,len(x),k,epochs)
            s["calibration"] = opt["calibration"]
            fy,sy = [targets(method,a,task=="absolute") for a in (y,t)]
            path = folder/f"{method}.pt"
            prov = {a:b for a,b in info.items() if a not in ("job","gpu","partition")}
            model,h,i,_ = fit(s,prov,base["targets"],teacher,x,fy,v,sy,path)
            decision = selection_indices(h,s,base["targets"]["relative_l0"])
            require(i==decision["selected"],"Selection drift")
            enc = model.encoder
            info.update(settings=s,decision=decision,step=h[i]["step"],dictionary=artifact(path),
                        target="input" if method=="sae" else "continuous" if task=="absolute" else
                        "probabilities" if method=="joint" else "logits",
                        objective={"sae":"reconstruct x", "oa":"reconstruct x and preserve teacher through reconstruction",
                                   "tc":"predict output", "joint":"reconstruct x and predict output"}[family])
        path = folder/f"{method}-encoder.pt"
        save_torch(path,freeze(enc).cpu())
        info.update(encoder=artifact(path),cutoff=float(enc.cutoff),width=width,requested=k,
                    identities="encoder sha256 and zero-based affine row")
        seal(out,info)


def timed(fn):
    fn()
    samples=[]
    for _ in range(7):
        start=time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns()-start)/256000)
    return float(np.median(samples))


def count(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


@torch.no_grad()
def cart(folder,task,rep,meta,rec,method):
    info = read_json(folder/f"{method}.json")
    require(info["teacher"]==rec["sha256"] and info["method"]==method, "Feature identity")
    teacher = restore(rec)
    x,fy,_ = split(meta,task,"FIT")
    v,truth,_ = split(meta,task,"STUDENT_VAL")
    y,t = predictions(teacher,x),predictions(teacher,v)
    enc = load_encoder(checked(info["encoder"])) if "encoder" in info else None
    model = load_dictionary(checked(info["dictionary"]),x,targets(method,y,task=="absolute")) if "dictionary" in info else None
    def features(a):
        if method=="oracle":
            cs = meta["data"]["formulas"][meta["tasks"][task][0]]["clauses"]
            return bits(a.numpy(),cs).astype("f")
        return encode(a,enc)
    z,zv = features(x),features(v)
    if model is not None:
        for key,value in model.encoder.state_dict().items():
            require(torch.equal(enc.state_dict()[key],value),"Encoder drift")
    if enc is not None:
        require(enc.mechanism=="batchtopk","Nonlocal gate")
        scores = ((v[:256]-enc.center).double() @ enc.affine.weight.double().T + enc.affine.bias).float()
        torch.testing.assert_close(enc.activate(scores),torch.from_numpy(zv[:256]))
    params = count(enc)
    enc_bytes = 4*(params+x.shape[1]+1) if enc else 0
    feature = digest(folder/f"{method}.json")
    base = dict(feature_sha256=feature,encoder_sha256=info.get("encoder",{}).get("sha256"),
                task=task,qualified=meta["cohorts"][task]["qualified"],replica=rep,
                seed=rec["identity"]["seed"],method=method,split="STUDENT_VAL",
                teacher_macs=rec["macs"],teacher_params=rec["params"],teacher_bytes=4*rec["params"],
                encoder_params=params,encoder_macs=z.shape[1]*x.shape[1] if enc else 0,
                decoder_params=count(model)-params if model else 0,
                activity=float(np.count_nonzero(zv)/len(v)),requested=info.get("requested"),
                dead_fraction=float((~z.any(0)).mean()),width=z.shape[1],
                host=platform.node(),job=os.getenv("SLURM_JOB_ID"))
    rows=[]
    def add(route,p,prob=False,**kw):
        d = metrics(p,t.softmax(1) if prob else t,truth,y.softmax(1) if prob else y,fy)
        if prob:
            d.update(probability_nmse=d.pop("nmse"),probability_rmse=d.pop("rmse"))
            d.pop("strict")
        rows.append(base | d | dict(route=route,**kw))
    if model and model.input_head is not None:
        recon = model.input_head(torch.from_numpy(zv))
        base["reconstruction_nmse"]=float((recon-v).square().mean()/x.var(0,unbiased=False).mean())
        add("reconstruction", predictions(teacher,recon))
    if model and model.output_head is not None:
        add("native",model.output_head(torch.from_numpy(zv)),method=="joint" and task!="absolute")
    ridge_file = folder/f"{method}-ridge.pt"
    p,coeff = ridge(torch.from_numpy(z),y,torch.from_numpy(zv),meta["audit_recipe"]["ridge"])
    save_torch(ridge_file,coeff)
    add("ridge",p,model=artifact(ridge_file))
    a=v[:256]
    ref=timed(lambda: teacher(a))
    for sweep,budget in budgets():
        label=budget or "unrestricted"
        path=folder/f"{method}-{sweep}-{label}.pkl"
        done=path.with_suffix(".json")
        if done.exists():
            row=read_json(done)
            checked(row["model"])
            require(row["feature_sha256"] == feature and row["sweep"] == sweep
                    and row["budget"] == label and row["model"]["path"] == str(path), "Stale tree")
            rows.append(row)
            continue
        start=time.perf_counter()
        tree=fit_tree(z,y.numpy(),sweep,budget,base["seed"])
        seconds=time.perf_counter()-start
        atomic(path,lambda p:p.write_bytes(pickle.dumps(tree,protocol=5)))
        pred=tree.predict(zv)
        lp,d,u=lazy(tree,torch.from_numpy(zv) if method=="oracle" else v,enc)
        np.testing.assert_array_equal(lp,pred)
        size=path.stat().st_size
        n=int(tree.tree_.node_count)
        oracle=method=="oracle"
        add("cart",pred,sweep=sweep,budget=label,depth=int(tree.get_depth()),nodes=n,
            leaves=int(tree.get_n_leaves()),internal=n-int(tree.get_n_leaves()),tree_bytes=size,
            total_bytes=None if oracle else size+enc_bytes,model=artifact(path),
            decisions=float(d.mean()),decisions_p95=float(np.percentile(d,95)),
            distinct=float(u.mean()),distinct_p95=float(np.percentile(u,95)),
            lazy_rows=float(u.mean()) if enc else 0,lazy_macs=float(u.mean()*x.shape[1]) if enc else 0,
            teacher_us=ref,cached_us=timed(lambda:tree.predict(zv[:256])),
            full_us=None if oracle else timed(lambda:tree.predict(features(a))),
            lazy_us=None if oracle else timed(lambda:lazy(tree,a,enc)),fit_seconds=seconds)
        save_json(done,rows[-1])
        print(task,rep,method,sweep,label,seconds,flush=True)
    save_json(folder/f"{method}-rows.json",rows)


def collect(raw,dest):
    meta=manifest(raw)
    rows=[]
    entries=[]
    for task in CFG["tasks"]:
        for rep,rec in enumerate(meta["cohorts"][task]["selected"]["models"]):
            checked(rec)
            folder=raw/task/str(rep)
            for method in methods(task):
                info=read_json(folder/f"{method}.json")
                require(info["teacher"]==rec["sha256"] and info["method"]==method and
                        info["replica"]==rep and info["task"]==task and info["seed"]==CFG["dictionary_seeds"][rep],
                        "Wrong dictionary")
                for key in ("dictionary","encoder"):
                    if key in info:
                        checked(info[key])
                group=read_json(folder/f"{method}-rows.json")
                for row in group:
                    require(row["feature_sha256"]==digest(folder/f"{method}.json")
                            and row["encoder_sha256"]==info.get("encoder",{}).get("sha256"), "Feature changed")
                    require((row["task"],row["replica"],row["seed"],row["method"],row["split"])==
                            (task,rep,rec["identity"]["seed"],method,"STUDENT_VAL"),"Wrong paired row")
                    if "model" in row:
                        checked(row["model"])
                    if row["route"]=="cart":
                        require(row==read_json(Path(row["model"]["path"]).with_suffix(".json")),"Row drift")
                rows.extend(group)
                entries.append(info | dict(diagnostics=[r for r in group if r["route"]!="cart"]))
    result=locks(rows)
    require(len(result)==sum(len(list(methods(t)))*(4 if t=="absolute" else 8) for t in CFG["tasks"]),
            "Lock coverage")
    seal(dest/"validation_locks.json",result)
    seal(dest/"feature_manifest.json",dict(schema="frozen-x-v1",training="FIT",selection="SELECT",
        validation="STUDENT_VAL",plan=CFG,entries=entries,teacher=read_json(raw/"verified.json"),
        deployment="float32 centered inputs, float64 dot and bias, float32 strict cutoff"))
    def write(path):
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            w.writeheader()
            w.writerows(rows)
    atomic(dest/"metrics.csv",write)


def main(raw,mode,index="0",method=None):
    raw=Path(raw).resolve()
    meta=manifest(raw)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if mode=="verify":
            return verify(raw,meta)
        require(read_json(raw/"verified.json")["sha256"]==CFG["manifest_sha256"],"Missing verification")
        if mode=="collect":
            return collect(raw,raw)
        require(0<=int(index)<40,"Invalid index")
        i,rep=divmod(int(index),5)
        task=CFG["tasks"][i]
        rec=meta["cohorts"][task]["selected"]["models"][rep]
        folder=raw/task/str(rep)
        folder.mkdir(parents=True,exist_ok=True)
        if mode=="train":
            return train(folder,task,rep,meta,rec)
        require(mode=="cart","Unknown mode")
        for name in methods(task):
            if method is None or name==method:
                cart(folder,task,rep,meta,rec,name)
