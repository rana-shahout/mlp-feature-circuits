"""Frozen multioutput CART grids, selection locks, and held-out scoring."""

from collections import defaultdict
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json
from ..cart import core
from ..cart.batchtopk_study import identity, measurements, positive_variance, quality_metrics
from ..cart.two_encoder_tree import benchmark_times
from . import concepts
from .data import examples
from .dictionary import load_export, site_index
from .plan import cart_dir, dictionary_dir, entries, read, teacher_dir
from .teacher import bank, load


def grid(plan):
    return [(f"{s}-{b}",s,b,opts) for s,b,opts in core.grids(plan,2**27,primary=False)]


def bind(path):
    return str(path),digest(path)


def verify(path, sha):
    if digest(path)!=sha:
        raise ValueError(f"Frozen artifact changed: {path}")
    return Path(path)


def model_for(raw,plan,depth,mode,replica,coefficient=None):
    seed = plan["teachers"][replica] if replica>=0 else plan["dev_teacher"]
    td = teacher_dir(raw,depth,seed)
    meta = read_json(td/"done.json")
    teacher = load(td,meta,"cpu")
    dictionary = dictionary_dir(raw,depth,mode,replica,coefficient) if mode["width"] else None
    encoder = None
    if dictionary:
        record = read_json(dictionary/"metrics.json")
        verify(dictionary/"encoder.pt",record["export_sha256"])
        contract = record["contract"]
        expected_seed = plan["dictionaries"][replica] if replica>=0 else plan["dev_dictionary"]
        expected_coefficient = read_json(raw/f"t{depth}"/"recipes.json")[mode["name"]] if replica>=0 else coefficient
        if (contract["sites"],contract["dimensions"],contract["width"],contract["seed"],contract["teacher"],
            contract["coefficient"]) != (mode["sites"],plan["architectures"][depth],mode["width"],expected_seed,
                                         meta["tensor_sha256"],expected_coefficient):
            raise ValueError("Encoder site, seed, teacher, width or recipe mismatch")
        prefix,encoder = load_export(dictionary/"encoder.pt",contract)
    else:
        prefix = teacher.export_prefix(site_index(mode["sites"][-1]))
    return td,teacher,prefix,encoder,dictionary


def project(views, mode, encoder=None, omit=None, indices=None):
    if encoder is None:
        return torch.cat([views[s] for s in mode["sites"]],dim=1)
    return encoder.project(encoder.normalized(views),indices,omit)


@torch.no_grad()
def features(views,mode,encoder=None,omit=None):
    return torch.cat([project({s:views[s][i:i+2048] for s in mode["sites"]},mode,encoder,omit)
                      for i in range(0,len(views["x"]),2048)]).numpy()


def cached(folder,split,data,mode,encoder,key):
    path = folder/f"{split}.npy"
    meta = folder/f"{split}-cache.json"
    if meta.exists():
        spec = read_json(meta)
        if spec["key"]!=key:
            raise ValueError("Stale feature cache contract")
        verify(path,spec["sha256"])
    else:
        z = features(data,mode,encoder)
        atomic(path,lambda tmp:np.save(tmp.open("wb"),z,allow_pickle=False))
        save_json(meta,dict(key=key,sha256=digest(path)))
    z = np.load(path,mmap_mode="r",allow_pickle=False)
    with torch.no_grad():
        fresh = project({s:data[s][:32] for s in mode["sites"]},mode,encoder).numpy()
    np.testing.assert_allclose(z[:32],fresh,rtol=1e-4,atol=2e-5)
    return z


def probes(raw,plan,depth,mode,coefficient):
    folder = dictionary_dir(raw,depth,mode,-1,coefficient)
    outcome = folder/"probes.json"
    if outcome.exists():
        return
    metrics = read_json(folder/"metrics.json")
    if "failure" in metrics or not metrics["select"]["l0"]:
        save_json(outcome,{"excluded":metrics.get("failure","Collapsed code")})
        return
    td,_,_,encoder,_ = model_for(raw,plan,depth,mode,-1,coefficient)
    f,v = (bank(td,s) for s in ("fit","tree_val"))
    fx,vx = (features(d,mode,encoder) for d in (f,v))
    variance = positive_variance(f["y"].numpy())
    rows = []
    for depth_cap in plan["probe_depths"]:
        tree = core.fit(fx,f["y"].numpy(),dict(max_depth=depth_cap),plan["dev_cart"],variance)
        rows.append(dict(cap=depth_cap,nodes=tree.tree_.node_count,
                         **quality_metrics(tree.predict(vx),v["y"].numpy(),v["labels"].numpy(),dict(teacher=variance))))
    save_json(outcome,dict(points=rows,l0=metrics["select"]["l0"]))


def recipes(raw,plan,depth):
    groups = defaultdict(list)
    for mode,coefficient,_ in entries(plan,depth,"development"):
        directory = dictionary_dir(raw,depth,mode,-1,coefficient)
        result = read_json(directory/"probes.json")
        if "points" in result:
            rows = result["points"]
            groups[mode["name"]].append((np.mean([r["nmse"] for r in rows]),np.mean([r["nodes"] for r in rows]),
                                         result["l0"],coefficient))
        else:
            groups[mode["name"]]
    choice = {mode:min(rows)[-1] if rows else None for mode,rows in groups.items()}
    path = raw/f"t{depth}"/"recipes.json"
    if path.exists() and read_json(path)!=choice:
        raise ValueError("Frozen recipes changed")
    save_json(path,choice)


def validate(raw,plan,depth,mode,replica):
    folder = cart_dir(raw,depth,mode,replica)
    folder.mkdir(parents=True,exist_ok=True)
    td,_,_,encoder,region = model_for(raw,plan,depth,mode,replica)
    fit,val = (bank(td,s) for s in ("fit","tree_val"))
    dependencies = [bind(td/name) for name in ("state.pt","done.json","fit.pt","fit.json","tree_val.pt","tree_val.json",
                                                "select.pt","select.json")]
    if region:
        dependencies += [bind(region/name) for name in ("encoder.pt","state.pt","metrics.json")]
    x,v = (cached(folder,s,bank_data,mode,encoder,identity(dict(mode=mode,split=s,dependencies=dependencies)))
           for s,bank_data in zip(("fit","tree_val"),(fit,val)))
    target = fit["y"].numpy()
    mean,variance = target.mean(0),positive_variance(target)
    seed = plan["carts"][replica]
    rows = {}
    for name,sweep,cap,opts in grid(plan):
        result = folder/f"{name}.json"
        treepath = folder/("unrestricted.joblib" if cap is None else f"{name}.joblib")
        if result.exists():
            row = read_json(result)
            verify(*row["tree"])
        else:
            start = time.monotonic()
            if sweep=="constant":
                tree = None
            elif cap is None and treepath.exists():
                tree = joblib.load(treepath)
            else:
                tree = core.fit(x,target,opts,seed,variance)
            seconds = time.monotonic()-start
            if not treepath.exists():
                atomic(treepath,lambda tmp:joblib.dump(tree,tmp))
            metrics = measurements(tree,v,val["y"].numpy(),val["labels"].numpy(),dict(teacher=variance),mean)
            row = dict(sweep=sweep,cap=cap,options=opts,seed=seed,tree=bind(treepath),seconds=seconds,**metrics)
            save_json(result,row)
        rows[name] = bind(result)
    for split in ("fit","tree_val"):
        dependencies += [bind(folder/f"{split}.npy"),bind(folder/f"{split}-cache.json")]
    diagnostics = folder/"diagnostics.json"
    if not diagnostics.exists():
        g = concepts.gates(fit["x"].numpy())
        shuffled = np.random.default_rng(plan["shuffle_seed"]).permutation(len(g))
        probes_fit = dict(gates=concepts.fit(x,g),shuffled=concepts.fit(x,g[shuffled]))
        ablation = {}
        if encoder is not None and len(mode["sites"])>1:
            tree = joblib.load(folder/"depth-8.joblib")
            base = tree.predict(v)
            for site in mode["sites"]:
                altered = tree.predict(features(val,mode,encoder,omit=site))
                ablation[site] = quality_metrics(altered,val["y"].numpy(),val["labels"].numpy(),dict(teacher=variance))
                ablation[site]["tree_logit_mse_change"] = float(np.square(base-altered).mean())
                ablation[site]["tree_decision_change"] = float((base.argmax(1)!=altered.argmax(1)).mean())
        save_json(diagnostics,dict(probes=probes_fit,tree_val_ablation=ablation))
    dependencies.append(bind(diagnostics))
    save_json(folder/"done.json",dict(mode=mode,replica=replica,seed=seed,variance=variance,mean=mean.tolist(),
                                     points=rows,dependencies=dependencies))


def choose(plan, grouped):
    choices = []
    for mode, data in grouped.items():
        for sweep,cost in (("depth","depth"),("leaf","nodes")):
            points = [name for name,s,_,_ in grid(plan) if s in ("constant",sweep)]
            averages = {p:{k:float(np.mean([r[k] for r in data[p]])) for k in (cost,"nodes","nmse","agreement")} for p in points}
            for metric in ("agreement","nmse"):
                for target in plan[metric+"_targets"]:
                    eligible = [p for p in points if (averages[p][metric]>=target if metric=="agreement" else averages[p][metric]<=target)]
                    point = min(eligible,key=lambda p:(averages[p][cost],averages[p]["nmse"],averages[p]["nodes"],points.index(p))) if eligible else None
                    choices.append(dict(mode=mode,sweep=sweep,metric=metric,target=target,point=point))
    return choices


def seal(raw,plan,manifest,depth):
    grouped = defaultdict(lambda:defaultdict(list))
    records = {}
    for mode,_,replica in entries(plan,depth,"cart"):
        folder = cart_dir(raw,depth,mode,replica)
        r = read_json(folder/"done.json")
        if r["mode"]!=mode or r["replica"]!=replica or r["seed"]!=plan["carts"][replica]:
            raise ValueError("Wrong validation replica")
        expected = {n for n,_,_,_ in grid(plan)}
        if set(r["points"])!=expected:
            raise ValueError("Incomplete validation grid")
        for artifact in r["dependencies"]:
            verify(*artifact)
        for point, artifact in r["points"].items():
            item = read_json(verify(*artifact))
            verify(*item["tree"])
            grouped[mode["name"]][point].append(item)
        records[str(folder.relative_to(raw))] = digest(folder/"done.json")
    record = dict(revision=manifest["git_commit"],config=manifest["config_sha256"],split=digest(raw/"data/manifest.json"),
                  recipes=digest(raw/f"t{depth}"/"recipes.json"),depth=depth,coverage=records,choices=choose(plan,grouped))
    path = raw/f"t{depth}"/"test-lock.json"
    candidate = dict(record=record,signature=identity(record))
    if path.exists() and read_json(path)!=candidate:
        raise ValueError("Existing evaluation lock differs")
    save_json(path,candidate)


def check_lock(raw,depth):
    plan,manifest = read(raw)
    path = raw/f"t{depth}"/"test-lock.json"
    if not path.is_file():
        raise ValueError("TEST requires a complete validation lock")
    payload = read_json(path)
    r = payload["record"]
    expected = {str(cart_dir(raw,depth,m,i).relative_to(raw)) for m,_,i in entries(plan,depth,"cart")}
    if (payload["signature"]!=identity(r) or r["revision"]!=manifest["git_commit"] or r["config"]!=manifest["config_sha256"]
            or r["split"]!=digest(raw/"data/manifest.json") or r["depth"]!=depth
            or r["recipes"]!=digest(raw/f"t{depth}"/"recipes.json") or set(r["coverage"])!=expected):
        raise ValueError("Invalid evaluation lock")
    for folder, checksum in r["coverage"].items():
        verify(raw/folder/"done.json",checksum)
    return r


def affine_cost(dimensions,mode,distinct,constant=False):
    if constant:
        return 0,0
    stop = site_index(mode["sites"][-1])
    prefix = sum(a*b for a,b in zip(dimensions[:stop],dimensions[1:stop+1]))
    block = sum(dimensions[site_index(s)] for s in mode["sites"]) if mode["width"] else 0
    return prefix+block*mode["width"],prefix+block*distinct


@torch.no_grad()
def indexed(tree,prefix,encoder,mode,x):
    views,cache = None,{}
    data = tree.tree_
    node = 0
    while data.feature[node]>=0:
        j = int(data.feature[node])
        if j not in cache:
            if views is None:
                views = prefix(x)
            value = (project(views,mode,encoder,indices=[j])[0,0] if encoder is not None
                     else project(views,mode)[0,j])
            cache[j] = float(np.float32(float(value)))
        node = data.children_left[node] if cache[j]<=data.threshold[node] else data.children_right[node]
    return data.value[node,:,0]


@torch.no_grad()
def heldout(raw,plan,depth,mode,replica):
    lock = check_lock(raw,depth)
    folder = cart_dir(raw,depth,mode,replica)
    frozen = read_json(verify(folder/"done.json",lock["coverage"][str(folder.relative_to(raw))]))
    for link in frozen["dependencies"]:
        verify(*link)
    rows = {k:read_json(verify(*v)) for k,v in frozen["points"].items()}
    for r in rows.values():
        verify(*r["tree"])
    _,teacher,prefix,encoder,_ = model_for(raw,plan,depth,mode,replica)
    _,x,t = examples(raw/"data","test",locked_depth=depth)
    inputs = torch.from_numpy(x)
    y = torch.cat([teacher(chunk) for chunk in inputs.split(2048)]).numpy()

    def extract(chunk):
        return project(prefix(chunk),mode,encoder)

    z = torch.cat([extract(chunk) for chunk in inputs.split(2048)]).numpy()
    mean = np.asarray(frozen["mean"])
    scaler = dict(teacher=frozen["variance"])
    targets = {"depth-8",*[item["point"] for item in lock["choices"] if item["mode"]==mode["name"]]}
    scores = {}
    for point,row in rows.items():
        tree = joblib.load(row["tree"][0])
        measured = measurements(tree,z,y,t,scaler,mean)
        eager,lazy = affine_cost(teacher.dimensions,mode,measured["distinct_mean"],measured["nodes"]==1)
        item = dict(validation={k:v for k,v in row.items() if k!="tree"},test=measured,eager_macs=eager,indexed_macs=lazy,
                    tree=row["tree"])
        if point in targets:
            item["timing"] = benchmark_times(tree,extract,teacher,x,mean if tree is None else tree.tree_.value[0,:,0])
            if tree is not None:
                checked = inputs[:256]
                eager_pred = tree.predict(extract(checked).numpy())
                lazy_pred = np.stack([indexed(tree,prefix,encoder,mode,r[None]) for r in checked])
                item["indexed_disagreements"] = int(np.any(eager_pred!=lazy_pred,axis=1).sum())
                item["indexed_checked"] = len(checked)
        scores[point] = item
    diag = read_json(folder/"diagnostics.json")
    g = concepts.gates(x)
    shuffled = np.random.default_rng(plan["shuffle_seed"]+1).permutation(len(x))
    tree = joblib.load(folder/"depth-8.joblib")
    concept = concepts.score(z,g,diag["probes"]["gates"],tree)
    control = concepts.score(z,g[shuffled],diag["probes"]["shuffled"])
    references = [float((x[:,3*j]==g[:,j]).mean()) for j in range(9)]
    references += [float((x[:,9*j]==g[:,9+j]).mean()) for j in range(3)]
    save_json(folder/"test.json",dict(points=scores,concept=concept,control=control,reference=references,
              teacher=quality_metrics(y,y,t,scaler),lock=identity(lock)))
