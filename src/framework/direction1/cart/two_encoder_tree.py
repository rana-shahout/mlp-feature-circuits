"""Multi-output CART over raw views or a frozen two-input encoder export."""

import argparse
import os
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json
from ..dictionary.two_encoder import MODES, load_encoder
from ..run import lock
from . import core
from .batchtopk_sources import fingerprint, frozen_teacher, teacher_bank, verified_file
from .batchtopk_study import identity, measurements, positive_variance, quality_metrics
from .two_encoder_run import plan_for


RAW_MODES = ("raw_input","raw_hidden","raw_both")
ALL_MODES = (*RAW_MODES, *MODES)


class Features:
    def __init__(self, mode, row, benchmark):
        self.mode = mode
        self.encoder = self.prefix = None
        if row:
            contract = row["contract"]
            if contract["benchmark"] != benchmark["teacher_sha256"] or contract["mode"] != mode:
                raise ValueError("Encoder teacher or mode differs")
            self.encoder, self.prefix = load_encoder(verified_file(row["export"], row["export_sha256"]), contract)
        elif mode != "raw_input":
            self.prefix = frozen_teacher(mode_dataset(benchmark),benchmark).W1

    def __call__(self, x):
        h = self.prefix(x).relu() if self.prefix is not None else None
        if self.encoder is not None:
            return self.encoder(x,h)
        if self.mode == "raw_both":
            return torch.cat((x,h),1)
        return x if self.mode == "raw_input" else h


def mode_dataset(benchmark):
    return "dnf" if benchmark["architecture"][-1] == 2 else "mnist"


@torch.no_grad()
def features(mode, x, row, benchmark):
    encoder = Features(mode,row,benchmark)
    return np.concatenate([encoder(torch.from_numpy(chunk.copy())).numpy() for chunk in np.array_split(
        x,max(1,(len(x)+2047)//2048))])


def cached(folder, split, encoder, x, row, benchmark):
    spec = dict(input_sha256=fingerprint(x), split=split, teacher=benchmark["teacher_sha256"],
                preprocessing=benchmark["preprocessing"], source_splits=benchmark["splits"], mode=encoder.mode,
                export=row["export_sha256"] if row else None)
    path = folder / f"{split}-features.npy"
    record = path.with_suffix(".json")
    with torch.no_grad():
        if record.exists():
            meta = read_json(record)
            if meta["spec"] != spec:
                raise ValueError("Stale two-view feature cache")
            verified_file(path,meta["sha256"])
        else:
            tensor = torch.from_numpy(x.copy())
            vals = torch.cat([encoder(chunk) for chunk in tensor.split(2048)]).numpy()
            atomic(path,lambda p:np.save(p.open("wb"),vals,allow_pickle=False))
            meta = dict(spec=spec,sha256=digest(path),path=str(path))
            save_json(record,meta)
        loaded = np.load(path,mmap_mode="r",allow_pickle=False)
        sample = np.linspace(0,len(x)-1,min(64,len(x)),dtype=int)
        np.testing.assert_allclose(loaded[sample],encoder(torch.from_numpy(x[sample])).numpy(),rtol=2e-4,atol=2e-5)
    return loaded, meta


def entries(plan):
    return [(d,mode,i) for d in plan["sources"] for mode in ALL_MODES for i in range(len(plan["cart_seeds"]))]


def folder_for(raw,d,mode,i):
    return raw / d / "trees" / f"{mode}-{i}"


def points(plan):
    result = list(core.grids(plan, 10**9, primary=False))
    return [(f"{s}-{k}",s,k,o) for s,k,o in result]


def validate(raw, plan, index, pilot=False):
    d,mode,i = entries(plan)[index]
    benchmark = read_json(raw / d / "audit.json")["benchmark"]
    folder = folder_for(raw,d,mode,i) if not pilot else raw / d / "tree-pilot"
    folder.mkdir(parents=True,exist_ok=True)
    row = None
    if pilot:
        if plan["widths"][d] > sum(benchmark["architecture"][:2]):
            mode = "mixed"
            (row,) = read_json(raw / d / "pilot-done.json")
        else:
            mode = "raw_both"
    elif mode in MODES:
        trials = read_json(raw / d / "confirmation-done.json")
        (row,) = [r for r in trials if r["mode"]==mode and r["seed"]==plan["confirmation_seeds"][i]]
        if "failure" in row:
            raise ValueError("Missing confirmed encoder weights")
        verified_file(row["checkpoint"],row["sha256"])
    encoder = Features(mode,row,benchmark)
    with lock(folder/".fit.lock"):
        banks = {key:(x,y,t) for key,x,y,t in teacher_bank(d,benchmark,"development")}
        fx,fy,_ = banks["fit"]
        sx,sy,st = banks["validation"]
        x, fcache = cached(folder,"fit",encoder,fx,row,benchmark)
        s, scache = cached(folder,"validation",encoder,sx,row,benchmark)
        mean, variance = fy.mean(0), positive_variance(fy)
        save_json(folder/"source.json",dict(row=row,mode=mode,benchmark=benchmark,cache=[fcache,scache],
                                           mean=mean.tolist(),variance=variance,cart_seed=plan["cart_seeds"][i]))
        grid = [("shallow","depth",4,{"max_depth":4}),("limited","leaf",256,{"max_leaf_nodes":256}),
                ("full","depth",None,{})] if pilot else points(plan)
        for name,sweep,budget,opts in grid:
            path = folder / f"{name}.json"
            if path.exists():
                continue
            treefile = folder / ("unrestricted.joblib" if budget is None else f"{name}.joblib")
            start = time.monotonic()
            if sweep == "constant":
                model = None
            elif budget is None and treefile.exists():
                model = joblib.load(treefile)
            else:
                model = core.fit(x,fy,opts,plan["cart_seeds"][i],variance)
            elapsed = time.monotonic()-start
            if not treefile.exists():
                atomic(treefile,lambda p:joblib.dump(model,p))
            scores = measurements(model,s,sy,st,{"teacher":variance},mean)
            if model is not None:
                lengths = core.leaf_paths(model)[1]
                scores["distinct_median"] = float(np.median(lengths[model.apply(s)]))
            scores["distinct_median"] = scores.get("distinct_median",0.)
            save_json(path,dict(dataset=d,mode=mode,replica=i,cart_seed=plan["cart_seeds"][i],
                                sweep=sweep,budget=budget,options=opts,validation=scores,seconds=elapsed,
                                tree=str(treefile),sha256=digest(treefile),bytes=treefile.stat().st_size))
        save_json(folder/"done.json", {"points":len(grid)})


def seal(raw,plan):
    coverage = {}
    all_sets = {}
    for d,mode,i in entries(plan):
        folder = folder_for(raw,d,mode,i)
        grid = points(plan)
        if read_json(folder/"done.json")["points"] != len(grid):
            raise ValueError("Incomplete five-seed CART cohort")
        source = read_json(folder/"source.json")
        for cache in source["cache"]:
            verified_file(cache["path"],cache["sha256"])
        if source["row"]:
            row = source["row"]
            verified_file(row["export"],row["export_sha256"])
            verified_file(row["checkpoint"],row["sha256"])
        links = {"source.json":digest(folder/"source.json")}
        for name,_,_,_ in grid:
            record = folder/f"{name}.json"
            row = read_json(record)
            verified_file(row["tree"],row["sha256"])
            links[record.name] = digest(record)
            all_sets.setdefault((d,mode,name),[]).append(row["validation"])
        coverage[str(folder.relative_to(raw))] = links
    choices = []
    for d in plan["sources"]:
        for mode in ALL_MODES:
            for sweep, cost in (("depth","depth"),("leaf","nodes")):
                available = [name for name, s, _, _ in points(plan) if s in (sweep,"constant")]
                averages = {name:{k:float(np.mean([r[k] for r in all_sets[d,mode,name]]))
                                  for k in (cost,"nodes","nmse","agreement")} for name in available}
                for metric in ("agreement","nmse"):
                    for target in plan[metric+"_targets"]:
                        viable = [name for name in available if (averages[name][metric]>=target
                                  if metric=="agreement" else averages[name][metric]<=target)]
                        chosen = min(viable,key=lambda n:tuple(averages[n][k] for k in (cost,"nmse","nodes"))
                                     + (available.index(n),)) if viable else None
                        choices.append(dict(dataset=d,mode=mode,sweep=sweep,metric=metric,target=target,point=chosen))
    candidate = dict(config=digest(raw/"config.yaml"),coverage=coverage,choices=choices)
    path = raw/"selection-lock.json"
    if path.exists() and read_json(path) != candidate:
        raise ValueError("Existing TEST lock differs")
    save_json(path,candidate)


def checked_lock(raw,plan):
    path = raw/"selection-lock.json"
    if not path.is_file():
        raise ValueError("TEST requires complete campaign validation lock")
    record = read_json(path)
    expected = {str(folder_for(raw,*entry).relative_to(raw)) for entry in entries(plan)}
    files = {"source.json",*(f"{name}.json" for name,_,_,_ in points(plan))}
    if record["config"] != digest(raw/"config.yaml") or set(record["coverage"]) != expected or any(
            set(item) != files for item in record["coverage"].values()):
        raise ValueError("Incomplete or incompatible TEST lock")
    return record


def lazy_predict(model, encoder, row):
    tree = model.tree_
    cache = {}
    h = None
    node = 0
    while tree.feature[node]>=0:
        k = int(tree.feature[node])
        if k not in cache:
            if encoder.prefix is not None and h is None:
                h = encoder.prefix(row).relu()
            if encoder.encoder is not None:
                score = encoder.encoder(row,h,[k])[0,0]
            elif encoder.mode=="raw_input" or (encoder.mode=="raw_both" and k<row.shape[1]):
                score = row[0,k]
            else:
                score = h[0,k-row.shape[1] if encoder.mode=="raw_both" else k]
            cache[k] = float(np.float32(float(score)))
        node = int(tree.children_left[node] if cache[k] <= tree.threshold[node] else tree.children_right[node])
    return tree.value[node,:,0],len(cache)


def macs(mode,d,m,k,distinct,constant):
    if constant:
        return 0,0
    prefix = 0 if mode in ("input","raw_input") else d*m
    size = {"input":d,"hidden":m,"mixed":d+m}.get(mode,0)
    return prefix+size*k,prefix+size*distinct


@torch.no_grad()
def benchmark_times(tree,encoder,native,x,mean):
    result = []
    for n in (1,32,256):
        raw = torch.from_numpy(x[:n].copy())
        z = encoder(raw).numpy()
        funcs = {"teacher":lambda:native(raw), "eager":lambda:tree.predict(encoder(raw).numpy()),
                 "tree_only":lambda:tree.predict(z)}
        if tree is None or tree.tree_.node_count==1:
            funcs["eager"] = funcs["tree_only"] = lambda:np.broadcast_to(mean,(n,len(mean)))
        for name, call in funcs.items():
            for _ in range(5):
                call()
            elapsed = []
            for _ in range(25):
                start = time.perf_counter_ns()
                call()
                elapsed.append((time.perf_counter_ns()-start)/1000)
            p10,median,p90 = np.quantile(elapsed,[.1,.5,.9])
            result.append(dict(batch=n,path=name,p10_us=p10,median_us=median,p90_us=p90))
    return result


def test(raw,plan,index):
    sealed = checked_lock(raw,plan)
    d,mode,i = entries(plan)[index]
    folder = folder_for(raw,d,mode,i)
    expected = sealed["coverage"][str(folder.relative_to(raw))]
    for name,sha in expected.items():
        verified_file(folder/name,sha)
    source = read_json(folder/"source.json")
    benchmark = source["benchmark"]
    encoder = Features(mode,source["row"],benchmark)
    timing = {r["point"] for r in sealed["choices"] if r["dataset"]==d and r["mode"]==mode} | {"depth-8"}
    mean = np.asarray(source["mean"])
    with lock(folder/".test.lock"), torch.no_grad():
        (_,x,y,t), = teacher_bank(d,benchmark,"test")
        z,_ = cached(folder,"test",encoder,x,source["row"],benchmark)
        native = frozen_teacher(d,benchmark)
        save_json(folder/"test-baselines.json",{
            "teacher":quality_metrics(y,y,t,{"teacher":source["variance"]}),
            "constant":quality_metrics(np.broadcast_to(mean,y.shape),y,t,{"teacher":source["variance"]})})
        for name,_,_,_ in points(plan):
            path = folder/f"{name}.test.json"
            if path.exists():
                continue
            row = read_json(folder/f"{name}.json")
            model = joblib.load(verified_file(row["tree"],row["sha256"]))
            scores = measurements(model,z,y,t,{"teacher":source["variance"]},mean)
            dims = benchmark["architecture"]
            width = source["row"]["width"] if source["row"] else 0
            eager, indexed = macs(mode,*dims[:2],width,scores["distinct_mean"],scores["nodes"]==1)
            result = row | dict(test=scores,eager_macs=eager,indexed_macs=indexed,teacher_macs=dims[0]*dims[1]+dims[1]*dims[2])
            if model is not None:
                result["test"]["distinct_median"] = float(np.median(core.leaf_paths(model)[1][model.apply(z)]))
            else:
                result["test"]["distinct_median"] = 0.
            if name in timing:
                result["timing"] = benchmark_times(model,encoder,native,x,mean if model is None else model.tree_.value[0,:,0])
                if model is not None:
                    raw_x = torch.from_numpy(x[:256].copy())
                    expected_prediction = model.predict(encoder(raw_x).numpy())
                    actual = np.stack([lazy_predict(model,encoder,value[None])[0] for value in raw_x])
                    result["indexed_disagreements"] = int(np.any(actual!=expected_prediction,axis=1).sum())
                    result["indexed_checked_rows"] = len(raw_x)
            save_json(path,result)
        save_json(folder/"test-done.json", {"points":len(points(plan))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("stage", choices=["pilot","fit","seal","test"])
    parser.add_argument("index",type=int,nargs="?")
    args = parser.parse_args()
    plan,_ = plan_for(args.raw)
    torch.set_num_threads(1)
    if args.stage=="seal":
        seal(args.raw,plan)
    elif args.stage=="test":
        test(args.raw,plan,args.index)
    else:
        validate(args.raw,plan,args.index,pilot=args.stage=="pilot")


if __name__ == "__main__":
    main()
