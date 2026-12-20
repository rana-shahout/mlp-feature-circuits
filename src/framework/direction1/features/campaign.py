"""Deterministic per-layer grids. Separate authorization-free replay from fitting."""
import math
import os
from collections import defaultdict
from pathlib import Path

from ..artifacts import atomic, digest, read_json, save_json
from . import data
from .data import require

RAW = ("RAW",0,False)
JOINT = ("JOINT",256,False)
JNL = ("JNL",256,False)
LEARNED = ("SAE","TC","JOINT")
AFF = ("affine",0,False)
SMALL = ("mlp",32,False)
ALIGNED = ("mlp",32,True)
EIGHT = ("mlp",8,False)


def direct(plan):
    return [AFF,ALIGNED]+[(family,k,False) for k in plan["widths"]+[plan["rank_check"]]
                          for family in ("factor","mlp")]


def screen(plan):
    grid = {RAW:direct(plan)}
    for method in (*LEARNED,"RANDOM"):
        for sparse in (False,True):
            for d in plan["sparse" if sparse else "dictionaries"]:
                grid[method,d,sparse] = [AFF,SMALL]
    grid[JOINT].append(EIGHT)
    grid[JNL] = [AFF,EIGHT,SMALL]
    return grid


def select(rows):
    scores = {}
    for row in rows:
        rep = (row["method"],row["d"],row["sparse"])
        if rep[0] in LEARNED and (row["family"],row["k"],row["pretrained"]) == SMALL:
            scores[rep] = (-row["accuracy"],rep[1],rep[2],rep[0])
    leaders = [min((r for r in scores if r[0]==m),key=scores.get) for m in LEARNED]
    return dict(winner=list(min(leaders,key=scores.get)), leaders=list(map(list,leaders)))


def remaining(plan,choice,confirm):
    grid = defaultdict(set)
    winner = tuple(choice["winner"])
    leaders = [winner] if confirm else list(map(tuple,choice["leaders"]))
    for rep in leaders:
        grid[rep].update(("mlp",k,False) for k in plan["widths"])
        grid[rep].update([AFF,ALIGNED])
    if confirm:
        grid[RAW].update(direct(plan))
        grid["RANDOM",*winner[1:]].update([AFF,SMALL])
        for rep in (JOINT,JNL):
            grid[rep].update([AFF,EIGHT,SMALL])
    else:
        for method in LEARNED:
            for d in (32,1024):
                grid[method,d,False].add(("mlp",plan["interaction"],False))
        for rep,heads in screen(plan).items():
            grid[rep].difference_update(heads)
    grid["TWIN",*winner[1:]].update([SMALL,ALIGNED])
    grid["TWIN",256,False].update([SMALL,EIGHT])
    return {r:sorted(v) for r,v in sorted(grid.items()) if v}


def checked(path,spec):
    require(digest(path)==path.with_suffix(".sha256").read_text(),"Cell changed")
    cell = read_json(path)
    require(cell["spec"]==spec and cell["job"],"Provenance")
    method,d,sparse = spec["rep"]
    expected = set(map(tuple,spec["heads"]))
    if not spec["reuse"] and method in ("JOINT","TC","JNL"):
        expected.add(("native",32 if method=="JNL" else 0,False))
    n = 8192 if spec["stage"]=="screen" else 100000
    seen = set()
    for row in cell["rows"]:
        require([row["method"],row["d"],row["sparse"]]==spec["rep"] and
                row["seed"]==spec["seed"] and math.isfinite(row["ce"]),"Wrong fit")
        expected.remove((row["family"],row["k"],row["pretrained"]))
        require(len(row["correct"])==n//4 and int(row["correct"],16).bit_count()/n==row["accuracy"],
                "Score mismatch")
        if spec["reuse"]:
            require(row["encoder_sha256"]==spec["reuse"],"Changed features")
        for key,sha in (("encoder_path","encoder_sha256"),("checkpoint","sha256")):
            file = row[key]
            if file and (file,row[sha]) not in seen:
                require(digest(Path(file))==row[sha],"Checkpoint drift")
                seen.add((file,row[sha]))
    require(not expected,"Missing scores")
    return cell


def layer_run(root,plan,layer,seed,lock=None,fit=False):
    confirm = lock is not None
    stage,role = ("confirm","VAL") if confirm else ("screen","SCREEN")
    folder = root/stage/str(layer)/str(seed)
    commit = read_json(root/"manifest.json")["git_commit"]
    rows,encoders,ledger = [],{},{}
    loaded = proj = None

    def process(grid,part):
        nonlocal loaded,proj
        for rep,heads in grid.items():
            m,d,s = rep
            path = folder/f"{part}-{m}-{d}-{int(s)}"/"metrics.json"
            prior = encoders.get(rep)
            spec = dict(rep=list(rep),heads=list(map(list,heads)),seed=seed,layer=layer,stage=stage,
                        commit=commit,lock=digest(root/"lock.json") if confirm else None,
                        reuse=prior and prior["encoder_sha256"])
            if fit and not path.with_suffix(".sha256").exists():
                from .train import run
                if loaded is None:
                    loaded = data.load(root,layer,plan["sizes"][int(confirm)],role)
                    proj = data.projection()
                cfg = dict(method=m,d=d,sparse=s,heads=heads,lr=plan["rate"],
                           epochs=plan["epochs"][int(confirm)],batch=plan["batch"])
                if prior:
                    cfg.update(encoder_path=prior["encoder_path"],encoder_sha256=prior["encoder_sha256"])
                result = run(loaded,seed,cfg,path.parent,role,proj)
                save_json(path,dict(spec=spec,rows=result,job=os.environ["SLURM_JOB_ID"]))
                atomic(path.with_suffix(".sha256"),lambda tmp:tmp.write_text(digest(path)))
                print("verified",path,flush=True)
            cell = checked(path,spec)
            ledger[str(path.relative_to(root))] = digest(path)
            if m in LEARNED:
                encoders[rep] = cell["rows"][0]
            for row in cell["rows"]:
                rows.append(dict(row,stage=stage,layer=layer,job=cell["job"],commit=commit))
    if confirm:
        choice = lock["choices"][str(layer)]
    else:
        process(screen(plan),"grid")
        choice = select(rows)
    process(remaining(plan,choice,confirm),"controls")
    for row in rows:
        rep = [row["method"],row["d"],row["sparse"]]
        row.update(selected=rep==choice["winner"],leader=rep in choice["leaders"])
    return rows,choice,ledger


def development(root,plan):
    choices,ledger,rows = {},{},[]
    for layer in range(30):
        values,choice,files = layer_run(root,plan,layer,plan["dev"])
        choices[str(layer)] = choice
        ledger.update(files)
        rows.extend(values)
    return rows,dict(choices=choices,screen=ledger,samples=plan["samples_hash"],
                     config=digest(root/"config.yaml"))


def execute(root,stage,index,plan):
    require(digest(root/"samples.json")==plan["samples_hash"],"Sample drift")
    if stage=="screen":
        for layer in range(index,30,10):
            layer_run(root,plan,layer,plan["dev"],fit=True)
    elif stage=="lock":
        _,lock = development(root,plan)
        path = root/"lock.json"
        if path.exists():
            require(read_json(path)==lock,"Selection drift")
        else:
            save_json(path,lock)
        data.capture_val(root)
    elif stage=="confirm":
        lock = read_json(root/"lock.json")
        data._checked(root,500000,"VAL")
        _,choice,files = layer_run(root,plan,index,plan["dev"])
        require(lock["choices"][str(index)]==choice and files.items()<=lock["screen"].items(),
                "Changed selection")
        for seed in plan["seeds"]:
            layer_run(root,plan,index,seed,lock,True)
    elif stage=="report":
        from .aggregate import collect
        collect(root,root,Path(read_json(root/"manifest.json")["bundle"]))
    else:
        raise ValueError(stage)
