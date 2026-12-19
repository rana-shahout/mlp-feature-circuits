"""Lock the entire grid and development-selected latency targets before validation."""
from pathlib import Path
import numpy as np

from .worker import CFG, MODEL, cells, fit, grid, require, read_json, save_json, digest
from . import timing

FIELDS = ("layer","method","d","k","family","width","cap","limit")


def key(r):
    return tuple(r[k] for k in FIELDS)


def identity(layer,method,d,k):
    if method in ("DIRECT","COMPUTE"):
        for w in (grid(CFG) if method=="COMPUTE" else CFG["widths"]):
            yield (layer,method,d,k,method.lower(),w,"none",0)
        return
    for f in (["affine","native"] if method in ("TC","JOINT") else ["affine"]):
        yield (layer,method,d,k,f,0,"none",0)
    for w in CFG["widths"]:
        yield (layer,method,d,k,"mlp",w,"none",0)
    for cap,limits in (("depth",CFG["depths"]),("leaves",CFG["leaves"])):
        for n in limits:
            yield (layer,method,d,k,"cart",0,cap,n)


def records(root,stage,layer,seed,ledger):
    for method,d,k in cells(CFG):
        path = root/stage/str(layer)/str(seed)/f"{method}-{d}-{k}"/"metrics.json"
        ledger[str(path.relative_to(root))] = digest(path)
        expected = set(identity(layer,method,d,k))
        for r in read_json(path):
            expected.remove(key(r))
            require(r["seed"]==seed and r["role"]==("SCREEN" if stage=="screen" else "VAL"),"Split")
            bits = np.unpackbits(np.frombuffer(bytes.fromhex(r["correct"]),dtype=np.uint8))
            require(len(bits)==(2048 if stage=="screen" else 4096) and bits.mean()==r["accuracy"],"Accuracy")
            if r["nodes"]:
                require(r["nodes"]==2*r["leaves"]-1 and r["tokens"]<=r["leaves"] and
                        r["accuracy"]<=r["ceiling"] and r["distinct"]<=r["path"]<=r["depth"],"Tree")
                r.update(internal_nodes=r["leaves"]-1,leaf_lookups=1,executed_comparisons=r["depth"])
            if stage=="confirm":
                ckpt=Path(r["checkpoint"])
                require(ckpt.parent==path.parent and digest(ckpt)==r["sha256"],"Checkpoint")
                ledger[str(ckpt.relative_to(root))]=r["sha256"]
            yield timing.account(r)
        require(not expected,"Missing comparison")


def choose(root):
    ledger={}
    ref=read_json(root/"reference.json")
    full=ref["full"]["SCREEN"]["accuracy"]
    selected=set()
    for layer in range(30):
        rows=list(records(root,"screen",layer,CFG["dev"],ledger))
        if layer in (0,15,29):
            for r in rows:
                if (r["d"] in (0,32) and not r["k"] and
                    ((r["width"]==32 and r["family"] in ("mlp","compute","direct")) or
                     r["family"]=="affine" or (r["cap"]=="leaves" and r["limit"]==64))):
                    selected.add(key(r))
        for gap in (.01,.02,.05):
            candidates=[r for r in rows if r["accuracy"]>=full-gap]
            if candidates:
                selected.add(key(min(candidates,key=lambda r:(r["total_macs"],r["bytes"],key(r)))))
    return dict(files=ledger,timed=[list(x) for x in sorted(selected)],full_screen=full)


def execute(root,stage,index):
    lock=root/"selection.json"
    if stage=="screen":
        for layer in range(index*3,index*3+3):
            fit(root,layer,stage,CFG["dev"],CFG)
    elif stage=="lock":
        save_json(lock,choose(root))
    elif stage=="confirm":
        require(read_json(lock)==choose(root),"Screen drift")
        for seed in CFG["seeds"]:
            fit(root,index,stage,seed,CFG)
    elif stage=="timing":
        chosen=read_json(lock)["timed"]
        rows=[r for i in range(30) for r in records(root,"confirm",i,CFG["seeds"][0],{})
              if list(key(r)) in chosen]
        require(len(rows)==len(chosen),"Missing timing target")
        save_json(root/"times.json",timing.run(root,MODEL,rows))
    else:
        raise ValueError(stage)


def collect(root,dest,bundle):
    from . import report
    ref=read_json(root/"reference.json")
    ledger={}
    for file in ("documents.json","reference.json","selection.json","times.json","pilot.json","smoke.json"):
        ledger[file]=digest(root/file)
    require(ref["documents"]==ledger["documents.json"] and read_json(root/"selection.json")==choose(root),"Lock")
    for name,h in ref["files"].items():
        require(digest(root/name)==h,"Cache changed")
    rows=[r for i in range(30) for s in CFG["seeds"] for r in records(root,"confirm",i,s,ledger)]
    times=read_json(root/"times.json")
    for t in times:
        require(len(t["samples_ns"])==20 and np.median(t["samples_ns"])/1000==t["median_us"],"Timing")
    expected={(tuple(x),mode) for x in read_json(root/"selection.json")["timed"]
              for mode in ("cached","prefill","decode")}
    for t in times:
        if t["layer"]>=0:
            expected.remove((key(t),t["mode"]))
    require(not expected,"Missing benchmark")
    save_json(dest/"ledger.json",dict(files=ledger,models=len(rows),full=timing.account(
        dict(layer=-1,macs=576*49152,params=0,bytes=0))))
    report.render(bundle,rows,times,ref)
