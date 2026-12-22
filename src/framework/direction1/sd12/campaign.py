"""SD1.2 development, bounded diagnosis and sealed confirmation."""
from pathlib import Path
from ..artifacts import digest, read_json, save_json
from . import worker as w

MENU=("evidence","focus","capacity","support","extra")
TREE=("rf",)+MENU
BASE=("rf","affine","mlp")
SOURCES=("forest","suffix")
FIELDS=("source","k","kind","rep")


def ident(task,x,rep=None):
    return f"{task}-{x['source']}-{x['k']}-{rep or x['rep']}-{x['kind']}"


def select(rows):
    by={x["id"]:x for x in rows}
    if len(by)!=len(rows):
        raise ValueError("Duplicate SCREEN records")
    def best(group,metric):
        return min(group,key=lambda x:(-metric(x),x.get("k",0),x["id"]))
    def acc(x):
        return x["agreement"]
    def prec(x):
        return x["50"]["precision"]
    original=best([by["original-"+s] for s in SOURCES],acc)
    source=original["id"].split("-")[1]
    rr=[x for x in rows if x.get("task")=="R"]
    token=best([x for x in rr if x["rep"]=="history"],acc)
    r=best([x for x in rr if x["rep"]=="TC" and x["kind"] in TREE],acc)
    v=best([x for x in rows if x.get("task")=="V" and x["source"]==source
            and x["rep"]=="TC" and x["kind"] in TREE],prec)
    margins=[acc(r)-max(acc(original),acc(token)),
             prec(v)-max(prec(by[ident("V",v,"history")]),prec(by["baseline-"+source+"-confidence"]))]
    return dict(R={k:r[k] for k in FIELDS},V={k:v[k] for k in FIELDS},
                original=original["id"],token=token["id"],margins=margins)


def expected(cfg,lock,seed):
    ids={"direct-TC","direct-RAW","direct-mlp"}
    for source in SOURCES:
        ids.add("original-"+source)
        if lock and source!=lock["V"]["source"]:
            continue
        for mode in ("confidence","random","majority"):
            ids.add(f"baseline-{source}-{mode}")
    if lock:
        ids.add(lock["token"])
    for task in ("R","V"):
        plans=[lock[task]] if lock else [dict(source=s,k=k,kind="rf") for s in SOURCES
                                          for k in (cfg["K"] if task=="R" else [1])]
        for p in plans:
            for rep in w.REPS:
                for kind in (*BASE,*w.families(p["kind"])):
                    ids.add(ident(task,dict(p,kind=kind),rep))
    return ids


def checked(root,seed,n,name,ids):
    folder=root/"models"/str(seed)
    rows=read_json(folder/(name+".json"))
    if len(rows)!=len(ids) or {x["id"] for x in rows}!=ids:
        raise ValueError("Incomplete fit grid")
    for x in rows:
        uid=x["id"]
        if (x["n"]!=n or x["seed"]!=seed or read_json(folder/(uid+".json"))!=x or
            digest(folder/(uid+".npz"))!=x["sha"] or
            ("task" in x and (ident(x["task"],x)!=uid or digest(folder/(uid+".joblib"))!=x["diag"]["sha"]))):
            raise ValueError("Fit drift: "+uid)
    return rows


def plan_for(root,j,state):
    path=root/f"round{j}-plan.json"
    p=read_json(path)
    targets={task:[state[task]["source"],state[task]["k"]] for task in ("R","V")}
    if (state["stop"] or j!=len(state["rounds"])+1 or
        p["kind"] not in MENU or p["kind"] in [x["kind"] for x in state["rounds"]] or
        p["before"]!=state["margins"] or p["targets"]!=targets or p["number"]!=j or
        p["cap"]!=8*len(w.families(p["kind"])) or
        not all(p[k].strip() for k in ("weakness","hypothesis","change","baseline","budget","criterion")) or
        digest(path)!=path.with_suffix(".sha256").read_text()):
        raise ValueError("Invalid development plan")
    return p


def development(root,cfg,count):
    seed=cfg["dev"]
    rows=checked(root,seed,100000,"base",expected(cfg,None,seed))
    state=select(rows)
    state.update(rounds=[],stop=False,stale=0)
    peak=state["margins"]
    for j in range(1,count+1):
        p=plan_for(root,j,state)
        ids={f"{t}-{s}-{k}-{rep}-{kind}" for t,(s,k) in p["targets"].items()
             for rep in w.REPS for kind in w.families(p["kind"])}
        more=checked(root,seed,100000,p["kind"],ids)
        rows+=more
        result=select(rows)
        gains=result["margins"]
        stale=0 if any(x>y for x,y in zip(gains,peak)) else state["stale"]+1
        peak=list(map(max,gains,peak))
        tc={x["task"]:x for x in more if x["rep"]=="TC" and x["kind"]==p["kind"]}
        detail=(f"R {100*tc['R']['agreement']:.3f}%, V precision {100*tc['V']['50']['precision']:.3f}%. "
                f"Selected margins {100*gains[0]:+.3f} and {100*gains[1]:+.3f} pp.")
        state=dict(result,rounds=state["rounds"]+[dict(p,result=detail)],
                   stale=stale,stop=stale>=2 or j>=cfg["max_rounds"])
    return rows,state


def checkpoint(root,cfg):
    count=sum((root/f"round{i}.json").exists() for i in (1,2,3))
    rows,state=development(root,cfg,count)
    if not state["stop"]:
        raise ValueError("Development unfinished")
    state["hashes"]={x["id"]:x["sha"] for x in rows}
    state["config"]=digest(root/"config.yaml")
    return state


def locked(root):
    if digest(root/"lock.json")!=(root/"lock.sha256").read_text():
        raise ValueError("Changed decision")
    return read_json(root/"lock.json")


def records(root,cfg):
    lock=locked(root)
    if checkpoint(root,cfg)!=lock:
        raise ValueError("Selection drift")
    dev,_=development(root,cfg,len(lock["rounds"]))
    full=[x for seed in cfg["seeds"] for x in checked(root,seed,500000,"base",expected(cfg,lock,seed))]
    return dev,full


def execute(root,stage,index,cfg):
    reg=read_json(root/"manifest.json")
    if digest(root/"samples.json")!=cfg["samples_hash"] or reg["full_gate"]["sha"]!=reg["git_commit"]:
        raise ValueError("Missing gate or changed inputs")
    if stage in ("capture","heads") or stage.startswith("round"):
        if (root/"lock.json").exists() or (root/"capture-VAL.json").exists():
            raise ValueError("No development after lock")
    if stage=="capture":
        for role in w.data.PILOT:
            w.data.capture(root,role)
    elif stage=="heads":
        w.study(root,100000,cfg["dev"],cfg)
        print(development(root,cfg,0)[1],flush=True)
    elif stage.startswith("round"):
        j=int(stage[-1])
        _,state=development(root,cfg,j-1)
        p=plan_for(root,j,state)
        w.study(root,100000,cfg["dev"],cfg,variant=p)
        save_json(root/(stage+".json"),p)
        print(development(root,cfg,j)[1],flush=True)
    elif stage=="lock":
        state=checkpoint(root,cfg)
        if (root/"lock.json").exists() and read_json(root/"lock.json")!=state:
            raise ValueError("Immutable comparison")
        save_json(root/"lock.json",state)
        (root/"lock.sha256").write_text(digest(root/"lock.json"))
    elif stage=="validate":
        if checkpoint(root,cfg)!=locked(root):
            raise ValueError("Lock drift")
        w.data.capture(root,"VAL")
    elif stage=="train":
        seed=cfg["seeds"][index]
        plan=locked(root)
        w.study(root,500000,seed,cfg,lock=plan)
        checked(root,seed,500000,"base",expected(cfg,plan,seed))
    elif stage=="report":
        from .aggregate import collect
        collect(root,root,Path(reg["bundle"]))
    else:
        raise ValueError(stage)
