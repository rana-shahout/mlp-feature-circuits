"""Development-only selection. Confirmation cannot update the design."""
from .worker import ARMS,DEV,FULL,Session,fit_encoders,head_grid,method,tree_grid
from . import data
from ..artifacts import digest,read_json,save_json

FIELDS=("arm","L","method","kind","recipe")
CHANGES={
    "all_ids":{"all_ids":True}, "membership":{"membership":True},
    "capacity":{"leaves":65536}, "quota":{"quota":12},
    "support":{"minleaf":8}, "forest":{"count":16},
    "extra":{"kind":"ET"}, "cart":{"kind":"CART","count":1}}


def signature(r):
    return {k:r[k] for k in FIELDS}


def pick(rows):
    return min(rows,key=lambda r:(-r["agreement"],r["L"],r["recipe"],r["arm"],r["kind"]))


def grid_rows(root):
    return [r for i in range(6) for r in read_json(root/f"grid-{i}.json")]


def leader(rows):
    return pick(r for r in rows if r["arm"] in ("B","C") and r["kind"]=="tree"
                and r["method"]=="TC" and r["L"]>1)


def control(row,name):
    if name in ("D","F"):
        return dict(arm=name,L=row["L"],method="RAW",kind="tree",recipe=row["recipe"])
    return dict(arm=name,L=1 if name=="Current" else row["L"],method="TC",kind="tree",recipe=row["recipe"])


def one(rows,spec):
    found,=[r for r in rows if signature(r)==spec]
    return found


def standings(rows):
    win=leader(rows)
    token=pick(r for r in rows if r["arm"]=="E")
    current=one(rows,control(win,"Current" if win["arm"]=="B" else "A"))
    gain=round(win["agreement"]-token["agreement"],12)
    better=win["agreement"]>current["agreement"]
    return dict(primary=signature(win),history=signature(token),current=signature(current),
                gain=gain,temporal=round(win["agreement"]-current["agreement"],12),
                target=gain>=.01 and better)


def development(root,cfg,count):
    rows=grid_rows(root)+read_json(root/"controls.json")+read_json(root/"heads.json")
    if any(r["n"]!=DEV or r["seed"]!=cfg["dev"] for r in rows):
        raise ValueError("Wrong screening sample")
    state=standings(rows)
    best=state["gain"]
    stale=0
    rounds=[]
    options=[cfg["base"]]
    for j in range(1,count+1):
        if state["target"] or stale>=2 or j>3:
            raise ValueError("Development already stopped")
        plan,opts=check_plan(root,j,state,options)
        options.append(opts)
        more=read_json(root/f"round{j}.json")
        check_round(more,j,state["primary"]["L"],opts,cfg["dev"])
        rows+=more
        state=standings(rows)
        stale=0 if state["gain"]>best else stale+1
        best=max(best,state["gain"])
        result=leader(more)
        rounds.append(dict(plan,result=f'{result["arm"]} {100*result["agreement"]:.3f}% agreement. Best overall margin over history {100*state["gain"]:+.3f} pp.'))
    raw=control(state["primary"],"D" if state["primary"]["arm"]=="B" else "F")
    state.update(raw=raw,pooled=dict(raw,kind="pooled-tree"),rounds=rounds,options=options,
                 stop=state["target"] or stale>=2 or count==3,stale=stale,
                 supports={r["kind"]:r["support"] for r in rows if r["kind"].startswith("suffix-")})
    return rows,state


def check_plan(root,j,state,options):
    path=root/f"round{j}-plan.json"
    p=read_json(path)
    if (p["number"]!=j or p["cap"]!=10 or p["before"]!=state["gain"] or
        not all(p[k].strip() for k in ("weakness","hypothesis","change","baseline","criterion")) or
        digest(path)!=(root/f"round{j}-plan.sha256").read_text()):
        raise ValueError("Missing preregistration")
    opts=dict(options[state["primary"]["recipe"]],**CHANGES[p["change"]])
    if opts in options:
        raise ValueError("Repeated recipe")
    return p,opts


def check_round(rows,j,L,opts,seed):
    expected={(arm,kind) for arm in ARMS for kind in (("tree","pooled-tree") if arm in "DEF" else ("tree",))}
    if (len(rows)!=10 or {(r["arm"],r["kind"]) for r in rows}!=expected or
        any(r["recipe"]!=j or r["options"]!=opts or r["method"]!=method(r["arm"])
            or r["seed"]!=seed or r["n"]!=DEV or r["L"]!=(1 if r["arm"]=="Current" else L) for r in rows)):
        raise ValueError("Incomplete paired round")


def checkpoint(root,cfg):
    rounds=sum((root/f"round{i}.json").exists() for i in (1,2,3))
    rows,state=development(root,cfg,rounds)
    if not state["stop"]:
        raise ValueError("Development round required")
    rows+=read_json(root/"random.json")
    state["selection_hashes"]={r["id"]:r["pred_hash"] for r in rows}
    return state


def locked(root):
    path=root/"lock.json"
    if digest(path)!=(root/"lock.sha256").read_text():
        raise ValueError("Changed decision")
    return read_json(path)


def random_trees(s,L,j,opts):
    for arm in ("B","C"):
        s.tree(arm,L,"RANDOM",j,opts)


def execute(root,stage,i,cfg):
    dev=cfg["dev"]
    if stage in ("capture","grid","controls","heads","lock") or stage.startswith("round"):
        if (root/"capture-VAL.json").exists():
            raise ValueError("No development after validation")
    if stage=="capture":
        for split in data.PILOT:
            data.capture(root,split)
        fit_encoders(root,DEV,dev)
    elif stage=="grid":
        s=Session(root,DEV,dev)
        if i==0:
            s.suffix(cfg)
        tree_grid(s,cfg["lengths"][i],0,cfg["base"],i==0)
        s.finish(f"grid-{i}")
    elif stage in ("heads","controls"):
        L=leader(grid_rows(root))["L"]
        s=Session(root,DEV,dev)
        if stage=="heads":
            head_grid(s,L)
        else:
            random_trees(s,L,0,cfg["base"])
        s.finish(stage)
    elif stage.startswith("round"):
        j=int(stage[-1])
        _,state=development(root,cfg,j-1)
        if state["stop"]:
            raise ValueError("Stop development")
        _,opts=check_plan(root,j,state,state["options"])
        s=Session(root,DEV,dev)
        tree_grid(s,state["primary"]["L"],j,opts)
        check_round(s.rows,j,state["primary"]["L"],opts,dev)
        s.finish(stage)
    elif stage=="lock":
        count=sum((root/f"round{j}.json").exists() for j in (1,2,3))
        _,state=development(root,cfg,count)
        if not state["stop"]:
            raise ValueError("Missing development")
        w=state["primary"]
        s=Session(root,DEV,dev)
        if w["recipe"]:
            random_trees(s,w["L"],w["recipe"],state["options"][w["recipe"]])
        s.finish("random")
        plan=checkpoint(root,cfg)
        if (root/"lock.json").exists() and plan!=locked(root):
            raise ValueError("Immutable selection")
        save_json(root/"lock.json",plan)
        (root/"lock.sha256").write_text(digest(root/"lock.json"))
    elif stage=="validate":
        if checkpoint(root,cfg)!=locked(root):
            raise ValueError("Lock mismatch")
        data.capture(root,"VAL")
    elif stage in ("train","tree"):
        state=locked(root)
        L,j=state["primary"]["L"],state["primary"]["recipe"]
        opts=state["options"][j]
        seed=cfg["seeds"][i]
        s=Session(root,FULL,seed)
        if stage=="train":
            fit_encoders(root,FULL,seed)
            head_grid(s,L)
        else:
            if i==0:
                s.suffix(cfg,state["supports"])
            tree_grid(s,L,j,opts)
            random_trees(s,L,j,opts)
            t=state["history"]
            if t["kind"] in ("tree","pooled-tree") and (t["recipe"],t["L"])!=(j,L):
                s.tree("E",t["L"],"TOKEN",t["recipe"],state["options"][t["recipe"]],t["kind"]=="pooled-tree")
        s.finish(f"{stage}-{seed}")
    elif stage=="report":
        from .aggregate import collect
        from pathlib import Path
        collect(root,root,Path(read_json(root/"manifest.json")["bundle"]))
    else:
        raise ValueError(stage)
