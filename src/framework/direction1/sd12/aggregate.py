"""Replay the locked candidate and forwarding decisions over whole prefixes."""
import csv
import html
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
import yaml

from ..artifacts import digest, read_json, save_json
from . import data, report, worker as w


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ranked_precision(weights, doc, hits, take):
    """Exact fixed-rate ranking on resampled documents, including partial ties.

    Aggregate the first 46 percent by document. Find the new median in a
    central band, falling back to the whole ranking for larger shifts.
    """
    lo, hi = len(doc)*46//100, len(doc)*54//100
    def totals(mask):
        return np.bincount(doc[:lo], weights=mask, minlength=weights.shape[1]).astype(np.int32)
    before, wins = totals(None), totals(hits[:lo])
    out = np.empty(len(weights))
    for i in range(0,len(weights),64):
        block = weights[i:i+64]
        left = take[i:i+64] - block @ before
        values = block @ wins
        mid = block[:,doc[lo:hi]]
        remaining = left[:,None] - mid.cumsum(1,dtype=np.int32)
        values += (mid + remaining.clip(max=0)).clip(min=0) @ hits[lo:hi].astype(np.int32)
        for j in np.flatnonzero((left<0) | (left>mid.sum(1))):
            counts = block[j,doc]
            values[j] = np.minimum(counts,(take[i+j]-counts.cumsum()+counts).clip(min=0)) @ hits
        out[i:i+len(block)] = values/take[i:i+len(block)]
    return out


def ties(score):
    return w.tie(score["doc"].numpy()*32+score["index"].numpy()%32)


def comparisons(lock, score, arrays, cfg):
    y = score["y"].numpy()
    keys = ties(score)
    _, doc = np.unique(score["doc"].numpy(),return_inverse=True)
    counts = np.bincount(doc)
    rng = np.random.default_rng(714269)
    weights = np.stack([np.bincount(rng.integers(len(counts),size=len(counts)),minlength=len(counts))
                        for _ in range(cfg["bootstrap"])]).astype(np.int32)
    total = weights @ counts
    original = "original-"+lock["V"]["source"]
    require(original == lock["original"],"Original source mismatch")
    results = []
    decisions = {}
    for task in ("R","V"):
        plan = lock[task]
        def ident(rep,kind=plan["kind"]):
            return report.ident(task,dict(plan,kind=kind),rep)
        primary = ident(plan["rep"])
        nn = "evidence_" if plan["kind"]=="evidence" else ""
        if task=="R":
            controls = ["original-"+plan["source"],original,lock["token"],ident("history")]
            extras = ["direct-mlp","direct-RAW","direct-TC"]
        else:
            controls = ["baseline-"+plan["source"]+"-confidence",ident("history")]
            extras = ["baseline-"+plan["source"]+"-random"]
        routes = list(dict.fromkeys([primary,*controls,ident("RAW"),ident("RANDOM"),
                                     ident(plan["rep"],nn+"affine"),ident(plan["rep"],nn+"mlp"),*extras]))
        estimates = {}
        for name in routes:
            sample, boot = [], []
            for seed in cfg["seeds"]:
                a = arrays[seed,name]
                if task=="R":
                    hit = a==y
                    sample.append(float(hit.mean()))
                    boot.append((weights @ np.bincount(doc,weights=hit).astype(np.int32))/total)
                else:
                    order = np.lexsort((keys,-a))
                    hit = (arrays[seed,original]==y)[order]
                    sample.append(float(hit[:len(y)//2].mean()))
                    boot.append(ranked_precision(weights,doc[order],hit,total//2))
            estimates[name] = np.asarray(sample),np.mean(boot,axis=0)
        passed = {}
        for name in routes[1:]:
            diff = estimates[primary][0]-estimates[name][0]
            low,high = np.quantile(estimates[primary][1]-estimates[name][1],[.025,.975])
            wins = int((diff>0).sum())
            passed[name] = bool(wins>=4 and low>0)
            results.append(dict(task=task,left=primary,right=name,delta=float(diff.mean()),
                                low=float(low),high=float(high),paired=diff.tolist(),wins=wins,
                                passed=passed[name]))
        decisions[task] = all(passed.get(name,False) for name in controls)
        decisions[task+"_dictionary"] = (decisions[task] and plan["rep"]=="TC"
            and passed[ident("RAW")] and passed[ident("RANDOM")])
        if task=="R":
            decisions["one_point"] = bool(estimates[primary][0].mean() >=
                                           max(estimates[name][0].mean() for name in controls)+.01)
    return results,decisions


def audit_seed(root, seed, rows, score, cfg, hashes):
    folder = root/"models"/str(seed)
    n = 100000 if seed==cfg["dev"] else 500000
    y = score["y"].numpy()
    keys = ties(score)
    def check(path,sha):
        require(digest(path)==sha,"Changed "+path.name)
        hashes[str(path.relative_to(root))] = sha
    cache = folder/"lists.npz"
    check(cache,read_json(folder/"lists.json")["sha"])
    proposals = {}
    with np.load(cache) as z:
        for source in ("suffix","forest"):
            ids = z[source+"0"]
            require(ids.shape==(n+cfg["splits"]["TUNE"]+len(y),50) and ids.min()>=0 and ids.max()<49152,
                    "Candidate shape or range")
            for chunk in range(0,len(ids),16384):
                require((np.diff(np.sort(ids[chunk:chunk+16384],axis=1),axis=1)>0).all(),"Repeated ID")
            proposals[source] = ids[-len(y):].copy()
            require(np.isfinite(z[source+"1"]).all() and np.isfinite(z[source+"2"]).all(),"Scores")
    out = {}
    for row in rows:
        name = row["id"]
        require(row["seed"]==seed and row["n"]==n and (seed,name) not in out,"Fit identity")
        path = folder/(name+".npz")
        check(path,row["sha"])
        if "diag" in row:
            check(folder/(name+".joblib"),row["diag"]["sha"])
            require(name==report.ident(row["task"],row,row["rep"]),"Classifier ID")
        with np.load(path) as p:
            if "pred" in p:
                a = p["pred"]
                require(a.shape==y.shape and a.dtype.kind in "iu" and a.min()>=0 and a.max()<49152,"Prediction IDs")
                metrics = dict(agreement=float((a==y).mean()))
                if name.startswith("original-"):
                    require(np.array_equal(a,proposals[name.split("-")[1]][:,0]),"Original ranking")
                elif row.get("task")=="R":
                    ids = proposals[row["source"]][:,:row["k"]]
                    ranks = w.rank_target(ids,a)
                    require((ranks<row["k"]).all(),"Prediction outside list")
                    _,metrics = w.rerank(ids,y,ranks)
            else:
                a = p["s"]
                require(a.shape==y.shape and np.isfinite(a).all() and a.min()>=0 and a.max()<=1,"Score")
                truth = proposals[name.split("-")[1]][:,0]==y
                metrics = w.rates(a,truth,keys,row["cut"])
            require(all(row[k]==v for k,v in metrics.items()),"Metric mismatch "+name)
            out[seed,name] = a
    return out


def examples(root,lock,score,arrays,seed):
    i = 0
    windows,_ = data._windows(root,"VAL")
    doc,pos = divmod(int(score["index"][i]),32)
    tok = data.tokenizer()
    def token(x):
        return tok.decode([int(x)],clean_up_tokenization_spaces=False)
    e = dict(seed=seed,index=i,prefix=tok.decode(windows[doc,:pos+1].tolist(),clean_up_tokenization_spaces=False),
             b=token(score["b"][i]),target=token(score["y"][i]))
    with np.load(root/"models"/str(seed)/"lists.npz") as z:
        for task in ("R","V"):
            plan = lock[task]
            a = arrays[seed,report.ident(task,plan,plan["rep"])]
            ids = z[plan["source"]+"0"][-len(a)+i,:plan["k"]]
            if task=="R":
                e["R"] = dict(first=token(ids[0]),proposed=token(a[i]),rank=int(np.flatnonzero(ids==a[i])[0])+1,
                              covered=bool(int(score["y"][i]) in ids))
            else:
                e["V"] = dict(first=token(ids[0]),score=float(a[i]),
                              forwarded=bool(i in np.lexsort((ties(score),-a))[:len(a)//2]))
    return e


def summary(dev,full,lock,e):
    lines = ["# SD1.2 · Choosing and forwarding one greedy token", "",
             "SmolLM2-135M on TinyStories, zero-based layer 13. The model has emitted b. "
             "The target is its next greedy token after b, including when the story diverges. "
             "Only the current MLP input can supply hidden features. No TEST evaluation.", "",
             "Development used one seed, 100,000 TRAIN and FIT positions each and 8,192 SCREEN positions. "
             "Locked confirmation used five paired seeds, 500,000 positions per training stage "
             "and 100,000 fresh VAL positions. A suffix uses up to four processed IDs plus b. "
             "The token forest uses two IDs plus b. Deterministic controls count once.", ""]
    for task in ("R","V"):
        plan = lock[task]
        lines.append(f"- {task} locked {report.ident(task,plan,plan['rep'])}.")
    lines.extend(["", "## Paired evidence", "",
                  "Differences are percentage points in unconditional agreement for R and precision at 50% "
                  "forwarding for V. Intervals resample entire documents 2,000 times, reranking V "
                  "within each draw. Seeds share each draw. Intervals condition on the fitted seeds. "
                  "Each required contrast needs four positive seeds and a positive lower bound.", "",
                  "| Task | Against | Difference | 95% interval | Wins |", "|---|---|---:|---:|---:|"])
    for c in lock["contrasts"]:
        lines.append(f"| {c['task']} | {c['right']} | {100*c['delta']:+.3f} | "
                     f"[{100*c['low']:+.3f}, {100*c['high']:+.3f}] | {c['wins']}/5 |")
    lines.append("")
    for k,v in lock["decisions"].items():
        lines.append(f"- {k} criterion {'met' if v else 'unmet'}.")
    lines.extend(["","R requires gains against the original ordering, strongest locked original and history "
                  "rerankers. The one-point target is separate. V requires gains over confidence and matched "
                  "history. Dictionary claims additionally require gains over RAW and random. "
                  "The unrestricted MLP and direct forests are separate references.", ""])
    for stem,desc in zip(report.STEMS,[
        "SCREEN initial forest. Coverage limits attainable agreement. Conditional accuracy excludes missing targets.",
        "VAL agreement and paired gain from the original proposal. Error bars show sample SD.",
        "VAL precision and discarded correct proposals by forwarding rate. Error bars show sample SD."]):
        lines.extend([f"![{stem}](figures/{stem}.png)","",f"{desc} [PDF](figures/{stem}.pdf)",""])
    lines.extend(["## Development decisions",""])
    for j,r in enumerate(lock["rounds"],1):
        lines.append(f"### Round {j}")
        lines.extend(f"- {k} — {v}" for k,v in r.items() if isinstance(v,str))
        lines.append("")
    if not lock["rounds"]:
        lines.append("No additional rounds.")
    lines.extend(["","## Worked examples","",f"First VAL prefix, seed {e['seed']}."])
    def quote(s):
        return "<code>"+html.escape(repr(s))+"</code>"
    r,v = e["R"],e["V"]
    lines.extend([f"Prefix {quote(e['prefix'])}, known b {quote(e['b'])}, target {quote(e['target'])}.",
                  f"- R started with {quote(r['first'])}, chose rank {r['rank']} {quote(r['proposed'])} "
                  f"and the target was {'present' if r['covered'] else 'absent'}.",
                  f"- V scored {quote(v['first'])} at {v['score']:.4f} and "
                  f"{'forwarded' if v['forwarded'] else 'discarded'} it at the 50% operating point.",
                  "", "## Confirmation", "", "Percent means ± sample SD. List misses count as errors. "
                  "Predicted absence keeps the original proposal.", "",
                  "| Method | Agreement | Coverage | Conditional | Corrections | Regressions |",
                  "|---|---:|---:|---:|---:|---:|"])
    groups = defaultdict(list)
    for row in full:
        name = row["id"]
        if (name=="original-suffix" or name.startswith("baseline-suffix-")) and groups[name]:
            continue
        groups[name].append(row)
    def fmt(vals):
        if None in vals:
            return "—"
        return f"{100*mean(vals):.3f}" + (f" ± {100*stdev(vals):.3f}" if len(vals)>1 else "")
    for name,rows in sorted(groups.items()):
        if "agreement" in rows[0]:
            lines.append("| "+name+" | "+" | ".join(fmt([x.get(k) for x in rows])
                         for k in ("agreement","coverage","conditional","corrections","regressions"))+" |")
    lines.extend(["","## Verification","", "Forward-all precision is prevalence. Counts per 100 are correct forwarded, "
                  "incorrect forwarded, correct discarded and incorrect discarded. The threshold row uses the "
                  "TUNE median including ties. Calibration uses ten equal-width bins.", "",
                  "| Method | Point | Forward % | Precision % | Recall % | Four counts | Brier | ECE % |",
                  "|---|---|---:|---:|---:|---|---:|---:|"])
    for name,rows in sorted(groups.items()):
        if "50" not in rows[0]:
            continue
        for p in ("25","50","75","100","threshold"):
            cells = [fmt([x[p][k] for x in rows]) for k in ("rate","precision","recall")]
            counts = ", ".join(f"{mean(x[p]['counts'][j] for x in rows):.3f}" for j in range(4))
            lines.append(f"| {name} | {p} | "+" | ".join(cells)+f" | {counts} | "
                         f"{mean(x['brier'] for x in rows):.4f} | {fmt([x['ece'] for x in rows])} |")
    lines.extend(["","## Limits","", "The initial rank model sees first-candidate identity and ordered scores, "
                  "without individual embeddings for lower ranks. The shared budget can dilute split opportunities. "
                  "An offline forwarding decision still needs dense verification. This study cannot establish "
                  "generation gains or exact decoding. Review the paired evidence and correct proposals lost "
                  "before deciding whether either approach merits follow-up.",""])
    return "\n".join(lines)


def collect(root,dest,bundle):
    from . import campaign
    reg = read_json(root/"manifest.json")
    cfg = yaml.safe_load((root/"config.yaml").read_text())
    require(digest(root/"config.yaml")==reg["config_sha256"] and
            reg["git_commit"]==reg["full_gate"]["sha"],"Registration")
    require(digest(root/"samples.json")==cfg["samples_hash"] and
            digest(root/"pilot.json")==reg["full_gate"]["pilot_hash"],"Pilot drift")
    lock = campaign.locked(root)
    require(lock==campaign.checkpoint(root,cfg),"Lock drift")
    dev,full = campaign.records(root,cfg)
    captures, hashes, arrays = {}, {}, {}
    for split in data.SIZES:
        captures[split] = read_json(root/f"capture-{split}.json")
        data.load(root,split)
    score = data.load(root,"VAL")
    for seed in [cfg["dev"],*cfg["seeds"]]:
        isdev = seed==cfg["dev"]
        rows = dev if isdev else [x for x in full if x["seed"]==seed]
        arrays.update(audit_seed(root,seed,rows,data.load(root,"SCREEN") if isdev else score,cfg,hashes))
        for method in ("RAW","TC","RANDOM"):
            path = w.neural.path_for(root,method,seed,100000 if isdev else 500000)
            if method=="RAW":
                path = path.parent/"pooled-mlp.pt"
            h = digest(path)
            require(h==path.with_suffix(".sha256").read_text().strip(),"Encoder drift")
            hashes[str(path.relative_to(root))]=h
            if method!="RANDOM":
                model = root/"models"/str(seed)/(method+".pt")
                hashes[str(model.relative_to(root))]=digest(model)
                require(digest(model)==model.with_suffix(".sha256").read_text().strip(),"Reference drift")
    for seed,key in arrays:
        if seed!=cfg["dev"] and (key=="original-suffix" or key.startswith("baseline-suffix-")):
            require(np.array_equal(arrays[seed,key],arrays[cfg["seeds"][0],key]),"Deterministic control")
    lock["contrasts"],lock["decisions"] = comparisons(lock,score,arrays,cfg)
    example = examples(root,lock,score,arrays,cfg["seeds"][0])
    rows = dev+full
    save_json(dest/"ledger.json",dict(sha=reg["git_commit"],lock=lock,examples=example,
                                     captures=captures,models=hashes,records=rows))
    bundle.mkdir(exist_ok=True)
    with (bundle/"metrics.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    (bundle/"SUMMARY.md").write_text(summary(dev,full,lock,example))
    report.render(bundle,dev,full,lock)
