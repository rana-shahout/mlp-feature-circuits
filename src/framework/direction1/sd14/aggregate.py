"""Replay shared decisions, then bootstrap locked contrasts by document."""
import csv
import json
from collections import defaultdict
from statistics import mean, stdev
import numpy as np
import yaml
from ..artifacts import digest, read_json, save_json
from ..sd12.aggregate import require, ranked_precision, ties
from ..sd12.worker import rates, rerank
from . import report
from .report import metric, REPS, WIDTHS, TARGET


def comparisons(lock,score,arrays,cfg):
    _,doc = np.unique(score["doc"].numpy(),return_inverse=True)
    keys = ties(score)
    m = int(doc.max())+1
    rng = np.random.default_rng(934526)
    weights = np.stack([np.bincount(rng.integers(m,size=m),minlength=m)
                        for _ in range(cfg["bootstrap"])]).astype(np.int32)
    total = weights @ np.bincount(doc).astype(np.int32)
    cache = {}

    def estimate(task,site,uid):
        key = task,site,uid
        if key not in cache:
            points, draws = [], []
            for seed in cfg["seeds"]:
                hit,s,correct = arrays[seed,site,uid]
                if task=="R":
                    points.append(float(hit.mean()))
                    draws.append((weights @ np.bincount(doc,weights=hit).astype(np.int32))/total)
                else:
                    require(task=="V","Unknown endpoint")
                    order = np.lexsort((keys,-s))
                    ranked = correct[order]
                    points.append(float(ranked[:len(doc)//2].mean()))
                    draws.append(ranked_precision(weights,doc[order],ranked,total//2))
            cache[key] = np.asarray(points),np.mean(draws,axis=0)
        return cache[key]

    effects=[]
    for c in lock["contrasts"]:
        left,a = estimate(c["task"],c["site"],c["left"])
        right,b = estimate(c["task"],c["right_site"],c["right"])
        diff = left-right
        low,high = np.quantile(a-b,[.025,.975])
        wins = int((diff>0).sum())
        effects.append(dict(c,delta=float(diff.mean()),low=float(low),high=float(high),
                            paired=diff.tolist(),wins=wins,passed=bool(wins>=4 and low>0),
                            reverse=bool((diff<0).sum()>=4 and high<0)))
    return effects


def audit(root,rows,score,seed,role,hashes,wanted):
    from . import generate
    y=score["y"].numpy()
    keys=ties(score)
    ids,scores,support=map(np.asarray,generate.load(root,seed,role))
    require(ids.shape==(len(y),10) and ids.dtype.kind in "iu" and
            ids.min()>=0 and ids.max()<49152 and
            (np.diff(np.sort(ids,axis=1).astype(int),axis=1)>0).all(),"Bad proposals")
    require(scores.shape==ids.shape and support.shape==(len(y),) and
            np.isfinite(scores).all() and np.isfinite(support).all(),"Bad draft data")
    correct=ids[:,0]==y
    hits={}
    def check(path,sha):
        name=str(path.relative_to(root))
        if name not in hashes:
            hashes[name]=digest(path)
        require(hashes[name]==sha,"Hash mismatch "+name)
    for row in rows:
        site,name=row["site"],row["id"]
        folder=root/"models"/str(seed)/site
        path=folder/(name+".npz")
        require(row==read_json(folder/(name+".json")),"Changed fit record")
        check(path,row["sha"])
        if name!="confidence":
            check(folder/(name+".joblib"),row["diag"]["sha"])
        if row.get("diag",{}).get("encoder_sha"):
            check(folder/("encoder-"+row["rep"]+".pt"),row["diag"]["encoder_sha"])
        with np.load(path) as values:
            s=values["s"]
            require(s.shape==ids.shape and np.isfinite(s).all() and s.min()>=0 and s.max()<=1,
                    "Invalid score "+name)
            if name=="confidence":
                require(np.allclose(s,scores),"Draft mismatch")
            pred,metrics=rerank(ids,y,s.argmax(1))
            require(np.array_equal(pred,values["pred"]),"Prediction mismatch "+name)
            metrics.update(rates(s[:,0],correct,keys,row["cut"]))
            require(all(row[k]==v for k,v in metrics.items()),"Decision mismatch "+name)
            if (site,name) in wanted:
                hits[seed,site,name]=(pred==y,s[:,0].copy(),correct)
    return hits


def summary(dev,full,lock,effects):
    groups=defaultdict(list)
    for x in full:
        groups[x["site"],x["id"]].append(x)
    require(all(len(a)==5 and len({x["seed"] for x in a})==5 for a in groups.values()),
            "Missing paired seed")
    def stats(rows,task):
        v=[metric(x,task)*100 for x in rows]
        return f"{mean(v):.3f} ± {stdev(v):.3f}"
    def qualifies(rows,t):
        return sum(metric(x,t)>=TARGET[t] for x in rows)>=4
    def minimum(site,rep,t):
        return next((str(k) for k in WIDTHS if qualifies(groups[site,f"{rep}-mlp-{k}"],t)),"UNMET")

    lines=["# SD1.4 · Candidate scoring across sites","",
           "Frozen SmolLM2-135M on TinyStories. The known emission follows the prefix. "
           "The target is the following greedy ID. Ten token-forest proposals are shared within each seed. "
           "R ranks all ten, including uncovered lists. V screens only the original top proposal.",
           "", "Development used 100,000 TRAIN and FIT positions each and 8,192 SCREEN positions. "
           "Confirmation used 500,000 positions at each training stage and 100,000 fresh VAL positions. "
           "TC and JOINT saw supervised TRAIN targets. MATCHED uses RAW with document-fold TRAIN proposals and FIT. "
           "Other downstream models use FIT alone. Each predictor uses only one site.",""]
    for stem,caption in zip(report.STEMS,("Unconditional agreement with the dense model.","Precision at half forwarding.")):
        lines += [f"![{stem}](figures/{stem}.png)","",
                  f"{caption} VAL shows mean ± sample SD over five paired fits. SCREEN shows one development seed. "
                  f"[PDF](figures/{stem}.pdf)",""]
    lines += ["## Smallest reliable tested MLP widths","",
              "At least four of five fits must reach 53% agreement or 74% precision respectively. "
              "Minimum widths describe this optimization recipe. Failed thresholds leave capacity unresolved. "
              "A fit at the epoch cap may still improve. Full diagnostics and per-fit results are in metrics.csv.","",
              "| Site | Input | R width | V width | R at 128 (%) | V at 128 (%) |",
              "|---|---|---:|---:|---:|---:|"]
    for site in lock["sites"]:
        for rep in REPS:
            rows=groups[site,f"{rep}-mlp-128"]
            lines.append(f"| {site} | {rep} | {minimum(site,rep,'R')} | {minimum(site,rep,'V')} | "
                         f"{stats(rows,'R')} | {stats(rows,'V')} |")
    lines += ["","## Locked paired differences","",
              "Percentage points. Pointwise 95% intervals resample whole documents 2,000 times across paired "
              "fits and recompute the forwarding order statistic. A win requires four positive seeds and a positive "
              "lower bound. SD across seeds and bootstrap uncertainty measure different sources of variation.","",
              "| Task | Left | Right | Difference | Interval | Positive pairs | Reliable winner |",
              "|---|---|---|---:|---|---:|---|"]
    for c in effects:
        win="Left" if c["passed"] else "Right" if c["reverse"] else "Unresolved"
        lines.append(f"| {c['task']} | {c['site']} {c['left']} | {c['right_site']} {c['right']} | "
                     f"{100*c['delta']:+.3f} | [{100*c['low']:+.3f}, {100*c['high']:+.3f}] | {c['wins']}/5 | {win} |")
    lines += ["","## Controls","",
              "The additive affine context term cancels within each list. Token-specific linear and native heads "
              "can change the ranking. Bilinear heads include a learned interaction with the candidate embedding. "
              "Any linear success limits claims of nonlinear necessity. History and confidence are common controls.",
              "", "| Site | Control | R (%) | V (%) | Reliable endpoints | Recall (%) | Correct lost per 100 |",
              "|---|---|---:|---:|---|---:|---:|"]
    for (site,uid),rows in sorted(groups.items()):
        if "-mlp-" in uid and not uid.startswith("history"):
            continue
        success=", ".join(t for t in TARGET if qualifies(rows,t)) or "UNMET"
        lines.append(f"| {site} | {uid} | {stats(rows,'R')} | {stats(rows,'V')} | {success} | "
                     f"{100*mean(x['50']['recall'] for x in rows):.3f} | "
                     f"{mean(x['50']['counts'][2] for x in rows):.3f} |")
    lines += ["","## Fit diagnostics","",
              "A missed target with fewer than four converged fits is inconclusive for capacity. "
              "All fits remain in the observed width decision. Forest counts sum nodes across trees "
              "and take maximum depth per fit, then average across seeds.","",
              "| Site | Forest | Nodes | Depth |","|---|---|---:|---:|"]
    for (site,uid),rows in sorted(groups.items()):
        if uid.endswith("-forest"):
            nodes=mean(x["diag"]["nodes"] for x in rows)
            depth=mean(max(x["diag"]["depth"]) for x in rows)
            lines.append(f"| {site} | {uid} | {nodes:.1f} | {depth:.1f} |")
    lines += ["","| Site | MLP | R (%) | V (%) | Parameters | Converged |","|---|---|---:|---:|---:|---:|"]
    for (site,uid),rows in sorted(groups.items()):
        if "-mlp-" in uid:
            n=sum(bool(x["diag"]["converged"]) for x in rows)
            lines.append(f"| {site} | {uid} | {stats(rows,'R')} | {stats(rows,'V')} | "
                         f"{rows[0]['params']} | {n}/5 |")
    lines += ["","## Development scores","",
              "SCREEN only, one fit per condition. These scores determined the shortlist.","",
              "| Site | Input and head | R (%) | V (%) |","|---|---|---:|---:|"]
    for x in dev:
        lines.append(f"| {x['site']} | {x['id']} | {100*metric(x,'R'):.3f} | {100*metric(x,'V'):.3f} |")
    lines += ["","## Scope","",
              "Development-only sites remain exploratory. Compare widths within the same population. "
              "Lower readout width alone cannot establish total savings. Dense verification remains necessary. "
              "Check matched RAW and linear controls before attributing gains to feature learning. "
              "Stop for Rana’s review."]
    return "\n".join(lines)+"\n"


def collect(root,dest,bundle):
    from . import campaign,data,generate
    reg=read_json(root/"manifest.json")
    cfg=yaml.safe_load((root/"config.yaml").read_text())
    require(digest(root/"config.yaml")==reg["config_sha256"] and
            reg["git_commit"]==reg["full_gate"]["sha"],"Registration")
    require(digest(root/"samples.json")==cfg["samples_hash"] and
            digest(root/"pilot.json")==reg["full_gate"]["pilot_hash"],"Pilot drift")
    lock=campaign.locked(root)
    dev,full=campaign.records(root,cfg)
    captures,hashes,arrays={},{},{}
    for split in data.SIZES:
        captures[split]=read_json(root/f"capture-{split}.json")
        data.load(root,split)
    wanted={(c["site"],c["left"]) for c in lock["contrasts"]}
    wanted.update((c["right_site"],c["right"]) for c in lock["contrasts"])
    for seed in [cfg["dev"],*cfg["seeds"]]:
        isdev=seed==cfg["dev"]
        role="SCREEN" if isdev else "VAL"
        rows=dev if isdev else [x for x in full if x["seed"]==seed]
        lists=root/"lists"/str(seed)/"manifest.json"
        hashes[str(lists.relative_to(root))]=digest(lists)
        for part in ("TRAIN","FIT","TUNE"):
            generate.load(root,seed,part)
        arrays.update(audit(root,rows,data.load(root,role),seed,role,hashes,set() if isdev else wanted))
    effects=comparisons(lock,data.load(root,"VAL"),arrays,cfg)
    rows=dev+full
    save_json(dest/"ledger.json",dict(sha=reg["git_commit"],lock=lock,contrasts=effects,
                                     captures=captures,models=hashes,records=rows))
    bundle.mkdir(exist_ok=True)
    with (bundle/"metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    (bundle/"SUMMARY.md").write_text(summary(dev,full,lock,effects))
    report.render(bundle,dev,full,lock)
