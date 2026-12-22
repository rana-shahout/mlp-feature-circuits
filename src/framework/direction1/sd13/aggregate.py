"""Replay K=10 decisions and resample documents jointly across methods and fitted seeds."""
import csv
import html
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
import yaml

from ..artifacts import digest, read_json, save_json
from ..sd12.aggregate import require, ranked_precision, ties
from ..sd12.worker import rates, rank_target, rerank
from . import data, report, worker as w


def comparisons(lock, score, arrays, cfg):
    y = score["y"].numpy()
    keys = ties(score)
    _, doc = np.unique(score["doc"].numpy(), return_inverse=True)
    counts = np.bincount(doc)
    rng = np.random.default_rng(934526)
    weights = np.stack([np.bincount(rng.integers(len(counts), size=len(counts)), minlength=len(counts))
                        for _ in range(cfg["bootstrap"])]).astype(np.int32)
    total = weights @ counts

    def shared(rep):
        return f"shared-{rep}-{lock['recipe']}"

    results = []
    for task in ("R", "V"):
        pairs = [(shared("JOINT"), shared("TC"))]
        for rep in ("TC", "JOINT"):
            controls = [shared(x) for x in ("history", "RAW", "RANDOM")]
            controls.extend([f"masked-{rep}-{lock['recipe']}", f"shared-{rep}-affine", f"shared-{rep}-mlp"])
            controls.extend(["original", f"rank-{rep}"] if task=="R" else ["confidence", f"gate-{rep}"])
            pairs.extend((shared(rep), name) for name in controls)
        estimates = {}
        for name in sorted(set(sum(pairs, ()))):
            sample, boot = [], []
            for seed in cfg["seeds"]:
                a = arrays[seed,name]
                if task == "R":
                    hit = (a["pred"]==y)
                    sample.append(float(hit.mean()))
                    boot.append((weights @ np.bincount(doc, weights=hit).astype(np.int32))/total)
                else:
                    order = np.lexsort((keys,-a["s"]))
                    hit = (arrays[seed,"original"]["pred"]==y)[order]
                    sample.append(float(hit[:len(y)//2].mean()))
                    boot.append(ranked_precision(weights,doc[order],hit,total//2))
            estimates[name] = np.asarray(sample), np.mean(boot,axis=0)
        for left, right in pairs:
            diff = estimates[left][0]-estimates[right][0]
            low,high = np.quantile(estimates[left][1]-estimates[right][1],[.025,.975])
            wins = int((diff>0).sum())
            losses = int((diff<0).sum())
            results.append(dict(task=task,left=left,right=right,delta=float(diff.mean()),
                                low=float(low),high=float(high),paired=diff.tolist(),wins=wins,
                                passed=bool(wins>=4 and low>0), reverse=bool(losses>=4 and high<0)))
    return results


def audit_seed(root, seed, rows, score, cfg, hashes):
    folder = root/"models"/str(seed)
    n = 100000 if seed==cfg["dev"] else 500000
    y = score["y"].numpy()
    keys = ties(score)

    def check(path, sha):
        require(digest(path)==sha, "Changed "+path.name)
        hashes[str(path.relative_to(root))] = sha

    cache = folder/"lists.npz"
    check(cache,read_json(folder/"lists.json")["sha"])
    with np.load(cache) as z:
        ids = z["forest0"]
        require(ids.shape==(n+cfg["splits"]["TUNE"]+len(y),10) and ids.dtype.kind in "iu"
                and ids.min()>=0 and ids.max()<49152, "Candidate shape or range")
        require((np.diff(np.sort(ids,axis=1).astype(np.int64),axis=1)>0).all(), "Repeated candidate")
        for k in ("forest1", "forest2"):
            require(z[k].shape==(ids.shape if k=="forest1" else (len(ids),)) and np.isfinite(z[k]).all(), "Scores")
        ids = ids[-len(y):].copy()
    out = {}
    for row in rows:
        name = row["id"]
        require(row["seed"]==seed and row["n"]==n and (seed,name) not in out, "Fit identity")
        path = folder/(name+".npz")
        check(path,row["sha"])
        if "diag" in row:
            check(folder/(name+".joblib"),row["diag"]["sha"])
        a, metrics = {}, {}
        with np.load(path) as p:
            if name.startswith(("shared-", "masked-")):
                s = p["s"]
                require(s.shape==ids.shape and np.isfinite(s).all() and s.min()>=0 and s.max()<=1,"Scores")
                rank = s.argmax(1)
                a["pred"] = ids[np.arange(len(ids)),rank]
                require(np.array_equal(a["pred"],p["pred"]),"Chosen token differs from score argmax")
                a["s"] = s[:,0].copy()
            elif name=="original" or name.startswith("rank-"):
                a["pred"] = p["pred"]
                require(a["pred"].shape==y.shape and a["pred"].dtype.kind in "iu", "Prediction IDs")
                if name=="original":
                    require(np.array_equal(a["pred"],ids[:,0]), "Original ranking")
            else:
                a["s"] = p["s"]
        if "pred" in a:
            ranks = rank_target(ids,a["pred"])
            require((ranks<10).all(),"Prediction outside list")
            _,metrics = rerank(ids,y,ranks)
        if "s" in a:
            s = a["s"]
            require(s.shape==y.shape and np.isfinite(s).all() and s.min()>=0 and s.max()<=1,"Score")
            metrics.update(rates(s,ids[:,0]==y,keys,row["cut"]))
        require(all(row[k]==v for k,v in metrics.items()),"Metric mismatch "+name)
        out[seed,name] = a
    return out


def examples(root,lock,score,arrays,seed):
    windows,_ = data._windows(root,"VAL")
    doc,pos = divmod(int(score["index"][0]),32)
    tok = data.tokenizer()

    def token(x):
        return tok.decode([int(x)],clean_up_tokenization_spaces=False)

    e = dict(seed=seed,index=0,prefix=tok.decode(windows[doc,:pos+1].tolist(),clean_up_tokenization_spaces=False),
             b=token(score["b"][0]),target=token(score["y"][0]))
    folder = root/"models"/str(seed)
    with np.load(folder/"lists.npz") as z:
        ids = z["forest0"][-len(score["y"])]
    e["candidates"] = [token(t) for t in ids]
    for rep in ("TC","JOINT"):
        name = f"shared-{rep}-{lock['recipe']}"
        a = arrays[seed,name]["s"]
        with np.load(folder/(name+".npz")) as p:
            scores = p["s"][0]
        e[rep] = dict(scores=scores.tolist(),rank=int(scores.argmax())+1,
                      forwarded=bool(0 in np.lexsort((ties(score),-a))[:len(a)//2]))
    return e


def summary(dev,full,lock,e):
    lines = ["# SD1.3 · One score for two decisions", "",
             "Can a single forest choose the next greedy token and judge the original draft? "
             "Frozen SmolLM2-135M on TinyStories has emitted b. We predict its following greedy token, "
             "including divergences from the story. Only the current layer 13 MLP input supplies hidden features. "
             "TC learns the token target and JOINT adds input reconstruction. Both receive supervision on TRAIN. "
             "RAW and random projections lack that training. Every scorer fits the same disjoint FIT proposals.",
             "", "One development seed used 100,000 positions per training stage and 8,192 SCREEN positions. "
             "Five paired confirmation seeds used 500,000 per stage and 100,000 fresh VAL prefixes. "
             "SD1.2-style controls were fitted here. Historical aggregate scores come from different prefixes. "
             "TEST remained sealed.", "", f"Locked forest recipe `{lock['recipe']}`.", "",
             "## Paired differences", "",
             "R measures unconditional agreement. V measures precision at half forwarding on the original top draft. "
             "Differences and intervals use percentage points. Each of 2,000 paired document draws recomputes "
             "the forwarding ranking. Intervals condition on the fitted seeds and are unadjusted for multiplicity. "
             "A win requires at least four positive seeds and a positive lower bound. "
             "Masking hides lower candidate identities during fitting and scoring.", "",
             "| Task | Left | Right | Difference | 95% interval | Positive seeds | Reliable winner |",
             "|---|---|---|---:|---:|---:|---|"]
    for c in lock["contrasts"]:
        winner = "Left" if c["passed"] else "Right" if c["reverse"] else "Unresolved"
        lines.append(f"| {c['task']} | {c['left']} | {c['right']} | {100*c['delta']:+.3f} | "
                     f"[{100*c['low']:+.3f}, {100*c['high']:+.3f}] | {c['wins']}/5 | {winner} |")
    lines.append("")
    for stem,desc in zip(report.STEMS,[
        "VAL top-one agreement over all prefixes. Bars show sample SD across seeds.",
        "VAL precision and correct proposals lost at four forwarding rates. Both axes show sample SD.",
        "VAL forest contrasts. Lines show paired document intervals. Ticks show individual seed differences."]):
        lines.extend([f"![{stem}](figures/{stem}.png)","",f"{desc} [PDF](figures/{stem}.pdf)",""])
    lines.extend(["## Development", "", "SCREEN agreement and verifier precision at half forwarding.", "",
                  "| Method | R (%) | V (%) |", "|---|---:|---:|"])
    for row in dev:
        if "agreement" in row and "50" in row:
            lines.append(f"| {row['id']} | {100*row['agreement']:.3f} | {100*row['50']['precision']:.3f} |")
    lines.append("")
    for j,r in enumerate(lock["rounds"],1):
        lines.append(f"### Round {j}")
        lines.extend(f"- {k} — {v}" for k,v in r.items() if isinstance(v,str))
    if not lock["rounds"]:
        lines.append("No additional rounds.")

    def quote(s):
        return "<code>"+html.escape(repr(s)).replace("|","&#124;")+"</code>"

    lines.extend(["", "## First confirmation example", "",
                  f"First VAL prefix, seed {e['seed']}. Prefix {quote(e['prefix'])}, known b "
                  f"{quote(e['b'])}, target {quote(e['target'])}.", "",
                  "| Rank | Candidate | TC | JOINT |", "|---:|---|---:|---:|"])
    for j,tok in enumerate(e["candidates"]):
        lines.append(f"| {j+1} | {quote(tok)} | {e['TC']['scores'][j]:.5f} | {e['JOINT']['scores'][j]:.5f} |")
    lines.append("")
    for rep in ("TC","JOINT"):
        rank = e[rep]["rank"]
        lines.append(f"- {rep} chose rank {rank} {quote(e['candidates'][rank-1])} and "
                     f"{'forwarded' if e[rep]['forwarded'] else 'discarded'} the original top draft at half forwarding.")
    lines.extend(["", "## Reranking", "", "Percent means ± sample SD. List misses count as errors.", "",
                  "| Method | Agreement | Coverage | Conditional | Corrections | Regressions |",
                  "|---|---:|---:|---:|---:|---:|"])
    groups = defaultdict(list)
    for row in full:
        name = row["id"]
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
    lines.extend(["", "## Interpretation limits", "",
                  "Only the matched masking contrast isolates access to lower candidate embeddings. "
                  "Changing to the rank predictor also changes the loss and split opportunities. "
                  "Agreement measures imitation on one corpus and model. Forwarding still needs dense verification. "
                  "No decoding benefit follows from offline precision alone. Compare the locked gate against "
                  "the shared score and weigh lost correct drafts before pursuing further verification.", ""])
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
        for method in ("TC","JOINT","RANDOM"):
            path = w.neural.path_for(root,method,seed,100000 if isdev else 500000)
            h = digest(path)
            require(h==path.with_suffix(".sha256").read_text().strip(),"Encoder drift")
            hashes[str(path.relative_to(root))]=h
    lock["contrasts"] = comparisons(lock,score,arrays,cfg)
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
