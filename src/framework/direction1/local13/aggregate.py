"""Verify seed-level interventions, then resample matched stories conditional on the fits."""
from collections import defaultdict

import numpy as np
import yaml

from ..artifacts import digest, read_json, save_json
from . import data,fit,report
from .data import require


def qualifies(row):
    return row["nmse"]<=.10 and row["loss_pp"]<=1+1e-10


def analyze(groups,draws):
    names=sorted(groups)
    boot={}
    for i,name in enumerate(names):
        rows=groups[name]
        columns=np.array([[r["doc_"+k] for k in ("sse","den","accuracy","ce","agreement")]
                          for r in rows],dtype=float)
        require(columns.shape==(5,5,3125) and np.isfinite(columns).all(),"Invalid documents")
        for r,(s,d,a,c,g) in zip(rows,columns):
            np.testing.assert_allclose([r["nmse"],r["accuracy"],r["ce"],r["agreement"]],
                                       [s.sum()/d.sum(),a.mean(),c.mean(),g.mean()],atol=1e-10)
        # Preserve seed-specific denominators and sample the same stories everywhere.
        sampled=(draws@columns.reshape(25,-1).T).reshape(len(draws),5,5)
        boot[name]=dict(nmse=(sampled[:,:,0]/sampled[:,:,1]).mean(1),
                        accuracy=sampled[:,:,2].mean(1)/3125*100,
                        ce=sampled[:,:,3].mean(1)/3125,
                        agreement=sampled[:,:,4].mean(1)/3125*100)
    for name,rows in groups.items():
        method=rows[0]["method"]
        fields=dict(passes=sum(map(qualifies,rows)))
        routes=[groups[k] for k in (method+"-native",method+"-affine") if k in groups]
        if routes:
            fields["linear_status"]=("solvable" if any(sum(map(qualifies,v))>=4 for v in routes)
                                     else "unmet" if all(r["converged"] for v in routes for r in v)
                                     else "inconclusive")
            fields["nonlinear_only"]=[r["seed"] for j,r in enumerate(rows)
                                      if r["family"] in ("tree","mlp") and qualifies(r)
                                      and not any(qualifies(v[j]) for v in routes)]
        def ci(key,values):
            low,high=np.quantile(values,[.025,.975])
            fields[key+"_low"]=float(low)
            fields[key+"_high"]=float(high)
        for key,values in boot[name].items():
            ci(key,values)
        ci("loss_pp",boot["intact"]["accuracy"]-boot[name]["accuracy"])
        ci("ce_change",boot[name]["ce"]-boot["intact"]["ce"])
        raw="RAW-"+name.split("-",1)[-1]
        for label,ref in (("raw",raw),("twin","RAW-twin-32")):
            if ref==name or ref not in groups or (label=="twin" and not name.endswith("mlp-32")):
                continue
            for key in ("nmse","accuracy"):
                ci(label+"_delta_"+key,boot[name][key]-boot[ref][key])
        for row in rows:
            row.update(fields)
            for key in list(row):
                if key.startswith("doc_"):
                    del row[key]


def collect(root,dest,bundle):
    from .campaign import fixed
    cfg=yaml.safe_load((root/"config.yaml").read_text())
    manifest=read_json(root/"manifest.json")
    require(digest(root/"config.yaml")==manifest["config_sha256"] and
            digest(root/"samples.json")==cfg["samples_hash"] and
            digest(root/"pilot.json")==manifest["full_gate"]["pilot_hash"],"Frozen inputs")
    lock=read_json(root/"lock.json")
    require(lock==fixed(root,cfg),"Selection changed")
    ledger={name:digest(root/name) for name in ("lock.json","selection.json","interpretation.json",
                                               "samples.json","manifest.json")}
    analysis=read_json(root/"interpretation.json")
    require([a["id"] for a in analysis["features"]]==read_json(root/"selection.json")["chosen"],
            "Interpretation drift")
    groups=defaultdict(list)
    for seed in cfg["seeds"]:
        path=root/f"validation-{seed}.json"
        record=read_json(path)
        ledger[path.name]=digest(path)
        require(record["seed"]==seed and record["role"]=="VAL" and record["lock"]==ledger["lock.json"]
                and set(record["rows"])==set(lock["models"])|{"intact","mean","replay","zero"},
                "Incomplete evaluation")
        state=fit.load_state(root,seed)
        require(state["seed"]==seed,"Seed drift")
        ref=record["rows"]["intact"]
        require(record["rows"]["replay"]["agreement"]==1 and record["rows"]["mean"]["nmse"]==1,
                "Baseline drift")
        for name,row in record["rows"].items():
            np.testing.assert_allclose([row["loss_pp"],row["ce_change"]],
                                       [100*(ref["accuracy"]-row["accuracy"]),row["ce"]-ref["ce"]])
            row.update(seed=seed,name=name,job=record["job"],commit=manifest["git_commit"])
            m=row["method"]
            if m in record["features"]:
                diag=record["features"][m]
                require(len(diag["frequency"])==1024,"Width")
                row.update(diag)
                row["encoder_converged"]=state["encoders"][m].get("converged")
            groups[name].append(row)
    require(len(groups)==72,"Grid gap")
    draws=np.random.default_rng(6213).multinomial(3125,np.full(3125,1/3125),
                                                 size=cfg["bootstrap"]).astype(float)
    analyze(groups,draws)
    bundle.mkdir(exist_ok=True,parents=True)
    report.render(bundle,[row for k in sorted(groups) for row in groups[k]],analysis)
    save_json(dest/"ledger.json",ledger)
