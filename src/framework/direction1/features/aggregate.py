"""Replay locked candidate identities and paired, document-level accuracy contrasts."""
from pathlib import Path

import numpy as np
import yaml

from ..artifacts import digest, read_json, save_json
from . import campaign, data, report
from .data import require


def intervals(rows, draws):
    groups = report.group(rows)
    for layer in range(30):
        runs = {key[2:]:v for key,v in groups.items() if key[:2]==(layer,"confirm")}
        counts = {}
        for key,v in runs.items():
            hits = [np.unpackbits(np.frombuffer(bytes.fromhex(r["correct"]),np.uint8)) for r in v]
            counts[key] = np.stack(hits).reshape(5,3125,32).sum(axis=2,dtype=np.int64)
        if not counts:
            continue
        # Each column is an exact integer total over the same resampled documents.
        samples = draws @ np.stack([a.sum(0) for a in counts.values()],axis=1).astype(float)
        boot = dict(zip(counts,samples.T))
        for key,v in runs.items():
            method,d,sparse,f,k,pre = key
            baselines = {"affine":(*campaign.RAW,*campaign.AFF),
                         "raw":(*campaign.RAW,"mlp",k,pre),
                         "factor":(*campaign.RAW,"factor",k,False),
                         "twin":("TWIN",d,sparse,"mlp",k,pre),
                         "random":("RANDOM",d,sparse,f,k,pre),
                         "fresh":(method,d,sparse,"affine",0,False)}
            if method=="JNL":
                baselines["joint"] = (*campaign.JOINT,f,0 if f=="native" else k,pre)
            if pre:
                baselines["learned"] = (*key[:-1],False)
            for label,base in baselines.items():
                if base not in counts or base==key:
                    continue
                low,high = np.quantile((boot[key]-boot[base])/5000,[.025,.975])
                diff = (counts[key]-counts[base]).sum(1)/1000
                for r,value in zip(v,diff):
                    r[label+"_pp"] = float(value)
                    r[label+"_sd"] = float(diff.std(ddof=1))
                    r[label+"_low"] = float(low)
                    r[label+"_high"] = float(high)


def collect(root,dest,bundle):
    cfg = yaml.safe_load((root/"config.yaml").read_text())
    reg = read_json(root/"manifest.json")
    require(digest(root/"config.yaml")==reg["config_sha256"] and
            digest(root/"pilot.json")==reg["full_gate"]["pilot_hash"] and
            digest(root/"samples.json")==cfg["samples_hash"],"Frozen assets")
    rows,lock = campaign.development(root,cfg)
    require(lock==read_json(root/"lock.json"),"Changed selection")
    ledger = {f:digest(root/f) for f in ("samples.json","lock.json","validation.json","manifest.json")}
    ledger.update(lock["screen"])
    for layer in range(30):
        for seed in cfg["seeds"]:
            result,_,files = campaign.layer_run(root,cfg,layer,seed,lock)
            ledger.update(files)
            rows.extend(result)
    for stage,n,evaluation in [("screen",100000,"SCREEN"),("confirm",500000,"VAL")]:
        ref = data.references(root,n,evaluation)
        for row in rows:
            if row["stage"]==stage:
                row.update(full=ref["full"],unigram=ref["unigram"],n=n,evaluation=evaluation)
    draws = np.random.default_rng(6201).multinomial(3125,np.full(3125,1/3125),
                                                   size=cfg["bootstrap"]).astype(float)
    intervals(rows,draws)
    bundle.mkdir(exist_ok=True,parents=True)
    report.render(bundle,rows)
    save_json(dest/"ledger.json",ledger)
