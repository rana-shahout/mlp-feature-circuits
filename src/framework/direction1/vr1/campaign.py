"""CPU pilot. All programs for a seed lock before the evaluation labels open."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from . import metrics


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False,
                              default=lambda v:v.tolist())+'\n')
    tmp.replace(path)


def fit(raw,index,smoke):
    import torch
    from . import bank, heads
    torch.set_num_threads(min(4,int(os.getenv('SLURM_CPUS_PER_TASK','1'))))
    cfg = yaml.safe_load((raw/'config.yaml').read_text())
    check(tuple(cfg["seeds"])==bank.SEEDS,"Seed schedule")
    seed = cfg['seeds'][index]
    out = raw/('smoke' if smoke else str(seed))
    out.mkdir(exist_ok=True)
    check(not (out/'done.json').exists(),'Completed seed')
    check(sha(raw/'splits.json')==cfg['split_lock'],'Changed preflight')
    split = json.loads((raw/'splits.json').read_text())
    print('Loading',seed,time.ctime(),flush=True)
    bank_data = bank.build(seed,smoke=smoke)
    ds = {role:bank_data[role] for role in ('fit','tune','eval','train')}
    for role in ('fit','tune','eval'):
        if smoke and role=='eval':
            continue
        ix = ds[role]['row']
        np.testing.assert_array_equal(ix,split['row_ids'][role][:len(ix)] if smoke else split['row_ids'][role])
    check(not set('VABX').intersection(ds['eval']),'Unsealed')
    bank_data['provenance']['oracle'] = heads.oracle_checks()
    activity = {}
    for rep in bank.REPS:
        active = ds['fit'][rep]>0
        activity[rep] = dict(mean=float(active.sum(1).mean()),dead=int((~active.any(0)).sum()))
    bank_data['provenance']['activity'] = activity
    labels = ds['tune']['V']
    results, arrays = [], {}
    print('Fitting',seed,time.ctime(),flush=True)
    for j,(meta,tune,pred) in enumerate(heads.fit_all(ds,seed,out,smoke=smoke)):
        key = f'p{j}'
        for role,values in [('tune',tune),('eval',pred)]:
            check(values.shape==(len(ds[role]['row']),) and np.isfinite(values).all()
                  and values.min()>=0 and values.max()<=1,'Invalid probabilities')
        cut = metrics.cutoff(tune,labels) if meta['task']=='V' else None
        arrays[key], arrays['t'+key] = pred.copy(),tune.copy()
        results.append(dict(meta,seed=seed,key=key,threshold=cut))
        print(j,meta['task'],meta['rep'],meta['family'],meta['size'],meta['converged'],time.ctime(),flush=True)
    validate(results)
    write(out/'lock.json',results)
    ev = ds['eval']
    for role in ('fit','tune'):
        for field in ('doc','row','A','B','X','V'):
            arrays[role+field] = ds[role][field]
    arrays.update({k:ev[k] for k in ('row','doc','tie')})
    np.savez(out/'sealed.npz',**arrays)
    write(out/'seal.json',{f:sha(out/f) for f in ['lock.json','sealed.npz']})
    truth = ds['tune'] if smoke else bank_data['unlock']()
    np.savez(out/'targets.npz',**{k:truth[k] for k in 'VABX'})
    write(out/'source.json',bank_data['provenance'])
    write(out/'done.json',{f:sha(out/f) for f in ['seal.json','source.json','targets.npz']})
    print('Locked and scored',seed,time.ctime(),flush=True)


def validate(rows):
    keys = [(r['task'],r['rep'],r['family'],r['size']) for r in rows]
    check(sorted(keys)==sorted(metrics.grid()),'Missing or duplicate programs')


def replay(out,seed):
    for manifest in ['done.json','seal.json']:
        for name,digest in json.loads((out/manifest).read_text()).items():
            check(sha(out/name)==digest,name)
    rows = json.loads((out/'lock.json').read_text())
    validate(rows)
    with np.load(out/'sealed.npz') as f, np.load(out/'targets.npz') as t:
        arr = {**f,**t}
    smoke = out.name=='smoke'
    check(all(r['smoke']==smoke for r in rows),'Stage mismatch')
    split = json.loads((out.parent/'splits.json').read_text())
    for role,key in [('fit','fitrow'), ('tune','tunerow'), ('tune' if smoke else 'eval','row')]:
        expected = split['row_ids'][role]
        np.testing.assert_array_equal(arr[key], expected[:2048 if role=='fit' else 512] if smoke else expected)
    support = []
    for role in ['fit','tune','eval']:
        d = {k:arr[('' if role=='eval' else role)+k] for k in ['A','B','X','doc']}
        check(np.array_equal(d['X'],np.logical_xor(d['A'],d['B'])),'XOR')
        support.extend(metrics.support(seed,role,d))
    eligible = min(r['docs'] for r in support)>=50
    for r in rows:
        check(r['seed']==seed,'Seed')
        if r.get('checkpoint'):
            check(sha(out/r['checkpoint'])==r['sha256'],'Checkpoint drift')
        if r['task']=='V':
            check(r['threshold']==metrics.cutoff(arr['t'+r['key']],arr['tuneV']),'Cutoff drift')
        r['eligible'] = int(eligible or r['task']=='V')
        r.update(metrics.assess(arr[r['key']],arr[r['task']],arr['tie'],
                               arr['A']*2+arr['B'],r['threshold']))
    return arr,rows,support


def table(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


def collect(raw,dest,stage):
    cfg = yaml.safe_load((raw/'config.yaml').read_text())
    seeds = cfg['seeds'] if stage=='report' else cfg['seeds'][:1]
    dest.mkdir(parents=True,exist_ok=True)
    records,rows,support = [],[],[]
    for seed in seeds:
        arr,points,cells = replay(raw/('smoke' if stage=='smoke' else str(seed)),seed)
        records.append((arr,points))
        rows.extend(points)
        support.extend(cells)
    table(dest/'metrics.csv',rows)
    table(dest/'support.csv',support)
    if stage!='smoke':
        from .report import render
        table(dest/'contrasts.csv',list(metrics.resample(records)))
        render(dest)


if __name__=='__main__':
    raw,stage,index = Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    manifest = json.loads((raw/'manifest.json').read_text())
    check(sha(raw/'config.yaml')==manifest['config_sha256'],'Configuration changed')
    if stage in ('smoke','seed'):
        fit(raw,index,stage=='smoke')
    if stage!='seed':
        collect(raw,Path(manifest['bundle']) if stage=='report' else raw/(stage+'-report'),stage)
