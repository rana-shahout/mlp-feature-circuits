"""Frozen operating points and whole-document paired uncertainty."""
from pathlib import Path
import csv

import numpy as np

from .data import FIELDS, check, load, read, save, sha


def cutoff(s,y):
    p=np.sort(s[y])
    check(len(p)>0,'No correct proposals')
    return float(p[len(p)//20])


def curve(s,y,levels):
    """Random inclusion within one score tie, stopping at the first crossing."""
    _,inv=np.unique(-s,return_inverse=True)
    correct=np.bincount(inv,weights=y)
    errors=np.bincount(inv,weights=~y)
    want=np.asarray(levels)*correct.sum()
    cumulative=correct.cumsum()
    k=np.searchsorted(cumulative,want,side='left')
    frac=(want-cumulative[k]+correct[k])/correct[k]
    return 100*(len(y)-correct.sum()-errors.cumsum()[k]+(1-frac)*errors[k])/len(y)


def score_stage(raw,role):
    from . import fit
    check(role in ('cal','eval'),'Unknown scoring role')
    p=raw/(role+'.npz')
    marker=p.with_suffix('.json')
    if marker.exists():
        check(sha(p)==read(marker)['sha256'],'Unverified score file')
        return
    model=fit
    if raw.name!='smoke':
        from . import balanced as model
    digest=sha(raw/('lock.json' if raw.name=='smoke' else 'balanced.json'))
    if role=='eval':
        check(read(raw/'cal.json')['lock']==digest,'Calibration lock')
    d=load(raw,role)
    inputs={key:d[key] for key in FIELDS if key not in ('doc','round')}
    records=[]
    arrays={k:d[k] for k in ('doc','round','step','y')}
    for j,(m,s) in enumerate(model.predict(raw,inputs)):
        check(s.shape==d['y'].shape and np.isfinite(s).all() and s.min()>=0 and s.max()<=1,'Bad score')
        name=f'p{j}'
        arrays[name]=s
        row={k:m.get(k,0) for k in ('rep','family','size','seed','params','nodes','depth','coordinates','layers','converged')}
        if role=='cal':
            row['cutoff']=cutoff(s,d['y'])
        records.append(dict(row,key=name))
    if role=='eval':
        cal=read(raw/'cal.json')['models']
        check(records==[{k:v for k,v in r.items() if k!='cutoff'} for r in cal],'Changed predictors')
    check(sha(raw/('lock.json' if raw.name=='smoke' else 'balanced.json'))==digest,'Changed lock')
    with p.with_suffix('.partial').open('wb') as f:
        np.savez(f,**arrays)
    p.with_suffix('.partial').rename(p)
    save(marker,dict(lock=digest,models=records,sha256=sha(p)))


def layout(d):
    y=d['y'].astype(bool)
    step=d['step']
    starts=np.flatnonzero(step==1)
    check(len(starts)>0 and starts[0]==0,'Missing round')
    group=np.cumsum(step==1)-1
    check(np.array_equal(step,np.arange(len(y))-starts[group]+1) and step.max()<=4,'Round positions')
    check(all(np.array_equal(d[k],d[k][starts][group]) for k in ('doc','round')),'Mixed rounds')
    check(np.all(y[:-1] | (step[1:]==1)),'Ineligible tail')
    lengths=np.add.reduceat(y,starts)
    return y,starts,group,lengths


def measure(s,cut,layout_info):
    y,starts,group,lengths=layout_info
    passed=s>=cut
    first=np.minimum.reduceat(np.where(passed,5,np.arange(len(y))-starts[group]+1),starts)
    kept=np.minimum(lengths,first-1)
    return dict(filtered=100*(~passed & ~y).mean(),lost=100*(~passed & y).mean(),
                retention=passed[y].mean(),forward=passed.mean(),
                precision=y[passed].mean() if passed.any() else float('nan'),
                exact95=curve(s,y,[.95])[0],kept_length=kept.mean(),
                lost_length=(lengths-kept).mean(),empty=(first==1).mean(),
                brier=((s.astype(float)-y)**2).mean())


def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw,bundle):
    cfg=read(raw/'lock.json')
    cal=read(raw/'cal.json')
    for role in ['cal','eval']:
        record=read(raw/(role+'.json'))
        check(record['lock']==sha(raw/('lock.json' if raw.name=='smoke' else 'balanced.json')) and record['sha256']==sha(raw/(role+'.npz')),'Record hash')
        d=load(raw,role,small=True)
        with np.load(raw/(role+'.npz')) as f:
            for k in ['doc','round','step','y']:
                np.testing.assert_array_equal(f[k],d[k])
            arrays=dict(f)
        if role=='cal':
            for m in cal['models']:
                check(cutoff(arrays[m['key']],d['y'])==m['cutoff'],'Wrong cutoff')
    info=layout(d)
    y,starts,group,lengths=info
    ids,doc=np.unique(d['doc'],return_inverse=True)
    n=len(ids)
    weights=np.random.default_rng(73199).multinomial(n,np.ones(n)/n,size=1000).astype(float)

    def totals(a):
        return weights @ np.bincount(doc,weights=a,minlength=n)

    def bounds(x):
        return np.quantile(x,[.025,.975]).tolist()

    pos=[]
    for j in range(1,5):
        mask=d['step']==j
        den=totals(mask)
        valid=den>0
        check(valid.all() or raw.name=="smoke","Insufficient documents by position")
        low,high=bounds(totals(mask & y)[valid]/den[valid]) if valid.any() else (None,None)
        pos.append(dict(step=j,n=int(mask.sum()),hits=int((mask & y).sum()),low=low,high=high))
    check(len(starts)==(len(y)-y.sum())+int(y[np.r_[starts[1:]-1,len(y)-1]].sum()),'Round counts')
    rejection=np.bincount(d['step'][~y],minlength=5)
    rejection[0]=len(starts)-rejection.sum()
    save(bundle/'rounds.json',dict(documents=n,eligible=len(y),rounds=len(starts),
         mean_length=lengths.mean(),accepted=np.bincount(lengths,minlength=5),
         rejection=rejection,position=pos))
    rows,curves,draws=[],[],{}
    levels=np.arange(80,101)/100
    for m in cal['models']:
        s=arrays[m['key']]
        point=measure(s,m['cutoff'],info)
        rows.append(dict(m,**point))
        fields={k:m[k] for k in ('rep','family','size','seed')}
        for rate,value in zip(levels,curve(s,y,levels)):
            curves.append(dict(fields,retention=rate,filtered=value))
        if raw.name=="smoke":
            continue
        if (m["family"]=='mlp' and m['size']==16) or m['rep']=='CONFIDENCE':
            passed=s>=m['cutoff']
            boot=dict(filtered=100*totals(~passed & ~y)/totals(None),
                      retention=totals(passed & y)/totals(y))
            draws.setdefault(m['rep'],{})[m['seed']]={k:np.r_[point[k],v] for k,v in boot.items()}
    if raw.name=="smoke":
        table(bundle/"metrics.csv",rows)
        return
    contrasts=[]
    for left,right in [('H','BEST'),('H','FINAL'),('H','CONFIDENCE'),('U','BEST'),('BEST','CONFIDENCE'),('BEST','L13')]:
        for metric in ('filtered','retention'):
            delta=np.array([v[metric]-draws[right][seed if right!='CONFIDENCE' else 0][metric]
                            for seed,v in sorted(draws[left].items())])
            low,high=bounds(delta[:,1:].mean(0))
            contrasts.append(dict(left=left,right=right,metric=metric,mean=delta[:,0].mean(),
                                  sd=delta[:,0].std(ddof=1),low=low,high=high))
    table(bundle/'metrics.csv',rows)
    table(bundle/'curves.csv',curves)
    table(bundle/'contrasts.csv',contrasts)
    table(bundle/'screen.csv',[dict(layer=m['layer'],tune_filtered=m['tune_filtered'],
          tune_retention=m['tune_retention'],best=int(m['layer']==cfg['best'])) for m in cfg['screen']])
