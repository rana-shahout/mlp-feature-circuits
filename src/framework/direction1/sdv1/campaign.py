"""One-way SDV1 stage boundaries and offline replay."""
from pathlib import Path
import os
import sys
import time

import numpy as np

from . import data, evaluate, fit, prompts
from .data import check, plan, read, save, sha


def seal(raw,stage,names):
    save(raw/(stage+'-seal.json'),{name:sha(raw/name) for name in names})


def verify(raw,stage):
    for name,digest in read(raw/(stage+'-seal.json')).items():
        check(sha(raw/name)==digest,'Changed '+name)


def replay(raw,bundle,full=True):
    from . import balanced
    for st in ['prepare','smoke','development','fit','balance','held','measure']:
        verify(raw,st)
    # Independent replay derives calibration and evaluation scores directly from
    # the frozen checkpoints. Never change the tuning lock or any cutoff.
    if full:
        for role in ('fit','tune','smoke'):
            folder=raw/'traces'/role
            for name,digest in read(folder/'manifest.json')['files'].items():
                check(sha(folder/name)==digest,'Changed historical shard')
        for role in ['cal','eval']:
            d=data.load(raw,role)
            inputs={k:d[k] for k in data.FIELDS if k not in ('doc','round')}
            with np.load(raw/(role+'.npz')) as f:
                for i,(meta,values) in enumerate(balanced.predict(raw,inputs)):
                    np.testing.assert_allclose(values,f['p'+str(i)],atol=2e-6,rtol=2e-6)
            del inputs,d
    from . import report
    bundle.mkdir(exist_ok=True,parents=True)
    evaluate.summarize(raw,bundle)
    report.render(bundle)
    rows=read(raw/'balanced.json')['records']
    tune=[]
    for rec in rows:
        base=rec['original']
        alt=rec['alternative']
        if alt is None:
            continue
        tune.append(dict(rep=base['rep'],family=base['family'],size=base['size'],seed=base['seed'],
                         original_bce=base['tune_bce'],alternative_bce=alt['tune_bce'],
                         original_filtered=base['tune_filtered'],alternative_filtered=alt['tune_filtered'],
                         choice=rec['choice']))
    evaluate.table(bundle/'development.csv',tune)
    with (bundle/'SUMMARY.md').open('a') as f:
        f.write("\n## FIT and TUNE development round 1\n\n")
        f.write("Early overfitting of the all-layer inputs motivated one matched activation-group "
                "rescaling option for every retained activation logistic and MLP head. "
                "The original layer choice stayed fixed. Shared-only scaling is the identity and "
                "CART uses the original coordinates. Selection used lower TUNE loss within each "
                "setting and seed, preferring converged logistic fits. "
                "See [paired development outcomes](development.csv).\n")



def main(raw,stage):
    from datetime import datetime, timezone
    meta=read(raw/'manifest.json')
    check(sha(raw/'config.yaml')==meta['config_sha256'],'Config')
    cfg=plan(raw)
    print(datetime.now(timezone.utc),stage,meta['git_commit'],flush=True)
    if stage=='prepare':
        prompts.prepare(raw,cfg['counts'])
        seal(raw,stage,['prompts.npz','prompts.json'])
        return
    verify(raw,'prepare')
    if stage in ('balance','held','measure'):
        check(sha(raw/'round1.yaml')==meta['round1_sha256'],'Round plan')
    if stage in ('held','measure'):
        verify(raw,'balance')
        check(read(raw/'selection.json')['balanced']==sha(raw/'balanced.json'),'Round selection')
    if stage in ('smoke','development','held'):
        import torch
        if stage=='held':
            verify(raw,'fit')
            check(read(raw/'selection.json')['lock']==sha(raw/'lock.json'),'Unapproved selection')
        print('GPU',torch.cuda.get_device_name(),torch.cuda.get_device_capability(),flush=True)
        assert torch.ones(1,device='cuda').item()==1.
        roles={'smoke':['smoke'],'development':['fit','tune'],'held':['cal','eval']}[stage]
        start=time.monotonic()
        data.capture(raw,roles)
        print('Capture seconds, max allocated, reserved',time.monotonic()-start,
              torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),flush=True)
        seal(raw,stage,[f'traces/{role}/manifest.json' for role in roles])
        if stage=='smoke':
            path=raw/'smoke'
            path.mkdir(exist_ok=True)
            fit.run(path,smoke=True)
            for role in ['cal','eval']:
                evaluate.score_stage(path,role)
            evaluate.summarize(path,path)
            print('Smoke',read(path/'rounds.json'),flush=True)
    elif stage=='fit':
        verify(raw,'development')
        fit.run(raw)
        seal(raw,stage,['lock.json'])
    elif stage=='balance':
        from . import balanced
        verify(raw,'development')
        verify(raw,'fit')
        check(not (raw/'traces'/'held').exists() and not (raw/'traces'/'eval').exists()
              and not (raw/'traces'/'cal').exists(), 'Closed development')
        balanced.run(raw)
        balanced.verify(raw)
        seal(raw,stage,['balanced.json','round1.yaml'])
    elif stage=='measure':
        verify(raw,'held')
        verify(raw,'fit')
        check(read(raw/'selection.json')['lock']==sha(raw/'lock.json'),'Changed analysis')
        for role in ['cal','eval']:
            evaluate.score_stage(raw,role)
        seal(raw,stage,['cal.json','cal.npz','eval.json','eval.npz','selection.json'])
        replay(raw,Path(meta['bundle']),full=False)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
