"""Historical T2 deployment. Only frozen [N,27] binary inputs and [N] task labels."""
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
import torch
from torch.nn.functional import linear

from ..artifacts import digest, read_json
from ..paired import worker as p
from ..paired.analysis import aggregate, LINEAR
from ..minimal_teachers.learn import restore
from ..minimal_teachers.data import require

PARENT = '20261218t135123z-d3cebbde-916f-4fb0-8a66-dda882cbffe3'
PRIMARY = {('RAW',27,0):[24,28,44,47], ('TC',23,17):[3],
           ('TC',23,0):[8], ('JOINT',34,26):[10]}


@lru_cache(None)
def parent():
    root = Path(os.environ['MLP_RUNS'])/'direction1/paired-readouts'/PARENT
    p.validate(root)
    require(digest(root/'ledger.json')=='7582dea01fe73bc8e09781e33d4b54ad5a3a89d517b109fb83392828b5f9cb1b'
            and digest(root/'records.json')=='62668dcea6e4ce9380bb1cb29870fddc64a061106b8222c32478a079ed70f30d',
            'Phase 4 evidence drift')
    ledger = read_json(root/'ledger.json')
    meta = p._source()
    for role in (*p.READOUT,'STUDENT_VAL'):
        require(ledger['splits'][role]==meta['data']['splits']['majority'][role], 'Split drift')
    return root, ledger, read_json(root/'records.json')


def accounting(d,k,width,features=None,normalize=False):
    """Float32 learned parameters plus explicit normalization and cutoff scalars."""
    n = features or d or 27
    a,b = 27*d,(n+2)*width
    biases = d+width+2
    params = a+b+biases
    extra = int(bool(d))+int(bool(k))+2*n*int(normalize)
    return dict(d=d,k=k,width=width,encoder_macs=a,readout_macs=b,macs=a+b,
                params=params,bytes=4*(params+extra),bias_adds=biases,
                relus=width+(0 if k else d),thresholds=d if k else 0,
                norm_subtractions=27*bool(d)+n*normalize,norm_multiplies=n*normalize)


def costs():
    """Every qualifying historical common setting, including oracle tree statistics."""
    rows = parent()[2]
    out = []
    for i in range(0,len(rows),5):
        c = aggregate(rows[i:i+5])
        for point in c['points'].values():
            if point['passes']<4:
                continue
            for r,v in zip(c['rows'],point['results']):
                d = r['width'] if r['macs'] else 0
                a = accounting(d,r['k'],v.get('width',0),r['width'],point['f']=='mlp')
                if point['f']!='mlp':
                    native = point['s']=='native'
                    affine = point['f']=='linear'
                    fresh = affine and not native
                    params = v.get('params',0)
                    a.update(params=d*28+params,macs=d*27+v.get('macs',0),
                             readout_macs=v.get('macs',0),bias_adds=d+2*native+fresh,
                             norm_subtractions=27*bool(d)+r['width']*fresh,
                             norm_multiplies=0,norm_divisions=r['width']*fresh,
                             bytes=(a['bytes']-8+4*params if native else
                                    a['bytes']-8+8*(params+2*r['width']+1) if fresh else
                                    Path(v['checkpoint']).stat().st_size))
                out.append(dict(**a,method=r['method'],feature_dim=r['width'],seed=r['seed'],
                                linear_status=c['linear_status'],family=point['f'],setting=point['s'],
                                accuracy=v['accuracy'],l0=r['l0'],nodes=v.get('nodes'),
                                path_comparisons=v.get('comparisons'),oracle_adds=0 if d else r['additions'],
                                oracle_comparisons=0 if d else r['comparisons']))
    return out


def routes(rows,r,z,y):
    scores = dict.fromkeys(LINEAR)
    valid = []
    for v in rows:
        name = v['family']
        if name not in LINEAR:
            continue
        if name=='native':
            pred = p.native(r,z).argmax(1)
        else:
            w = np.asarray(v['weights'])
            pred = ((z-v['center'])/v['scale']) @ w[:-1]+w[-1] > v['threshold']
        acc = float(np.mean(pred==y))
        require(acc==v['accuracy'],'Linear replay drift')
        scores[name] = acc
        valid.append(False if acc>=.99 and v['converged'] else True if v['converged'] else None)
    require(len(valid)==2+int(r['method']!='RAW'),'Route count')
    scores['linear_miss'] = False if False in valid else True if all(valid) else None
    return scores


def encoder(record,device):
    if record['method']=='RAW':
        return lambda x:x
    e = record['encoder']
    s = torch.load(e['checkpoint'],map_location=device,weights_only=True)['state']
    w,b = (s['encoder.affine.'+name] for name in ('weight','bias'))
    cutoff = e['threshold']
    def encode(x):
        z = linear(x-.5,w,b)
        return torch.threshold(z,cutoff,0.) if record['k'] else z.relu()
    return encode


def head(v,device):
    mu,gain = (torch.tensor(v['normalization'][k],device=device) for k in ('mean','gain'))
    a,b,c,e = [torch.tensor(t,device=device) for t in v['weights']]
    return lambda z:linear(linear((z-mu)*gain,a,b).relu(),c,e)


def histories(device,pilot=False):
    root,ledger,records = parent()
    keys,groups = p.source()
    require(ledger['keys']==list(map(list,keys)),'Order')
    x,y = p.final()
    teachers = p._source()['cohorts'][p.TASK]['selected']['models']
    for j,seed in enumerate(p.CFG['seeds'][:1 if pilot else 5]):
        t = teachers[j]
        require(t['architecture']==[27,43,2],'Teacher')
        net = restore(t)
        ref = net(torch.from_numpy(x))
        row = dict(model='Teacher',seed=seed,readout_seed=t['identity']['seed'],
                   epochs=t["epochs"],sha256=t["sha256"],accuracy=float(np.mean(ref.argmax(1).numpy()==y)),
                   l0=None,linear_miss=None,native=None,ridge=None,logistic=None,
                   **accounting(0,0,43))
        a,b = net.to(device).layers
        yield row,None,lambda x,a=a,b=b:linear(linear(x,a.weight,a.bias).relu(),b.weight,b.bias),None,ref
        for key,widths in PRIMARY.items():
            i = keys.index(key)
            r = groups[key][j]
            data,h = p.materialize(r,True)
            z = data['STUDENT_VAL'][0]
            record = records[5*i+j]
            def checked(stage):
                name = f'{i}/{stage}-{j}.json'
                require(digest(root/name)==ledger['files'][name][1],'Checkpoint')
                a = read_json(root/name)
                require(a['key']==list(key) and a['encoder_seed']==seed and
                        a['seed']==p.CFG['readout'][j] and h==a['hashes']==record['hashes'],'Pair')
                return a['results']
            lin = routes(checked('assess'),r,z,y)
            train = checked('train')
            _,norm = p.mlp._normalize(data,'cpu')
            for w in widths:
                v, = [a for a in train if a['width']==w]
                require(v['normalization']==norm,'Normalization drift')
                ref = head(v,'cpu')(torch.from_numpy(z))
                require(abs(float(np.mean(ref.argmax(1).numpy()==y))-v['accuracy'])<1e-7,'MLP drift')
                m,d,k = key
                raw = m=='RAW'
                model = f'RAW{w}' if raw else f'{m}{d}'+(f'K{k}' if k else 'Dense')
                row = dict(model=model,seed=seed,readout_seed=v['seed'],accuracy=v['accuracy'],
                           sha256=ledger['files'][f'{i}/train-{j}.json'][1],encoder_sha=record['encoder'],
                           steps=v["steps"],epochs=v["epochs"],l0=None if raw else float((z!=0).sum(1).mean()),
                           **lin,**accounting(0 if raw else d,k,w,normalize=True))
                yield row,None if raw else encoder(r,device),head(v,device),None if raw else torch.from_numpy(z),ref
