"""One site's frozen-code and matched direct fits. Never pool sites."""
from pathlib import Path
import joblib
import numpy as np
import torch
from ..artifacts import atomic, digest, read_json, save_json
from ..sd12.worker import tie, rates, rerank, save_arrays
from . import data, generate, neural, scoring

WIDTHS = (1,2,4,8,16,32,64,128)
RANKS = (1,4,16,32)
REPS = ('RAW','RANDOM','TC','JOINT')


def grid(site,rep,lock):
    if rep=='history':
        if site=='13':
            yield 'forest',0
            yield 'mlp',128
        return
    if rep!='MATCHED':
        if rep in ('TC','JOINT'):
            yield 'native',0
        yield 'linear',0
        yield 'forest',0
        yield 'affine',0
        for k in RANKS if lock is None else [lock['ranks'][site][rep]]:
            if k not in RANKS:
                raise ValueError("Rank")
            yield 'bilinear',k
    for k in WIDTHS:
        yield 'mlp',k


def study(root,n,seed,site,pilot=False,lock=None):
    root = Path(root)
    site = str(site)
    if lock is not None and site not in lock['sites']:
        raise ValueError('Site outside shortlist')
    folder = root/'models'/str(seed)/site
    folder.mkdir(exist_ok=True,parents=True)
    score = 'SCREEN' if lock is None else 'VAL'
    roles = ['FIT','TUNE',score]
    rows = {k:{f:x[:n] for f,x in data.load(root,k,pilot,site).items()}
            for k in ['TRAIN','SELECT',*roles]}
    lists = {k:generate.load(root,seed,k) for k in ['TRAIN',*roles]}
    embedding = data.embedding(root)
    table = (embedding@neural.token_projection()[:,:32]).numpy()
    ids = lists[score][0]
    y = rows[score]['y'].numpy()
    keys = tie(rows[score]['doc'].numpy()*32+rows[score]['index'].numpy()%32)
    records = []

    def restored(uid):
        if not (folder/(uid+'.json')).exists():
            return False
        row = read_json(folder/(uid+'.json'))
        if (row['id']!=uid or row['seed']!=seed or row['site']!=site or row['n']!=n or
                digest(folder/(uid+'.npz'))!=row['sha'] or
                (uid!='confidence' and digest(folder/(uid+'.joblib'))!=row['diag']['sha']) or
                ('encoder_sha' in row['diag'] and
                 digest(folder/('encoder-'+row['rep']+'.pt'))!=row['diag']['encoder_sha'])):
            raise ValueError('Restored fit drift '+uid)
        records.append(row)
        return True

    def emit(uid,rep,kind,width,s,t,diag,ck,params):
        for a,k in ((s,score),(t,'TUNE')):
            if a.shape!=lists[k][0].shape or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
                raise ValueError('Bad candidate probabilities')
        pred,metrics = rerank(ids,y,s.argmax(axis=1))
        metrics.update(rates(s[:,0],ids[:,0]==y,keys,float(np.quantile(t[:,0],.5))))
        if ck is not None:
            path = folder/(uid+'.joblib')
            atomic(path,lambda p:joblib.dump(ck,p))
            diag['sha'] = digest(path)
        row = dict(id=uid,site=site,n=n,seed=seed,rep=rep,kind=kind,width=width,
                   params=params,diag=diag,sha=save_arrays(folder/(uid+'.npz'),s=s,pred=pred),**metrics)
        save_json(folder/(uid+'.json'),row)
        records.append(row)
        print(site,uid,row['agreement'],row['50']['precision'],diag.get('epoch'),diag.get('tune'),flush=True)

    if site=='13' and not restored('confidence'):
        emit('confidence','history','confidence',0,lists[score][1],lists['TUNE'][1],{},None,0)

    def fit(rep):
        configs = list(grid(site,rep,lock))
        if not configs:
            return
        parts = roles+(['TRAIN'] if rep=='MATCHED' else [])
        info = {}
        state = None
        if rep in ('RAW','MATCHED'):
            stats = neural.norm(rows['TRAIN']['h'])
            banks = {k:neural.standard(rows[k]['h'],stats) for k in parts}
        elif rep=='history':
            banks = {k:None for k in parts}
        else:
            path = folder/('encoder-'+rep+'.pt')
            state = neural.encoder(path,rep,seed,pilot,rows,embedding)
            banks = {k:neural.bank(rows[k],state) for k in parts}
            active = (banks['FIT']>0).float().mean(0)
            info = dict(encoder_sha=digest(path),encoder=state.get('training'),
                        mean_active=float(active.sum()),dead_fraction=float((active==0).float().mean()),
                        frequency=active.tolist())
        views = {k:scoring.inputs({f:rows[k][f] for f in ('history','b')},table,
                                  *lists[k],banks[k]) for k in parts}
        labels = {k:rows[k]['y'].numpy() for k in parts if k!=score}
        batches = None
        for kind,width in configs:
            uid = f'{rep}-{kind}'+(f'-{width}' if width else '')
            if restored(uid):
                continue
            if kind in ('linear','native'):
                s,t,diag,ck,p = neural.vocab(kind,state,rows,banks,embedding,lists,[score,'TUNE'],seed,pilot)
            elif kind=='forest':
                s,t,diag,ck = scoring._forest([views[k] for k in roles],
                                              [scoring.labels(views[k],labels[k]) for k in roles[:2]],seed,True)
                diag['nodes'] = sum(2*x-1 for x in diag['leaves'])
                p = None
            else:
                if batches is None:
                    batches = scoring.Batches(views,labels)
                s,t,diag,ck,p = scoring.train(batches,kind,width,seed,pilot,score)
            diag.update(info)
            emit(uid,rep,kind,width,s,t,diag,ck,p)
            del ck
    for rep in ('history',*REPS,'MATCHED'):
        fit(rep)
    save_json(folder/'base.json',records)
    return records
