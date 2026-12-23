"""Fixed operating points and paired whole-document inference for VR1."""
from itertools import product

import numpy as np

REPS = ('RAW', 'RANDOM', 'TC', 'JOINT')
PAIRS = (('TC','RAW'), ('JOINT','RAW'), ('TC','JOINT'), ('TC','RANDOM'), ('JOINT','RANDOM'))


def grid():
    for task in 'VABX':
        v = task == 'V'
        for rep in REPS + (('SHARED','MATCHED') if v else ()):
            if rep != 'MATCHED':
                yield task, rep, 'logistic', 0
                for cap in (8,32,128):
                    yield task, rep, 'cart', cap
            for w in ((16,32,64,128) if v else (4,16,64)):
                yield task, rep, 'mlp', w
        if v:
            yield task, 'SHARED', 'confidence', 0
            for rep in ('TC','JOINT'):
                yield task, rep, 'native', 0
        else:
            yield task, 'LAST', 'lookup', 0


def cutoff(scores, labels):
    positive = np.sort(scores[labels.astype(bool)])
    if not len(positive):
        raise ValueError("No tune positives")
    return float(positive[len(positive)//10])


def operating(y, mask, tag):
    return {'precision'+tag: y[mask].mean() if mask.any() else np.nan,
            'forward'+tag: mask.mean(), 'recall'+tag: mask[y].mean(),
            'filtered'+tag: 100*((~mask)&(~y)).mean(), 'lost'+tag: 100*((~mask)&y).mean()}


def assess(scores, y, tie, cells, threshold):
    y = y.astype(bool)
    if threshold is not None:
        order = np.lexsort((tie,-scores))
        passed = np.zeros(len(y), bool)
        passed[order[:len(y)//2]] = True
        return {**operating(y,passed,'50'), **operating(y,scores>=threshold,'90'),
                'brier':np.mean((scores-y)**2), 'prevalence':y.mean()}
    correct = (scores>=.5)==y
    per_cell = [correct[cells==i].mean() if (cells==i).any() else np.nan for i in range(4)]
    return dict(accuracy=correct.mean(), balanced=np.mean(per_cell), prevalence=y.mean(),
                **{'cell'+str(i):v for i,v in enumerate(per_cell)})


def support(seed, split, arrays):
    for a,b in product(range(2), repeat=2):
        mask = (arrays['A']==a)&(arrays['B']==b)
        yield dict(seed=seed,split=split,a=a,b=b,count=int(mask.sum()),
                   docs=len(np.unique(arrays['doc'][mask])))


def resample(records):
    """One shared bootstrap matrix for all models, tasks and seeds."""
    from ..sd12.aggregate import ranked_precision
    first = records[0][0]
    ids, doc = np.unique(first['doc'],return_inverse=True)
    rng = np.random.default_rng(716249)
    weights = rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=1000).astype(np.int32)

    def counts(mask):
        return weights @ np.bincount(doc,weights=mask,minlength=len(ids))

    n = counts(None)
    take = (n//2).astype(np.int32)
    results = {}
    for arrays,rows in records:
        for field in ('doc','row','A','B','X','tie'):
            np.testing.assert_array_equal(arrays[field],first[field])
        cells = arrays['A']*2+arrays['B']
        den = [counts(cells==i) for i in range(4)]
        for row in rows:
            task,rep,family,size = (row[k] for k in ('task','rep','family','size'))
            if (family,size) not in [('cart',32),('mlp',16)]:
                continue
            y = arrays[task].astype(bool)
            scores = arrays[row['key']]
            if task=='V':
                order = np.lexsort((arrays['tie'],-scores))
                passed = scores>=row['threshold']
                stats = dict(precision50=ranked_precision(weights,doc[order],y[order],take),
                             filtered90=100*counts(~passed & ~y)/n,
                             recall90=counts(passed & y)/counts(y))
            else:
                ok = (scores>=.5)==y
                stats = dict(balanced=np.mean([counts(ok & (cells==i))/den[i] for i in range(4)],axis=0))
            for metric,draws in stats.items():
                group = results.setdefault((task,family,size,metric),{})
                group.setdefault(rep,[]).append(np.r_[row[metric],draws])
    for (task,family,size,metric),group in results.items():
        pairs = PAIRS + ((('TC','MATCHED'),('JOINT','MATCHED')) if task=='V' and family=='mlp' else ())
        for left,right in pairs:
            diff = np.array(group[left])-np.array(group[right])
            mean = diff.mean(0)
            low,high = np.quantile(mean[1:],[.025,.975])
            yield dict(task=task,family=family,size=size,left=left,right=right,metric=metric,
                       mean=mean[0],sd=diff[:,0].std(ddof=1) if len(diff)>1 else None,
                       low=low,high=high)
