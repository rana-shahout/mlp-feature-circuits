"""FIT-only single-coordinate probes for the known Boolean gates."""

import numpy as np

from .data import oracle


def gates(x):
    a,b,_ = oracle(x.astype(np.uint8,copy=False))
    return np.concatenate((a,b),1)


def fit(x, labels):
    """Optimize balanced accuracy over distinct splits and both polarities."""
    n,q = labels.shape
    positives = labels.sum(0)
    negatives = n-positives
    if min(positives.min(),negatives.min())==0:
        raise ValueError("Degenerate gate class balance")
    best = [.5]*q
    probes = [dict(feature=0,threshold=float(x[:,0].max()),greater=True,fit=.5) for _ in range(q)]
    for feature, values in enumerate(x.T):
        order = np.argsort(values,kind="stable")
        values = values[order]
        boundaries = np.flatnonzero(values[1:]!=values[:-1])
        if not len(boundaries):
            continue
        p = np.cumsum(labels[order],axis=0,dtype=np.int32)[boundaries]
        neg = boundaries[:,None]+1-p
        greater = .5*((positives-p)/positives+neg/negatives)
        candidates = np.maximum(greater,1-greater)
        for gate, i in enumerate(candidates.argmax(0)):
            value = float(candidates[i,gate])
            if value>best[gate]:
                left = boundaries[i]
                best[gate] = value
                probes[gate] = dict(feature=feature,threshold=(float(values[left])+float(values[left+1]))/2,
                                    greater=bool(greater[i,gate]>=.5),fit=value)
    return probes


def score(x, labels, probes, tree=None):
    rows = []
    path = tree.decision_path(x).tocsc() if tree is not None else None
    for gate, probe in enumerate(probes):
        j = probe["feature"]
        predicted = x[:,j]>probe["threshold"]
        if not probe["greater"]:
            predicted = ~predicted
        pos = labels[:,gate].astype(bool)
        result = dict(gate=f"a{gate+1}" if gate<9 else f"b{gate-8}",**probe,
                      balanced_accuracy=float(.5*(predicted[pos].mean()+(~predicted[~pos]).mean())))
        if tree is not None:
            nodes = np.flatnonzero(tree.tree_.feature==j)
            used = np.asarray(path[:,nodes].sum(1)).reshape(-1)>0
            result.update(queried=bool(len(nodes)),path_fraction=float(used.mean()))
        rows.append(result)
    return rows
