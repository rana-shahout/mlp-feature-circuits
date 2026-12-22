"""Train on suffixes ending at the already emitted ID. Numeric ordering never defines a split."""
import numpy as np


def ids(rows,n=None):
    return np.column_stack((rows["history"][:n].numpy(),rows["b"][:n].numpy())).astype(np.uint16)


def table(keys,y,queries):
    """Collapse seen strings to categories, count target IDs and return ranked sparse votes."""
    def encode(x):
        return np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize*x.shape[1]))).flatten()
    cats,index,counts=np.unique(encode(keys),return_inverse=True,return_counts=True)
    pair,freq=np.unique(index.reshape(-1)*49152+y,return_counts=True)
    group=pair//49152
    token=pair%49152
    order=np.lexsort((token,-freq,group))
    offsets=np.cumsum(np.bincount(group))
    lengths=np.diff(offsets,prepend=0)
    ranks=np.arange(len(group))-np.repeat(offsets-lengths,lengths)
    keep=ranks<5
    top=np.full((len(cats),5),-1,np.int32)
    top[group[keep],ranks[keep]]=token[order[keep]]
    # Zero-count ties break toward the smallest remaining ID.
    for i in range(5):
        valid=(top!=i).all(1)&(top[:,-1]<0)
        top[np.flatnonzero(valid),(top[valid]>=0).sum(1)]=i
    q=encode(queries)
    j=np.searchsorted(cats,q).clip(max=len(cats)-1)
    return np.where(cats[j]==q,counts[j],0),top[j]


def counts(train,fit,tune,score,n,support,limit=17,locked=None):
    """Apply one support threshold throughout the backoff chain for each tuned order."""
    x=np.concatenate([ids(train,n),ids(fit,n)])
    y=np.concatenate([r["y"][:n].numpy() for r in (train,fit)]).astype(np.int64)
    q=np.concatenate([ids(tune),ids(score)])
    t=tune["y"].numpy()
    base=np.argsort(-np.bincount(y,minlength=49152),kind="stable")[:5]
    last=np.broadcast_to(base,(len(support),len(q),5)).copy().astype(np.int32)
    for k in range(limit+1):
        if k:
            freq,rank=table(x[:,-k:],y,q[:,-k:])
            for a,threshold in enumerate(support):
                mask=freq>=threshold
                last[a,mask]=rank[mask]
        acc=(last[:,:len(t),0]==t).mean(1)
        best=int(acc.argmax()) if locked is None else support.index(locked[f"suffix-{k}"])
        yield k,support[best],acc.tolist(),last[best,len(t):].copy()
