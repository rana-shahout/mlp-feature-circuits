"""Single immutable K=10 forest cache per seed across sites. TRAIN predictions are cross-fitted."""
from pathlib import Path

import numpy as np
import torch

from ..artifacts import digest, read_json, save_json
from ..sd13.generate import generate
from ..sd13.worker import save_arrays
from . import data

KEYS = ("history","doc","b")


def folds(doc,seed):
    unique,back = np.unique(np.asarray(doc),return_inverse=True)
    if len(unique)<2:
        raise ValueError("Need distinct training documents")
    return (np.random.default_rng(seed).permutation(len(unique))%2)[back]


def oof(train,seed,pilot=False):
    fold = folds(train["doc"],seed)
    arrays = None
    for f in (0,1):
        fit = {k:v[fold!=f] for k,v in train.items()}
        query = {k:train[k][fold==f] for k in KEYS}
        values = generate(fit,query,seed,pilot)["forest"]
        if arrays is None:
            arrays = tuple(np.empty((len(fold),*v.shape[1:]),dtype=v.dtype) for v in values)
        for a,v in zip(arrays,values):
            a[fold==f] = v
    return arrays,fold


def prepare(root,n,seed,pilot=False,final=False):
    root = Path(root)
    folder = root/"lists"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"manifest.json"
    roles = ("FIT","TUNE","VAL" if final else "SCREEN")
    if pilot and final:
        raise ValueError("Pilot cannot open VAL")
    captures = {k:digest(data._paths(root,k,pilot)[1]) for k in ("TRAIN",*roles)}
    spec = dict(n=n,seed=seed,pilot=pilot,final=final,captures=captures)
    if path.is_file():
        if read_json(path)["spec"]!=spec:
            raise ValueError("List provenance drift")
        for role in captures:
            load(root,seed,role)
        return digest(path)
    def inputs(k):
        rows = data.load(root,k,pilot)
        return {a:rows[a][:n] for a in (*KEYS,"y") if k=="TRAIN" or a!="y"}
    train = inputs("TRAIN")
    parts = [inputs(k) for k in roles]
    if len(train["doc"])!=n or len(parts[0]["doc"])!=n:
        raise ValueError("Wrong training budget")
    query = {k:torch.cat([p[k] for p in parts]) for k in KEYS}
    values = generate(train,query,seed,pilot)["forest"]
    banks,fold = oof(train,seed,pilot)
    files = {}
    def write(role,items,**extra):
        ids,scores,support = items
        files[role] = save_arrays(folder/(role+".npz"),ids=ids,scores=scores,support=support,**extra)
    write("TRAIN",banks,fold=fold)
    start = 0
    for role,p in zip(roles,parts):
        stop = start+len(p["doc"])
        write(role,[v[start:stop] for v in values])
        start = stop
    save_json(path,dict(files=files,spec=spec))
    return digest(path)


def load(root,seed,role):
    folder = Path(root)/"lists"/str(seed)
    meta = read_json(folder/"manifest.json")
    path = folder/(role+".npz")
    spec = meta["spec"]
    if (spec["seed"]!=seed or role not in meta["files"] or digest(path)!=meta["files"][role]
            or digest(data._paths(Path(root),role,spec["pilot"])[1])!=spec["captures"][role]):
        raise ValueError("Proposal drift")
    with np.load(path) as packet:
        ids,scores,support = (packet[k] for k in ("ids","scores","support"))
        if role=="TRAIN":
            docs = data.load(root,role,spec["pilot"])["doc"][:spec["n"]]
            if not np.array_equal(packet["fold"],folds(docs,seed)):
                raise ValueError("Changed folds")
    size = min(spec["n"],(data.PILOT if spec["pilot"] else data.SIZES)[role])
    if (ids.shape!=(size,10) or scores.shape!=ids.shape or support.shape!=(size,)
            or ids.min()<0 or ids.max()>=49152 or not np.isfinite(scores).all()
            or not np.isfinite(support).all() or (np.diff(np.sort(ids,axis=1),axis=1)==0).any()):
        raise ValueError("Malformed proposals")
    return ids,scores,support
