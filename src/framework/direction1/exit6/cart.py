"""Single-threaded exact CART. No dense leaf-by-vocabulary storage."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch


@lru_cache(None)
def _grow():
    with tempfile.TemporaryDirectory() as folder:
        library = str(Path(folder)/"cart.so")
        subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                        "-shared", str(Path(__file__).with_suffix(".cpp")), "-o", library],
                       check=True)
        fn = ctypes.CDLL(library).grow
    i, p = ctypes.c_int, ctypes.c_void_p
    fn.argtypes = [p,p,i,i,i,p,i,i,p,p]
    fn.restype = i
    return fn


def trees(x, y, caps, mode):
    if mode not in ("depth", "leaves"):
        raise ValueError(mode)
    if not len(caps):
        return
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.asarray(y)
    if (x.ndim != 2 or not min(x.shape) or not np.isfinite(x).all() or
            y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=2**31):
        raise ValueError("Invalid CART inputs")
    caps = np.array(sorted(caps), dtype=np.int32)
    if caps.ndim!=1 or caps.min()<1:
        raise ValueError("Invalid CART budgets")
    # Compact in sorted order to preserve smallest-token majority ties.
    labels, ids = np.unique(y,return_inverse=True)
    ids = np.ascontiguousarray(ids,dtype=np.int32)
    n,d = x.shape
    thresholds = np.empty((len(caps),2*n),np.float32)
    rows = np.full((*thresholds.shape,5),-1,np.int32)
    status = _grow()(x.ctypes.data,ids.ctypes.data,n,d,len(labels),caps.ctypes.data,
                     len(caps),int(mode=="depth"),rows.ctypes.data,thresholds.ctypes.data)
    if status:
        raise RuntimeError(f"CART failed ({status})")
    for cap,record,threshold in zip(caps,rows,thresholds,strict=True):
        m = int((record[:,4]>=0).sum())
        col,left,right,token,depth = record[:m].T
        values = (col, threshold[:m],left,right,labels[token].astype(np.int32))
        yield int(cap),dict(branches=[torch.from_numpy(v.copy()) for v in values],
                            depth=int(depth.max()))
