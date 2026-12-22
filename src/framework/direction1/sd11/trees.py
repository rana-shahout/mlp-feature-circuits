"""Sparse SD1.1 forests. Lag 0 denotes t, b is a separate embedding group.

A view retains [positions,d] features and stores one integer lookup per
history slot. Numeric splits test <=, ID splits test equality or membership.
Candidate counts measure coordinates offered to the splitter (including
constant columns and evaluated frontier nodes). Used counts measure internal
nodes. Usage counts measure branches visited on supplied predictions.
"""
import ctypes as C
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


class _View(C.Structure):
    _fields_ = [(k,C.c_void_p) for k in ('features','b','idx','x')] + [
        (k,C.c_int) for k in ('d','L','ids','bd')]


@lru_cache(None)
def _lib():
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'trees.so'
        subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(path)],check=True)
        lib=C.CDLL(str(path))
    p,i=C.c_void_p,C.c_int
    lib.grow.argtypes=[p,p,i,i,i,C.c_uint,p,p,p,p,i,p,p]
    lib.rank5.argtypes=[p,i,i,i,p,p,p,p,p,p]
    return lib


def _numeric(x):
    a=np.ascontiguousarray(x,dtype=np.float32)
    if a.ndim!=2 or not 1<=len(a)<=10000000 or not 1<=a.shape[1]<=32768:
        raise ValueError('Invalid coordinate matrix')
    for k in range(0,len(a),4096):
        if not np.isfinite(a[k:k+4096]).all():
            raise ValueError('Nonfinite coordinate')
    return a


def design(values,index,tokens,b,arm,L):
    """values [positions,d], index [N] or [N,16], tokens [N,16], b [N,576].

    Histories supplied oldest first. The caller is responsible for checking
    original document boundaries before pooling. No lookups for excluded groups.
    """
    if arm not in ('Current','A','B','C','D','E','F') or not 1<=L<=16:
        raise ValueError('Unknown history arm')
    b=_numeric(b)
    n=len(b)
    slots=0 if arm=='E' else 1 if arm in ('Current','A') else L
    ids=L if arm in ('A','C','E','F') else 0
    z=np.empty((0,0),np.float32)
    idx=x=np.empty((n,0),np.int32)
    if slots:
        z=_numeric(values)
        pos=np.asarray(index)
        if pos.dtype.kind not in 'iu' or len(pos)!=n:
            raise ValueError('Invalid history indices')
        if pos.ndim==1:
            pos=pos.astype(np.int64)[:,None]-np.arange(slots)
        elif pos.ndim==2 and pos.shape[1]>=slots:
            pos=pos[:,::-1][:,:slots]
        else:
            raise ValueError('Incomplete index')
        if pos.min()<0 or pos.max()>=len(z):
            raise ValueError('Position outside activation bank')
        idx=np.ascontiguousarray(pos,np.int32)
    if ids:
        tok=np.asarray(tokens)
        if tok.ndim!=2 or tok.shape[1]<ids or len(tok)!=n or tok.dtype.kind not in 'iu':
            raise ValueError('Invalid tokens')
        tok=tok[:,::-1][:,:ids]
        if tok.min()<0 or tok.max()>=49152:
            raise ValueError('ID out of range')
        x=np.ascontiguousarray(tok,np.int32)
    label='H' if arm in ('D','F') else 'Z'
    groups=[f'{label}:{i}' for i in range(slots)] + ['b:0'] + [f'X:{i}' for i in range(ids)]
    arrays=z,b,idx,x
    layout=z.shape[1],slots,ids,b.shape[1]
    return dict(arrays=arrays,layout=layout,groups=groups,n=n)


def _raw(view):
    return _View(*(a.ctypes.data for a in view['arrays']),*view['layout'])


def _threads(count):
    return min(count,max(1,int(os.environ.get('SD11_THREADS',os.environ.get('SD1_THREADS','1')))))


def fit(view,y,kind,leaves,count,seed,quota=4,minleaf=1,all_ids=False,membership=False):
    """RF bootstraps rows. ET randomizes continuous cuts. CART uses best Gini.

    Each continuous group gets quota coordinates without replacement. Sample
    one categorical lag unless all_ids. Test all singleton categories. Optional
    membership additionally searches ordered splits by within-category
    prevalence of the node's modal class. Unseen categories go right.
    """
    n=view['n']
    y=np.asarray(y)
    if y.shape!=(n,) or y.dtype.kind not in 'iu' or y.min()<0 or y.max()>=49152:
        raise ValueError('Expected greedy class per example')
    y=np.ascontiguousarray(y,np.int32)
    family=('CART','RF','ET').index(kind)
    if (not 1<=count<=leaves<=262144 or leaves%count or
            (kind=='CART' and count!=1) or not 1<=quota<=4096 or not 1<=minleaf<=n):
        raise ValueError('Invalid tree settings')
    cfg=np.array([quota,minleaf,all_ids,membership],np.int32)
    cap=leaves//count
    raw=_raw(view)
    lib=_lib()
    proposed=np.zeros((count,len(view['groups'])),np.int64)
    def build(i):
        nodes=np.zeros((2*cap-1,6),np.int32)
        cuts=np.zeros(len(nodes),np.float64)
        hist=np.empty((n,2),np.int32)
        # Each row can belong to the smaller side at most floor(log2 n) times.
        members=np.empty(n*n.bit_length() if membership else 1,np.int32)
        ident=int(np.random.SeedSequence([int(seed),i]).generate_state(1)[0])
        size=lib.grow(C.byref(raw),y.ctypes.data,n,family,cap,ident,nodes.ctypes.data,
                      cuts.ctypes.data,hist.ctypes.data,members.ctypes.data,len(members),
                      cfg.ctypes.data,proposed[i].ctypes.data)
        if size<1:
            raise RuntimeError('Tree construction failed')
        nodes=nodes[:size].copy()
        leaf=nodes[:,0]<0
        return (nodes,cuts[:size].copy(),hist[:nodes[leaf,3].max()].copy(),
                members[:nodes[~leaf,3].max(initial=0)].copy())
    with ThreadPoolExecutor(_threads(count)) as pool:
        forest=list(pool.map(build,range(count)))
    return dict(kind=kind,leaves=int(leaves),seed=int(seed),groups=view['groups'],layout=view['layout'],
                proposed=dict(zip(view['groups'],proposed.sum(0).tolist())),forest=forest,
                quota=quota,minleaf=minleaf,all_ids=all_ids,membership=membership)


def _check(model,view):
    if model['layout']!=view['layout'] or model['groups']!=view['groups']:
        raise ValueError('Wrong history layout')


def _rank(model,view):
    _check(model,view)
    raw=_raw(view)
    forest=model['forest']
    pointers=[np.asarray([a.ctypes.data for a in arrays],dtype=np.uintp) for arrays in zip(*forest)]
    n=view['n']
    out=np.empty((n,5),np.int32)
    lib=_lib()
    def chunk(start):
        used=np.zeros(len(view['groups']),np.int64)
        if lib.rank5(C.byref(raw),start,min(n-start,2048),len(forest),
                     *(p.ctypes.data for p in pointers),out[start:].ctypes.data,used.ctypes.data):
            raise RuntimeError('Sparse prediction failed')
        return used
    with ThreadPoolExecutor(_threads(n)) as pool:
        hits=sum(pool.map(chunk,range(0,n,2048)))
    return out,dict(zip(view['groups'],hits.tolist()))


def predict(model,view,return_usage=False):
    result=_rank(model,view)
    return result if return_usage else result[0]


def usage(model,view):
    return _rank(model,view)[1]


def _feature(model,j):
    d,L,ids,bd=model['layout']
    if j<L*d:
        return model['groups'][j//d],j%d
    if j<L*d+bd:
        return 'b:0',j-L*d
    return model['groups'][L+1+j-L*d-bd],0


def stats(model):
    nodes=[tree[0] for tree in model['forest']]
    used=dict.fromkeys(model['groups'],0)
    for a in nodes:
        for j in a[:,0]:
            if j>=0:
                used[_feature(model,int(j))[0]]+=1
    leaves=sum((len(a)+1)//2 for a in nodes)
    return dict(nodes=sum(map(len,nodes)),leaves=leaves,depth=max(int(a[:,4].max()) for a in nodes),
                leaf_samples_mean=sum(int(a[0,5]) for a in nodes)/leaves,
                used=used,proposed=model['proposed'])


def trace(model,view,i,component=0):
    """One component path. Categorical thresholds denote equality, never numeric order."""
    _check(model,view)
    nodes,cuts,hist,members=model['forest'][component]
    z,b,idx,x=view['arrays']
    node=0
    path=[]
    while nodes[node,0]>=0:
        j,child,start,end=map(int,nodes[node,:4])
        key,k=_feature(model,j)
        g,lag=key.split(':')
        lag=int(lag)
        threshold=float(cuts[node])
        op='<='
        if g=='X':
            value=int(x[i,lag])
            op='in' if threshold<0 else '=='
            threshold=members[start:end].tolist() if op=='in' else int(threshold)
            left=value in threshold if op=='in' else value==threshold
        else:
            value=float(b[i,k] if g=='b' else z[idx[i,lag],k])
            left=value<=threshold
        path.append(dict(node=node,group=g,lag=lag,feature=k,value=value,op=op,
                         threshold=threshold,branch='left' if left else 'right'))
        node=child+int(not left)
    return path
