"""TRAIN-only full-vocabulary generators, one top-50 list per endpoint.

Inputs use SD1.1 history (oldest first) and known b. The suffix model uses the
longest seen order through five including b. The forest uses two preceding
IDs and the frozen input embedding of b. Support denotes the number of
matching TRAIN positions or the mean bootstrap leaf occupancy. Scores are
untruncated empirical probabilities. Ties on positive mass use ascending ID.
Complete short lists with distinct TRAIN unigram ranks at zero local mass.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ..sd11 import trees
from ..sd11.data import embedding

V = 49152
K = 50


def _keys(rows):
    x = np.asarray(rows["history"])
    b = np.asarray(rows["b"])
    if (x.ndim != 2 or x.shape[1] < 4 or b.shape != (len(x),)
            or not len(x) or any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= V
                                  for a in (x, b))):
        raise ValueError("Invalid token histories")
    return np.column_stack([x[:, -4:], b]).astype(np.int32)


def _arrays(n):
    return (np.full((n, K), -1, np.int32), np.zeros((n, K), np.float32),
            np.zeros(n, np.float32))


def _prior(y):
    counts = np.bincount(y, minlength=V)
    return np.argsort(-counts, kind="stable").astype(np.int32), counts


def suffix(x, y, q):
    """Keys are [N,5] including b. Search descending orders for unseen targets."""
    y = np.asarray(y, np.int64)
    prior, counts = _prior(y)
    out, prob, support = _arrays(len(q))
    unresolved = np.arange(len(q))
    for k in range(5, 0, -1):
        if not len(unresolved):
            break

        def code(a):
            return np.ascontiguousarray(a[:, -k:], np.int32).view(np.dtype((np.void, 4*k))).ravel()

        keys, inverse, total = np.unique(code(x), return_inverse=True, return_counts=True)
        query = code(q[unresolved])
        pos = np.searchsorted(keys, query).clip(max=len(keys)-1)
        known = keys[pos] == query
        if not known.any():
            continue

        pairs, freq = np.unique(inverse.reshape(-1)*V + y, return_counts=True)
        group, ids = divmod(pairs, V)
        order = np.lexsort((ids, -freq, group))
        starts = np.cumsum(np.bincount(group)) - np.bincount(group)
        idx, match = unresolved[known], pos[known]
        support[idx] = total[match]
        for j in range(K):
            offsets = starts[match] + j
            valid = offsets < len(group)
            valid[valid] &= group[offsets[valid]] == match[valid]
            if not valid.any():
                break
            idx, match = idx[valid], match[valid]
            p = order[offsets[valid]]
            out[idx, j] = ids[p]
            prob[idx, j] = freq[p] / total[match]
        unresolved = unresolved[~known]

    out[unresolved] = prior[:K]
    prob[unresolved] = counts[prior[:K]] / len(y)
    support[unresolved] = len(y)
    _lib().complete(len(q), out.ctypes.data, prior.ctypes.data)
    return out, prob, support


# Reuse SD1.1 traversal and forest layout without changing historical code.
_CPP = r"""
extern "C" void complete(int n,int *ids,const int *prior) {
    for(int i=0;i<n;++i,ids+=50){
        int j=0;
        while(j<50 && ids[j]>=0) ++j;
        int positives=j;
        for(int k=0;j<50;++k){
            if(std::find(ids,ids+positives,prior[k])==ids+positives)
                ids[j++]=prior[k];
        }
    }
}

extern "C" void predict50(const View *v,int n,int nt,const int **nodes,
                         const double **cuts,const int **hist,const int **members,
                         int *out,float *prob,float *support){
    std::vector<double> s(V);
    std::vector<int> active;
    for(int i=0;i<n;++i){
        for(int t=0;t<nt;++t){
            int id=0;
            auto p=nodes[t];
            while(p[0]>=0){
                id=p[1]+!v->goes_left(i,p[0],cuts[t][id],members[t]+p[2],members[t]+p[3]);
                p=nodes[t]+id*6;
            }
            support[i]+=float(p[5])/nt;
            for(int k=p[2];k<p[3];++k){
                int c=hist[t][2*k];
                if(s[c]==0)active.push_back(c);
                s[c]+=double(hist[t][2*k+1])/p[5];
            }
        }
        int m=std::min(size_t(50),active.size());
        std::partial_sort(active.begin(),active.begin()+m,active.end(),[&](int a,int b){
            return s[a]!=s[b]?s[a]>s[b]:a<b;
        });
        for(int j=0;j<m;++j){
            out[50*i+j]=active[j];
            prob[50*i+j]=s[active[j]]/nt;
        }
        for(int c:active)s[c]=0;
        active.clear();
    }
}
"""


@lru_cache(None)
def _lib():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "generate.so"
        subprocess.run(["g++", "-x", "c++", "-O3", "-std=c++17", "-shared", "-fPIC",
                        "-include", str(Path(trees.__file__).with_suffix(".cpp")),
                        "-", "-o", str(so)], input=_CPP, text=True, check=True)
        lib = ct.CDLL(str(so))
    lib.complete.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    lib.predict50.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p]*7
    lib.complete.restype = lib.predict50.restype = None
    return lib


def forest_scores(model, view, y):
    trees._check(model, view)
    ptrs = [np.asarray([a.ctypes.data for a in arrays], dtype=np.uintp)
            for arrays in zip(*model["forest"])]
    out = _arrays(view["n"])
    prior, _ = _prior(y)
    _lib().predict50(ct.byref(trees._raw(view)), view["n"], len(model["forest"]),
                     *(a.ctypes.data for a in [*ptrs, *out]))
    _lib().complete(view["n"], out[0].ctypes.data, prior.ctypes.data)
    return out


def generate(train, query, seed, pilot=False):
    """Generate both frozen lists. Query requires history and b only."""
    if "doc" in train and "doc" in query and np.intersect1d(train["doc"], query["doc"]).size:
        raise ValueError("Generator document overlap")
    x, q = _keys(train), _keys(query)
    y = np.asarray(train["y"])
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= V:
        raise ValueError("Invalid TRAIN targets")
    y = y.astype(np.int64)
    table = np.asarray(embedding(None), np.float32)

    def view(a):
        return trees.design(None, None, a[:, :-1], table[a[:, -1]], "E", 2)

    model = trees.fit(view(x), y, "RF", 1024 if pilot else 65536, 8, seed, quota=12)
    return {"suffix": suffix(x, y, q), "forest": forest_scores(model, view(q), y)}
