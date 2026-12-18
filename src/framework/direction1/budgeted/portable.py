"""Read-only Phase 3 feature replay independent of BLAS reduction order."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from ..artifacts import digest, read_json
from ..minimal_teachers.data import require
from .worker import FIXED, READOUT, extract, inputs


def ordered(x, weight, bias, cutoff):
    """27 float32 products summed in the reference CPU order, followed by bias and gate."""
    x = np.asarray(x, dtype=np.float32)
    require(x.ndim == 2 and x.shape[1] == 27, "Expected 27 inputs")
    z = np.zeros((len(x),len(bias)),dtype=np.float32)
    for start in range(0,len(x),2048):
        part = z[start:start+2048]
        centered = x[start:start+2048] - np.float32(.5)
        # Narrow matrices use four partial sums for the first eight
        # output columns and eight for the tail. Reduce even and odd
        # lanes separately before the final three input products.
        narrow = len(bias) in (9,11)
        if narrow:
            for sl,lanes in ((slice(8),4),(slice(8,None),8)):
                sums = [np.zeros_like(part[:,sl]) for _ in range(lanes)]
                for j in range(24):
                    sums[j%lanes] += centered[:,j:j+1] * weight[sl,j]
                while len(sums)>1:
                    h = len(sums)//2
                    sums = [a+b for a,b in zip(sums[:h],sums[h:])]
                part[:,sl] = sums[0]
        for j in range(24 if narrow else 0,27):
            part += centered[:,j:j+1] * weight[:,j]
        part += bias
        part[part <= cutoff] = 0.
    return z


def deploy(record, x):
    """Pass one records.json or matched.json row, and raw input bits."""
    r = record["encoder"]
    if r["method"] in FIXED:
        return extract(r,x)[0]
    require(digest(r["checkpoint"])==r["sha256"], "Weight drift")
    state = torch.load(r["checkpoint"],weights_only=True,map_location="cpu")["state"]
    require(float(state["encoder.cutoff"])==r["threshold"] and
            (state["encoder.center"]==.5).all().item(), "Transform drift")
    return ordered(x,state["encoder.affine.weight"].numpy(),state["encoder.affine.bias"].numpy(),
                   r["threshold"])


def verify(raw):
    data = inputs(READOUT)
    count = 0
    for name in ("records.json","matched.json"):
        for r in read_json(raw/name):
            for role in READOUT:
                z = deploy(r,data[role][0])
                require(sha256(z.tobytes()).hexdigest()==r["feature_hashes"][role],
                        (r["method"],r["width"],r["seed"],role))
                count += 1
    print("Verified ordered feature matrices",count)


if __name__=="__main__":
    verify(Path(sys.argv[1]))
