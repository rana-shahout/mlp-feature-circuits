"""Identity-checked caches for deployed dictionary codes."""

import hashlib

import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json


def cached_features(path, encoder, inputs, identity):
    metadata = path.with_suffix(".identity.json")
    shape = (len(inputs), encoder.affine.out_features)
    manifest = identity | dict(version=1, shape=list(shape), dtype="float32",
                               rows_sha256=hashlib.sha256(np.ascontiguousarray(inputs)).hexdigest(),
                               feature_order=list(range(shape[1])),
                               deployment=dict(gate=encoder.mechanism,k=encoder.k,
                                               cutoff=float(encoder.cutoff),mode="deployment"))
    samples = np.unique(np.linspace(0,len(inputs)-1,min(len(inputs),16),dtype=int))
    with torch.inference_mode():
        expected = encoder(torch.from_numpy(inputs[samples])).numpy()
        if path.exists() and metadata.exists():
            try:
                old = read_json(metadata)
                if old["identity"] == manifest and old["sha256"] == digest(path):
                    cache = np.load(path,mmap_mode="r",allow_pickle=False)
                    if (cache.shape==shape and cache.dtype==np.float32 and
                            np.allclose(cache[samples],expected,rtol=2e-5,atol=2e-6)):
                        return cache
            except (ValueError, OSError, KeyError):
                pass

        def write(target):
            data = np.lib.format.open_memmap(target,mode="w+",dtype=np.float32,
                                            shape=shape,fortran_order=True)
            for start in range(0,len(inputs),2048):
                data[start:start+2048]=encoder(torch.from_numpy(inputs[start:start+2048])).numpy()
            data.flush()

        atomic(path,write)
        cache=np.load(path,mmap_mode="r",allow_pickle=False)
        np.testing.assert_allclose(cache[samples],expected,rtol=2e-5,atol=2e-6)
        save_json(metadata,dict(identity=manifest,sha256=digest(path)))
        return cache
