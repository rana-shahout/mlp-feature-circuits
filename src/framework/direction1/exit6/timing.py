"""Single sequence, float32. Prefix costs terminate at the selected MLP input."""
from pathlib import Path
import time

import numpy as np
import torch

from . import data, learn, model
from ..artifacts import digest

H, KV, FF, S, V = 576, 192, 1536, data.LEN, data.VOCAB


def account(row):
    """Last-token decoder projection once. Tied embeddings occupy one table.
    Charge dense attention scores and mixing before masking. SDPA may skip tiles.
    Counts are analytical. Rotations count per-element products and additions.
    """
    layer = row["layer"]
    data.require(-1 <= layer < 30, "Bad layer")
    full = layer == -1
    a = 30 if full else layer+1
    m = 30 if full else layer
    norms = 2*a + int(full)
    weights = 2*a*H*(H+KV) + 3*m*H*FF
    params = V*H + weights + norms*H
    decode = weights + 2*a*H*S
    prefill = S*decode
    out = dict(row, prefix_macs=decode, total_macs=decode+row["macs"],
               prefix_prefill_macs=prefill, total_prefill_macs=prefill+row["macs"],
               prefix_params=params, prefix_bytes=4*params,
               kv_bytes=4*2*a*KV*S, prefix_embedding_lookups=1,
               prefix_norms=norms, prefix_rms_elements=norms*H,
               prefix_residual_adds=(a+m)*H, prefix_silu=m*FF, prefix_gate_products=m*FF,
               prefix_attention_scores=a*9*S, prefix_softmax_rows=a*9,
               prefix_rope_products=2*(H+KV)*a, prefix_rope_adds=(H+KV)*a,
               prefix_rope_angles=H//18, prefix_rope_sin_cos=2*H//9,
               prefix_attention_macs=2*a*H*S,
               prefill_causal_attention_macs=a*H*S*(S+1))
    out["total_params"] = params+row.get("params",0)
    out["selection_comparisons"] = 0 if row.get("nodes") else V-1
    if "bytes" in row:
        out["total_bytes"] = 4*params+row["bytes"]
    return out


def _sample(fn, reset, expected):
    samples = []
    for j in range(23):
        reset()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        value = fn()
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns()-start
        data.require(torch.equal(value,expected), "Prediction changed during timing")
        if j>=3:
            samples.append(elapsed)
    q25, mid, q75 = np.percentile(samples,[25,50,75])/1000
    return dict(median_us=float(mid), q25_us=float(q25), q75_us=float(q75),
                throughput=float(1e6/mid), samples_ns=samples)


@torch.inference_mode()
def run(raw, model_dir, rows, role="VAL"):
    """Frozen benchmark identities supplied by the development selection lock."""
    from transformers import DynamicCache
    net = model.load(model_dir)
    root = Path(raw)
    ids = data.tokens(root)[role][:1,:S].contiguous().cuda()
    results = []
    torch.set_num_threads(1)
    info = data.read_json(root/"reference.json")
    data.require(info["documents"]==digest(root/"documents.json"),"Documents")
    for name, sha in info["model_files"].items():
        data.require(digest(Path(model_dir)/name)==sha, "Model file changed")
    ref = root/"predictions.pt"
    data.require(digest(ref)==info["files"][ref.name], "Reference changed")
    target = torch.load(ref,map_location="cpu",weights_only=True)[role][S-1:S].cuda()
    full = dict(method="FULL",family="full",layer=-1,d=0,k=0,width=0,seed=-1)
    site = None
    for row in [full]+sorted(rows,key=lambda r:r["layer"]):
        meta = {k:row[k] for k in full}
        meta.update(cap=row.get("cap"),limit=row.get("limit"),sha256=row.get("sha256"))
        layer = row["layer"]
        if layer>=0:
            if layer != site:
                cached = data.load(root,layer)[role][0][S-1:S].cuda()
                site = layer
            data.require(digest(row["checkpoint"])==row["sha256"],"Checkpoint digest")
            state = torch.load(row["checkpoint"],map_location="cuda",weights_only=True)
            target = learn.predict(state,cached)
        def infer(x,kv=None):
            if layer==-1:
                return net(input_ids=x,use_cache=kv is not None,past_key_values=kv,
                           logits_to_keep=1).logits[:,0].argmax(-1)
            return learn.predict(state,model.prefix(net,x,layer,kv)[:,-1])
        def add(mode, fn, reset=lambda:None):
            stats = _sample(fn,reset,target)
            results.append(dict(meta, mode=mode, batch=1, context=S, gpu=torch.cuda.get_device_name(),
                                **stats))
        if layer>=0:
            add("cached",lambda:learn.predict(state,cached))
        add("prefill",lambda:infer(ids))
        cache = DynamicCache()
        infer(ids[:,:-1],cache)
        data.require(cache.get_seq_length()==S-1, "Cache length")
        current = ids[:,-1:]
        add("decode",lambda:infer(current,cache),lambda:cache.crop(S-1))
        data.require(cache.get_seq_length()==S, "Cache did not advance")
    return results
