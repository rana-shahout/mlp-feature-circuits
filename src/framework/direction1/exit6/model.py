"""Frozen Llama reference and strict pre-MLP exits, indexed from zero."""
import math
from pathlib import Path
import torch

from ..artifacts import atomic, digest, save_json
from .data import LEN, VOCAB, require, tokens

REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def load(model_dir, device="cuda"):
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = False
    net = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    c = net.config
    require((c.model_type,c.num_hidden_layers,c.hidden_size,c.intermediate_size,
             c.num_attention_heads,c.num_key_value_heads,c.vocab_size)==
            ("llama",30,576,1536,9,3,VOCAB), "Wrong base architecture")
    return net


class _Stop(Exception):
    pass


@torch.inference_mode()
def prefix(net, ids, layer, cache=None):
    """DynamicCache, if supplied, is updated through this layer's attention only."""
    def stop(module,args):
        raise _Stop(args[0])
    with net.model.layers[layer].mlp.register_forward_pre_hook(stop):
        try:
            net.model(input_ids=ids, use_cache=cache is not None, past_key_values=cache)
        except _Stop as done:
            return done.args[0]
    raise RuntimeError("Missed exit")


def metrics(logits, labels, full):
    pred = logits.argmax(-1)
    hits = pred==labels
    ce = float(torch.nn.functional.cross_entropy(logits,labels))
    return dict(accuracy=int(hits.sum())/len(labels),
                top5=int(logits.topk(5).indices.eq(labels[:,None]).any(1).sum())/len(labels),
                ce=ce,perplexity=math.exp(ce),agreement=int((pred==full).sum())/len(labels),
                doc_accuracy=hits.view(-1,LEN).float().mean(1).tolist())


@torch.inference_mode()
def extract(raw, model_dir, device="cuda"):
    """Single reference pass per minibatch. Save no vocabulary logits."""
    root = Path(raw)
    with torch.inference_mode(False):
        net = load(model_dir,device)
    version = [p._version for p in net.parameters()]
    ids = tokens(root)
    docs = digest(root/"documents.json")
    info = dict(documents=docs, revision=REV, model_files={
        f.name:digest(f) for f in Path(model_dir).iterdir()
        if f.is_file() and f.suffix in (".json",".safetensors")},
        full={},unigram={},projection={},files={})
    counts = torch.bincount(ids["TRAIN"][:,1:].flatten(), minlength=VOCAB)
    unigram = (counts.float()+1).log().to(device)
    layers = net.model.layers
    cache = [dict(layer=i,documents=docs) for i in range(len(layers))]
    predictions = {}
    captured = {}
    def hook(i):
        def capture(module,args):
            require(i not in captured, "Duplicate invocation")
            captured[i] = args[0].detach().cpu()
        return capture
    handles = [b.mlp.register_forward_pre_hook(hook(i)) for i,b in enumerate(layers)]
    try:
        for role, block in ids.items():
            logits = []
            features = [[] for _ in layers]
            for batch in block.split(16):
                captured.clear()
                out = net(input_ids=batch[:,:-1].contiguous().to(device),use_cache=False)
                require(list(captured)==list(range(len(layers))), "Layer sequence")
                logits.append(out.logits.flatten(0,1))
                for i, x in captured.items():
                    features[i].append(x.flatten(0,1))
            scores = torch.cat(logits)
            del logits, out
            y = block[:,1:].flatten().to(device)
            pred = scores.argmax(1)
            predictions[role] = pred.cpu()
            info["full"][role] = metrics(scores,y,pred)
            del scores
            info["unigram"][role] = metrics(unigram.expand(len(y),-1),y,pred)
            for i, chunks in enumerate(features):
                cache[i][role] = torch.cat(chunks)
                projected = net.lm_head(net.model.norm(cache[i][role].to(device)))
                info["projection"].setdefault(str(i),{})[role] = metrics(projected,y,pred)
                del projected
    finally:
        for h in handles:
            h.remove()
    # Position and layer sentinels on training data only. Independent runs truncate
    # or change the continuation while retaining exactly the same first 16 IDs.
    from transformers import DynamicCache
    base = ids["TRAIN"][:1,:LEN].to(device)
    alternate = base.clone()
    alternate[:,16:] = (alternate[:,16:]+7)%VOCAB
    for i, layer in enumerate(layers):
        norm = []
        with layer.post_attention_layernorm.register_forward_hook(
                lambda m,a,y:norm.append(y)):
            direct = prefix(net,base,i)
        require(len(norm)==1 and torch.equal(norm[0],direct), "MLP input hook")
        torch.testing.assert_close(direct[0].cpu(),cache[i]["TRAIN"][:LEN],rtol=.001,atol=.001)
        for run in (alternate,base[:,:16]):
            torch.testing.assert_close(prefix(net,run,i)[:,:16],direct[:,:16],rtol=.001,atol=.001)
        if i in (0,15,29):
            kv = DynamicCache()
            prefix(net,base[:,:-1],i,kv)
            step = prefix(net,base[:,-1:],i,kv)
            torch.testing.assert_close(step,direct[:,-1:],rtol=.001,atol=.001)
    require(version==[p._version for p in net.parameters()] and
            not any(p.requires_grad for p in net.parameters()), "Transformer modified")
    for i, blob in enumerate(cache+[predictions]):
        name = f"layer-{i}.pt" if i<len(cache) else "predictions.pt"
        atomic(root/name, lambda p:torch.save(blob,p))
        info["files"][name] = digest(root/name)
    save_json(root/"reference.json",info)
    return info
