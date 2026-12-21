"""Only SmolLM2 layer 13 is instrumented. Targets are pre-residual writes."""
from pathlib import Path
import os
import torch
from torch.nn import functional as F

from ..features import data as parent
from ..exit6 import model
from ..scaling import samples
from ..artifacts import digest, read_json, save_json, atomic
from ..scaling.samples import require

SIZES = dict(TRAIN=500000, FIT=500000, SELECT=8192, TUNE=8192, SCREEN=8192, VAL=100000)
B = "20261220t145500z-bfd497f3-c53d-48cc-bf3f-ff599b474710"
B_HASH = "bc07cc8d79e34b07444db5342907e1d4d3281d15c22f9a06d0f3030d36fd7366"


def down():
    from safetensors import safe_open
    with safe_open(str(parent._assets()/"model.safetensors"), framework="pt", device="cpu") as f:
        weight = f.get_tensor("model.layers.13.mlp.down_proj.weight").float()
    require(weight.shape == (576,1536), "Down projection")
    return weight


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(parent._assets(), local_files_only=True)


def prepare(root):
    root = Path(root)
    b = Path(os.environ["MLP_RUNS"])/"direction1/transformer-feature-scaling"/B
    require(digest(b/"samples.json")==B_HASH, "Parent manifest")
    a = parent._source()
    historical = read_json(a/"samples.json")
    corpus = Path(os.environ["MLP_DATASETS"])/parent._plan()["corpus"]
    prior = a.parent.parent/"transformer-mlp-trees-v1"/parent._plan()["prior"]/"documents.json"
    require(digest(corpus)==samples.CORPUS and digest(prior)==samples.PRIOR,"Source")
    old = [d for v in read_json(prior)["roles"].values() for d in v]
    idx = {d["index"] for d in old}
    hashes = {d["sha256"] for d in old}
    for folder in (a,b):
        for name,sha in read_json(folder/"samples.json")["files"].items():
            require(digest(folder/name)==sha,"Historical split")
            packet = torch.load(folder/name,weights_only=True,mmap=True,map_location="cpu")
            doc = packet["index"].tolist()
            require(not idx.intersection(doc) and not hashes.intersection(packet["sha256"]),"Overlap")
            idx.update(doc)
            hashes.update(packet["sha256"])
    skip = max(historical["coverage"]["scanned"],max(idx)+1)
    draw = parent._draw(tokenizer(),corpus,skip,idx,hashes)
    path = root/parent.VAL_FILE
    def write(tmp):
        with tmp.open("wb") as stream:
            torch.save(draw,stream)
    if path.exists():
        cached = torch.load(path,weights_only=True)
        for k,v in draw.items():
            require(cached[k]==v if isinstance(v,list) else torch.equal(cached[k],v),"Draw drift")
    else:
        atomic(path,write)
    doc = dict(parent=B,parent_sha=B_HASH,prior=samples.PRIOR,corpus=samples.CORPUS,
               history=digest(a/"samples.json"),skip=skip,seed=parent.SEED,
               files={parent.VAL_FILE:digest(path)},sizes=SIZES)
    path = root/"samples.json"
    if path.exists():
        require(read_json(path)==doc,"Manifest drift")
    else:
        save_json(path,doc)
    return digest(path)


def _ids(root,role,n):
    require(role in SIZES and 0<n<=SIZES[role] and n%32==0,"Split")
    if role=="VAL":
        require((root/"lock.json").is_file(),"VAL sealed")
    source = root if role=="VAL" else parent._source()
    ids,docs = samples.windows(source,"random",role,0,n)
    labels,_ = samples.labels(source,"random",role,0,n)
    require(ids.shape==(n//32,33) and torch.equal(ids[:,1:].flatten(),labels) and
            docs.unique().numel()==n//32,"Windows")
    return ids


def _paths(root,role,n):
    folder = root/"local-cache"/role/str(n)
    return folder/"pairs.pt",folder/"meta.json"


def load(root,role,n=None):
    root = Path(root)
    n = SIZES[role] if n is None else n
    ids = _ids(root,role,n)
    path,meta = _paths(root,role,n)
    require(read_json(meta)==dict(role=role,n=n,layer=13,sha=digest(path),
            samples=digest(root/"samples.json"),revision=model.REV),"Pair integrity")
    record = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    require(torch.equal(record["ids"],ids),"Shift drift")
    return record


def _block(net):
    layer = net.model.layers[13]
    require(dict(net.named_modules())["model.layers.13.mlp"] is layer.mlp and
            layer.mlp.down_proj.weight.shape==(576,1536) and
            not any(p.requires_grad for p in net.parameters()) and not net.training,"Layer identity")
    return layer


def observe(net,x):
    layer = _block(net)
    seen = {}
    def store(k,v):
        require(k not in seen,"Repeated layer")
        seen[k]=v
    def norm(mod,args,y):
        store("r",args[0])
        store("norm",y)
    def mlp(mod,args,y):
        store("h",args[0])
        store("u",y)
    with layer.post_attention_layernorm.register_forward_hook(norm), \
         layer.mlp.register_forward_hook(mlp), \
         layer.mlp.down_proj.register_forward_pre_hook(lambda m,args:store("g",args[0])), \
         layer.register_forward_hook(lambda m,args,y:store("out",y if torch.is_tensor(y) else y[0])):
        net.model(input_ids=x,use_cache=False)
    require(seen["h"] is seen["norm"] and torch.equal(seen["out"],seen["r"]+seen["u"]),
            "Pre-residual write")
    return seen


@torch.inference_mode()
def capture(root,role,n=None):
    root = Path(root)
    n = SIZES[role] if n is None else n
    path,meta = _paths(root,role,n)
    if meta.exists():
        load(root,role,n)
        return digest(meta)
    ids = _ids(root,role,n)
    net = model.load(parent._assets())
    mlp = _block(net).mlp
    version = [p._version for p in net.parameters()]
    result = {k:torch.empty(n,w) for k,w in (("h",576),("u",576),("g",1536))}
    result["ids"] = ids
    cursor=0
    for batch in ids.split(128):
        x=batch[:,:32].contiguous().cuda()
        seen=observe(net,x)
        if not cursor:
            h=seen["h"]
            gated=F.silu(mlp.gate_proj(h))*mlp.up_proj(h)
            torch.testing.assert_close(gated,seen["g"])
            torch.testing.assert_close(mlp.down_proj(gated),seen["u"])
            changed=x.clone()
            changed[:,16:]=(changed[:,16:]+1)%49152
            other=observe(net,changed)
            for k in ("h","g","u"):
                torch.testing.assert_close(seen[k][:,:16],other[k][:,:16],atol=.0001,rtol=.0001)
        for k in ("h","u","g"):
            dest=result[k][cursor:cursor+x.numel()]
            src=seen[k].flatten(0,1)
            require(dest.shape==src.shape and torch.isfinite(src).all(),"Capture shape")
            dest.copy_(src)
        cursor+=x.numel()
    require(cursor==n and version==[p._version for p in net.parameters()],"Model drift")
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic(path,lambda tmp: torch.save(result,tmp))
    save_json(meta,dict(role=role,n=n,layer=13,sha=digest(path),
              samples=digest(root/"samples.json"),revision=model.REV))
    return digest(meta)


class Replacement(torch.nn.Module):
    def __init__(self,predictor):
        super().__init__()
        self.predictor=predictor
        self.calls=0

    def forward(self,h):
        self.calls+=1
        u=self.predictor(h.flatten(0,1))
        require(u.shape==(h.numel()//576,576) and u.device==h.device and u.dtype==h.dtype,
                "Replacement output")
        self.write=u.reshape_as(h)
        return self.write


def inject(net,x,predictor):
    layer=_block(net)
    original=layer.mlp
    module=Replacement(predictor)
    layer.mlp=module
    check={}
    def norm(mod,args,y):
        check["r"]=args[0]
    def output(mod,args,y):
        check["out"]=y if torch.is_tensor(y) else y[0]
    try:
        with layer.post_attention_layernorm.register_forward_hook(norm),layer.register_forward_hook(output):
            logits=net(input_ids=x,use_cache=False).logits
        require(module.calls==1 and torch.equal(check["out"],check["r"]+module.write),
                "Incorrect replacement")
        return logits,module.write
    finally:
        layer.mlp=original


@torch.inference_mode()
def evaluate(root,role,n,predictors,train_n=500000,example=31):
    require(role in ("SCREEN","VAL") and 0<=example<n,"Evaluation role")
    packet=load(root,role,n)
    net=model.load(parent._assets())
    _block(net)
    version=[p._version for p in net.parameters()]
    mean=load(root,"TRAIN",train_n)["u"].mean(0).cuda()
    names=["intact","replay","zero","mean",*predictors]
    require(len(set(names))==len(names),"Duplicate control")
    scores={name:[] for name in names}
    examples={}
    cursor=0
    for batch in packet["ids"].split(128):
        x=batch[:,:32].contiguous().cuda()
        labels=batch[:,1:].contiguous().cuda()
        intact=[]
        with _block(net).mlp.register_forward_hook(lambda m,args,y:intact.append((args[0],y))):
            full=net(input_ids=x,use_cache=False).logits
        gold=full.argmax(-1)
        (hidden,true),=intact
        for k,actual in (("u",true),("h",hidden)):
            stored=packet[k][cursor:cursor+x.numel()].cuda().view(*x.shape,576)
            torch.testing.assert_close(stored,actual,atol=.0005,rtol=.0005)
        den=(true-mean).square().sum(-1)
        def replay(h):
            return true.flatten(0,1)
        methods=dict(replay=replay,zero=torch.zeros_like,mean=lambda h:mean.expand_as(h),**predictors)
        for name in names:
            if name=="intact":
                logits,write=full,true
            else:
                logits,write=inject(net,x,methods[name])
            if name=="replay":
                require(torch.equal(logits,full),"Intact replay drift")
            if name=="zero":
                require(not write.count_nonzero(),"Zero sentinel")
            pred=logits.argmax(-1)
            ce=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction="none").view_as(labels)
            sse=(true-write).square().sum(-1)
            scores[name].append(torch.stack([sse.sum(1),den.sum(1),(pred==labels).float().mean(1),
                                             ce.mean(1),(pred==gold).float().mean(1)],dim=1).cpu())
            j=example-cursor
            if 0<=j<x.numel():
                examples[name]=dict(index=example,target=int(labels.flatten()[j]),pred=int(pred.flatten()[j]),
                                    sse=float(sse.flatten()[j]),nmse=float(sse.flatten()[j]/den.flatten()[j]))
            del logits
        cursor+=x.numel()
    require(version==[p._version for p in net.parameters()] and cursor==n,"Weight drift")
    result={}
    for name,values in scores.items():
        a=torch.cat(values).double()
        require(torch.isfinite(a).all() and a[:,1].sum()>0,"Nonfinite evaluation")
        s,d,acc,ce,agree=a.T
        result[name]=dict(nmse=float(s.sum()/d.sum()),accuracy=float(acc.mean()),ce=float(ce.mean()),
                          agreement=float(agree.mean()),doc_sse=s.tolist(),doc_den=d.tolist(),
                          doc_accuracy=acc.tolist(),doc_ce=ce.tolist(),doc_agreement=agree.tolist(),
                          example=examples[name])
        result[name].update(loss_pp=100*(result["intact"]["accuracy"]-result[name]["accuracy"]),
                            ce_change=result[name]["ce"]-result["intact"]["ce"])
    return result
