"""Frozen SmolLM2 prefix capture. Store only scored inputs in binary16."""
from pathlib import Path
import torch
from ..artifacts import atomic, digest, read_json, save_json
from ..exit6 import model
from . import samples
from .samples import require


def _dir(root,condition,role):
    samples.count(condition,role)
    return Path(root)/"cache"/condition/role


def extract(root,model_dir,condition,role,start=0,stop=None,device="cuda",net=None):
    root=Path(root)
    if stop is None:
        stop=samples.count(condition,role)
    dest=_dir(root,condition,role)/f"{start}-{stop}"
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"meta.json"
    doc_hash=digest(root/"samples.json")
    if path.exists():
        rec=read_json(path)
        require(rec["samples"]==doc_hash and all(digest(dest/f)==h for f,h in rec["files"].items()),
                "Completed capture changed")
        return rec
    if net is None:
        net=model.load(model_dir,device)
    net.eval()
    version=[p._version for p in net.parameters()]
    require(not any(p.requires_grad for p in net.parameters()),"Unfrozen model")
    with torch.inference_mode():
        ids,docs=samples.windows(root,condition,role,start,stop)
        last=condition.startswith("c")
        y=ids[:,-1] if last else ids[:,1:].flatten()
        require(len(y)==len(docs)==stop-start,"Target alignment")
        layers=net.model.layers
        require(len(layers)==30,"Layer count")
        captured={}
        def hook(i):
            def receive(module,args):
                require(i not in captured,"Duplicate input")
                z=args[0]
                captured[i]=z[:,-1] if last else z.flatten(0,1)
            return receive
        cache=[torch.empty((len(y),576),dtype=torch.float16) for _ in layers]
        pred=torch.empty(len(y),dtype=torch.long)
        cursor=0
        error=torch.zeros((),device=device)
        handles=[layer.mlp.register_forward_pre_hook(hook(i)) for i,layer in enumerate(layers)]
        try:
            for batch in ids.split(4096//(ids.shape[1]-1)):
                captured.clear()
                x=batch[:,:-1].contiguous().to(device)
                result=net(input_ids=x,use_cache=False,logits_to_keep=1 if last else 0)
                require(list(captured)==list(range(30)),"Wrong hook order")
                guess=result.logits.flatten(0,1).argmax(1)
                end=cursor+len(guess)
                pred[cursor:end]=guess.cpu()
                z=torch.stack(list(captured.values()))
                q=z.half()
                # Nearest binary16 has relative error <= 2^-11 plus subnormal floor.
                delta=(q.float()-z).abs()
                error=torch.maximum(error,(delta/(z.abs()*2**-11+2**-25)).max())
                host=q.cpu()
                for i in range(30):
                    cache[i][cursor:end]=host[i]
                cursor=end
                del result,host,z,q,delta
        finally:
            for h in handles:
                h.remove()
        require(cursor==len(y) and float(error)<=1.00001,"Cache rounding")
        # Separate norm hook and prefix sentinel, only altered continuations are synthetic.
        if start==0 and role=="TRAIN":
            x=ids[:1,:-1].contiguous().to(device)
            changed=x.clone()
            changed[:,16:]=(changed[:,16:]+1)%samples.VOCAB
            for i,layer in enumerate(layers):
                norm=[]
                with layer.post_attention_layernorm.register_forward_hook(lambda m,a,z:norm.append(z)):
                    z=model.prefix(net,x,i)
                require(len(norm)==1 and torch.equal(norm[0],z),"Layer mismatch")
                torch.testing.assert_close(z[0,-1].cpu(),cache[i][0 if last else 31].float(),
                                           rtol=.002,atol=.002)
                torch.testing.assert_close(z[:,:16],model.prefix(net,changed,i)[:,:16],rtol=.001,atol=.001)
        require(version==[p._version for p in net.parameters()],"Changed parameters")
        files={}
        for i,arr in enumerate(cache+[pred]):
            f=dest/(f"layer-{i}.pt" if i<30 else "pred.pt")
            atomic(f,lambda tmp:torch.save(arr,tmp))
            files[f.name]=digest(f)
        rec=dict(condition=condition,role=role,start=start,stop=stop,samples=doc_hash,
                 revision=model.REV,files=files,rounding_ratio=float(error),
                 correct=int((pred==y).sum()))
        save_json(path,rec)
        return rec


def _read(root,condition,role,name,n):
    seq=[]
    cursor=0
    sample_hash=digest(Path(root)/"samples.json")
    for p in sorted(_dir(root,condition,role).glob("*/meta.json"),
                    key=lambda t:int(t.parent.name.split("-")[0])):
        info=read_json(p)
        require(info["samples"]==sample_hash and info["revision"]==model.REV and
                (info["condition"],info["role"],info["start"])==(condition,role,cursor),
                "Noncontiguous capture")
        f=p.parent/name
        require(digest(f)==info["files"][name],"Cache SHA")
        a=torch.load(f,map_location="cpu",weights_only=True,mmap=True)
        require(len(a)==info["stop"]-cursor,"Invalid length")
        seq.append(a)
        cursor=info["stop"]
        if cursor>=n:
            break
    require(cursor>=n,"Missing rows")
    return torch.cat(seq)[:n]


def load(root,condition,role,layer,n=None):
    if n is None:
        n=samples.count(condition,role)
    y,docs=samples.labels(root,condition,role,0,n)
    x=_read(root,condition,role,f"layer-{layer}.pt",n)
    require(x.shape==(n,576) and x.dtype==torch.float16,"Shape")
    return x.float(),y,docs


def references(root,training_condition,evaluation_condition,role,n):
    train,_=samples.labels(root,training_condition,"TRAIN",0,n)
    y,docs=samples.labels(root,evaluation_condition,role)
    full=_read(root,evaluation_condition,role,"pred.pt",len(y))
    token=int(torch.bincount(train,minlength=samples.VOCAB).argmax())
    out={"token":token}
    for name,pred in (("full",full),("unigram",token)):
        hits=(y==pred).double()
        out[name]=float(hits.mean())
        out[name+"_doc"]=hits.view(-1,32).mean(1).tolist()
    return out
