"""Phase 6.1A only. Frozen [tokens,576] inputs, observed int64 next-token IDs.

Each method receives its own reset optimizer per stage. SELECT/TUNE checkpoint
choice is independent of all evaluation calls. No transformer output is loaded.
"""
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

from ..artifacts import atomic, digest


@triton.jit
def _full_ce(x,y,loss,grad,V:tl.constexpr,B:tl.constexpr,WRITE:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,B)
    valid=j<V
    v=tl.load(x+i*V+j,valid,other=-float("inf")).to(tl.float32)
    tgt=tl.load(y+i)
    hi=tl.max(v,axis=0)
    exp=tl.exp(v-hi)
    den=tl.sum(exp,axis=0)
    truth=tl.load(x+i*V+tgt).to(tl.float32)
    tl.store(loss+i,tl.log(den)+(hi-truth))
    if WRITE:
        tl.store(grad+i*V+j,exp/den-(j==tgt).to(tl.float32),valid)


class _Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y):
        n,v=x.shape
        loss=torch.empty(n,device=x.device,dtype=torch.float32)
        g=torch.empty_like(x) if x.requires_grad else None
        _full_ce[(n,)](x.contiguous(),y.contiguous(),loss,g,v,triton.next_power_of_2(v),
                       x.requires_grad,num_warps=16)
        ctx.save_for_backward(g)
        return loss.mean()

    @staticmethod
    def backward(ctx,d):
        g,=ctx.saved_tensors
        return g*(d/len(g)),None


_checked=set()


def ce(x,y):
    if not x.is_cuda:
        return F.cross_entropy(x.float(),y)
    ident=(x.device,x.dtype,x.shape[1])
    if ident not in _checked and x.requires_grad:
        t=x[:8].detach().requires_grad_()
        u=y[:len(t)]
        a=_Loss.apply(t,u)
        b=F.cross_entropy(t.float(),u)
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
        da,db=(torch.autograd.grad(value,t)[0] for value in (a,b))
        torch.testing.assert_close(da.float(),db.float(),rtol=.011,atol=1e-7)
        _checked.add(ident)
    return _Loss.apply(x,y)


def norm(x):
    sd,mu=torch.std_mean(x.float(),dim=0,unbiased=False)
    return mu,sd.clamp_min(.01).reciprocal()


def standard(x,pair):
    return (x.float()-pair[0])*pair[1]


class Net(nn.Module):
    def __init__(self,h,v,encoder=False,hidden=False,rec=False,predict=True):
        super().__init__()
        self.encoder=nn.Linear(h,32) if encoder else None
        if encoder:
            nn.init.zeros_(self.encoder.bias)
        self.hidden=nn.Linear(32 if encoder else h,32) if hidden else None
        self.head=nn.Linear(32 if hidden or encoder else h,v) if predict else None
        self.rec=nn.Linear(32,h) if rec else None

    def features(self,x):
        return self.encoder(x).relu() if self.encoder else x

    def loss(self,x,y):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            z=self.features(x)
            rec=F.mse_loss(self.rec(z),x) if self.rec else None
            if self.head is None:
                return rec
            logits=self.head(self.hidden(z).relu() if self.hidden else z)
        score=ce(logits,y)
        return score if rec is None else (score/math.log(logits.shape[1])+rec)*.5


def fit(net,train,valid,seed,cfg,init=True):
    x,y=train
    vx,vy=valid
    batch=cfg.get("batch",2048)
    fixed=cfg.get("fixed",False)
    if init and net.head:
        with torch.no_grad():
            net.head.bias.copy_(torch.bincount(y,minlength=net.head.out_features).float().add_(.01).log_())
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.01,fused=x.is_cuda)
    rng=torch.Generator(device=x.device).manual_seed(seed)
    steps=cfg.get("steps") or (489 if fixed else cfg["epochs"]*math.ceil(len(y)/batch))
    interval=min(cfg.get("interval",489),math.ceil(len(y)/batch))
    if fixed:
        interval=cfg.get("interval",100)
    step=stale=seen=count=0
    ids=torch.empty(0,dtype=torch.long,device=x.device)
    total=torch.zeros((),device=x.device)
    history=[]
    best=math.inf
    while step<steps:
        while not len(ids) or (fixed and len(ids)<batch):
            ids=torch.cat([ids,torch.randperm(len(y),device=x.device,generator=rng)])
        ix,ids=ids[:batch],ids[batch:]
        opt.zero_grad(set_to_none=True)
        loss=net.loss(x[ix],y[ix])
        loss.backward()
        opt.step()
        total+=loss.detach()*len(ix)
        count+=len(ix)
        seen+=len(ix)
        step+=1
        if step%interval and step!=steps:
            continue
        with torch.no_grad():
            val=float(sum(net.loss(a,b)*len(a) for a,b in zip(vx.split(batch),vy.split(batch),strict=True))/len(vy))
            train_loss=float(total)/count
        if not (math.isfinite(val) and math.isfinite(train_loss)):
            raise FloatingPointError("Nonfinite optimization")
        history.append(dict(epoch=seen/len(y),step=step,train=train_loss,tune=val))
        total.zero_()
        count=0
        if (fixed and step==steps) or (not fixed and val<best):
            best=val
            chosen=history[-1]
            weights={n:p.clone() for n,p in net.state_dict().items()}
            stale=0
        else:
            stale+=1
            if stale>=3 and not fixed:
                break
    net.load_state_dict(weights)
    plateau=len(history)>=4 and history[-1]["tune"]>=history[-4]["tune"]*.99
    return dict(history=history,steps=step,epoch=chosen["epoch"],selected_step=chosen["step"],
                converged=(not fixed and stale>=3) or plateau,
                overfit=any(h["tune"]>best*1.01 and h["train"]<chosen["train"]
                            for h in history if h["step"]>chosen["step"]))


def layer(module):
    return tuple(p.detach() for p in module.parameters()) if module else None


@torch.no_grad()
def _score(state,x,y):
    dev=state["head"][0].device
    hits=[]
    loss=torch.zeros((),device=dev)
    for a,b in zip(x.split(2048),y.split(2048),strict=True):
        z=standard(a.to(dev),state["norm"])
        if state["encoder"]:
            z=F.linear(z,*state["encoder"]).relu()
        if state["scale"]:
            z=standard(z,state["scale"])
        if state["hidden"]:
            z=F.linear(z,*state["hidden"]).relu()
        scores=F.linear(z,*state["head"])
        b=b.to(dev)
        hits.append(scores.argmax(1)==b)
        loss+=ce(scores,b)*len(b)
    correct=torch.cat(hits).cpu().numpy()
    return dict(accuracy=float(correct.mean()),correct=np.packbits(correct).tobytes().hex(),
                ce=float(loss)/len(y))


def evaluate(path,x,y,device=None):
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    state=torch.load(path,map_location=device,weights_only=True)
    return _score(state,torch.as_tensor(x),torch.as_tensor(y,dtype=torch.long))


def run(data,seed,cfg,out,evaluation="SCREEN"):
    """Run one independent layer/condition/seed and return records per classifier."""
    device=torch.device(cfg.get("device","cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32=False
    vocab=cfg.get("vocab",49152)
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    methods=cfg.get("methods") or (["RAW","FIT","TC","DIRECT"]+
                                   (["SAE","JOINT","RANDOM"] if cfg.get("extra") else []))
    if evaluation not in ("SCREEN","VAL"):
        raise ValueError(evaluation)
    other=cfg.get("other",[])
    inputs={}
    for split in ("TRAIN","SELECT","FIT","TUNE",evaluation,*other):
        if "TEST" in split.upper():
            raise ValueError(split)
        a,b=data[split][:2]
        x=torch.as_tensor(a,device=device)
        y=torch.as_tensor(b,device=device,dtype=torch.long)
        if x.ndim!=2 or y.shape!=(len(x),) or y.min()<0 or y.max()>=vocab:
            raise ValueError("Invalid features or tokens")
        inputs[split]=x,y
    h=inputs["TRAIN"][0].shape[1]
    results=[]
    for method in methods:
        if method not in ("RAW","DIRECT","FIT","TC","JOINT","SAE","RANDOM"):
            raise ValueError(method)
        meta=dict(method=method,seed=seed,lr=cfg["lr"],activity=None,dead=None,
                  reconstruction=None,encoder_history=None,encoder_converged=None,
                  encoder_path=None,encoder_sha256=None)
        normal=norm(inputs["FIT" if method=="FIT" else "TRAIN"][0])
        def subset(role):
            x,y=inputs[role]
            return standard(x,normal),y
        def emit(net,info,family,encoder=None,scale=None):
            state=dict(norm=normal,encoder=layer(encoder),scale=scale,
                       hidden=layer(net.hidden),head=layer(net.head))
            with tempfile.TemporaryDirectory() as folder:
                path=(out if cfg.get("retain") else Path(folder))/f"{method}-{family}.pt"
                atomic(path,lambda p:torch.save(state,p))
                record=_score(state,*inputs[evaluation])
                loaded=torch.load(path,map_location=device,weights_only=True)
                if record!=_score(loaded,*inputs[evaluation]):
                    raise ValueError("Replay mismatch")
                alt={r:_score(loaded,*inputs[r]) for r in other}
                results.append(dict(**meta,**info,**record,family=family,other=alt,
                                    checkpoint=str(path) if cfg.get("retain") else None,
                                    sha256=digest(path)))
        if method in ("RAW","DIRECT","FIT"):
            for family in (["direct"] if method=="DIRECT" else ["affine","mlp"]):
                torch.manual_seed(seed)
                net=Net(h,vocab,method=="DIRECT",family!="affine").to(device)
                first=None
                if method!="FIT":
                    first=fit(net,subset("TRAIN"),subset("SELECT"),seed,cfg)
                    meta.update(encoder_history=first["history"],encoder_converged=first["converged"],
                                first_stage=first)
                info=fit(net,subset("FIT"),subset("TUNE"),seed+1,cfg,first is None)
                emit(net,info,family,net.encoder)
            continue
        torch.manual_seed(seed)
        net=Net(h,vocab,True,False,method in ("SAE","JOINT"),method in ("TC","JOINT")).to(device)
        first=None
        if method!="RANDOM":
            first=fit(net,subset("TRAIN"),subset("SELECT"),seed,cfg)
            meta.update(encoder_history=first["history"],encoder_converged=first["converged"],
                        first_stage=first)
        net.eval().requires_grad_(False)
        def features(split):
            x,y=subset(split)
            return net.features(x),y
        x,_=subset(evaluation)
        z=net.features(x)
        meta.update(activity=float((z>0).float().sum(1).mean()),dead=float((z==0).all(0).float().mean()),
                    reconstruction=float(F.mse_loss(net.rec(z),x)) if net.rec else None)
        path=out/f"{method}-encoder.pt"
        atomic(path,lambda p:torch.save(dict(norm=normal,encoder=layer(net.encoder)),p))
        meta.update(encoder_path=str(path),encoder_sha256=digest(path))
        if net.head:
            emit(net,first,"native",net.encoder)
        fx,fy=features("FIT")
        tx,ty=features("TUNE")
        scale=norm(fx)
        for family in ("affine","mlp"):
            torch.manual_seed(seed)
            head=Net(32,vocab,hidden=family=="mlp").to(device)
            info=fit(head,(standard(fx,scale),fy),(standard(tx,scale),ty),seed+1,cfg)
            emit(head,info,family,net.encoder,scale)
    return results
