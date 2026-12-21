"""Frozen layer 13 regressors. All learned targets are 576-vectors, never tokens."""
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import atomic, digest

METHODS = ("RAW", "SAE", "TC", "JOINT", "RANDOM")
WIDTHS = (8,16,32,64,128,256)
CAPS = (8,32,128,512)
SUB = 8192


def _file(root,seed,pilot,name):
    return Path(root)/("pilot-fit" if pilot else "fit")/str(seed)/(name+".pt")


def _save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic(path,lambda p:torch.save(obj,p))
    atomic(path.with_suffix(".sha256"),lambda p:p.write_text(digest(path)))


def _load(path):
    if digest(path)!=path.with_suffix(".sha256").read_text():
        raise ValueError("Changed checkpoint")
    return torch.load(path,map_location="cpu",weights_only=True)


def load_state(root,seed,pilot=False):
    return _load(_file(root,seed,pilot,"neural"))


def _center(x):
    mu=x.mean(0)
    return mu,(x-mu).square().mean().sqrt().clamp_min(1e-8)


def _std(x,stats):
    return (x-stats[0])/stats[1]


def _layers(net):
    return [(m.weight.detach().cpu(),m.bias.detach().cpu()) for m in net if isinstance(m,nn.Linear)]


def _fit(net,x,y,v,t,seed,pilot):
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01,fused=x.is_cuda)
    rng=torch.Generator(device=x.device).manual_seed(seed)
    best=math.inf
    stale=0
    history=[]
    for epoch in range(2 if pilot else 12):
        total=x.new_zeros(())
        for ix in torch.randperm(len(x),device=x.device,generator=rng).split(2048):
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(net(x[ix]),y[ix])
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ix)
        with torch.no_grad():
            score=float(F.mse_loss(net(v),t))
        if not math.isfinite(score):
            raise FloatingPointError("Invalid validation loss")
        history.append([float(total)/len(x),score])
        if score<best:
            best=score
            saved={k:p.clone() for k,p in net.state_dict().items()}
            stale=0
        else:
            stale+=1
            if stale==3:
                break
    net.load_state_dict(saved)
    return dict(history=history,selected_epoch=len(history)-stale,
                converged=stale>=3 or (len(history)>=4 and score>=.99*history[-4][1]))


def _ridge(x,y,v,t):
    # Solve using double sufficient statistics and an unpenalized intercept.
    mx,my=x.mean(0).double(),y.mean(0).double()
    gram=torch.zeros((x.size(1),x.size(1)),dtype=torch.float64,device=x.device)
    cross=torch.zeros((x.size(1),y.size(1)),dtype=torch.float64,device=x.device)
    for a,b in zip(x.split(16384),y.split(16384),strict=True):
        z=a.double()-mx
        gram.addmm_(z.T,z)
        cross.addmm_(z.T,b.double()-my)
    scores=[]
    best=math.inf
    eye=torch.eye(len(mx),dtype=torch.float64,device=x.device)
    for j in range(-7,0):
        alpha=10.**j
        w=torch.linalg.solve(gram+alpha*len(x)*eye,cross)
        bias=my-mx@w
        pair=w.T.contiguous().float(),bias.float()
        score=float(F.mse_loss(F.linear(v,*pair),t))
        scores.append([alpha,score])
        if score<best:
            best=score
            chosen=alpha
            weights=[tuple(a.cpu() for a in pair)]
    return weights,dict(grid=scores,alpha=chosen,converged=True)


def _meta(method,family,width=0,**info):
    return dict(method=method,family=family,width=width,**{"converged":None,**info})


def _name(meta):
    return f'{meta["method"]}-{meta["family"]}'+(f'-{meta["width"]}' if meta["width"] else '')


def _pairs(root,role,n,device):
    from . import data
    packet=data.load(root,role,n)
    x,y=(packet[k].reshape(-1,576).to(device=device,dtype=torch.float32) for k in ("h","u"))
    if x.shape!=y.shape or len(x)!=n:
        raise ValueError(role)
    return x,y


def train(root,seed,pilot=False):
    path=_file(root,seed,pilot,"neural")
    if path.with_suffix(".sha256").exists():
        return _load(path)
    torch.backends.cuda.matmul.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    n=SUB if pilot else 500000
    x,y=_pairs(root,"TRAIN",n,device)
    hs,us=_center(x),_center(y)
    x,y=_std(x,hs),_std(y,us)
    def pair(role,size):
        h,u=_pairs(root,role,size,device)
        return _std(h,hs),_std(u,us)
    v,t=pair("SELECT",8192)
    a,b=pair("FIT",n)
    c,e=pair("TUNE",8192)
    encoders,heads={},{}
    def put(meta,weights):
        heads[_name(meta)]=dict(meta=meta,weights=weights)
    for method in METHODS:
        torch.manual_seed(seed)
        if method=="RAW":
            z,q=a,c
        else:
            net=nn.Sequential(nn.Linear(576,1024),nn.ReLU(),
                              nn.Linear(1024,1152 if method=="JOINT" else 576)).to(device)
            info={}
            if method!="RANDOM":
                def target(h,u):
                    if method=="JOINT":
                        return torch.cat([h,u],dim=1)
                    return h if method=="SAE" else u
                info=_fit(net,x,target(x,y),v,target(v,t),seed,pilot)
            net.requires_grad_(False).eval()
            encoder,head=_layers(net)
            record=dict(encoder=encoder,**info)
            if method in ("SAE","JOINT"):
                record["reconstruction"]=tuple(p[:576] for p in head)
            if method in ("TC","JOINT"):
                put(_meta(method,"native",**info),[tuple(p[-576:] for p in head)])
            encoders[method]=record
            z,q=net[:2](a),net[:2](c)
        for subset in (False,True):
            count=SUB if subset else n
            stats=z[:count].mean(0),z[:count].std(0,unbiased=False).clamp_min(.0001)
            features,valid=_std(z[:count],stats),_std(q,stats)
            def fresh(meta,weights):
                put(meta,weights)
                heads[_name(meta)]["stats"]=tuple(p.cpu() for p in stats)
            raw=method=="RAW"
            if raw and not subset:
                weights,info=_ridge(torch.cat([_std(x,stats),features]),torch.cat([y,b]),valid,e)
            else:
                weights,info=_ridge(features,b[:count],valid,e)
            fresh(_meta(method,"subaffine" if subset else "affine",**info),weights)
            for w in ((32,) if subset else WIDTHS):
                torch.manual_seed(seed)
                model=nn.Sequential(nn.Linear(features.size(1),w),nn.ReLU(),nn.Linear(w,576)).to(device)
                extra={}
                if raw:
                    extra["first"]=_fit(model,_std(x,stats),y,_std(v,stats),t,seed,pilot)
                info=_fit(model,features,b[:count],valid,e,seed+1,pilot)
                fresh(_meta(method,"submlp" if subset else "mlp",w,**extra,**info),_layers(model))
            del features
        del z,q
        print("Fitted",method,flush=True)
    torch.manual_seed(seed)
    twin=nn.Sequential(nn.Linear(576,1024),nn.ReLU(),nn.Linear(1024,32),nn.ReLU(),nn.Linear(32,576)).to(device)
    first=_fit(twin,x,y,v,t,seed,pilot)
    info=_fit(twin,a,b,c,e,seed+1,pilot)
    put(_meta("RAW","twin",32,first=first,**info),_layers(twin))
    state=dict(seed=seed,job=os.getenv("SLURM_JOB_ID"),heads=heads,encoders=encoders,
               hs=tuple(p.cpu() for p in hs),us=tuple(p.cpu() for p in us))
    _save(path,state)
    return state


class Predictor:
    def __init__(self,state,head):
        self.meta=head["meta"]
        self.hs,self.us=state["hs"],state["us"]
        self.encoder=state["encoders"].get(self.meta["method"],{})
        self.tree=head.get("tree")
        self.weights=head.get("weights",[])
        self.stats=head.get("stats")

    def to(self,device):
        def move(obj):
            if torch.is_tensor(obj):
                return obj.to(device)
            if isinstance(obj,dict):
                return {k:move(v) for k,v in obj.items()}
            if isinstance(obj,(tuple,list)):
                return tuple(map(move,obj))
            return obj
        for attr in ("hs","us","encoder","tree","weights","stats"):
            setattr(self,attr,move(getattr(self,attr)))
        return self

    def features(self,h):
        if not self.encoder:
            return h
        return F.linear(_std(h,self.hs),*self.encoder["encoder"]).relu()

    def reconstruct(self,h):
        return self.hs[0]+self.hs[1]*F.linear(self.features(h),*self.encoder["reconstruction"])

    @property
    def direction(self):
        if self.meta["family"]!="native":
            raise ValueError("Native head only")
        return self.us[1]*self.weights[0][0]

    def _route(self,z,trace):
        tree=self.tree
        idx=torch.zeros(z.shape[:-1],device=z.device,dtype=torch.long)
        path=[]
        for _ in range(self.meta["depth"]):
            left=tree["left"][idx]
            done=left<0
            if trace:
                path.append(idx.masked_fill(done,-1))
            col=tree["feature"][idx].clamp_min(0)
            val=z.gather(-1,col.unsqueeze(-1)).squeeze(-1)
            lower=val.double()<=tree["threshold"][idx]
            idx=torch.where(done,idx,torch.where(lower,left,tree["right"][idx]))
        return torch.stack(path,-1) if trace else tree["value"][idx]

    def paths(self,h):
        return self._route(self.features(h),True)

    def decode(self,z):
        if self.tree:
            return self._route(z,False)
        if not self.encoder:
            z=_std(z,self.hs)
        if self.stats:
            z=_std(z,self.stats)
        for weight in self.weights[:-1]:
            z=F.linear(z,*weight).relu()
        return self.us[0]+self.us[1]*F.linear(z,*self.weights[-1])

    def __call__(self,h):
        return self.decode(self.features(h))


def tree(root,seed,pilot=False):
    from sklearn.tree import DecisionTreeRegressor
    path=_file(root,seed,pilot,"trees")
    if path.with_suffix(".sha256").exists():
        return _load(path)
    state=load_state(root,seed,pilot)
    h,u=_pairs(root,"FIT",SUB if pilot else 500000,"cpu")
    h,u=h[:SUB].clone(),u[:SUB].clone()
    heads={}
    for method in METHODS:
        z=Predictor(state,state["heads"][method+"-affine"]).features(h)
        reg=DecisionTreeRegressor(max_leaf_nodes=max(CAPS),random_state=seed).fit(z.numpy(),u.numpy())
        t=reg.tree_
        # sklearn best-first appends each pair of children in split order.
        for cap in CAPS:
            size=2*cap-1
            if t.node_count<size:
                raise ValueError("Insufficient distinct leaves")
            left=t.children_left[:size].copy()
            right=t.children_right[:size].copy()
            leaf=(left<0)|(left>=size)
            left[leaf]=right[leaf]=-1
            col=t.feature[:size].copy()
            col[leaf]=-2
            depth=np.zeros(size,dtype=int)
            for j in range(size):
                if not leaf[j]:
                    if not j<left[j]<right[j]<size:
                        raise ValueError("Invalid split order")
                    depth[left[j]]=depth[right[j]]=depth[j]+1
            meta=_meta(method,"tree",cap,nodes=size,depth=int(depth.max()),leaves=int(leaf.sum()))
            arrays=dict(left=left,right=right,feature=col,threshold=t.threshold[:size].copy(),
                        value=t.value[:size,:,0].astype(np.float32))
            obj=dict(meta=meta,tree={k:torch.from_numpy(v) for k,v in arrays.items()})
            heads[_name(meta)]=obj
            if cap==max(CAPS):
                torch.testing.assert_close(Predictor(state,obj)(h),torch.from_numpy(reg.predict(z.numpy())).float())
        print("Verified CART",method,flush=True)
    result=dict(heads=heads,job=os.getenv("SLURM_JOB_ID"),seed=seed,
                neural=digest(_file(root,seed,pilot,"neural")))
    _save(path,result)
    return result


def predictors(root,seed,pilot=False):
    state=load_state(root,seed,pilot)
    trees=_load(_file(root,seed,pilot,"trees"))
    if trees["neural"]!=digest(_file(root,seed,pilot,"neural")):
        raise ValueError("Different dictionary")
    return {key:Predictor(state,head) for key,head in (state["heads"]|trees["heads"]).items()}
