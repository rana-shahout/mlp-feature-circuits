"""SD1.1. Only y is supervised. Only normalized layer-13 inputs enter E.

For each eligible position the probe concatenates z_t or chronological Z/H,
optional ordered fixed X embeddings, and the full b embedding (always last).
Projection of X uses fixed orthonormal columns. No row of the vocabulary
classifier is dropped. Save vocabulary parameters in bfloat16 and evaluate
their round trip in float32. Standardization uses only fitting positions.
"""
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ..artifacts import digest
from ..scaling.train import norm, standard
from ..sd1.neural import Encoder, Probe, _cfg, _read, _save, _weights
from . import data

WIDTH = 512
LENGTHS = (1, 2, 3, 5, 8, 16)


def path_for(root, method, seed, n, pilot=False):
    prefix = "pilot-" if pilot else ""
    return Path(root)/"neural"/f"{prefix}{method}-{seed}-{n}"/"encoder.pt"


def token_projection():
    rng = torch.Generator().manual_seed(71389)
    q, r = torch.linalg.qr(torch.randn(576, 128, dtype=torch.float64, generator=rng))
    return (q * r.diagonal().sign()).float()


def _deploy(net):
    if net.head is not None:
        with torch.no_grad():
            for p in net.head.parameters():
                p.copy_(p.bfloat16().float())


def _export(net):
    return {k: (p.bfloat16() if k.startswith("head.") else p) for k,p in _weights(net).items()}


def _fit(net, train, valid, seed, cfg, tag, init=True):
    """Use SD1 selection rules with indexed minibatches and per-epoch diagnostics."""
    x,y = train
    vx,vy = valid
    batch = cfg["batch"]
    if init and net.head is not None:
        with torch.no_grad():
            net.head.bias.copy_(torch.bincount(y, minlength=49152).float().add_(.01).log_())
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=.01, fused=True)
    rng = torch.Generator(device=y.device).manual_seed(seed)
    history, best, stale = [], math.inf, 0

    @torch.no_grad()
    def agreement(x, y):
        if net.head is None:
            return None
        z = x[:batch]
        if isinstance(net, Encoder):
            z = net.head(torch.cat([net.encoder(z[:, :576]).relu(), z[:, 576:]], 1))
        else:
            z = net(z)
        return float((z.argmax(1)==y[:batch]).float().mean())

    for epoch in range(1, cfg["epochs"]+1):
        total = torch.zeros((), device=y.device)
        for ix in torch.randperm(len(y), device=y.device, generator=rng).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[ix], y[ix])
            loss.backward()
            opt.step()
            total += loss.detach()*len(ix)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            val = float(sum(net.loss(vx[i:i+batch], vy[i:i+batch])*len(vy[i:i+batch])
                            for i in range(0,len(vy),batch))/len(vy))
        tr = float(total/len(y))
        if not math.isfinite(tr+val):
            raise FloatingPointError(tag)
        row = dict(epoch=epoch, train=tr, tune=val, train_agreement=agreement(x,y),
                   tune_agreement=agreement(vx,vy))
        print(tag, row, flush=True)
        history.append(row)
        if val < best:
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
            chosen, best, stale = row, val, 0
        else:
            stale += 1
            if stale >= 3:
                break
    net.load_state_dict(state)
    return dict(history=history, epoch=chosen["epoch"], steps=len(history)*math.ceil(len(y)/batch),
                converged=stale>=3 or (len(history)>=4 and history[-1]["tune"]>=history[-4]["tune"]*.99),
                overfit=any(v["epoch"]>chosen["epoch"] and v["tune"]>best*1.01 and
                            v["train"]<chosen["train"] for v in history))


def train(root, method, seed, n, pilot=False):
    if method not in ("TC","JOINT","SAE","RANDOM"):
        raise ValueError(method)
    path = path_for(root,method,seed,n,pilot)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix(".sha256").exists():
        _read(path)
        return path
    cfg = _cfg(n,pilot)
    supervised = method in ("TC","JOINT")
    table = data.embedding(root) if supervised else None
    def pair(split,count=None):
        rows = data.load(root,split,pilot)
        x = rows["h"][:count].float()
        if supervised:
            x = torch.cat([x,table[rows["b"][:count]]],1)
        if count and len(x)!=count:
            raise ValueError("Insufficient training rows")
        return x.cuda(), (rows["y"][:count].long().cuda() if supervised else
                          torch.zeros(len(x),dtype=torch.long,device="cuda"))
    torch.manual_seed(seed)
    net = Encoder(method,WIDTH,"B").cuda()
    x,y = pair("TRAIN",n)
    stats = norm(x)
    state = dict(method=method,seed=seed,n=n,pilot=pilot,cfg=cfg,norm=tuple(v.cpu() for v in stats))
    if method!="RANDOM":
        vx,vy = pair("SELECT")
        state["training"] = _fit(net,(standard(x,stats),y),(standard(vx,stats),vy),seed,cfg,path.parent.name)
    _deploy(net)
    state["weights"] = _export(net)
    _save(path,state)
    return path


@torch.no_grad()
def transform(path, rows):
    """All positions, including positions ineligible as endpoints. CPU float32."""
    state = _read(Path(path))
    mu,inv = state["norm"]
    w = state["weights"]
    x = rows["all_h"]
    z = torch.empty((len(x),WIDTH),dtype=torch.float32)
    for i in range(0,len(x),8192):
        block = standard(x[i:i+8192].float(),(mu[:576],inv[:576]))
        z[i:i+8192] = F.linear(block,w["encoder.weight"],w["encoder.bias"]).relu()
    return z


class History:
    """Materialize only requested rows. Position index is into unfiltered h."""
    def __init__(self, rows, arm, L, table, projected, path, count=None, device="cuda"):
        self.arm,self.L = arm,L
        self.ids = rows["history"][:count,-L:].long().to(device)
        self.end = rows["index"][:count].long().to(device)
        self.b = rows["b"][:count].long().to(device)
        if (self.end%32 < L-1).any() or (count and len(self.end)!=count):
            raise ValueError("Invalid temporal sample")
        self.table,self.projected = table,projected
        if arm!="E":
            matrix = transform(path,rows) if path else rows["all_h"]
            self.matrix = matrix[:int(self.end.max())+1].to(device)
            self.offset = torch.arange(1-(1 if arm in ("Current","A") else L),1,device=device)
        self.stats = None

    def __getitem__(self, ix):
        groups = []
        if self.arm!="E":
            groups.append(self.matrix[self.end[ix,None]+self.offset].flatten(1))
        if self.arm in ("A","C","E","F"):
            groups.append(self.projected[self.ids[ix]].flatten(1))
        groups.append(self.table[self.b[ix]])
        x = torch.cat(groups,1)
        return standard(x,self.stats) if self.stats is not None else x

    def moments(self):
        total, squares = 0,0
        for i in range(0,len(self.end),2048):
            x = self[i:i+2048]
            total = total+x.sum(0,dtype=torch.float64)
            squares = squares+x.square().sum(0,dtype=torch.float64)
        mu = total/len(self.end)
        inv = (squares/len(self.end)-mu.square()).clamp_min(.0001).rsqrt()
        return mu.float(),inv.float()


@torch.no_grad()
def rank(fn, x):
    out = []
    for i in range(0,len(x.end),1024):
        scores = fn(x[i:i+1024]).float()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite scores")
        ids = []
        for _ in range(5):
            idx = scores.argmax(1,keepdim=True)
            ids.append(idx)
            scores.scatter_(1,idx,-torch.inf)
        out.append(torch.cat(ids,1).cpu())
    return torch.cat(out)


def heads(root, method, arm, L, seed, n, pilot=False):
    if L not in LENGTHS or arm not in ("Current","A","B","C","D","E","F"):
        raise ValueError((arm,L))
    if arm=="Current":
        L=1
    if L==1:
        arm={"B":"Current","C":"A"}.get(arm,arm)
    base = path_for(root,method,seed,n,pilot)
    base.parent.mkdir(parents=True,exist_ok=True)
    direct = arm in ("D","E","F")
    if direct and method!=("TOKEN" if arm=="E" else "RAW"):
        raise ValueError(method)
    path = None if direct else base
    parent = digest(path) if path else None
    table = data.embedding(root).cuda()
    projected = (table.cpu() @ token_projection()).cuda()
    def pair(split,count=None):
        rows = data.load(root,split,pilot)
        return (History(rows,arm,L,table,projected,path,count),rows["y"][:count].long().cuda())
    scoring = "VAL" if n==500000 and not pilot else "SCREEN"
    names=["mlp","affine"]
    if direct:
        names += ["pooled-mlp","pooled-affine"]
    if arm=="Current" and method in ("TC","JOINT"):
        names.append("native")
    fit = tune = score = None
    norms={}
    def run(name):
        nonlocal fit,tune,score
        out = base.parent/f"{arm}-{L}-{name}.pt"
        if out.with_suffix(".sha256").exists():
            state=_read(out)
            if state["encoder"]!=parent or state["split"]!=scoring:
                raise ValueError("Head drift")
            return state["top5"]
        info=dict(encoder=parent,split=scoring,arm=arm,L=L,method=method,seed=seed,n=n)
        if score is None:
            score = pair(scoring)[0]
        if name=="native":
            enc=_read(path)
            w=enc["weights"]
            mu,inv=enc["norm"]
            score.stats=None
            stats=(mu[576:].cuda(),inv[576:].cuda())
            weight,bias=w["head.weight"].float().cuda(),w["head.bias"].float().cuda()
            def fn(x):
                b=standard(x[:,WIDTH:],stats)
                return F.linear(torch.cat([x[:,:WIDTH],b],1),weight,bias)
            info["top5"]=rank(fn,score)
        else:
            if fit is None:
                fit,tune=pair("FIT",n),pair("TUNE")
            pooled=name.startswith("pooled-")
            pool="TRAIN" if pooled else "FIT"
            if pooled:
                train_pair,select_pair=pair("TRAIN",n),pair("SELECT")
            if pool not in norms:
                norms[pool]=(train_pair if pooled else fit)[0].moments()
            stats=norms[pool]
            d=len(stats[0])
            mlp=name.endswith("mlp")
            torch.manual_seed(seed+1)
            net=Probe(d,mlp).cuda()
            cfg=_cfg(n,pilot)
            if not mlp:
                cfg["lr"]*=min(1.,math.sqrt(1152/d))
            info.update(cfg=cfg,norm=tuple(v.cpu() for v in stats))
            fit[0].stats=tune[0].stats=score.stats=stats
            if pooled:
                train_pair[0].stats=select_pair[0].stats=stats
                info["training"]=_fit(net,train_pair,select_pair,seed,cfg,out.stem+"-TRAIN")
                del train_pair,select_pair
            info["fitting"]=_fit(net,fit,tune,seed+1,cfg,out.stem+"-FIT",init=not pooled)
            _deploy(net)
            info["top5"]=rank(net,score)
            info["weights"]=_export(net)
        _save(out,info)
        return info["top5"]
    return {name:run(name) for name in names}
