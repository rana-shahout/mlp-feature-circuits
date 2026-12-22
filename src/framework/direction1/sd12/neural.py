"""SD1.2. Single-position TC and random features, plus pooled RAW reference."""
from pathlib import Path

import torch
from torch.nn import functional as F

from ..scaling.train import norm, standard
from ..sd1.neural import Encoder, Probe, _cfg, _read, _save
from ..sd11.neural import WIDTH, path_for, token_projection, _deploy, _export, _fit
from . import data


def train(root, method, seed, n, pilot=False):
    if method not in ("TC","RANDOM"):
        raise ValueError(method)
    path = path_for(root,method,seed,n,pilot)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix(".sha256").exists():
        _read(path)
        return path
    cfg = _cfg(n,pilot)
    supervised = method=="TC"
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
    """Only eligible endpoints. CPU float32."""
    state = _read(Path(path))
    mu,inv = state["norm"]
    w = state["weights"]
    x = rows["h"]
    z = torch.empty((len(x),WIDTH),dtype=torch.float32)
    for i in range(0,len(x),8192):
        block = standard(x[i:i+8192].float(),(mu[:576],inv[:576]))
        z[i:i+8192] = F.linear(block,w["encoder.weight"],w["encoder.bias"]).relu()
    return z


def direct(root,n,seed,pilot=False):
    """Full-vocabulary width-128 MLP. Only h_t, two processed IDs and b."""
    scoring = "VAL" if n==500000 and not pilot else "SCREEN"
    path = path_for(root,"RAW",seed,n,pilot).parent/"pooled-mlp.pt"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix(".sha256").exists():
        state = _read(path)
        if state["split"] != scoring or state["seed"] != seed or state["n"] != n:
            raise ValueError("Direct checkpoint drift")
        return state["top1"].numpy()

    table = data.embedding(root)
    projected = (table @ token_projection()).cuda()
    table = table.cuda()
    def matrix(rows,count=None):
        ids = rows["history"][:count,-2:].cuda()
        b = rows["b"][:count].cuda()
        h = rows["h"][:count].cuda()
        return torch.cat([h,projected[ids].flatten(1),table[b]],1)
    def pair(split,count=None):
        rows = data.load(root,split,pilot)
        return matrix(rows,count),rows["y"][:count].long().cuda()

    torch.manual_seed(seed+1)
    net = Probe(576+256+576,True).cuda()
    cfg = _cfg(n,pilot)
    info = dict(seed=seed,n=n,split=scoring,cfg=cfg)
    for stage,source,evaluation,offset in (("training","TRAIN","SELECT",0),
                                          ("fitting","FIT","TUNE",1)):
        x,y = pair(source,n)
        vx,vy = pair(evaluation)
        if not offset:
            stats = norm(x)
            info["norm"] = tuple(v.cpu() for v in stats)
        info[stage] = _fit(net,(standard(x,stats),y),(standard(vx,stats),vy),
                           seed+offset,cfg,"direct-"+source,init=not offset)
        del x,y,vx,vy
    _deploy(net)
    info["weights"] = _export(net)
    with torch.no_grad():
        outs = []
        for x in matrix(data.load(root,scoring,pilot)).split(1024):
            logits = net(standard(x,stats))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Invalid direct reference")
            outs.append(logits.argmax(1).cpu())
        info["top1"] = torch.cat(outs)
    _save(path,info)
    return info["top1"].numpy()
