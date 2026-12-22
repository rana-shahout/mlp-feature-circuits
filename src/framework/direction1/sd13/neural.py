"""SD1.3. Frozen layer 13 TC, JOINT and random ReLU features."""
from pathlib import Path

import torch
from torch.nn import functional as F

from ..scaling.train import norm, standard
from ..sd1.neural import Encoder, _cfg, _read, _save
from ..sd11.neural import WIDTH, path_for, token_projection, _deploy, _export, _fit
from . import data


def train(root, method, seed, n, pilot=False):
    if method not in ("TC","JOINT","RANDOM"):
        raise ValueError(method)
    path = path_for(root,method,seed,n,pilot)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix(".sha256").exists():
        _read(path)
        return path
    cfg = _cfg(n,pilot)
    supervised = method!="RANDOM"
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
