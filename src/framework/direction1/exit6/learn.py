"""Frozen MLP input [N,H] -> full tokenizer class IDs [N].

Only y is a training target. Full-model predictions are evaluated separately.
CART uses incremental Gini scores and stores only branch arrays and leaf IDs.
"""
import hashlib
import heapq
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dictionary.gates import batch_topk
from .cart import trees


def _best(x, y):
    """Exact split. Adding class j increases sum of squared counts by 2*c_j+1."""
    n = len(y)
    size = np.arange(1, n)
    counts = np.bincount(y)
    baseline = counts @ counts
    if baseline == n*n or n < 2:
        return None
    best = None
    for start in range(0, x.shape[1], 64):
        block = x[:, start:start+64].T
        order = np.argsort(block, axis=1)
        labels = y[order]
        values = np.take_along_axis(block, order, axis=1)
        by_label = np.argsort(labels, axis=1, kind="stable")
        sorted_y = np.take_along_axis(labels, by_label, axis=1)
        starts = np.ones_like(sorted_y, dtype=bool)
        starts[:, 1:] = sorted_y[:, 1:] != sorted_y[:, :-1]
        rank = np.arange(n) - np.maximum.accumulate(starts*np.arange(n), axis=1)
        prev = np.empty_like(rank)
        np.put_along_axis(prev, by_label, rank, axis=1)
        left = (2*prev+1).cumsum(1)[:, :-1]
        right = baseline - (2*(counts[labels]-prev)-1).cumsum(1)[:, :-1]
        gain = left/size + right/(n-size) - baseline/n
        gain[values[:, 1:] == values[:, :-1]] = -np.inf
        j, i = np.unravel_index(gain.argmax(), gain.shape)
        if np.isfinite(gain[j,i]) and (best is None or gain[j,i] > best[0]):
            best = float(gain[j,i]), int(start+j), float(values[j,i])
    return best


def reference_trees(x, y, caps, mode):
    """Best-first growth. All equal-depth cuts taken before expanding that level."""
    caps = sorted(caps)
    if not caps:
        return
    branches, queue = [], []

    def insert(ids, depth):
        i = len(branches)
        yy = y[ids]
        branches.append([0, 0., i, i, int(np.bincount(yy).argmax()), depth])
        if mode == "depth" and depth >= caps[-1]:
            return
        split = _best(x[ids], yy)
        if split:
            score, j, t = split
            heapq.heappush(queue, (depth if mode=="depth" else 0, -score, i, j, t, ids))

    insert(np.arange(len(y)), 0)
    for cap in caps:
        while queue and (queue[0][0] < cap if mode=="depth" else (len(branches)+1)//2 < cap):
            _, _, i, j, t, ids = heapq.heappop(queue)
            branches[i][:4] = [j, t, len(branches), len(branches)+1]
            take = x[ids, j] <= t
            for child in (ids[take], ids[~take]):
                insert(child, branches[i][5]+1)
        columns = list(zip(*branches))
        yield cap, dict(branches=[torch.tensor(c, dtype=torch.float32 if j==1 else torch.int32)
                                  for j,c in enumerate(columns[:5])], depth=max(columns[5]))


def _path(state, z, stats=False):
    coord, threshold, left, right, token = state["branches"]
    idx = torch.zeros(len(z), dtype=torch.long, device=z.device)
    rows = torch.arange(len(z), device=z.device)
    visited = []
    for _ in range(state["depth"]):
        col = coord[idx]
        if stats:
            visited.append(torch.where(left[idx]!=idx, col, -1))
        idx = torch.where(z[rows,col] <= threshold[idx], left[idx], right[idx]).long()
    result = token[idx].long()
    if not stats:
        return result
    paths = torch.stack(visited, 1).cpu().numpy() if visited else np.zeros((len(z),0))
    return dict(path=float((paths>=0).sum(1).mean()),
                distinct=float(np.mean([len(set(row)-{-1}) for row in paths])))


def encode(state, x):
    if "projection" not in state:
        return x.float()
    mu, scale, w, b = state["projection"]
    return F.threshold(F.linear((x.float()-mu)*scale, w, b), state["threshold"], 0.)


def _logits(state, z):
    if "scale" in state:
        mu, gain = state["scale"]
        z = (z-mu)*gain
    if "hidden" in state:
        z = F.linear(z, *state["hidden"]).relu()
    return F.linear(z, *state["output"])


def classify(state, z):
    return _path(state, z) if "branches" in state else _logits(state, z).argmax(1)


def predict(state, x):
    return classify(state, encode(state, x))


def _norm(x):
    return x.mean(0), x.std(0,unbiased=False).clamp_min(.01).reciprocal()


class _Model(nn.Module):
    def __init__(self, h, d, k, method, width, vocab, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.k = k
        self.threshold = 0.
        self.projection = nn.Linear(h,d) if d else None
        if d:
            nn.init.constant_(self.projection.bias, .75 if k else 0.)
        self.rec = nn.Linear(d,h) if method in ("SAE","JOINT") else None
        self.hidden = nn.Linear(d or h,width) if width else None
        self.output = nn.Linear(width or d or h,vocab) if method not in ("SAE","RANDOM") else None

    def forward(self,x):
        if self.projection is None:
            return x
        a = self.projection(x)
        if self.training and self.k:
            return batch_topk(a,self.k)
        return F.threshold(a,self.threshold,0.)

    def loss(self, x, y):
        z = self(x)
        mse = F.mse_loss(self.rec(z),x) if self.rec else None
        if self.output is None:
            return mse
        if self.hidden:
            z = self.hidden(z).relu()
        ce = F.cross_entropy(self.output(z), y)
        return .5*(ce/math.log(self.output.out_features)+mse) if mse is not None else ce

    @torch.no_grad()
    def calibrate(self,x):
        if self.k:
            flat = self.projection(x).flatten()
            t = flat.kthvalue(len(flat)-len(x)*self.k).values
            self.threshold = max(0.,float(t))


def _opt(net, data, fit, select, cfg, seed, penalty=0., affine=False):
    x, y = data[fit][:2]
    valid, target = data[select][:2]
    epochs = cfg["affine_epochs"] if affine else cfg["epochs"]
    batch = cfg["batch"]
    rng = torch.Generator(device=x.device).manual_seed(seed)
    if net.output is not None and not hasattr(net,"started"):
        with torch.no_grad():
            prior = torch.bincount(y,minlength=net.output.out_features).float().add_(.01).log_()
            net.output.bias.copy_(prior)
        net.started = True
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=penalty,fused=x.is_cuda)
    history = []
    best = None
    for epoch in range(1,epochs+1):
        net.train()
        for ids in torch.randperm(len(x),device=x.device,generator=rng).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[ids],y[ids])
            loss.backward()
            opt.step()
        net.eval()
        net.calibrate(data["TRAIN"][0])
        with torch.no_grad():
            value = float(sum(net.loss(a,b)*len(a) for a,b in
                              zip(valid.split(batch),target.split(batch),strict=True))/len(valid))
            if not math.isfinite(value):
                raise ValueError("Nonfinite development loss")
            history.append(value)
            if best is None or value < best["objective"]:
                best = dict(epoch=epoch,objective=value,threshold=net.threshold)
                weights = {k:v.clone() for k,v in net.state_dict().items()}
        if epoch-best["epoch"]>=3:
            break
    net.load_state_dict(weights)
    net.threshold = best["threshold"]
    best.update(history=history,cap_hit=len(history)==epochs,converged=len(history)>=4 and (
        best["epoch"] <= len(history)-3 or history[-1] >= .99*history[-4]))
    return best


def _extract(net,norm):
    state = {}
    if net.projection:
        state["projection"] = [*norm, *[v.detach() for v in net.projection.parameters()]]
        state["threshold"] = net.threshold
    return state


@torch.no_grad()
def _evaluate(state,x,y,full,batch):
    z = encode(state,x)
    vocab_stats = dict(ce=None,ppl=None,top5=None)
    if "branches" in state:
        pred = classify(state,z)
    else:
        predictions, loss, hits = [], 0., 0
        for a,b in zip(z.split(batch),y.split(batch),strict=True):
            logits = _logits(state,a)
            predictions.append(logits.argmax(1))
            loss += F.cross_entropy(logits,b,reduction="sum")
            hits += (logits.topk(5).indices==b[:,None]).any(1).sum()
        pred = torch.cat(predictions)
        ce = float(loss)/len(y)
        vocab_stats.update(ce=ce,ppl=math.exp(ce),top5=int(hits)/len(y))
    correct = (pred==y).cpu().numpy()
    return dict(accuracy=float(correct.mean()),agreement=int((pred==full).sum())/len(y),
                correct=np.packbits(correct).tobytes().hex(),tokens=int(pred.unique().numel()),
                **vocab_stats)


def _cost(state,k):
    params = macs = relu = gates = normalization = size = bias = 0
    result = {}
    for key in ("projection","hidden","output"):
        n = 0
        if key in state:
            w,b = state[key][-2:]
            n = w.numel()
            params += n+b.numel()
            bias += b.numel()
            if key == "hidden" or key == "projection" and not k:
                relu += b.numel()
            if key == "projection":
                if k:
                    gates = b.numel()
                normalization += 2*w.shape[1]
        result[dict(projection="encoder",hidden="hidden",output="vocab")[key]+"_macs"] = n
        macs += n
    if "scale" in state:
        normalization += 2*state["scale"][0].numel()
    for values in state.values():
        if isinstance(values,list):
            size += sum(t.numel()*t.element_size() for t in values)
    return dict(params=params,macs=macs,bytes=size+4*bool(gates),normalizations=normalization,
                bias_adds=bias,relu_ops=relu,gate_ops=gates,**result)


def run(data,method,d,k,seed,cfg,out,evaluation="SCREEN"):
    """Run one setting for one layer and seed. Input role -> (x,y,full_top1)."""
    if method not in {"RAW","SAE","TC","JOINT","RANDOM","DIRECT","COMPUTE"}:
        raise ValueError(method)
    if (not d)!=(method in {"RAW","COMPUTE"}) or (k and not 0<k<d):
        raise ValueError("Invalid dimensions")
    if evaluation not in {"SCREEN","VAL"}:
        raise ValueError(evaluation)
    start = time.monotonic()
    device = cfg.get("device","cuda" if torch.cuda.is_available() else "cpu")
    vocab = cfg.get("vocab",49152)
    batch = cfg["batch"]
    raw = {}
    for role in ("TRAIN","SELECT","FIT","TUNE",evaluation):
        x,y,full = data[role]
        x = torch.as_tensor(x,dtype=torch.float32,device=device).detach()
        y = torch.as_tensor(y,dtype=torch.long,device=device)
        full = torch.as_tensor(full,dtype=torch.long,device=device)
        if x.ndim!=2 or y.shape!=full.shape or y.shape!=(len(x),) or y.min()<0 or y.max()>=vocab:
            raise ValueError("Misaligned or invalid inputs")
        raw[role] = (x,y,full)
    h = raw["TRAIN"][0].shape[1]
    rows = []
    meta = dict(method=method,d=d,k=k,seed=seed,activity=None,dead=None,reconstruction=None,
                encoder_converged=None,threshold=None,encoder_history=None)
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)

    def standardized(samples,key):
        mu,gain = _norm(samples[key][0])
        return {r:((x-mu)*gain,y,f) for r,(x,y,f) in samples.items()}, (mu,gain)

    def fit(net,train,first=True,penalty=0.,affine=False):
        roles = ("TRAIN","SELECT") if first else ("FIT","TUNE")
        return _opt(net,train,*roles,cfg,seed+int(not first),penalty,affine)

    def emit(state,family,width=0,head=None,info=None,scale=None,cap="none",limit=0,extra=None):
        nonlocal start
        state = dict(state)
        if head is not None:
            for attr in ("hidden","output"):
                module = getattr(head,attr)
                if module:
                    state[attr] = [v.detach() for v in module.parameters()]
        if scale:
            state["scale"] = list(scale)
        row = dict(**meta,family=family,width=width,cap=cap,limit=limit,
                   converged=info["converged"] if info else None,training=info,
                   nodes=None,leaves=None,depth=None,path=None,distinct=None,ceiling=None,
                   checkpoint=None,sha256=None,**_cost(state,k))
        if extra:
            row.update(extra)
        row.update(_evaluate(state,*raw[evaluation],batch))
        if cfg.get("save",evaluation=="VAL"):
            path = out/f"{family}-{width}-{cap}-{limit}.pt"
            temp = path.with_suffix(".tmp")
            torch.save(state,temp)
            temp.replace(path)
            with path.open("rb") as f:
                row.update(checkpoint=str(path),sha256=hashlib.file_digest(f,"sha256").hexdigest())
        row["seconds"] = time.monotonic()-start
        start = time.monotonic()
        rows.append(row)

    train, norm = standardized(raw,"TRAIN")
    if method in ("DIRECT","COMPUTE"):
        for width in cfg["compute" if method=="COMPUTE" else "widths"]:
            net = _Model(h,d,k,method,width,vocab,seed).to(device)
            first = fit(net,train)
            second = fit(net,train,False)
            meta.update(encoder_history=first,encoder_converged=first["converged"])
            state = _extract(net,norm)
            if d:
                active = encode(state,raw[evaluation][0])>0
                meta.update(activity=int(active.sum())/len(active),
                            dead=int((~active.any(0)).sum())/d,threshold=net.threshold)
            emit(state,method.lower(),width,net,second,None if d else norm)
        return rows

    frozen, samples = {}, raw
    if d:
        net = _Model(h,d,k,method,0,vocab,seed).to(device)
        if method=="RANDOM":
            net.eval()
            net.calibrate(train["TRAIN"][0])
            info = None
        else:
            info = fit(net,train)
        net.eval().requires_grad_(False)
        frozen = _extract(net,norm)
        samples = {r:(encode(frozen,x),y,f) for r,(x,y,f) in raw.items()}
        z = samples[evaluation][0]
        meta.update(activity=int((z>0).sum())/len(z),dead=
                    int((~(z>0).any(0)).sum())/d,threshold=net.threshold,encoder_history=info,
                    encoder_converged=info["converged"] if info else None,
                    reconstruction=float(F.mse_loss(net.rec(z),train[evaluation][0])) if net.rec else None)
        if net.output:
            emit(frozen,"native",head=net,info=info)
    tuned, scale = standardized(samples,"FIT")
    best = None
    grid = []
    for penalty in cfg["penalties"]:
        probe = _Model(d or h,0,0,"probe",0,vocab,seed).to(device)
        trial = fit(probe,tuned,False,penalty,True)
        trial["penalty"] = penalty
        grid.append(trial)
        if best is None or trial["objective"] < best["objective"]:
            best, winner = trial, probe
    emit(frozen,"affine",head=winner,info=dict(best,grid=grid),scale=scale)
    del probe,winner
    for width in cfg["widths"]:
        head = _Model(d or h,0,0,"probe",width,vocab,seed).to(device)
        info = fit(head,tuned,False)
        emit(frozen,"mlp",width,head,info,scale)
    x,y,_ = samples["FIT"]
    x,y = x.cpu().numpy(), y.cpu().numpy()
    for cap,limits in (("depth",cfg["depths"]),("leaves",cfg["leaves"])):
        for limit,tree in trees(x,y,limits,cap):
            tree["branches"] = [a.to(device) for a in tree["branches"]]
            nodes = tree["branches"][0].numel()
            leaves = (nodes+1)//2
            hist = torch.bincount(samples[evaluation][1],minlength=vocab)
            ceiling = int(hist.topk(min(leaves,vocab)).values.sum())/int(hist.sum())
            extra = dict(nodes=nodes,leaves=leaves,depth=tree["depth"],ceiling=ceiling,
                         **_path(tree,samples[evaluation][0],True))
            emit(dict(frozen,**tree),"cart",cap=cap,limit=limit,extra=extra)
    return rows
