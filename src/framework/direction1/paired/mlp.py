"""Independent ground-truth readouts vectorized over candidate hidden widths.

FIT/TUNE/WIDTH and optional STUDENT_VAL/domain map to float32 [N,d] features
and int64 [N] binary labels. WIDTH and final assessment never rank checkpoints.
Every network has distinct parameters, optimizer moments and stopping history.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCH = 1024


def _normalize(data, device):
    z = np.asarray(data["FIT"][0])
    mu = z.mean(0, dtype=np.float64)
    std = z.std(0, dtype=np.float64)
    scale = np.maximum(std, .01)
    scale[np.ptp(z, axis=0) == 0] = 0
    inv = np.divide(1., scale, out=np.zeros_like(scale), where=scale > 0)
    mean = torch.as_tensor(mu, dtype=torch.float32, device=device)
    gain = torch.as_tensor(inv, dtype=torch.float32, device=device)
    splits = {}
    for role in ("FIT", "TUNE", "WIDTH", "STUDENT_VAL", "domain"):
        if role not in data:
            continue
        x, y = data[role]
        if x.shape != (len(y), len(mu)) or y.shape != (len(x),) or not len(y):
            raise ValueError("Invalid paired split shape")
        x = (torch.as_tensor(x, device=device, dtype=torch.float32) - mean) * gain
        y = torch.as_tensor(y, device=device)
        if y.dtype != torch.long or not ((y == 0) | (y == 1)).all() or not torch.isfinite(x).all():
            raise ValueError("Expected finite features and binary integer labels")
        splits[role] = x, y
    return splits, dict(mean=mean.tolist(), gain=gain.tolist())


def _initialize(d, widths, seed, device):
    padded = max(widths)
    params = [torch.zeros(len(widths), *shape) for shape in
              [(padded,d), (padded,), (2,padded), (2,)]]
    with torch.random.fork_rng(devices=[]):
        for i,w in enumerate(widths):
            torch.random.default_generator.manual_seed(seed)
            first, second = nn.Linear(d,w), nn.Linear(w,2)
            params[0][i,:w].copy_(first.weight.detach())
            params[1][i,:w].copy_(first.bias.detach())
            params[2][i,:,:w].copy_(second.weight.detach())
            params[3][i].copy_(second.bias.detach())
    return [nn.Parameter(p.to(device)) for p in params]


def _forward(x, params):
    # Extra units start at exactly zero. ReLU'(0)=0 and zero activations
    # keep both incoming and outgoing padded parameters fixed at zero.
    a,b,c,d = params
    h = torch.relu(torch.baddbmm(b[:,None,:], x.expand(len(a),-1,-1), a.transpose(1,2)))
    return torch.baddbmm(d[:,None,:], h, c.transpose(1,2)), h


@torch.no_grad()
def _score(pair, params):
    x,y = pair
    output = torch.cat([_forward(batch,params)[0] for batch in x.split(4096)], dim=1)
    target = y.expand(len(params[0]),-1)
    scores = (output.argmax(-1)==target).sum(1).tolist()
    losses = F.cross_entropy(output.flatten(0,1), target.reshape(-1),
                             reduction="none").reshape_as(target).mean(1).tolist()
    if not all(map(math.isfinite, losses)):
        raise FloatingPointError("Nonfinite validation loss")
    return [(s / len(y), l) for s,l in zip(scores, losses)]


def fit(data, widths, seed, epochs=200, lr=.003):
    widths = list(map(int,widths))
    if not widths or min(widths)<1 or len(set(widths))!=len(widths) or epochs<1 or lr<=0:
        raise ValueError("Invalid MLP configuration")
    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    splits, norm = _normalize(data, device)
    x,y = splits["FIT"]
    d = x.shape[1]
    params = _initialize(d,widths,seed,device)
    best = [p.detach().clone() for p in params]
    rate = x.new_tensor(lr) if gpu else lr
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0., fused=gpu, capturable=gpu)
    generator = torch.Generator(device=device).manual_seed(seed)
    count = len(widths)
    total = x.new_zeros(count)

    def update(idx):
        opt.zero_grad(set_to_none=True)
        logits = _forward(x[idx],params)[0]
        labels = y[idx].expand(count,-1)
        loss = F.cross_entropy(logits.flatten(0,1),labels.reshape(-1),
                               reduction="none").reshape_as(labels).sum(1)
        (loss.sum() / len(idx)).backward()
        opt.step()
        total.add_(loss.detach())

    static = torch.empty(BATCH, device=device, dtype=torch.long)
    graph = None
    histories = [[] for _ in widths]
    stopped = [False]*count
    selected = [None]*count
    for epoch in range(1,epochs+1):
        if epoch==epochs//2+1 and epoch>1:
            if gpu:
                rate.fill_(lr*.2)
            else:
                opt.param_groups[0]["lr"] = lr*.2
        total.zero_()
        for idx in torch.randperm(len(x),device=device,generator=generator).split(BATCH):
            if not gpu or epoch==1 or len(idx)!=BATCH:
                update(idx)
                continue
            static.copy_(idx)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(static)
            graph.replay()
        if epoch%5 and epoch!=epochs:
            continue
        if int(opt.state[params[0]]["step"]) != epoch*math.ceil(len(x)/BATCH):
            raise RuntimeError("Unexpected update count")
        training = (total/len(x)).tolist()
        for i,(accuracy,loss) in enumerate(_score(splits["TUNE"],params)):
            if stopped[i]:
                continue
            row = dict(epoch=epoch,accuracy=accuracy,loss=loss,train_loss=training[i])
            histories[i].append(row)
            old = selected[i]
            if old is None or (-accuracy,loss)<(-old["accuracy"],old["loss"]):
                selected[i] = row
                for dst,p in zip(best,params):
                    dst[i].copy_(p[i].detach())
            elif epoch-old["epoch"]>=40:
                # Other models may keep updating. This slot's frozen best
                # state is never changed after patience has elapsed.
                stopped[i] = True
        if all(stopped):
            break
    scores = {role:_score(splits[role],best) for role in ("WIDTH","STUDENT_VAL","domain")
              if role in splits}
    active = torch.zeros(count,max(widths),device=device,dtype=torch.bool)
    for batch in x.split(4096):
        active |= (_forward(batch,best)[1]>0).any(1)
    dead = [int(w)-n for w,n in zip(widths,active.sum(1).tolist())]
    a,b,c,e = [p.cpu() for p in best]
    records = {}
    for i,w in enumerate(widths):
        acc = scores["STUDENT_VAL"][i][0] if "STUDENT_VAL" in scores else None
        domain = scores["domain"][i][0] if "domain" in scores else None
        end = histories[i][-1]["epoch"]
        pick = selected[i]
        records[w] = dict(width=w,seed=seed,accuracy=acc,screening=scores["WIDTH"][i][0],
            tune=pick["accuracy"],exact=bool(acc==1 and domain in (1,None)),domain_accuracy=domain,
            params=(d+3)*w+2,macs=(d+2)*w,dead=dead[i],epochs=end,best_epoch=pick["epoch"],
            steps=end*math.ceil(len(x)/BATCH),early_stop=stopped[i] and end<epochs,
            converged=pick["accuracy"]==1 or end-pick["epoch"]>=10,
            history=histories[i],normalization=norm,lr=lr,batch=BATCH,
            weights=[a[i,:w].tolist(),b[i,:w].tolist(),c[i,:,:w].tolist(),e[i].tolist()])
    return records
