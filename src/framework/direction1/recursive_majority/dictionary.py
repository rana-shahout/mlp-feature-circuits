"""Output-supervised sparse projections over an explicit set of affine inputs."""

import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from ..dictionary.general_training import stability
from ..dictionary.two_encoder import statistics
from ..training import cpu_state, freeze, save_torch
from .teacher import Prefix


class Encoder(nn.Module):
    def __init__(self, sites, dimensions, width):
        super().__init__()
        if list(sites) != sorted(set(sites),key=lambda s: 0 if s=="x" else int(s[1:])) or not sites:
            raise ValueError("Expected an ordered set of affine input sites")
        self.sites = list(sites)
        self.blocks = nn.ModuleDict()
        for site in sites:
            index = site_index(site)
            if site != ("x" if index==0 else f"h{index}") or index>=len(dimensions)-1:
                raise ValueError(f"Invalid encoder site {site}")
            size = dimensions[index]
            self.blocks[site] = nn.Linear(size,width,bias=False)
            self.register_buffer(f"mean_{site}",torch.zeros(size))
            self.register_buffer(f"scale_{site}",torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(width))

    def normalized(self, views):
        return {site:(views[site]-getattr(self,f"mean_{site}"))/getattr(self,f"scale_{site}") for site in self.sites}

    def project(self, normalized, indices=None, omit=None):
        value = self.bias if indices is None else self.bias[indices]
        for site, block in self.blocks.items():
            if site != omit:
                weight = block.weight if indices is None else block.weight[indices]
                value = value + F.linear(normalized[site],weight)
        return value.relu()

    def forward(self, views, indices=None):
        return self.project(self.normalized(views),indices)

    @torch.no_grad()
    def fit_stats(self, views):
        for site in self.sites:
            mean,scale = statistics(views[site])
            getattr(self,f"mean_{site}").copy_(mean)
            getattr(self,f"scale_{site}").copy_(scale)


def site_index(site):
    if site=="x":
        return 0
    if not site.startswith("h") or not site[1:].isdigit() or int(site[1:])<1:
        raise ValueError(f"Invalid affine input site {site}")
    return int(site[1:])


class Dictionary(nn.Module):
    def __init__(self, sites, dimensions, width):
        super().__init__()
        self.encoder = Encoder(sites,dimensions,width)
        self.decoder = nn.Linear(width,2)
        self.register_buffer("mean_y",torch.zeros(2))
        self.register_buffer("scale_y",torch.ones(()))

    def penalty(self,z):
        return (z*torch.linalg.vector_norm(self.decoder.weight,dim=0)).sum(1).mean()


@torch.no_grad()
def score(model, data, detail=False, omit=None):
    views,y,labels = data
    width = len(model.encoder.bias)
    device = y.device
    counts = torch.zeros(width,dtype=torch.long,device=device)
    hist = counts.new_zeros(width+1)
    numbers = y.new_zeros(7,dtype=torch.float64)
    for start in range(0,len(y),2048):
        sl = slice(start,start+2048)
        x = {k:v[sl] for k,v in views.items()}
        z = model.encoder.project(x,omit=omit)
        p = model.decoder(z)*model.scale_y+model.mean_y
        active = z>0
        numbers[:5] += torch.stack((((p-y[sl])/model.scale_y).square().sum(),len(z)*model.penalty(z),
                                    active.sum(),(p.argmax(1)==y[sl].argmax(1)).sum(),
                                    (p.argmax(1)==labels[sl]).sum())).double()
        if detail:
            counts += active.sum(0)
            hist += torch.bincount(active.sum(1),minlength=width+1)
        if omit:
            full = model.encoder.project(x)
            numbers[5:] += torch.stack(((full-z).square().sum()/width,((full>0)!=active).sum())).double()
    nmse,penalty,l0,agreement,accuracy,code_mse,gate_changes = (numbers/len(y)).tolist()
    result = dict(nmse={"output":nmse},penalty=penalty,l0=l0,agreement=agreement,accuracy=accuracy)
    if detail:
        result.update(frequency=(counts/len(y)).tolist(),histogram=hist.tolist(),inactive=float((counts==0).float().mean()))
    if omit:
        result.update(code_mse=code_mse,gate_changes=gate_changes)
    return result


def optimize(fit, select, contract, plan, path, *, stop=None):
    seed, width, sites = (contract[k] for k in ("seed","width","sites"))
    coefficient = contract["coefficient"]
    cap,warmup = plan["steps"],plan["sparsity_warmup"]
    torch.manual_seed(seed)
    model = Dictionary(sites,contract["dimensions"],width).to(fit["y"])
    model.encoder.fit_stats(fit)
    mean,scale = statistics(fit["y"])
    model.mean_y.copy_(mean)
    model.scale_y.copy_(scale)
    banks = [(model.encoder.normalized(bank),bank["y"],bank["labels"]) for bank in (fit,select)]
    x, y, _ = banks[0]
    target = ((y-mean)/scale).detach()
    opt = torch.optim.AdamW(model.parameters(),lr=plan["lr"],weight_decay=0.)
    sampler = torch.Generator(device=y.device).manual_seed(seed)
    age = torch.zeros(width,device=y.device,dtype=torch.long)
    ever = torch.zeros_like(age,dtype=torch.bool)
    start,history,best,rank = 0,[],None,None
    if path.exists():
        saved = torch.load(path,map_location="cpu",weights_only=True)
        if saved["identity"]!=contract:
            raise ValueError("Incompatible dictionary checkpoint identity")
        model.load_state_dict(saved["last"])
        opt.load_state_dict(saved["optimizer"])
        sampler.set_state(saved["sampler"])
        age.copy_(saved["age"])
        ever.copy_(saved["ever"])
        start,history,best,rank = (saved[k] for k in ("step","history","best","rank"))
    batch = plan["batch"]
    offsets = torch.arange(1,batch+1,device=y.device)[:,None]
    last = min(cap,stop or cap)
    for step in range(start+1,last+1):
        idx = torch.randint(len(y),(batch,),generator=sampler,device=y.device)
        z = model.encoder.project({site:v[idx] for site,v in x.items()})
        strength = coefficient*min(1.,step/max(1,warmup))
        loss = (model.decoder(z)-target[idx]).square().sum(1).mean()+strength*model.penalty(z)
        lr = plan["lr"]*min(1.,step/plan["lr_warmup"])*(.1+.45*(1+math.cos(math.pi*step/cap)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            fired = torch.where(z>0,offsets,0).amax(0)
            age.copy_(torch.where(fired>0,batch-fired,age+batch))
            ever |= fired>0
        if step%plan["evaluate"]==0 or step==last:
            f,s = (score(model,bank) for bank in banks)
            nmse = s["nmse"]["output"]
            qualified = nmse<=plan["nmse_quality"] and abs(nmse-f["nmse"]["output"])<=plan["gap_quality"]
            key = (not qualified,nmse+coefficient*s["penalty"],step)
            state = cpu_state(model)
            if (coefficient==0 or step>=warmup) and (rank is None or key<rank):
                rank,best = key,dict(state=state,step=step,qualified=qualified,age=age.cpu().clone(),
                                     ever=ever.cpu().clone())
            history.append(dict(step=step,lr=lr,strength=strength,fit=f,select=s))
            saved = dict(identity=contract,step=step,last=state,optimizer=opt.state_dict(),sampler=sampler.get_state(),
                         age=age.cpu(),ever=ever.cpu(),best=best,history=history,rank=rank)
            save_torch(path,saved)
    return model,saved,banks


def trial(directory, fit, select, teacher, contract, plan):
    started = time.monotonic()
    model,state,banks = optimize(fit,select,contract,plan,directory/"state.pt")
    best = state["best"]
    model.load_state_dict(best["state"])
    selected_fit, selected = (score(model,bank,detail=True) for bank in banks)
    window = len(fit["y"])
    ablations = {site:score(model,banks[1],omit=site) for site in contract["sites"]} if len(contract["sites"])>1 else {}
    reasons = stability(state["history"],["output"],{"stable_points":4,"relative_change":.05},
                        plan["sparsity_warmup"] if contract["coefficient"] else 0)
    prefix = teacher.export_prefix(site_index(contract["sites"][-1]))
    save_torch(directory/"encoder.pt",dict(contract=contract,prefix=cpu_state(prefix),encoder=cpu_state(model.encoder)))
    return dict(contract=contract,fit=selected_fit,select=selected,step=best["step"],qualified=best["qualified"],
                dead=float((best["age"]>=window).float().mean()),never=float((~best["ever"]).float().mean()),
                dead_window=window,ablations=ablations,stability_reasons=reasons,history=state["history"],
                parameters=sum(p.numel() for p in model.parameters()),
                prefix_parameters=sum(p.numel() for p in prefix.parameters()),seconds=time.monotonic()-started)


def load_export(path, expected):
    payload = torch.load(path,map_location="cpu",weights_only=True)
    if payload["contract"]!=expected:
        raise ValueError("Incompatible encoder export")
    sites,dims,width = (expected[k] for k in ("sites","dimensions","width"))
    prefix = Prefix(dims[:site_index(sites[-1])+1])
    prefix.load_state_dict(payload["prefix"])
    encoder = Encoder(sites,dims,width)
    encoder.load_state_dict(payload["encoder"])
    return freeze(prefix),freeze(encoder)
