"""Dense teachers, epoch resume, and aligned affine-input caches."""

import hashlib
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import digest, read_json, save_json
from ..training import cpu_state, freeze, save_torch
from .data import examples


class Prefix(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a,b) for a,b in zip(dimensions, dimensions[1:]))

    def forward(self, x):
        views = {"x": x}
        for i, layer in enumerate(self.layers, 1):
            x = layer(x).relu()
            views[f"h{i}"] = x
        return views


class Teacher(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.dimensions = list(dimensions)
        self.layers = nn.ModuleList(nn.Linear(a,b) for a,b in zip(dimensions, dimensions[1:]))

    def sites(self, x, stop):
        if not 0 <= stop < len(self.layers):
            raise ValueError("Invalid prefix site")
        views = {"x": x}
        for i in range(stop):
            x = self.layers[i](x).relu()
            views[f"h{i+1}"] = x
        return views

    def forward(self, x):
        return self.layers[-1](self.sites(x,len(self.layers)-1)[f"h{len(self.layers)-1}"])

    def export_prefix(self, stop):
        prefix = Prefix(self.dimensions[:stop+1])
        for destination, source in zip(prefix.layers, self.layers):
            destination.load_state_dict(source.state_dict())
        return freeze(prefix)


def tensor_hash(state):
    sha = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        sha.update(f"{name}:{array.dtype}:{array.shape}\n".encode())
        sha.update(array.tobytes())
    return sha.hexdigest()


def load(path, identity, device):
    if digest(path/"state.pt") != identity["sha256"]:
        raise ValueError("Teacher checkpoint changed")
    state = torch.load(path/"state.pt", map_location="cpu", weights_only=True)
    if state["identity"] != identity["contract"] or tensor_hash(state["best"]) != identity["tensor_sha256"]:
        raise ValueError("Invalid teacher state identity")
    model = Teacher(state["identity"]["dimensions"]).to(device)
    model.load_state_dict(state["best"])
    return freeze(model)


def train(directory, fit, select, contract, plan, device):
    torch.manual_seed(contract["seed"])
    model = Teacher(contract["dimensions"]).to(device)
    x, y = (torch.as_tensor(a,device=device) for a in fit)
    sx, sy = (torch.as_tensor(a,device=device) for a in select)
    rng = torch.Generator(device=device).manual_seed(contract["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=0.)
    path = directory/"state.pt"
    history, best, rank = [], None, None
    if path.exists():
        saved = torch.load(path,weights_only=True,map_location="cpu")
        if saved["identity"] != contract:
            raise ValueError("Changed teacher training identity")
        model.load_state_dict(saved["last"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sampler"])
        history, best, rank = saved["history"], saved["best"], saved["rank"]
    epochs = plan["epochs"]
    for epoch in range(len(history)+1,epochs+1):
        start = time.monotonic()
        lr = plan["lr"]*(.1+.45*(1+math.cos(math.pi*(epoch-1)/max(1,epochs-1))))
        optimizer.param_groups[0]["lr"] = lr
        train_loss, correct = x.new_zeros(()), x.new_zeros(())
        for idx in torch.randperm(len(x),device=device,generator=rng).split(plan["batch"]):
            out = model(x[idx])
            loss = F.cross_entropy(out,y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            train_loss += loss.detach()*len(idx)
            correct += (out.detach().argmax(1)==y[idx]).sum()
        with torch.no_grad():
            out = torch.cat([model(chunk) for chunk in sx.split(2048)])
            p = out.argmax(1)
            confusion = torch.bincount(sy*2+p,minlength=4).reshape(2,2)
            acc = float((p==sy).double().mean())
            ce = float(F.cross_entropy(out,sy))
        key = (-acc,ce,epoch)
        last = cpu_state(model)
        if rank is None or key < rank:
            rank,best = key,last
        counts = confusion.sum(1)
        row = dict(epoch=epoch, lr=lr, train_accuracy=float(correct/len(x)),
                   train_loss=float(train_loss/len(x)), val_accuracy=acc, val_loss=ce,
                   balanced_accuracy=float((confusion.diag()[counts>0]/counts[counts>0]).double().mean()),
                   confusion=confusion.tolist(), seconds=time.monotonic()-start)
        history.append(row)
        save_torch(path,dict(identity=contract,best=best,last=last,optimizer=optimizer.state_dict(),
                            sampler=rng.get_state(),history=history,rank=rank))
        print(row,flush=True)
    model.load_state_dict(best)
    record = dict(contract=contract,sha256=digest(path),tensor_sha256=tensor_hash(best),selected=history[rank[2]-1],
                  history=history,qualified=-rank[0]>=plan["teacher_quality"],
                  class_counts=dict(train=torch.bincount(y,minlength=2).tolist(),val=torch.bincount(sy,minlength=2).tolist()),
                  parameters=sum(p.numel() for p in model.parameters()))
    return freeze(model), record


@torch.no_grad()
def cache(directory, source, model, record, split):
    path = directory/f"{split}.pt"
    info = directory/f"{split}.json"
    manifest = read_json(source/"manifest.json")
    spec = dict(teacher=record["tensor_sha256"], ids=manifest["splits"][split]["sha256"], dtype="float32",
                device=str(next(model.parameters()).device), precision=torch.get_float32_matmul_precision(),
                torch=str(torch.__version__), sites=["x",*[f"h{i}" for i in range(1,len(model.layers))]])
    if path.exists() and info.exists():
        if read_json(info) != dict(spec=spec,sha256=digest(path)):
            raise ValueError("Stale activation cache")
        return
    ids,x,t = examples(source,split)
    x = torch.from_numpy(x).to(next(model.parameters()).device)
    batches = []
    for chunk in x.split(2048):
        views = model.sites(chunk,len(model.layers)-1)
        batches.append({**views,"y":model.layers[-1](views[f"h{len(model.layers)-1}"])})
    seen = {}
    def capture(name):
        def hook(_, inputs):
            seen[name] = inputs[0]
        return hook
    hooks = [layer.register_forward_pre_hook(capture(site)) for layer,site in zip(model.layers,spec["sites"])]
    try:
        model(x[:64])
    finally:
        for handle in hooks:
            handle.remove()
    for site in spec["sites"]:
        torch.testing.assert_close(seen[site],batches[0][site][:64],rtol=1e-4,atol=2e-5)
    save_torch(path,dict(ids=torch.from_numpy(ids),labels=torch.from_numpy(t),
                        **{k:torch.cat([b[k] for b in batches]).cpu() for k in batches[0]}))
    save_json(info,dict(spec=spec,sha256=digest(path)))


def bank(directory, split, device="cpu"):
    path = directory/f"{split}.pt"
    info = read_json(directory/f"{split}.json")
    if digest(path)!=info["sha256"]:
        raise ValueError("Changed activation cache")
    return torch.load(path,map_location=device,weights_only=True)
