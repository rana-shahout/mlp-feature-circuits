"""Official MNIST development split and frozen two-affine teacher."""

import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch.nn import functional as F

from src.models import OriginalMLP
from ..artifacts import atomic, digest, read_json, save_json
from ..training import cpu_state, save_torch


FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def sources(directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, checksum in FILES.items():
        path = directory / name

        def valid(p):
            return hashlib.md5(p.read_bytes()).hexdigest() == checksum

        if not path.exists():
            def download(temp):
                with urlopen(URL + name, timeout=45) as response:
                    temp.write_bytes(response.read())
                if not valid(temp):
                    raise ValueError(f"Wrong official MNIST digest: {name}")
            atomic(path, download)
        if not valid(path):
            raise ValueError(f"Wrong official MNIST digest: {name}")
        paths[name] = path
    return paths


def grouped_indices(images, seed, fit_n, select_n):
    """Keep pixel-identical source rows together, with deterministic order."""
    _, codes = np.unique(images,axis=0,return_inverse=True)
    order=np.argsort(codes,kind="stable")
    groups=np.split(order,np.flatnonzero(np.diff(codes[order]))+1)
    rng=np.random.default_rng(seed)
    arrangement=rng.permutation(len(groups))
    assembled=[[],[],[]]
    sizes=[0,0,0]
    for i in arrangement:
        part=0 if sizes[0]<fit_n else 1 if sizes[1]<select_n else 2
        assembled[part].append(groups[i])
        sizes[part]+=len(groups[i])
    return [np.concatenate(v) if v else np.empty(0,dtype=int) for v in assembled]


def prepare(raw, directory, seed):
    paths=sources(directory)
    images=gzip.decompress(paths["train-images-idx3-ubyte.gz"].read_bytes())
    labels=gzip.decompress(paths["train-labels-idx1-ubyte.gz"].read_bytes())
    assert struct.unpack(">4I",images[:16])==(2051,60000,28,28)
    assert struct.unpack(">2I",labels[:8])==(2049,60000)
    x=np.frombuffer(images,np.uint8,offset=16).reshape(60000,784)
    y=np.frombuffer(labels,np.uint8,offset=8)
    ids=grouped_indices(x,seed,50000,5000)
    hashes={}
    splits={}
    for name,i in zip(("fit","select","tree-validation-reserved"),ids):
        file=raw/f"mnist-{name}.npz"
        def write(temp):
            with temp.open("wb") as f:
                np.savez(f,x=x[i],y=y[i],source_ids=i)
        atomic(file,write)
        hashes[name]=digest(file)
        splits[name]=dict(rows=len(i),unique=len(np.unique(x[i],axis=0)),
                          classes=np.bincount(y[i],minlength=10).tolist())
    save_json(raw/"mnist-data.json",dict(schema=1,image_shape=[28,28],seed=seed,
              preprocessing="flatten row-major uint8 / 255",hashes=hashes,splits=splits,
              official_test=dict(rows=10000,source_ids="official t10k rows 0 through 9999; unopened"),
              source_files={k:dict(path=str(v),sha256=digest(v)) for k,v in paths.items()}))


def development_split(raw, name):
    if name not in ("fit","select"):
        raise ValueError("Only FIT and SELECT may be used for MNIST development")
    data=read_json(raw/"mnist-data.json")
    path=raw/f"mnist-{name}.npz"
    if digest(path)!=data["hashes"][name]:
        raise ValueError("MNIST development split hash changed")
    with np.load(path,allow_pickle=False) as bank:
        return torch.from_numpy(bank["x"].astype(np.float32)/255),torch.from_numpy(bank["y"].astype(np.int64)),bank["source_ids"]


def train_teacher(raw, plan, device):
    paths=raw/"mnist-teacher-state.pt"
    final=raw/"mnist-teacher.json"
    if final.exists():
        if read_json(final)["status"]!="ready":
            raise RuntimeError("MNIST teacher failed its SELECT readiness target")
        return
    xf,yf,_=development_split(raw,"fit")
    xs,ys,_=development_split(raw,"select")
    xf,yf,xs,ys=[z.to(device) for z in (xf,yf,xs,ys)]
    torch.manual_seed(plan["seed"])
    model=OriginalMLP(784,plan["hidden"],10).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan["lr"])
    rng=torch.Generator(device=device).manual_seed(plan["seed"])
    history=[]
    best=None
    identity=dict(plan=plan,data=read_json(raw/"mnist-data.json")["hashes"])
    if paths.exists():
        state=torch.load(paths,map_location="cpu",weights_only=True)
        if state["identity"]!=identity:
            raise ValueError("MNIST teacher resume identity differs")
        model.load_state_dict(state["current"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["sampler"])
        history,best=state["history"],state["best"]
    for epoch in range(len(history)+1,plan["epochs"]+1):
        for i in torch.randperm(len(xf),device=device,generator=rng).split(plan["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(xf[i]),yf[i])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred=model(xs)
            correct=pred.argmax(1)==ys
            acc=float(correct.float().mean())
            balanced=float(torch.stack([correct[ys==k].float().mean() for k in range(10)]).mean())
            history.append(dict(epoch=epoch,accuracy=acc,balanced_accuracy=balanced,
                                select_cross_entropy=float(F.cross_entropy(pred,ys))))
            if best is None or balanced>best["balanced"]:
                best=dict(weights=cpu_state(model),balanced=balanced,epoch=epoch)
        save_torch(paths,dict(identity=identity,current=cpu_state(model),optimizer=optimizer.state_dict(),
                              sampler=rng.get_state(),history=history,best=best))
    model.load_state_dict(best["weights"])
    model.eval().requires_grad_(False)
    checkpoint=raw/"mnist-teacher.pt"
    targets=raw/"mnist-targets.pt"
    save_torch(checkpoint,cpu_state(model))
    with torch.no_grad():
        save_torch(targets,dict(fit=model(xf).cpu(),select=model(xs).cpu()))
    ready=best["balanced"]>=plan["readiness"]
    save_json(final,dict(status="ready" if ready else "failed",architecture=[784,plan["hidden"],10],
                         identity=identity,history=history,selected_epoch=best["epoch"],
                         balanced_accuracy=best["balanced"],teacher_hash=digest(checkpoint),
                         target_hash=digest(targets)))
    if not ready:
        raise RuntimeError(f"MNIST teacher SELECT balanced accuracy {best['balanced']:.4f} below target")
