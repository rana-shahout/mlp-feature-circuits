"""Slurm worker entry points for the versioned recursive-majority experiment."""

import argparse
import os
from pathlib import Path
import resource
import time

import torch

from ..artifacts import digest, read_json, save_json
from ..cart import core
from ..run import cuda, lock
from . import data, dictionary, evaluation, teacher
from .plan import dictionary_dir, entries, read, teacher_dir


def train_teacher(raw,depth,seed,plan,manifest,device):
    path = teacher_dir(raw,depth,seed)
    path.mkdir(parents=True,exist_ok=True)
    with lock(path/".lock"):
        if (path/"done.json").exists():
            teacher.load(path,read_json(path/"done.json"),"cpu")
            return
        banks = [data.examples(raw/"data",name)[1:] for name in ("teacher_train","teacher_val")]
        contract = dict(dataset_id=plan["dataset_id"],depth=depth,dimensions=plan["architectures"][depth],
                        seed=seed,version=1,revision=manifest["git_commit"],config=manifest["config_sha256"],
                        data=digest(raw/"data/manifest.json"))
        model,record = teacher.train(path,*banks,contract,plan,device)
        for split in ("fit","select","tree_val"):
            teacher.cache(path,raw/"data",model,record,split)
        if teacher.tensor_hash(model.state_dict())!=record["tensor_sha256"]:
            raise ValueError("Teacher weights changed during caching")
        save_json(path/"done.json",record|dict(job=os.environ.get("SLURM_JOB_ID")))


def train_dictionary(raw,plan,manifest,depth,mode,replica,coefficient,device):
    if replica>=0:
        coefficient = read_json(raw/f"t{depth}"/"recipes.json")[mode["name"]]
    path = dictionary_dir(raw,depth,mode,replica,coefficient)
    path.mkdir(parents=True,exist_ok=True)
    with lock(path/".lock"):
        outcome = path/"metrics.json"
        if outcome.exists():
            return
        if coefficient is None:
            save_json(outcome,{"failure":"No usable development encoder"})
            return
        seed = plan["dev_teacher"] if replica<0 else plan["teachers"][replica]
        td = teacher_dir(raw,depth,seed)
        record = read_json(td/"done.json")
        model = teacher.load(td,record,device)
        contract = dict(dataset_id=plan["dataset_id"],version=1,depth=depth,dimensions=plan["architectures"][depth],
                        sites=mode["sites"],width=mode["width"],seed=plan["dev_dictionary"] if replica<0 else plan["dictionaries"][replica],
                        teacher=record["tensor_sha256"],teacher_seed=seed,coefficient=coefficient,
                        revision=manifest["git_commit"],config=manifest["config_sha256"],
                        splits={s:digest(td/f"{s}.json") for s in ("fit","select")})
        banks = [teacher.bank(td,s,device) for s in ("fit","select")]
        try:
            result = dictionary.trial(path,*banks,model,contract,plan)
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            save_json(outcome,dict(contract=contract,failure=str(error)))
            return
        if teacher.tensor_hash(model.state_dict())!=record["tensor_sha256"]:
            raise ValueError("Teacher changed during dictionary fitting")
        save_json(outcome,result|dict(export_sha256=digest(path/"encoder.pt"),checkpoint_sha256=digest(path/"state.pt"),
                                     job=os.environ.get("SLURM_JOB_ID")))


def pilot(raw,plan,device):
    """CUDA teacher and encoder smoke, plus full-row CPU CART resource profiles."""
    torch.manual_seed(plan["dev_teacher"])
    folder = raw/("gpu-pilot" if device.type=="cuda" else "cpu-pilot")
    folder.mkdir(exist_ok=True)
    model = teacher.Teacher(plan["architectures"][4]).to(device)
    if device.type=="cuda":
        x,y = data.examples(raw/"data","fit")[1:]
        tensor = torch.from_numpy(x[:4096]).to(device)
        initial = time.monotonic()
        opt = torch.optim.AdamW(model.parameters(),lr=plan["lr"])
        labels = torch.from_numpy(y[:len(tensor)]).to(device)
        for batch in torch.arange(len(tensor),device=device).split(512):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(tensor[batch]),labels[batch]).backward()
            opt.step()
        with torch.no_grad():
            banks = model.sites(tensor,3)|dict(y=model(tensor),labels=labels)
        settings = plan|dict(steps=192,lr_warmup=16,sparsity_warmup=32,evaluate=64)
        spec = dict(seed=plan["dev_dictionary"],sites=["x","h1","h2","h3"],width=512,dimensions=model.dimensions,
                    coefficient=.003,stage="pilot",config=digest(raw/"config.yaml"))
        dictionary.trial(folder,banks,banks,model,spec,settings)
        save_json(folder/"done.json",dict(seconds=time.monotonic()-initial,peak_gpu=torch.cuda.max_memory_allocated(),
                                        device=torch.cuda.get_device_name()))
    else:
        seed = plan["dev_teacher"]
        td = teacher_dir(raw,4,seed)
        cache = teacher.bank(td,"fit")
        raw_x = evaluation.features(cache,dict(sites=["x","h1","h2","h3"],width=0))
        logits = cache["y"].numpy()
        v = evaluation.positive_variance(logits)
        results = []
        for opts in ({"max_depth":4},{"max_leaf_nodes":256},{}):
            start = time.monotonic()
            tree = core.fit(raw_x,logits,opts,plan["dev_cart"],v)
            results.append(dict(seconds=time.monotonic()-start,nodes=tree.tree_.node_count,options=opts))
        save_json(folder/"done.json",dict(points=results,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                        dimensions=list(raw_x.shape)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("stage")
    parser.add_argument("depth",type=int,nargs="?",default=4)
    parser.add_argument("index",type=int,nargs="?",default=0)
    args = parser.parse_args()
    raw,stage,depth,index = args.raw,args.stage,args.depth,args.index
    plan,manifest = read(raw)
    if stage=="audit":
        data.audit(raw/"data",plan)
        save_json(raw/"audit.json",{"split_manifest":digest(raw/"data/manifest.json")})
    elif stage in ("gpu-pilot","cpu-pilot"):
        pilot(raw,plan,cuda() if stage=="gpu-pilot" else torch.device("cpu"))
    elif stage=="teacher":
        train_teacher(raw,depth,entries(plan,depth,stage)[index],plan,manifest,cuda())
    elif stage in ("development","confirmation","development-group","confirmation-group"):
        phase = stage.split("-")[0]
        trials = entries(plan,depth,phase)
        if stage=="development-group":
            n = len(plan["lambdas"])
            work = trials[index*n:(index+1)*n]
        elif stage=="confirmation-group":
            work = [item for item in trials if item[2]==index]
        else:
            work = [trials[index]]
        device = cuda()
        for mode,coefficient,replica in work:
            train_dictionary(raw,plan,manifest,depth,mode,replica,coefficient,device)
    elif stage=="probes":
        mode,coefficient,_ = entries(plan,depth,"development")[index]
        evaluation.probes(raw,plan,depth,mode,coefficient)
    elif stage=="recipes":
        evaluation.recipes(raw,plan,depth)
    elif stage=="seal":
        evaluation.seal(raw,plan,manifest,depth)
    elif stage in ("cart","test"):
        mode,_,replica = entries(plan,depth,"cart")[index]
        folder = evaluation.cart_dir(raw,depth,mode,replica)
        folder.mkdir(parents=True,exist_ok=True)
        with lock(folder/f".{stage}.lock"):
            if stage=="cart":
                evaluation.validate(raw,plan,depth,mode,replica)
            elif not (folder/"test.json").exists():
                evaluation.heldout(raw,plan,depth,mode,replica)
    elif stage=="report":
        from .report import publish

        publish(raw,plan,manifest)
    else:
        raise ValueError(f"Unknown stage {stage}")


if __name__=="__main__":
    main()
