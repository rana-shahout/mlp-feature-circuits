"""Deterministic disjoint TinyStories draws. Every selected story supplies 32 targets."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..artifacts import atomic, digest, read_json, save_json
from ..exit6.data import require, VOCAB

N = 32
BASE = dict(TRAIN=100000, SELECT=8192, FIT=100000, TUNE=8192, SCREEN=8192, VAL=100000)
RANDOM = dict(BASE, TRAIN=1000000, FIT=1000000)
CONDITIONS = ("random","opening","c32","c128","c512")
CORPUS = "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443"
PRIOR = "7c1333fcaea33fe3cdaa860acc2f53e4849a02ab0f7522151f53cf51f95b0a34"


def count(condition,role):
    require(condition in CONDITIONS, "Unknown sample")
    return (RANDOM if condition=="random" else BASE)[role]


def documents(path):
    rest = b""
    with open(path,"rb") as src:
        while block:=src.read(4<<20):
            pieces = (rest+block).split(b"<|endoftext|>")
            rest = pieces.pop()
            for text in pieces:
                yield text.decode().strip()


def select(tokenizer, corpus, prior):
    """Use first complete eligible documents, then independently permute each pool."""
    old = [d for rows in prior["roles"].values() for d in rows]
    indices = {d["index"] for d in old}
    hashes = {d["sha256"] for d in old}
    special = set(tokenizer.all_special_ids)
    standard, long = [], []
    required = sum(RANDOM.values())//N
    extended = sum(BASE.values())//N
    coverage = {str(x):0 for x in (33,129,513,544)}
    scanned = 0
    unique = 0
    for i,text in enumerate(documents(corpus)):
        scanned += 1
        if i in indices or not text:
            continue
        key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if key in hashes:
            continue
        hashes.add(key)
        ids = tokenizer.backend_tokenizer.encode(text,add_special_tokens=False).ids
        if special.intersection(ids):
            continue
        unique += 1
        for bound in coverage:
            coverage[bound] += int(len(ids)>=int(bound))
        if len(ids)<N+1:
            continue
        if len(standard)<required:
            target = standard
        elif len(ids)>=512+N:
            target = long
        else:
            continue
        target.append((i,key,np.asarray(ids,dtype=np.int32)))
        if len(long)==extended:
            break
    stats = dict(scanned=scanned,unique_ordinary=unique,length_at_least=coverage,
                 ordinary_selected=len(standard),extended_selected=len(long))
    print("Coverage in scanned training prefix",stats,flush=True)
    require(len(standard)==required and len(long)==extended, f"Insufficient stories: {stats}")
    return standard,long,stats


def prepare(root,model_dir,corpus_path,prior_path):
    from transformers import AutoTokenizer
    root = Path(root)
    path = root/"samples.json"
    require(digest(corpus_path)==CORPUS and digest(prior_path)==PRIOR,"Source mismatch")
    if path.exists():
        meta = read_json(path)
        require(meta["corpus"]==CORPUS and meta["prior"]==PRIOR,"Existing source mismatch")
        for name,h in meta["files"].items():
            require(digest(root/name)==h,"Changed sample")
        return digest(path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    require(len(tokenizer)==VOCAB,"Tokenizer")
    prior = read_json(prior_path)
    normal,long,stats = select(tokenizer,corpus_path,prior)
    rng = np.random.default_rng(6101)
    files = {}
    for docs, sizes, name in ((normal,RANDOM,"ordinary"),(long,BASE,"extended")):
        rng.shuffle(docs)
        cursor = 0
        for role,n in sizes.items():
            chosen = docs[cursor:cursor+n//N]
            cursor += n//N
            num = len(chosen)
            ids = np.empty((num,N,513),np.int32) if name=="extended" else np.empty((num,33),np.int32)
            offsets = np.empty((num,N),np.int32)
            starts = np.empty((num,N+1),np.int32) if name=="ordinary" else None
            for j,(_,_,tokens) in enumerate(chosen):
                if name=="ordinary":
                    first = int(rng.integers(len(tokens)-N))
                    offsets[j] = first+np.arange(1,N+1)
                    ids[j] = tokens[first:first+N+1]
                    starts[j] = tokens[:N+1]
                else:
                    offsets[j] = np.sort(rng.choice(len(tokens)-512,N,replace=False))+512
                    ids[j] = tokens[offsets[j,:,None]+np.arange(-512,1)]
                require(np.array_equal(tokens[offsets[j]],ids[j,1:] if starts is not None
                                       else ids[j,:,-1]),"Label shift")
            entry = dict(ids=torch.from_numpy(ids),offsets=torch.from_numpy(offsets),
                         index=torch.tensor([x[0] for x in chosen]),sha256=[x[1] for x in chosen],
                         lengths=torch.tensor([len(x[2]) for x in chosen]))
            if starts is not None:
                entry["opening"]=torch.from_numpy(starts[:BASE[role]//N].copy())
            dest = root/f"{name}-{role}.pt"
            def dump(temp):
                with temp.open("wb") as stream:
                    torch.save(entry,stream)
            atomic(dest,dump)
            files[dest.name]=digest(dest)
    save_json(path,dict(files=files,coverage=stats,corpus=CORPUS,prior=PRIOR,seed=6101,
                        random=RANDOM,anchor=BASE))
    return digest(path)


def windows(root,condition,role,start=0,stop=None):
    """Return [batch, history+1] incl label. Context cohorts score last only."""
    root=Path(root)
    n=count(condition,role)
    if stop is None:
        stop=n
    require(0<=start<stop<=n and start%N==stop%N==0,"Shard boundaries")
    long=condition.startswith("c")
    f=root/(("extended" if long else "ordinary")+f"-{role}.pt")
    require(digest(f)==read_json(root/"samples.json")["files"][f.name],"Sample hash")
    packet=torch.load(f,weights_only=True,map_location="cpu",mmap=True)
    sl=slice(start//N,stop//N)
    ids=packet["opening" if condition=="opening" else "ids"][sl]
    if long:
        size=int(condition[1:])+1
        ids=ids[:,:,-size:].reshape(-1,size)
    docs=packet["index"][sl].repeat_interleave(N)
    require(ids.min()>=0 and ids.max()<VOCAB and len(docs)==stop-start,"Tokens")
    return ids.long(),docs


def labels(root,condition,role,start=0,stop=None):
    ids,docs=windows(root,condition,role,start,stop)
    y=ids[:,-1] if condition.startswith("c") else ids[:,1:].flatten()
    return y,docs
