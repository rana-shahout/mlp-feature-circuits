"""Locked SCREEN descriptions, VAL contrasts and single-context TC CART audit."""
import math
import os
from pathlib import Path

import torch

from ..artifacts import read_json

SEED = 621301
MODEL = Path(os.environ["MLP_MODEL_WEIGHTS"]) / "smollm2-135m-93efa2f"


def _inputs(root, role):
    from . import data, fit
    packet = data.load(root,role)
    models = fit.predictors(root,SEED)
    tc,tree = models["TC-native"],models["TC-tree-8"]
    z = tc.features(packet["h"])
    return packet,tc,tree,z


def _tags(ids):
    x = ids[:,:32]
    previous = torch.full_like(x,49152)
    previous[:,1:] = x[:,:-1]
    return {"token":x.flatten().long(),"after":previous.flatten().long()}


def _hypothesis(a, tags):
    threshold = float(torch.quantile(a,.95))
    strong = a>threshold
    if strong.sum()<10:
        return None
    candidates = []
    for kind, t in tags.items():
        count = torch.bincount(t,minlength=49153)
        high = torch.bincount(t[strong],minlength=49153)
        expected = count.double()*float(strong.double().mean())
        excess = (high-expected)/expected.clamp_min(1).sqrt()
        for j in torch.where((high>=10)&(high>=2*expected))[0].tolist():
            candidates.append((float(excess[j]),kind,j,int(high[j]),int(count[j])))
    if not candidates:
        return None
    score,kind,j,h,n = max(candidates)
    return dict(kind=kind,token=j,hits=h,n=n,cutoff=threshold,base=float(strong.double().mean()))


def _centered(x):
    x = x.double()
    x -= x.mean(0)
    return x / x.norm(dim=0).clamp_min(1e-12)


@torch.no_grad()
def selection(root):
    packet,tc,tree,z = _inputs(root,"SCREEN")
    freq = (z>0).double().mean(0)
    effect = z.double().square().mean(0).sqrt()*tc.direction.double().norm(dim=0)
    split = [int(j) for j in tree.tree["feature"] if int(j)>=0]
    choices = {split[0]:"root split"}
    for reason,scores,limit in [("frequent",freq,2),("large decoded RMS",effect,5)]:
        for j in torch.argsort(scores,descending=True,stable=True).tolist():
            if j not in choices and scores[j]>0:
                choices[j] = reason
            if len(choices)==limit:
                break
    if len(choices)!=5:
        raise ValueError("Insufficient active TC features")
    tags = _tags(packet["ids"])
    cols = list(dict.fromkeys([*choices,*split]))
    corr = _centered(z[:,cols]).T @ _centered(packet["g"])
    result = {}
    for i,j in enumerate(cols):
        units = torch.argsort(corr[i].abs(),descending=True,stable=True)[:3].tolist()
        control = min((k for k in range(len(freq)) if k not in choices),
                      key=lambda k:(abs(float(freq[k]-freq[j])),k))
        result[str(j)] = dict(id=j,reason=choices.get(j,"other split"),control=control,
                              frequency=float(freq[j]),control_frequency=float(freq[control]),
                              effect=float(effect[j]),hypothesis=_hypothesis(z[:,j],tags),
                              neurons=[dict(id=k,r=float(corr[i,k])) for k in units])
    return dict(seed=SEED,chosen=list(choices),descriptions=result)


def _meaning(item,tags,a,decode):
    hyp = item["hypothesis"]
    if not hyp:
        return "unclear","no strong development association"
    tag,tid = hyp["kind"],hyp["token"]
    phrase = "window start" if tid==49152 else f"{tag} {decode([tid])!r}"
    mask = tags[tag]==tid
    strong = a>hyp["cutoff"]
    h,n = int((mask&strong).sum()),int(mask.sum())
    base = float(strong.double().mean())
    confirmed = h>=10 and h>=2*n*base
    label = phrase if confirmed else "unclear"
    check = (f"{phrase} above SCREEN cutoff, {h}/{n} vs {100*base:.2f}% overall"
             + (" (enriched)" if confirmed else " (unconfirmed)"))
    return label,check


def _contexts(ids,a,decode):
    used = set()
    def pick(desc,num):
        contexts = []
        for idx in torch.argsort(a,descending=desc,stable=True).tolist():
            story,offset = divmod(idx,32)
            if story in used:
                continue
            if desc and float(a[idx])<=0:
                break
            used.add(story)
            word = decode([int(ids[story,offset])])
            text = decode(ids[story,:offset].tolist())
            contexts.append(f"{text} **⟦{word}⟧** [{float(a[idx]):.4g}, story {story}]")
            if len(contexts)==num:
                break
        return contexts
    high = pick(True,3)
    low = pick(False,1)
    return high,low[0]


def _trace(packet,tree,z,hyp,decode,rows):
    ids = packet["ids"][0]
    t = tree.tree
    nodes = []
    for i,j in enumerate(t["feature"]):
        if int(j)>=0:
            nodes.append(dict(id=i,feature=int(j),threshold=float(t["threshold"][i]),
                              left=int(t["left"][i]),right=int(t["right"][i])))
    node = 0
    path = []
    while int(t["feature"][node])>=0:
        j = int(t["feature"][node])
        a = float(z[31,j])
        threshold = float(t["threshold"][node])
        branch = "left" if a<=threshold else "right"
        path.append(dict(node=node,feature=j,value=a,threshold=threshold,
                         branch=branch,meaning=hyp[j][0]))
        node = int(t[branch][node])
    u = packet["u"][31]
    predicted = tree(packet["h"][31:32])[0]
    torch.testing.assert_close(t["value"][node].reshape(-1),predicted)
    error = float((predicted-u).square().sum())
    before,after = (rows[k]["example"] for k in ("intact","TC-tree-8"))
    if not math.isclose(error,after["sse"],rel_tol=1e-4,abs_tol=1e-6):
        raise ValueError("Tree trace differs from measured intervention")
    if int(ids[32])!=after["target"] or before["target"]!=after["target"]:
        raise ValueError("Trace target shift")
    return dict(prefix=decode(ids[:31].tolist()),current=decode([int(ids[31])]),
                nodes=nodes,path=path,leaf=node,error=after["nmse"],sse=error,
                intact=decode([before["pred"]]),replaced=decode([after["pred"]]),
                target=decode([after["target"]]))


@torch.no_grad()
def analyze(root):
    from . import data
    root = Path(root)
    dev = read_json(root/"selection.json")
    records = read_json(root/f"validation-{SEED}.json")
    packet,tc,tree,z = _inputs(root,"VAL")
    tags = _tags(packet["ids"])
    decode = data.tokenizer().decode
    hyp = {int(j):_meaning(v,tags,z[:,int(j)],decode) for j,v in dev["descriptions"].items()}
    trace = _trace(packet,tree,z,hyp,decode,records["rows"])
    down = data.down().double()
    g = packet["g"]
    mean = data.load(root,"TRAIN")["u"].double().mean(0)
    denominator = (packet["u"].double()-mean).square().sum()
    residual = (tc.decode(z)-packet["u"]).double()
    def delta(j):
        contribution = z[:,j:j+1].double()*tc.direction[:,j].double()
        return float(((residual-contribution).square().sum()-residual.square().sum())/denominator)
    features = []
    for j in dev["chosen"]:
        item = dev["descriptions"][str(j)]
        high,low = _contexts(packet["ids"],z[:,j],decode)
        meaning,heldout = hyp[j]
        direction = tc.direction[:,j].double()
        for neuron in item["neurons"]:
            k = neuron["id"]
            unit = down[:,k]
            # Flattened cosine of the two position-by-write contribution matrices.
            cosine = torch.nn.functional.cosine_similarity
            angle = cosine(direction,unit,dim=0)
            activity = cosine(z[:,j].double(),g[:,k].double(),dim=0)
            pair = torch.stack([z[:,j],g[:,k]],1)
            centered = _centered(pair)
            neuron.update(direction_cosine=float(angle),contribution_cosine=float(angle*activity),
                          heldout_r=float(centered[:,0] @ centered[:,1]))
        item.update(high=high,low=low,meaning=meaning,heldout=heldout,delta_nmse=delta(j),
                    control_delta_nmse=delta(item["control"]))
        features.append(item)
    return dict(features=features,trace=trace)
