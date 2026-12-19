"""Ten fixed GPU workers. Preserve committed pilot shards and cover every suffix."""
from pathlib import Path

from ..artifacts import digest, read_json
from ..exit6 import model
from . import capture, samples
from .samples import require


def plan():
    pilot, pending = [], []
    for condition in samples.CONDITIONS:
        history = int(condition[1:]) if condition.startswith("c") else 1
        step = min(65536, 4194304//history)
        for role in samples.BASE:
            first = (8192 if role != "VAL" else 0) if condition == "random" else (
                512 if role == "TRAIN" else 0)
            n = samples.count(condition, role)
            if first:
                pilot.append((condition,role,0,first))
            for start in range(first,n,step):
                stop = min(n,start+step)
                pending.append(((stop-start)*history,(condition,role,start,stop)))
    batches = [[] for _ in range(10)]
    work = [0]*10
    for cost, item in sorted(pending, reverse=True):
        j = work.index(min(work))
        batches[j].append(item)
        work[j] += cost
    return pilot,batches


def run(root,index):
    from .worker import MODEL
    require(0<=index<10,"Worker number")
    net = model.load(MODEL)
    for item in plan()[1][index]:
        print("Capture",*item,flush=True)
        capture.extract(root,MODEL,*item,net=net)


def verify(root):
    """Recompute the immutable cache ledger for both lock and final replay."""
    root = Path(root)
    base = root/"cache"
    sha = digest(root/"samples.json")
    pilot, batches = plan()
    items = pilot+[item for batch in batches for item in batch]
    ledger = {}
    expected = {"pred.pt"} | {f"layer-{i}.pt" for i in range(30)}
    for condition,role,start,stop in items:
        folder = base/condition/role/f"{start}-{stop}"
        meta = folder/"meta.json"
        row = read_json(meta)
        require((row["condition"],row["role"],row["start"],row["stop"])==
                (condition,role,start,stop) and row["samples"]==sha and
                row["revision"]==model.REV and 0<=row["rounding_ratio"]<=1.00001 and
                0<=row["correct"]<=stop-start and set(row["files"])==expected,
                f"Cache identity {meta}")
        for name,h in row["files"].items():
            require(digest(folder/name)==h, f"Cache mismatch {folder/name}")
        ledger[str(meta.relative_to(root))]=digest(meta)
    require(set(ledger)=={str(p.relative_to(root)) for p in base.glob("*/*/*/meta.json")},
            "Unexpected cache shards")
    return ledger
