"""Phase 2.1 controls. No fitting, validation selection or teacher targets."""
import hashlib
import itertools
import json
import os
import pickle
from pathlib import Path

import torch
from torch import nn

from ..artifacts import save_json
from ..minimal_teachers.data import require

PARENT = "20261217t134517z-093cf864-2054-46b6-941b-27b970c57bad"
RECORD = "e88e4b870671340887d3b68a608881f99fb34181ee5f345a54bddc9a9c46db95"
CHECKPOINT = "0917ec41f482cc0ed579ef865b81a716db61e7ff5f5a8ef3e1e97e98dd864d9f"


def domain():
    x = torch.tensor(list(itertools.product((0, 1), repeat=9)), dtype=torch.float64)
    # Independent Boolean circuit using pairwise conjunctions.
    def vote(z):
        a, b, c = z[:, ::3], z[:, 1::3], z[:, 2::3]
        return (a & b) | (b & c) | (a & c)
    return x, vote(vote(x.bool())).flatten()


def load_model(record):
    """Rebuild a CPU module from a controls.json models entry."""
    w, v = (torch.as_tensor(a, dtype=torch.float64) for a in record["weights"])
    b, c = (torch.as_tensor(a, dtype=torch.float64) for a in record["biases"])
    require(w.shape == (len(b), 9) and v.shape == (len(c), len(b)), "Control dimensions")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        net = nn.Sequential(nn.Linear(9, len(b)), nn.ReLU(), nn.Linear(len(b), len(c))).double()
        for dest, src in zip(net.parameters(), (w, b, v, c), strict=True):
            dest.copy_(src)
    return net.eval().requires_grad_(False)


def constructed():
    triples = torch.tensor([[68,20,16], [5,-15,56], [37,-13,16], [-32,-17,40]])
    return load_model(dict(weights=[triples.repeat_interleave(3, dim=1), [[1,1,-1,-1]]],
                           biases=[[-136,-56,-19,-31], [-10]]))


def describe(net, x, labels):
    # Fixed-order binary64 sums keep evidence identical across BLAS implementations.
    w, b, v, c = (a.detach().double() for a in net.parameters())
    h = b.expand(len(x), -1)
    for i in range(9):
        h = h + x[:, i:i+1]*w[:, i]
    out = c.expand(len(x), -1)
    for i in range(len(b)):
        out = out + h[:, i:i+1].relu()*v[:, i]
    torch.testing.assert_close(out, net(x), rtol=1e-12, atol=1e-12)
    score = out[:, 0] if len(c) == 1 else out[:, 1] - out[:, 0]
    margins = torch.where(labels, score, -score)
    require(bool((margins > 0).all()), "Incorrect or tied control")
    return dict(weights=[w.tolist(), v.tolist()], biases=[b.tolist(), c.tolist()],
                correct=int((margins > 0).sum()), min_margin=float(margins.min()),
                margins=margins.tolist())


@torch.no_grad()
def verify(raw: Path, dest: Path):
    """Recheck the fixed Phase 2 checkpoint and write portable evidence to dest."""
    path = Path(os.environ["MLP_RUNS"]) / "direction1/majority-controls" / PARENT / "6"
    meta = (path/"rescue-6.json").read_bytes()
    blob = (path/"rescue-6.pkl").read_bytes()
    require(hashlib.sha256(meta).hexdigest() == RECORD and
            hashlib.sha256(blob).hexdigest() == CHECKPOINT == json.loads(meta)["sha256"],
            "Phase 2 rescue identity")
    original = pickle.loads(blob).model.eval()
    x, labels = domain()
    require(torch.equal(original(x.float()).argmax(1).bool(), labels), "Original outputs")
    six = original.double()
    w, b, v, c = list(six.parameters())
    pre = six[0](x)
    keep = pre.amax(0) > 0
    require(keep.tolist() == [True, True, True, False, True, True], "Unexpected inactive units")
    require((pre[:, 3].relu()[:, None]*v[:, 3] == 0).all().item(), "Inactive contribution")
    five = load_model(dict(weights=[w[keep], v[:, keep]], biases=[b[keep], c]))
    torch.testing.assert_close(six(x), five(x), rtol=1e-12, atol=1e-12)
    models = {str(width): describe(net, x, labels)
              for width, net in ((4, constructed()), (5, five), (6, six))}
    require(models["5"]["margins"] == models["6"]["margins"], "Removal changed margins")
    evidence = dict(source_run=PARENT, checkpoint_sha256=CHECKPOINT, record_sha256=RECORD,
                    removed_index=3, inactive_max=round(float(pre[:, 3].max()), 10),
                    domain_order="Lexicographic 000000000 to 111111111",
                    score="Scalar for width 4, logit 1 minus logit 0 otherwise. Positive predicts 1.",
                    models=models)
    save_json(dest/"controls.json", evidence)
    return evidence
