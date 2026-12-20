"""Phase 6.1B. Each call fits one representation and its prespecified readouts."""
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import atomic, digest
from ..scaling.train import ce, fit, norm, standard


class Net(nn.Module):
    def __init__(self, h, vocab, d=0, sparse=False, family="affine", k=0,
                 reconstruct=False, predict=True, projection=None):
        super().__init__()
        self.encoder = nn.Linear(h, d) if d else None
        if self.encoder:
            nn.init.zeros_(self.encoder.bias)
        self.rec = nn.Linear(d, h) if reconstruct else None
        self.hidden = nn.Linear(d or h, k) if k else None
        self.family = family
        self.head = nn.Linear(k or d or h, projection[0].numel() if projection else vocab) if predict else None
        self.projection = projection
        self.target = d // 4 if sparse else 0
        if sparse and not self.target:
            raise ValueError("Invalid sparse width")
        self.register_buffer("threshold", torch.zeros(()))
        self.calibration = None
        self.pending = False

    @torch.no_grad()
    def calibrate(self, x):
        if self.target:
            a = self.encoder(x).relu().flatten()
            self.threshold.copy_(a.kthvalue(len(a) - len(x) * self.target).values)
        self.pending = False

    def features(self, x):
        if self.encoder is None:
            return x
        z = self.encoder(x).relu()
        if self.target:
            if torch.is_grad_enabled() and self.training:
                self.pending = True
                values, indices = z.flatten().topk(len(z)*self.target, sorted=False)
                return torch.zeros_like(z.flatten()).scatter(0, indices, values).view_as(z)
            return z * (z > self.threshold)
        return z

    def logits(self, z):
        if self.hidden:
            z = self.hidden(z)
            if self.family == "mlp":
                z = z.relu()
        a = self.head(z)
        if self.projection:
            scale, eps, weight = self.projection
            a = a.float()
            a = scale * (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps))
            return F.linear(a, weight)
        return a

    def loss(self, x, y):
        # scaling.fit evaluates checkpoints under no_grad, once per epoch.
        if self.pending and not torch.is_grad_enabled():
            self.calibrate(self.calibration)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda and torch.is_grad_enabled()):
            z = self.features(x)
            rec = F.mse_loss(self.rec(z), x) if self.rec else None
            if not self.head:
                return rec
            logits = self.logits(z)
        task = ce(logits, y)
        return task if rec is None else .5 * (task / math.log(logits.shape[1]) + rec)


def stage(net, data, train, tune, seed, cfg, init=True):
    net.train()
    net.calibration = data[train][0][:8192] if net.target else None
    info = fit(net, data[train], data[tune], seed, cfg, init and net.projection is None)
    net.eval()
    net.calibration = None
    return info


@torch.no_grad()
def score(net, x, y):
    hits = []
    loss = x.new_zeros(())
    residual = None
    for a, b in zip(x.split(2048), y.split(2048), strict=True):
        features = net.features(a)
        logits = net.logits(features)
        if net.family == "factor" and residual is None:
            w, v = net.head, net.hidden
            collapsed = F.linear(features[:16].double(), w.weight.double() @ v.weight.double(),
                                 w.bias.double() + w.weight.double() @ v.bias.double())
            residual = float((logits[:16].double()-collapsed).abs().max())
            torch.testing.assert_close(logits[:16].double(), collapsed, atol=.0005, rtol=.0001)
        hits.append(logits.argmax(1) == b)
        loss += ce(logits, b)*len(a)
    correct = torch.cat(hits).cpu().numpy()
    return dict(correct=np.packbits(correct).tobytes().hex(), accuracy=float(correct.mean()),
                ce=float(loss)/len(y), collapse_error=residual)


@torch.no_grad()
def diagnostics(net, x):
    z = net.features(x)
    active = (z > 0).float().mean(0)
    return dict(activity=float(active.sum()), dead=float((active == 0).float().mean()),
                utilization=float((active > 0).float().mean()), threshold=float(net.threshold),
                target=net.target or None,
                reconstruction=float(F.mse_loss(net.rec(z), x)) if net.rec else None)


def run(data, seed, cfg, out, evaluation="SCREEN", projection=None):
    if evaluation not in ("SCREEN", "VAL"):
        raise ValueError(evaluation)
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    method, d, sparse = cfg["method"], cfg["d"], cfg["sparse"]
    if method not in ("RAW","TWIN","RANDOM","TC","SAE","JOINT","JNL"):
        raise ValueError(method)
    vocab = cfg.get("vocab", 49152)
    inputs = {}
    for role in ("TRAIN", "SELECT", "FIT", "TUNE", evaluation):
        x, y = data[role][:2]
        x = torch.as_tensor(x, device=device, dtype=torch.float32)
        y = torch.as_tensor(y, device=device, dtype=torch.long)
        if x.ndim != 2 or y.shape != (len(x),) or y.min()<0 or y.max()>=vocab:
            raise ValueError(role)
        inputs[role] = x, y
    h = inputs["TRAIN"][0].shape[1]
    normal = norm(inputs["TRAIN"][0])
    inputs = {r:(standard(x, normal), y) for r,(x,y) in inputs.items()}
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    meta = dict(seed=seed, method=method, d=d, sparse=sparse, lr=cfg["lr"],
                activity=None, dead=None, utilization=None, reconstruction=None,
                threshold=None, target=None, encoder_path=None, encoder_sha256=None,
                encoder_converged=None, encoder_history=None)
    scale = None

    def emit(net, info, family, k, pretrained, retain=False):
        state = dict(norm=normal, scale=scale, weights=net.state_dict(), pretrained=pretrained,
                     family=family, k=k, encoder_sha256=meta["encoder_sha256"])
        with tempfile.TemporaryDirectory() as tmp:
            path = (out if retain else Path(tmp)) / f"{method}-{family}-{k}-{int(pretrained)}.pt"
            atomic(path, lambda p:torch.save(state,p))
            result = score(net, *inputs[evaluation])
            saved = torch.load(path, map_location=device, weights_only=True)
            net.load_state_dict(saved["weights"])
            if score(net, *inputs[evaluation]) != result:
                raise ValueError("Checkpoint replay mismatch")
            rows.append(dict(**meta, **info, **result, family=family, k=k, pretrained=pretrained,
                             checkpoint=str(path) if retain else None, sha256=digest(path)))

    direct = method in ("RAW", "TWIN")
    if not direct:
        torch.manual_seed(seed)
        nonlinear = method == "JNL"
        enc = Net(h, vocab, d, sparse, "mlp" if nonlinear else "affine", 32 if nonlinear else 0,
                  method in ("JOINT","JNL","SAE"), method in ("JOINT","JNL","TC")).to(device)
        reuse = cfg.get("encoder_path")
        path = Path(reuse) if reuse else out / f"{method}-encoder.pt"
        identity = (method, seed, d, sparse, cfg["lr"], cfg["epochs"])
        if reuse:
            if digest(path) != cfg["encoder_sha256"]:
                raise ValueError("Changed frozen weights")
            saved = torch.load(path, map_location=device, weights_only=True)
            if saved["identity"] != identity or not all(torch.equal(a,b) for a,b in zip(normal,saved["norm"])):
                raise ValueError("Different encoder")
            enc.encoder.load_state_dict(saved["weights"])
            enc.threshold.copy_(saved["threshold"])
            first = saved["first"]
            stats = saved["stats"]
        else:
            first = None
            if method != "RANDOM":
                first = stage(enc,inputs,"TRAIN","SELECT",seed,cfg)
            else:
                enc.calibrate(inputs["TRAIN"][0][:8192])
            stats = diagnostics(enc, inputs[evaluation][0])
            state = dict(identity=identity, norm=normal, weights=enc.encoder.state_dict(),
                         threshold=enc.threshold, first=first, stats=stats)
            atomic(path, lambda p:torch.save(state,p))
            saved = torch.load(path, map_location=device, weights_only=True)
            for name, value in enc.encoder.state_dict().items():
                if not torch.equal(saved["weights"][name],value):
                    raise ValueError("Encoder replay mismatch")
        enc.eval().requires_grad_(False)
        meta.update(stats, encoder_path=str(path), encoder_sha256=digest(path))
        if first:
            meta.update(encoder_converged=first["converged"], encoder_history=first["history"])
        if enc.head and not reuse:
            emit(enc, first, "native", 32 if nonlinear else 0, False,
                 method in ("JOINT","JNL") and d == 256 and not sparse)
        inputs = {r:(enc.features(x),y) for r,(x,y) in inputs.items() if r in ("FIT","TUNE",evaluation)}
        scale = norm(inputs["FIT"][0])
        inputs = {r:(standard(x, scale),y) for r,(x,y) in inputs.items()}
        del enc

    for family, k, pretrained in cfg["heads"]:
        if family not in ("affine","mlp","factor") or (family=="affine") != (k==0):
            raise ValueError("Head shape")
        if pretrained and (family != "mlp" or projection is None):
            raise ValueError("Projection")
        frozen = None
        if pretrained:
            gamma, eps, weight = projection
            if gamma.shape != (h,) or weight.shape != (vocab,h):
                raise ValueError("Frozen projection shape")
            frozen = (gamma.detach().to(device).float(), float(eps), weight.detach().to(device).float())
        torch.manual_seed(seed)
        twin = method == "TWIN"
        net = Net(h if direct else d, vocab, d if twin else 0, sparse and twin, family, k,
                  projection=frozen).to(device)
        if direct:
            first = stage(net,inputs,"TRAIN","SELECT",seed,cfg)
            meta.update(encoder_history=first["history"], encoder_converged=first["converged"])
        info = stage(net,inputs,"FIT","TUNE",seed+1,cfg,not direct)
        if twin:
            meta.update(diagnostics(net,inputs[evaluation][0]))
        emit(net,info,family,k,pretrained)
    return rows
