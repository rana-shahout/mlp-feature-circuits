"""Scratch controls. Input [N,27] binary, encoder [N,d], logits [N,2]."""

import torch
from torch import nn

from ..dictionary.gates import Encoder


class JointControl(nn.Module):
    """Both layers always train together, with no auxiliary targets."""

    def __init__(self, d, k, width, seed, readout_seed):
        super().__init__()
        if not (0 <= k <= d and d > 0 and width > 0):
            raise ValueError("Invalid architecture")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.encoder = Encoder(27, d, "batchtopk" if k else "relu",
                                   k, torch.full((27,), .5), .5)
            nn.init.constant_(self.encoder.affine.bias, .5 if k else 0.)
            torch.random.default_generator.manual_seed(readout_seed)
            self.readout = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, 2))

    def predict(self, x, training=False):
        scores = self.encoder.scores(x)
        z = self.encoder.activate(scores, train_gate=training)
        return z, self.readout(z), None


@torch.no_grad()
def load(record, device="cpu"):
    """Return inference modules accepting raw bits and unscaled features respectively."""
    net = JointControl(*(record[key] for key in ("d", "k", "width", "seed", "readout_seed")))
    values = record["encoder"] + record["weights"]
    for p, saved in zip(net.parameters(), values, strict=True):
        value = torch.tensor(saved, dtype=torch.float32)
        if p.shape != value.shape or not torch.isfinite(value).all():
            raise ValueError("Invalid control weights")
        p.copy_(value)
    cutoff = record["threshold"]
    if not 0 <= cutoff < float("inf") or (not record["k"] and cutoff):
        raise ValueError("Invalid control threshold")
    net.encoder.cutoff.fill_(cutoff)
    net.to(device).eval().requires_grad_(False)
    return net.encoder, net.readout
