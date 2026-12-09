"""Acausal dictionary with one ReLU code and ordered, named activation sites."""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


RECIPE = "general_crosscoder_relu_l1norm"


class GeneralCrosscoder(nn.Module):
    def __init__(self, site_dimensions, width, *, device=None, dtype=None):
        super().__init__()
        self.sites = tuple(site_dimensions)
        self.dimensions = tuple(site_dimensions.values())
        self.width = width
        if not self.sites or min(self.dimensions) < 1 or width < 1:
            raise ValueError("Expected nonempty activation sites and positive dimensions and width")
        self.encoder = nn.Linear(sum(self.dimensions), width, device=device, dtype=dtype)
        self.decoder = nn.Linear(width, sum(self.dimensions), device=device, dtype=dtype)
        self.register_buffer("mean", self.encoder.weight.new_zeros(sum(self.dimensions)))
        self.register_buffer("scale", self.encoder.weight.new_ones(len(self.sites)))
        self.register_buffer("fitted", torch.tensor(False, device=device))
        self.register_buffer("column_scale", self.mean.clone())

    def pack(self, activations):
        if not isinstance(activations, Mapping):
            raise TypeError("Expected a mapping of required activation sites")
        missing = set(self.sites) - activations.keys()
        extra = activations.keys() - set(self.sites)
        if missing or extra:
            raise ValueError(f"Activation sites mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
        columns = [activations[site] for site in self.sites]
        for site, dim, block in zip(self.sites, self.dimensions, columns):
            if block.ndim != 2 or block.shape[1] != dim:
                raise ValueError(f"Site {site} must have shape (batch, {dim})")
        if len({len(block) for block in columns}) != 1:
            raise ValueError("Activation sites have inconsistent batch sizes")
        return torch.cat(columns, dim=1)

    def unpack(self, matrix):
        return dict(zip(self.sites, matrix.split(self.dimensions, dim=1)))

    @torch.no_grad()
    def fit_normalization(self, fit):
        if self.fitted:
            raise ValueError("FIT normalization is already frozen")
        packed = self.pack(fit)
        mean = packed.mean(0)
        scales = torch.stack([(block.square().sum(1).mean()).sqrt()
                              for block in (packed-mean).split(self.dimensions, dim=1)])
        for site, scale in zip(self.sites, scales):
            if not torch.isfinite(scale) or scale <= 1e-8:
                raise ValueError(f"Degenerate FIT variance at site {site}")
        self.mean.copy_(mean)
        self.scale.copy_(scales)
        self.column_scale.copy_(scales.repeat_interleave(torch.tensor(self.dimensions, device=scales.device)))
        self.fitted.fill_(True)

    def normalized(self, activations):
        if not self.fitted:
            raise ValueError("Fit normalization on FIT before encoding")
        return (self.pack(activations)-self.mean)/self.column_scale

    def encode(self, activations, indices=None):
        """Encode a complete site mapping, optionally computing only selected rows."""
        values = self.normalized(activations)
        if indices is None:
            return self.encoder(values).relu()
        return F.linear(values, self.encoder.weight[indices], self.encoder.bias[indices]).relu()

    def decode(self, codes):
        return self.unpack(self.decoder(codes)*self.column_scale+self.mean)

    def forward(self, activations):
        codes = self.encode(activations)
        return codes, self.decode(codes)

    def decoder_norms(self):
        return torch.stack([torch.linalg.vector_norm(block, dim=0)
                            for block in self.decoder.weight.split(self.dimensions, dim=0)])

    def penalty(self, codes):
        return (codes*self.decoder_norms().sum(0)).sum(1).mean()

    def losses(self, reconstruction, target):
        return torch.stack([error.square().sum(1).mean()
                            for error in (reconstruction-target).split(self.dimensions, dim=1)])

    def contract(self):
        sites = list(zip(self.sites, self.dimensions))
        return dict(recipe=RECIPE, version=1, encoder_sites=sites, decoder_sites=sites, width=self.width)

    def artifact(self):
        from ..training import cpu_state

        return dict(contract=self.contract(), state=cpu_state(self))


def load_crosscoder(path, *, state="selected", device="cpu"):
    """Load an export or one named state of a resumable crosscoder checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload = payload if "contract" in payload else payload[state]
    description = payload["contract"]
    if description["recipe"] != RECIPE or description["version"] != 1:
        raise ValueError("Incompatible acausal crosscoder contract")
    model = GeneralCrosscoder(dict(description["encoder_sites"]), description["width"],
                              device=device, dtype=payload["state"]["mean"].dtype)
    if description != model.contract():
        raise ValueError("Incompatible encoder/decoder site descriptions")
    model.load_state_dict(payload["state"])
    return model.eval().requires_grad_(False)
