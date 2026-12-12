"""Load selected dictionary states and trusted standalone encoder exports."""

import torch

from .gates import Encoder
from .objectives import Dictionary


def load_encoder(path, *, device="cpu"):
    """Load an encoder export from a trusted local Direction 1 run."""
    encoder = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(encoder, Encoder):
        raise TypeError("Expected a Direction 1 dictionary encoder export")
    return encoder.eval().requires_grad_(False)


def load_dictionary(path, fit_inputs, fit_logits):
    """Restore the selected v2–v4 training model on the FIT tensor device."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    version = identity.get("version")
    if version == 2:
        settings = identity["configuration"]
    elif version in (3, 4):
        settings = identity["settings"]
    else:
        raise ValueError("Expected a v2, v3 or v4 dictionary checkpoint")
    if settings.get("named_joint"):
        from .named_joint import NamedJoint
        model = NamedJoint(fit_inputs, fit_logits, settings)
    else:
        model = Dictionary(fit_inputs, fit_logits, settings)
    model.load_state_dict(state["best"])
    model.encoder.bandwidth = state["bandwidth"]
    return model.eval().requires_grad_(False)
