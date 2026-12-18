"""Round-trip a model through Theta with every tensor rescaled first, one stored number per tensor.

    from theta import WeightSpacePipeline
    from theta_rescale import roundtrip_with_rescale

    pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M")
    state = roundtrip_with_rescale(pipeline, model, lape=lape, target=0.3)   # a state dict for load_state_dict
    model.load_state_dict(state)

Why: Theta rebuilds vectors whose values are all close to zero (standard deviation below about 0.1) as nearly
zero. Before encoding, every tensor of a copy of the model is multiplied by one number so that its standard
deviation becomes `target`; normalization gains are treated as deviations from 1. After decoding, each tensor
is divided by the same number. The original model is not changed.

Tested on small GPTs with nn.LayerNorm (1.1M parameters, Theta-200M): this removed 39 to 51% of the round-trip
damage, in every one of 30 models. On Theta's ViT-S CIFAR-10 benchmark models it lowered accuracy instead.
Measure on your own models before relying on it.
"""
import copy
import re

import torch

NORM = re.compile(r"(^|\.)(ln\w*|\w*norm\w*)\.weight$", re.IGNORECASE)


def gain_keys(state_dict):
    """Normalization-layer gains (1-D weights such as ln1.weight or input_layernorm.weight), centred on 1."""
    return {k for k, v in state_dict.items() if v.dim() == 1 and NORM.search(k)}


def scale_factors(state_dict, target=0.3):
    """One number per floating-point tensor: what its centred values are multiplied by before encoding."""
    gains = gain_keys(state_dict)
    factors = {}
    for k, v in state_dict.items():
        if not torch.is_floating_point(v) or v.numel() < 2:
            continue
        s = ((v.float() - 1) if k in gains else v.float()).std().item()
        factors[k] = target / s if s > 1e-8 else 1.0
    return factors, gains


@torch.no_grad()
def roundtrip_with_rescale(pipeline, model, lape=None, target=0.3, **kwargs):
    """Encode and decode `model` with Theta, with every tensor rescaled to standard deviation `target` before
    encoding and scaled back after decoding. Returns the decoded state dict."""
    factors, gains = scale_factors(model.state_dict(), target)
    scaled = copy.deepcopy(model).cpu()
    sd = scaled.state_dict()
    for k, f in factors.items():
        if k in gains:
            sd[k].sub_(1).mul_(f).add_(1)
        else:
            sd[k].mul_(f)
    encoded = pipeline.encode(scaled, lape=lape, **kwargs)
    state = {k: v.detach().cpu().float() for k, v in pipeline.decode(encoded, lape=lape, **kwargs).state_dict.items()}
    for k, f in factors.items():
        state[k] = 1 + (state[k] - 1) / f if k in gains else state[k] / f
    return state
