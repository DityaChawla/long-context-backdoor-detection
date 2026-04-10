from dataclasses import dataclass
from typing import Dict, List, Optional
import torch
import contextlib

@dataclass
class HookedActivations:
    acts: Dict[int, torch.Tensor]  # layer -> [B, T, D]

@contextlib.contextmanager
def capture_layers(model, layer_ids: List[int]):
    """
    Captures outputs of transformer blocks at given indices.
    Assumes a standard HF causal LM with model.model.layers (LLaMA/Qwen-ish).
    """
    handles = []
    out: Dict[int, torch.Tensor] = {}

    # Try common module path
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
    else:
        raise RuntimeError("Unsupported model architecture: can't find layers container.")

    def make_hook(layer_idx: int):
        def hook(_module, _inp, output):
            # output can be tuple in some models
            x = output[0] if isinstance(output, (tuple, list)) else output
            out[layer_idx] = x.detach()
        return hook

    for li in layer_ids:
        if li < 0 or li >= len(layers):
            raise ValueError(f"Layer {li} out of range [0, {len(layers)-1}]")
        handles.append(layers[li].register_forward_hook(make_hook(li)))

    try:
        yield out
    finally:
        for h in handles:
            h.remove()
