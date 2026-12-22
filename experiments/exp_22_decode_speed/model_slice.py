"""Load the first L decoder layers of the real checkpoint (BF16, real weights) on one small GPU.

A full Llama-8B decode step does not fit a 10 GB RTX 3080 in BF16, but every decoder layer has the same shapes and
does the same work per token, so a step's time is  t(L) = fixed + L * per_layer,  where `fixed` is the embedding,
final norm, lm_head and argmax. Timing L = 1, 2, 4 gives both terms and the 32-layer estimate fixed + 32 * per_layer.
The model is a stock HF LlamaForCausalLM with `num_hidden_layers = L`; only the tensors it needs are read from the
safetensors shards (memory-mapped, straight to the GPU).
"""
import json
import os

import torch
from safetensors import safe_open
from transformers import AutoConfig, LlamaForCausalLM

DEFAULT = os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~/scratch")), "models",
                       "DeepSeek-R1-Distill-Llama-8B")


def load_slice(layers, path=DEFAULT, device="cuda", dtype=torch.bfloat16, random=False):
    """LlamaForCausalLM with the first `layers` layers of the checkpoint at `path` (or random weights)."""
    cfg = AutoConfig.from_pretrained(path)
    cfg.num_hidden_layers = layers
    cfg.torch_dtype = dtype
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg).to(dtype)          # cast on meta: no FP32 copy on the GPU
    model.to_empty(device=device)
    # rotary inv_freq is a non-persistent buffer: recompute it on the real device
    with torch.device(device):
        model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    params = dict(model.named_parameters())
    if random:
        g = torch.Generator(device=device).manual_seed(0)
        for name, p in params.items():
            if name.endswith("norm.weight"):
                p.data.fill_(1.0)
            else:
                p.data.normal_(0, 0.02, generator=g)
        return model.eval()
    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    by_file = {}
    for name in params:
        by_file.setdefault(where[name], []).append(name)
    for fname, names in by_file.items():
        with safe_open(os.path.join(path, fname), framework="pt", device=device) as f:
            for name in names:
                params[name].data.copy_(f.get_tensor(name))
    return model.eval()
