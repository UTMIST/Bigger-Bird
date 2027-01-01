"""GemFilter's selection against a copy of the authors' formula, and the early stop of `lean_prefill` (CPU, tiny Llama)."""
import importlib
import sys
import types

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from bigger_bird.attention.dilute_second import ready
from bigger_bird.attention.lean_prefill import lean_prefill


def test_filter_pass_scores_and_choice(monkeypatch):
    torch.manual_seed(0)
    m = ready(LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                                           num_attention_heads=8, num_key_value_heads=2)).float().eval())
    ids = torch.randint(0, 128, (1, 150))
    zoom = {"r": 1, "extra": True}
    lean_prefill(m, ids, dense=True, zoom=zoom, upto=3)
    got, seen = zoom["last"][2], {}

    def hook(mod, args, kwargs, out):                       # the layer's own inputs, for the authors' formula
        seen["h"], seen["pe"] = kwargs["hidden_states"], kwargs["position_embeddings"]
    a = m.model.layers[2].self_attn
    h = a.register_forward_hook(hook, with_kwargs=True)
    m(input_ids=ids)
    h.remove()
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    q = a.q_proj(seen["h"]).view(1, 150, 8, 8).transpose(1, 2)
    k = a.k_proj(seen["h"]).view(1, 150, 2, 8).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *seen["pe"])
    ip = torch.matmul(q[:, :, -1:], repeat_kv(k, 4).transpose(-1, -2))[:, :, 0].sum(1, keepdim=True)
    assert torch.allclose(got, ip[0, 0], atol=1e-4)
    want = F.avg_pool1d(ip, kernel_size=5, padding=2, stride=1).topk(20, dim=-1).indices[0, 0].sort().values
    stub = types.ModuleType("experiments.search.longmem_run")
    stub.GEM_LAYER = 13
    z = types.ModuleType("experiments.search.zoom_r1")
    z.ZRunner, z.main = object, None
    modules = (stub, z, types.ModuleType("experiments.prefill.scale_1m"))
    for module in modules:
        package, name = module.__name__.rsplit(".", 1)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(importlib.import_module(package), name, module, raising=False)
    from experiments.search.gemfilter import choose
    assert choose(got, 20).tolist() == want.tolist()
    kept = choose(got, 20, ((0, 10), (140, 150)))
    assert len(kept) == 40 and set(range(10)) <= set(kept.tolist())
