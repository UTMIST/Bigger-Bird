"""GemFilter's selection against a copy of the authors' formula, and the early stop of `lean_prefill` (CPU, tiny Llama)."""
import sys
import types

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from modal_rd.dilute_second import ready
from modal_rd.lean_prefill import lean_prefill


def test_filter_pass_scores_and_choice():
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
    stub = types.ModuleType("modal_rd.longmem_run")
    stub.GEM_LAYER = 13
    saved = {k: sys.modules.get(k) for k in ("modal_rd.longmem_run", "modal_rd.zoom_r1", "modal_rd.scale_1m")}
    z = types.ModuleType("modal_rd.zoom_r1")
    z.ZRunner, z.main = object, None
    sys.modules.update({"modal_rd.longmem_run": stub, "modal_rd.zoom_r1": z, "modal_rd.scale_1m": types.ModuleType("s")})
    try:
        import modal_rd
        for k, v in (("longmem_run", stub), ("scale_1m", sys.modules["modal_rd.scale_1m"])):
            setattr(modal_rd, k, v)
        from modal_rd.gemfilter import choose
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
                if hasattr(modal_rd, k.split(".")[1]):
                    delattr(modal_rd, k.split(".")[1])
            else:
                sys.modules[k] = v
                setattr(modal_rd, k.split(".")[1], v)
    assert choose(got, 20).tolist() == want.tolist()
    kept = choose(got, 20, ((0, 10), (140, 150)))
    assert len(kept) == 40 and set(range(10)) <= set(kept.tolist())
