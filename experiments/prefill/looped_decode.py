"""Greedy CUDA-graph decode for a training-free looped model (stage E; `lean_prefill(..., loop=...)`).

Same one-token step as `graph_decode.StaticDecoder`, but layers a..b run K times as damped Euler steps
(x <- x + (B(x) - x) / K, then the optional beta mix), exactly as in the looped prefill. Each extra pass has its own
K/V buffers (`lean_prefill.loop_slot`), filled by the prefill with that pass's K/V, so every pass of a decode token
attends to the prompt K/V of the same pass. With loop=None this is StaticDecoder's step.
"""
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from bigger_bird.attention.graph_decode import StaticDecoder
from bigger_bird.attention.lean_prefill import loop_slot, loop_slots


class LoopDecoder(StaticDecoder):
    def __init__(self, model, capacity, loop=None):
        super().__init__(model, capacity)
        self.loop = loop
        n_layers = len(self.layers)
        extra = loop_slots(loop, n_layers) - n_layers
        if extra:
            if any(self.sparse):
                raise ValueError("looped decode supports dense decode layers only")
            self.k += [torch.zeros_like(self.k[0]) for _ in range(extra)]
            self.v += [torch.zeros_like(self.v[0]) for _ in range(extra)]
            self.sparse += [False] * extra

    def _layer(self, i, buf, h, cos, sin, slot):
        layer = self.layers[i]
        attn = layer.self_attn
        base = getattr(attn, "_rd_base", attn)
        x = layer.input_layernorm(h)
        q = base.q_proj(x).view(1, 1, self.h, self.d).transpose(1, 2)
        k = base.k_proj(x).view(1, 1, self.hk, self.d).transpose(1, 2)
        v = base.v_proj(x).view(1, 1, self.hk, self.d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        self.k[buf].index_copy_(1, slot, k[0])
        self.v[buf].index_copy_(1, slot, v[0])
        o = self.attention(buf, attn, q[0, :, 0])
        h = h + base.o_proj(o.reshape(1, 1, -1))
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def step(self):
        if self.loop is None:
            return super().step()
        a, b, K, beta = self.loop
        n_layers = len(self.layers)
        h = self.h_in if self.host_embed is not None else self.model.model.embed_tokens(self.token)
        cos, sin = self.model.model.rotary_emb(h, self.position[None])
        slot = self.length.clone()
        self.length.add_(1)
        for i in range(a):
            h = self._layer(i, i, h, cos, sin, slot)
        y0 = None
        for rep in range(K):
            y = h
            for j in range(a, b + 1):
                y = self._layer(j, loop_slot(self.loop, n_layers, j, rep), y, cos, sin, slot)
            if rep == 0 and beta:
                y0 = y
            h = y if K == 1 else (h.float() + (y.float() - h.float()) / K).to(h.dtype)
        if beta:
            h = (h.float() + (y0.float() - h.float()) * beta).to(h.dtype)
        for i in range(b + 1, n_layers):
            h = self._layer(i, i, h, cos, sin, slot)
        logits = self.model.lm_head(self.model.model.norm(h))
        self.last_logits = logits[0, -1]               # for checks (eager steps); unused by generation
        nxt = logits[0, -1].argmax().view(1, 1)
        self.out.index_copy_(0, self.step_i, nxt[0])
        self.token.copy_(nxt)
        self.position.add_(1)
        self.step_i.add_(1)
