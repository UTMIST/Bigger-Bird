"""FusedDecoder: bigger_bird.attention.graph_decode.StaticDecoder with the one-token step done by fused_kernels (6 kernels/layer).

Same interface and state as StaticDecoder (load / feed / capture / run / generate / rewind), dense decode over the
filled cache (the v3 and v3 + eviction decode path). The residual stream lives in one [hidden] buffer that the last
kernel of a step refills with the next token's embedding, so a captured step needs no host work between tokens.

Weights are not copied: q/k/v and gate/up are concatenated once and the original nn.Linear weights become views of
the concatenated tensors (prefill keeps using them unchanged). FP8 weights (bigger_bird.runtime.fp8.FP8Linear) are concatenated
the same way, with their row scales.
"""
import torch
import torch.nn as nn

from experiments.exp_22_decode_speed import fused_kernels as fk
from bigger_bird.attention.graph_decode import StaticDecoder


def _concat(mods):
    """Concatenate the weights of Linear / FP8Linear modules along rows; rebind each module to a view.

    Returns (weight [sum N, K] (BF16 or uint8 FP8 bits), row scales FP32 or None)."""
    if all(isinstance(m, nn.Linear) for m in mods):
        w = torch.cat([m.weight.data for m in mods])
        o = 0
        for m in mods:
            n = m.weight.shape[0]
            m.weight.data = w[o:o + n]
            o += n
        return w, None
    if all(hasattr(m, "weight_fp8") for m in mods):
        w = torch.cat([m.weight_fp8.view(torch.uint8) for m in mods])
        s = torch.cat([m.weight_scale for m in mods])
        o = 0
        for m in mods:
            n = m.weight_fp8.shape[0]
            m.weight_fp8 = w[o:o + n].view(m.weight_fp8.dtype)
            m.weight_scale = s[o:o + n]
            o += n
        return w, s
    raise ValueError("unsupported projection types: " + ", ".join(type(m).__name__ for m in mods))


def _single(m):
    if isinstance(m, nn.Linear):
        return m.weight.data, None
    return m.weight_fp8.view(torch.uint8), m.weight_scale


class FusedDecoder(StaticDecoder):
    def __init__(self, model, capacity, turbo=None):
        if turbo is not None:
            raise ValueError("FusedDecoder: compressed cache not supported")
        super().__init__(model, 1)                  # stock buffers at capacity 1, replaced below
        self.capacity = capacity
        dev0, dt0 = self.k[0].device, self.k[0].dtype
        # one [L, Hkv, cap, D] tensor per K and V (the tree decoder compacts accepted slots across all layers at once)
        self.kall = torch.zeros(len(self.layers), self.hk, capacity, self.d, device=dev0, dtype=dt0)
        self.vall = torch.zeros_like(self.kall)
        self.k, self.v = list(self.kall.unbind(0)), list(self.vall.unbind(0))
        self.out = torch.zeros(capacity, dtype=torch.long, device=dev0)
        if any(self.sparse):
            raise ValueError("FusedDecoder: dense decode only (v3 / v3 + eviction)")
        cfg = model.config
        dev = self.k[0].device
        self.dt = self.k[0].dtype
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        rot = model.model.rotary_emb
        self.inv_freq = rot.inv_freq.float().contiguous()
        self.rot_scale = float(rot.attention_scaling)
        self.w = []
        for layer in self.layers:
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            mlp = layer.mlp
            qkv, qkv_s = _concat([base.q_proj, base.k_proj, base.v_proj])
            gu, gu_s = _concat([mlp.gate_proj, mlp.up_proj])
            o, o_s = _single(base.o_proj)
            dn, dn_s = _single(mlp.down_proj)
            self.w.append(dict(ln1=layer.input_layernorm.weight, ln2=layer.post_attention_layernorm.weight,
                               qkv=qkv, qkv_s=qkv_s, o=o, o_s=o_s, gu=gu, gu_s=gu_s, dn=dn, dn_s=dn_s,
                               scaling=base.scaling))
        self.inter = self.w[0]["dn"].shape[1]
        self.norm_w = model.model.norm.weight
        self.head_w = model.lm_head.weight
        self.embed_w = model.model.embed_tokens.weight if self.host_embed is None else None
        self.hbuf = torch.zeros(self.hidden, device=dev, dtype=self.dt)
        self.qbuf = torch.zeros(self.h * self.d, device=dev, dtype=self.dt)
        self.obuf = torch.zeros_like(self.qbuf)
        self.act = torch.zeros(self.inter, device=dev, dtype=self.dt)
        self.splits, self.split_len = fk.attn_splits(capacity, self.hk, dev)
        g = self.h // self.hk
        self.pm = torch.empty(self.hk * self.splits * g, device=dev, dtype=torch.float32)
        self.pl = torch.empty_like(self.pm)
        self.po = torch.empty(self.hk * self.splits * g, self.d, device=dev, dtype=torch.float32)
        hp = -(-self.head_w.shape[0] // fk.Launch.head["BN"])
        self.pv = torch.empty(hp, device=dev, dtype=torch.float32)
        self.pi = torch.empty(hp, device=dev, dtype=torch.int32)

    @torch.inference_mode()
    def feed(self, token):
        self.token.fill_(token)
        if self.host_embed is not None:
            self.h_stage.copy_(self.host_embed[token])
            self.hbuf.copy_(self.h_stage, non_blocking=True)
        else:
            self.hbuf.copy_(self.embed_w[token])

    def step(self):
        g = self.h // self.hk
        fp8 = self.w[0]["qkv_s"] is not None
        for i, w in enumerate(self.w):
            fk.qkv_rope(self.hbuf, w["ln1"], w["qkv"], w["qkv_s"], self.inv_freq, self.position, self.length,
                        self.qbuf, self.k[i], self.v[i], nq=self.h, nkv=self.hk, d=self.d, eps=self.eps,
                        rot_scale=self.rot_scale, fp8=fp8)
            fk.attention(self.qbuf, self.k[i], self.v[i], self.length, self.pm, self.pl, self.po, self.obuf,
                         splits=self.splits, split_len=self.split_len, groups=g, scale=w["scaling"])
            fk.gemv_residual(self.obuf, w["o"], w["o_s"], self.hbuf, "o", fp8=fp8)
            fk.gate_up(self.hbuf, w["ln2"], w["gu"], w["gu_s"], self.act, eps=self.eps, fp8=fp8)
            fk.gemv_residual(self.act, w["dn"], w["dn_s"], self.hbuf, "down", fp8=fp8)
        fk.head_argmax(self.hbuf, self.norm_w, self.head_w, self.pv, self.pi, eps=self.eps)
        fk.finish(self.pv, self.pi, self.embed_w, self.hbuf, self.out, self.token, self.position, self.length,
                  self.step_i, embed=self.embed_w is not None)

    def _state(self):
        return super()._state() + [self.hbuf.clone()]

    def _restore(self, saved):
        super()._restore(saved[:-1])
        self.hbuf.copy_(saved[-1])
