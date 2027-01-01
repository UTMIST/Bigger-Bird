"""BatchedDecoder: greedy decode of B independent sequences per step, each with its own ragged KV cache.

One step decodes one token for every sequence. Weights are read once per step for all B rows (batched_kernels.py);
attention reads each sequence's own cache up to its own length. All state (lengths, positions, tokens, outputs, the
residual stream) lives in GPU tensors with fixed shapes, so the step is captured once as a CUDA graph for a fixed
(B, capacity) and replayed per token.

Caches (per layer, one row per sequence, capacity slots each):
  kv="bf16"   K / V [B, Hkv, cap, D] in the model dtype (the BF16 eviction cache: fill it with the kept keys)
  kv="turbo4" 4-bit TurboKV codes [B, Hkv, cap, D/2] uint8 + FP16 norms [B, Hkv, cap] (bigger_bird/attention/turbo_kv.py format,
              evenly spaced codebook); each new token is quantized in the step

Backends:
  "triton"  fused kernels (CUDA)
  "torch"   the same step from the HF modules and plain PyTorch ops (CPU / MPS / CUDA): the reference for tests

Prefill is per sequence and outside this class (an ordinary HF forward); `load(b, cache, prompt_len, first_token)`
copies a DynamicCache into row b. Sequences keep stepping after EOS (no continuous batching); callers drop tokens past
their EOS.
"""
import functools
import math

import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


# --------------------------------------------------------------------------------------------- 4-bit quantizer
@functools.lru_cache(maxsize=None)
def _uniform_levels(bits, grid=200001):
    """Same levels as bigger_bird.attention.turbo_kv.uniform_gaussian (evenly spaced, MSE-optimal step for N(0, 1))."""
    x = torch.linspace(-8, 8, grid, dtype=torch.float64)
    w = torch.exp(-x * x / 2)
    w = w / w.sum()
    k = torch.arange(2 ** bits, dtype=torch.float64) - (2 ** bits - 1) / 2
    best = None
    for step in torch.linspace(0.05, 2.5, 2451, dtype=torch.float64):
        c = step * k
        q = c[torch.bucketize(x, (c[1:] + c[:-1]) / 2)]
        mse = (w * (x - q) ** 2).sum()
        if best is None or mse < best[0]:
            best = (mse, c)
    return best[1].float()


class Quantizer:
    """bigger_bird.attention.turbo_kv.TurboQuantizer (uniform=True) without its Triton import: same rotation, levels and packing."""

    def __init__(self, d, bits=4, device="cpu", seed=0):
        g = torch.Generator().manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
        self.rot = (q * torch.sign(torch.diagonal(r))).float().contiguous().to(device)    # QR gives column-major
        c = _uniform_levels(bits).clone()
        c = (c - c.flip(0)) / 2
        self.c, self.c_list = c.to(device), c.tolist()
        self.edges = (self.c[1:] + self.c[:-1]) / 2
        self.d, self.bits = d, bits
        self.step, self.off = self.c_list[1] - self.c_list[0], (len(self.c_list) - 1) / 2

    def encode(self, x):
        y = x.float() @ self.rot
        norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        codes = torch.bucketize(y / norm * math.sqrt(self.d), self.edges).to(torch.uint8)
        h = self.d // 2
        return codes[..., :h] | (codes[..., h:] << 4), norm[..., 0].half()

    def decode(self, packed, norm, dtype=torch.float32):
        codes = torch.cat([packed & 15, packed >> 4], -1).long()
        y = self.c[codes] * (norm.float()[..., None] / math.sqrt(self.d))
        return (y @ self.rot.T).to(dtype)


def _concat(mods):
    """exp 22 fused_decode._concat (copied: that module imports Triton): concatenated weight, modules become views."""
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


def triton_next_pow2(x):
    return 1 << (x - 1).bit_length()


def _single(m):
    if isinstance(m, nn.Linear):
        return m.weight.data, None
    return m.weight_fp8.view(torch.uint8), m.weight_scale


class BatchedDecoder:
    def __init__(self, model, batch, capacity, kv="bf16", backend="triton", quant=None, splits=None, max_out=4096):
        if kv not in ("bf16", "turbo4"):
            raise ValueError("kv must be 'bf16' or 'turbo4'")
        cfg = model.config
        self.model, self.B, self.capacity, self.kv, self.backend = model, batch, capacity, kv, backend
        self.layers = model.model.layers
        self.L = len(self.layers)
        self.hk, self.h = cfg.num_key_value_heads, cfg.num_attention_heads
        self.d = getattr(self.layers[0].self_attn, "head_dim", cfg.hidden_size // self.h)
        self.g = self.h // self.hk
        self.hidden, self.eps = cfg.hidden_size, cfg.rms_norm_eps
        dev = model.lm_head.weight.device
        self.dev = dev
        self.dt = model.model.embed_tokens.weight.dtype
        B, L, hk, d = batch, self.L, self.hk, self.d
        if kv == "bf16":
            self.kall = torch.zeros(L, B, hk, capacity, d, device=dev, dtype=self.dt)
            self.vall = torch.zeros_like(self.kall)
        else:
            self.quant = quant or Quantizer(d, 4, dev)
            if len(self.quant.c_list) != 16:
                raise ValueError("turbo4 needs a 4-bit evenly spaced codebook")
            self.kc = torch.zeros(L, B, hk, capacity, d // 2, device=dev, dtype=torch.uint8)
            self.vc = torch.zeros_like(self.kc)
            self.kn = torch.zeros(L, B, hk, capacity, device=dev, dtype=torch.float16)
            self.vn = torch.zeros_like(self.kn)
            self.knew = torch.zeros(B, hk, 1, d, device=dev, dtype=self.dt)    # this step's k / v before quantizing
            self.vnew = torch.zeros_like(self.knew)
        self.length = torch.zeros(B, dtype=torch.long, device=dev)      # filled cache slots per sequence
        self.position = torch.zeros(B, dtype=torch.long, device=dev)    # RoPE position of the next token
        self.token = torch.zeros(B, dtype=torch.long, device=dev)
        self.step_i = torch.zeros(B, dtype=torch.long, device=dev)
        self.out = torch.zeros(B, max_out, dtype=torch.long, device=dev)
        self.hbuf = torch.zeros(B, self.hidden, device=dev, dtype=self.dt)
        self.rows = torch.arange(B, device=dev)
        self.graph = None
        if backend == "triton":
            self._init_triton(splits)

    # ------------------------------------------------------------------------------------------------ state
    def k_layer(self, i):
        return self.kall[i], self.vall[i]

    @torch.inference_mode()
    def load(self, b, cache, prompt_len, first_token):
        """Copy a prefilled cache (DynamicCache-like: .layers[i].keys / .values [1, Hkv, m, D]) into row b."""
        m = cache.layers[0].keys.shape[-2]
        if m >= self.capacity:
            raise ValueError("capacity too small for the prompt")
        for i, layer in enumerate(cache.layers):
            k, v = layer.keys[0], layer.values[0]
            if self.kv == "bf16":
                self.kall[i, b, :, :m].copy_(k)
                self.vall[i, b, :, :m].copy_(v)
            else:
                for x, codes, norms in ((k, self.kc, self.kn), (v, self.vc, self.vn)):
                    c, n = self.quant.encode(x)
                    codes[i, b, :, :m].copy_(c)
                    norms[i, b, :, :m].copy_(n)
        self.length[b] = m
        self.position[b] = prompt_len
        self.step_i[b] = 0
        self.feed(b, first_token)

    @torch.inference_mode()
    def fill_random(self, lengths, token=1000):
        """Benchmark state: row b holds lengths[b] random cache entries."""
        for b, n in enumerate(lengths):
            if self.kv == "bf16":
                self.kall[:, b, :, :n].normal_()
                self.vall[:, b, :, :n].normal_()
            else:
                self.kc[:, b, :, :n].random_(0, 256)
                self.vc[:, b, :, :n].random_(0, 256)
                self.kn[:, b, :, :n].uniform_(5, 15)
                self.vn[:, b, :, :n].uniform_(0.5, 2)
            self.length[b] = n
            self.position[b] = n
            self.step_i[b] = 0
            self.feed(b, token)

    @torch.inference_mode()
    def feed(self, b, token):
        self.token[b] = token
        self.hbuf[b].copy_(self.model.model.embed_tokens.weight[token])

    def _state(self):
        return [t.clone() for t in (self.length, self.position, self.token, self.step_i, self.hbuf)]

    def _restore(self, saved):
        for t, x in zip((self.length, self.position, self.token, self.step_i, self.hbuf), saved):
            t.copy_(x)

    def generated(self, b):
        return self.out[b, :int(self.step_i[b])].tolist()

    # ------------------------------------------------------------------------------------------------ step
    def step(self):
        self._step_triton() if self.backend == "triton" else self._step_torch()

    def _write_new(self, i, k, v, slot):
        """k / v [B, Hkv, D] -> cache row b at slot[b]."""
        if self.kv == "bf16":
            self.kall[i][self.rows, :, slot] = k
            self.vall[i][self.rows, :, slot] = v
        else:
            for x, codes, norms in ((k, self.kc, self.kn), (v, self.vc, self.vn)):
                c, n = self.quant.encode(x)
                codes[i][self.rows, :, slot] = c
                norms[i][self.rows, :, slot] = n

    def _step_torch(self):
        """Reference step from the HF modules: masked attention over every slot <= length[b] (FP32 softmax)."""
        B = self.B
        h = self.hbuf[:, None]
        cos, sin = self.model.model.rotary_emb(h, self.position[:, None])
        slot = self.length.clone()
        visible = torch.arange(self.capacity, device=self.dev)[None] <= slot[:, None]           # [B, cap]
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(h)
            q = attn.q_proj(x).view(B, 1, self.h, self.d).transpose(1, 2)
            k = attn.k_proj(x).view(B, 1, self.hk, self.d).transpose(1, 2)
            v = attn.v_proj(x).view(B, 1, self.hk, self.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self._write_new(i, k[:, :, 0], v[:, :, 0], slot)
            if self.kv == "bf16":
                K, V = self.kall[i].float(), self.vall[i].float()
            else:
                K = self.quant.decode(self.kc[i], self.kn[i])
                V = self.quant.decode(self.vc[i], self.vn[i])
            qg = q[:, :, 0].float().view(B, self.hk, self.g, self.d)
            s = (qg @ K.transpose(-1, -2)) * attn.scaling                                       # [B, Hkv, G, cap]
            s = s.masked_fill(~visible[:, None, None], -float("inf"))
            o = (s.softmax(-1) @ V).to(self.dt).reshape(B, 1, self.h * self.d)
            h = h + attn.o_proj(o)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(self.model.model.norm(h))[:, 0]
        nxt = logits.argmax(-1)
        self.out[self.rows, self.step_i.clamp(max=self.out.shape[1] - 1)] = nxt
        self.token.copy_(nxt)
        self.length.add_(1)
        self.position.add_(1)
        self.step_i.add_(1)
        self.hbuf.copy_(self.model.model.embed_tokens(nxt))

    # ------------------------------------------------------------------------------------------------ triton
    def _init_triton(self, splits):
        from experiments.exp_29_batched import batched_kernels as bk
        self.bk = bk
        dev, B = self.dev, self.B
        rot = self.model.model.rotary_emb
        self.inv_freq = rot.inv_freq.float().contiguous()
        self.rot_scale = float(rot.attention_scaling)
        cached = getattr(self.model, "_exp29_weights", None)
        q0 = self.layers[0].self_attn.q_proj
        q0 = q0.weight if isinstance(q0, nn.Linear) else q0.weight_fp8
        if cached is not None and cached[0]["qkv"].data_ptr() == q0.data_ptr():
            self.w = cached                     # this model's projections are already concatenated views
        else:
            self.w = []
            for layer in self.layers:
                attn, mlp = layer.self_attn, layer.mlp
                qkv, qkv_s = _concat([attn.q_proj, attn.k_proj, attn.v_proj])
                gu, gu_s = _concat([mlp.gate_proj, mlp.up_proj])
                o, o_s = _single(attn.o_proj)
                dn, dn_s = _single(mlp.down_proj)
                self.w.append(dict(ln1=layer.input_layernorm.weight, ln2=layer.post_attention_layernorm.weight,
                                   qkv=qkv, qkv_s=qkv_s, o=o, o_s=o_s, gu=gu, gu_s=gu_s, dn=dn, dn_s=dn_s,
                                   scaling=attn.scaling))
            self.model._exp29_weights = self.w
        self.fp8 = self.w[0]["qkv_s"] is not None
        self.inter = self.w[0]["dn"].shape[1]
        self.norm_w = self.model.model.norm.weight
        self.head_w = self.model.lm_head.weight
        self.embed_w = self.model.model.embed_tokens.weight
        self.xn = torch.zeros(B, self.hidden, device=dev, dtype=self.dt)
        self.qbuf = torch.zeros(B, self.h * self.d, device=dev, dtype=self.dt)
        self.obuf = torch.zeros_like(self.qbuf)
        self.act = torch.zeros(B, self.inter, device=dev, dtype=self.dt)
        if self.kv == "bf16":
            self.splits = splits or bk.attn_splits(self.capacity, B, self.hk, dev)
            rs = self.g
        else:
            self.splits = splits or bk.attn_splits(self.capacity, B, self.hk, dev, bn=bk.Launch.turbo["BN"])
            rs = max(16, triton_next_pow2(self.g + 2))
            self.qr = torch.zeros(B, self.hk, rs, self.d, device=dev, dtype=torch.float16)
            self.zero_slot = torch.zeros(B, dtype=torch.long, device=dev)
            self.orot = torch.zeros(B, self.h, self.d, device=dev, dtype=torch.float32)
            self.rot = self.quant.rot.float().contiguous()
            self.quant.edges = self.quant.edges.float().contiguous()
        self.pm = torch.empty(B * self.hk * self.splits * rs, device=dev, dtype=torch.float32)
        self.pl = torch.empty_like(self.pm)
        self.po = torch.empty(B * self.hk * self.splits * rs, self.d, device=dev, dtype=torch.float32)
        hp = bk.head_programs(self.head_w.shape[0])
        self.pv = torch.empty(hp, bk.bp(B), device=dev, dtype=torch.float32)
        self.pi = torch.empty(hp, bk.bp(B), device=dev, dtype=torch.int32)

    def _step_triton(self):
        bk, fp8 = self.bk, self.fp8
        turbo = self.kv == "turbo4"
        for i, w in enumerate(self.w):
            bk.rmsnorm(self.hbuf, w["ln1"], self.xn, eps=self.eps)
            if turbo:
                kdst, vdst, slot = self.knew, self.vnew, self.zero_slot
            else:
                kdst, vdst, slot = self.kall[i], self.vall[i], self.length
            bk.qkv_rope(self.xn, w["qkv"], w["qkv_s"], self.inv_freq, self.position, slot, self.qbuf, kdst, vdst,
                        nq=self.h, nkv=self.hk, d=self.d, rot_scale=self.rot_scale, fp8=fp8)
            if turbo:
                bk.turbo_prep(self.qbuf, self.knew, self.vnew, self.rot, self.quant.edges, self.length, self.qr,
                              self.kc[i], self.kn[i], self.vc[i], self.vn[i])
                bk.turbo_attention(self.qr, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.rot, self.length,
                                   self.pm, self.pl, self.po, self.orot, self.obuf, splits=self.splits, groups=self.g,
                                   scale=w["scaling"], step=self.quant.step, off=self.quant.off)
            else:
                bk.attention(self.qbuf, self.kall[i], self.vall[i], self.length, self.pm, self.pl, self.po,
                             self.obuf, splits=self.splits, groups=self.g, scale=w["scaling"])
            bk.gemm_residual(self.obuf, w["o"], w["o_s"], self.hbuf, "o", fp8=fp8)
            bk.rmsnorm(self.hbuf, w["ln2"], self.xn, eps=self.eps)
            bk.gate_up(self.xn, w["gu"], w["gu_s"], self.act, fp8=fp8)
            bk.gemm_residual(self.act, w["dn"], w["dn_s"], self.hbuf, "down", fp8=fp8)
        bk.rmsnorm(self.hbuf, self.norm_w, self.xn, eps=self.eps)
        bk.head_argmax(self.xn, self.head_w, self.pv, self.pi)
        bk.finish(self.pv, self.pi, self.embed_w, self.hbuf, self.out, self.token, self.position, self.length,
                  self.step_i)

    # ------------------------------------------------------------------------------------------------ graphs
    @torch.inference_mode()
    def capture(self):
        """Record `step` as a CUDA graph (state restored around the warm-up runs; cache slots they wrote are beyond
        every sequence's length and get overwritten)."""
        saved = self._state()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self.step()
                self._restore(saved)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.step()
        self._restore(saved)

    @torch.inference_mode()
    def run(self, steps, graph=True):
        if graph and self.graph is None:
            self.capture()
        for _ in range(steps):
            self.graph.replay() if graph else self.step()
