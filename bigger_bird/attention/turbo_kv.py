"""TurboQuant-style compressed KV cache (accuracy test of a full cache with no eviction).

Every cached key/value vector (head_dim d) is stored as b-bit codes, following TurboQuant's MSE quantizer
(Zandieh et al. 2025, arXiv 2504.19874): rotate by a fixed random orthogonal matrix so each coordinate is
approximately N(0, |x|^2 / d), store |x| (FP16) and quantize every coordinate of x / |x| * sqrt(d) with the
b-bit quantizer for N(0, 1): evenly spaced levels by default (1M follow-up facts 91 vs 92 of 100 for Lloyd-Max,
within noise, and a ~3x faster decode kernel at 1M; `uniform=False` for Lloyd-Max). The paper's 1-bit QJL
residual (unbiased inner products) is not used, so keys are slightly biased; this is the conservative variant. Codes are kept 4 bits each (2 per byte) for
b <= 4; memory figures for b = 3 count 3 bits.

Prefill attends over the exact K/V it just computed and only stores codes. Decode attends densely over the
whole quantized cache: with `fused` (default on CUDA) through bigger_bird/kernels/turbo_decode.py, which reads codes and norms
directly (query rotated once, output un-rotated once; ~21x faster than rebuilding the cache, RTX 3080 at 128K);
otherwise by dequantizing one layer's cache at a time. bigger_bird.attention.attention's exact decode path calls `attend`. With `stage_on_cpu`
the codes are written to CPU memory during prefill and moved to the GPU by `after_prefill()`, so they do not
add to the prefill activation peak (needed at ~1M tokens on an 80 GB GPU). That makes decode
slow (it rebuilds BF16 K/V per layer per token); it measures accuracy, not speed. Batch 1.

Opt-in landmark sparse decode (`landmark=` config, experiments/exp_24_landmark_sparse): each layer also keeps fp8
mean key / value summaries per C-token chunk (built after prefill, refreshed as decode appends), and a decode step
attends exactly to the sink, the window and the top budget / C chunks, plus one landmark term per skipped chunk
(bigger_bird/kernels/turbo_decode.turbo_decode_landmark; `landmark_decode_ref` is the PyTorch reference). Off by default.
"""
import math

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

try:
    from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode, turbo_decode_landmark
except ModuleNotFoundError as e:          # no Triton (CPU): only the PyTorch paths below work
    if e.name != "triton":
        raise
    landmark_summarize = turbo_decode = turbo_decode_landmark = None

LANDMARK = {"variant": "mean", "store": "fp8", "C": 32, "budget": 8192, "rescore": 1, "tail": True, "sink": 64,
            "window": 4096}


def lloyd_max_gaussian(bits, iters=200, grid=200001):
    """Centroids of the b-bit Lloyd-Max (MSE-optimal) scalar quantizer for N(0, 1)."""
    x = torch.linspace(-8, 8, grid, dtype=torch.float64)
    w = torch.exp(-x * x / 2)
    c = torch.linspace(-2.5, 2.5, 2 ** bits, dtype=torch.float64)
    for _ in range(iters):
        edges = (c[1:] + c[:-1]) / 2
        cell = torch.bucketize(x, edges)
        c = torch.zeros_like(c).index_add_(0, cell, w * x) / torch.zeros_like(c).index_add_(0, cell, w)
    return c.float()


def uniform_gaussian(bits, grid=200001):
    """Evenly spaced 2^b levels (step * (i - (2^b - 1) / 2)) with the step minimizing MSE for N(0, 1)."""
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


class TurboQuantizer:
    def __init__(self, d, bits, device, seed=0, uniform=True):
        """`uniform` (default): evenly spaced levels (decoded with one multiply-add; ~10-20% more MSE than Lloyd-Max).
        `uniform=False`: Lloyd-Max (MSE-optimal) levels."""
        if not 1 <= bits <= 4:
            raise ValueError("bits must be in 1..4")
        g = torch.Generator().manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
        self.rot = (q * torch.sign(torch.diagonal(r))).float().to(device)   # random orthogonal [d, d]
        c = uniform_gaussian(bits) if uniform else lloyd_max_gaussian(bits)
        c = (c - c.flip(0)) / 2                                  # exactly symmetric (bigger_bird/kernels/turbo_decode.py relies on it)
        self.c = c.to(device)
        self.c_list = c.tolist()                                 # for the decode kernel without a GPU -> CPU read
        self.edges = (self.c[1:] + self.c[:-1]) / 2
        self.d, self.bits = d, bits

    def encode(self, x):
        """[..., d] -> (uint8 codes [..., d/2], FP16 norms [...]). Byte i holds coordinate i in its low nibble and
        coordinate i + d/2 in its high nibble (the decode kernel works on the two halves without interleaving)."""
        y = x.float() @ self.rot
        norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        codes = torch.bucketize(y / norm * math.sqrt(self.d), self.edges).to(torch.uint8)
        h = self.d // 2
        return codes[..., :h] | (codes[..., h:] << 4), norm[..., 0].half()

    def decode(self, packed, norm, dtype):
        codes = torch.cat([packed & 15, packed >> 4], -1).long()
        y = self.c[codes] * (norm.float()[..., None] / math.sqrt(self.d))
        return (y @ self.rot.T).to(dtype)


def landmark_config(cfg):
    """Fill in and check a landmark config (exp 24 README keys). Only the recommended recipe is implemented: mean
    summaries in fp8, lse aggregation, no token rescoring."""
    cfg = {**LANDMARK, **(cfg or {})}
    unknown = set(cfg) - set(LANDMARK) - {"agg"}
    if unknown:
        raise ValueError(f"unknown landmark keys {sorted(unknown)}")
    if cfg["variant"] != "mean" or cfg["store"] != "fp8" or cfg["rescore"] != 1 or cfg.get("agg", "lse") != "lse":
        raise ValueError("landmark decode implements variant=mean, store=fp8, rescore=1, agg=lse only")
    C = cfg["C"]
    if C < 16 or C & (C - 1) or cfg["window"] < C or cfg["budget"] < C or cfg["sink"] < 0:
        raise ValueError("landmark: C a power of two >= 16, window >= C, budget >= C")
    return cfg


def fp8_bits(x):
    """fp32 -> e4m3fn bit patterns (uint8), saturating at +-448."""
    return x.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def fp8_values(b):
    return b.view(torch.float8_e4m3fn).float()


def rotated(quant, packed, norm):
    """Packed codes + norms -> rotated dequantized vectors y_hat = c[code] * |y| / sqrt(d) (fp32)."""
    codes = torch.cat([packed & 15, packed >> 4], -1).long()
    return quant.c.to(packed.device)[codes] * (norm.float()[..., None] / math.sqrt(quant.d))


def landmark_summarize_ref(quant, kc, kn, vc, vn, mk, mv, C, lo, hi):
    """PyTorch version of bigger_bird.kernels.turbo_decode.landmark_summarize: fp8 mean rotated key / value of every chunk holding
    tokens [lo, hi), over its tokens before hi."""
    if hi <= lo:
        return
    c0, c1 = lo // C, (hi - 1) // C + 1
    for codes, norms, out in ((kc, kn, mk), (vc, vn, mv)):
        y = rotated(quant, codes[:, c0 * C:hi], norms[:, c0 * C:hi])
        y = torch.nn.functional.pad(y, (0, 0, 0, (c1 - c0) * C - y.shape[1])).view(y.shape[0], c1 - c0, C, -1)
        cnt = (torch.arange((c1 - c0) * C, device=y.device) < hi - c0 * C).view(c1 - c0, C).sum(1)
        out[:, c0:c1] = fp8_bits(y.sum(2) / cnt[None, :, None]).to(out.device)


def landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, scale, n, cfg, return_selection=False, starts=None):
    """PyTorch reference of bigger_bird.kernels.turbo_decode.turbo_decode_landmark: q [H, d] over the first n cached tokens.
    Computes the skipped chunks' landmark terms directly (the kernel path subtracts the chosen ones from a total).
    `starts` [Hkv, k] (token starts of chosen chunks, -1 = none) overrides the selection (tests)."""
    cfg = landmark_config(cfg)
    C, sink, window = cfg["C"], cfg["sink"], cfg["window"]
    h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    l2e = 1 / math.log(2)
    qr = (q.float() @ quant.rot.to(q.device)).view(hk, g, d)
    yk, yv = rotated(quant, kc[:, :n], kn[:, :n]), rotated(quant, vc[:, :n], vn[:, :n])
    ns = -(-sink // C)
    w0 = max(ns, max(n - window, 0) // C)
    pos = torch.arange(n, device=q.device)
    always = (pos < ns * C) | (pos >= w0 * C)
    logits = scale * l2e * torch.einsum("hgd,hnd->hgn", qr, yk)               # log2 units
    lse2 = lambda x: torch.logsumexp(x / l2e, -1) * l2e
    lse_a = lse2(logits[..., always])
    est = scale * l2e * torch.einsum("hgd,hcd->hgc", qr, fp8_values(mk[:, ns:w0]).to(q.device)) + math.log2(C)
    lse = torch.logaddexp2(lse_a, lse2(est)) if est.shape[-1] else lse_a
    score = (est - lse[..., None]).amax(1)                                     # [hk, w0 - ns]
    k = min(cfg["budget"] // C, score.shape[-1])
    idx = score.topk(k, -1).indices
    chosen = torch.zeros(hk, score.shape[-1], dtype=torch.bool, device=q.device)
    if starts is None:
        chosen.scatter_(1, idx, True)
    else:
        for h_, s_ in enumerate(starts.tolist()):
            for x in s_:
                if x >= 0:
                    chosen[h_, x // C - ns] = True
    keep = always.expand(hk, n).clone()
    keep[:, ns * C:w0 * C] |= chosen.repeat_interleave(C, 1)
    tok = logits.masked_fill(~keep[:, None], -float("inf"))
    lm = est.masked_fill(chosen[:, None], -float("inf"))
    if not cfg["tail"]:
        lm = lm.masked_fill(torch.ones_like(chosen)[:, None], -float("inf"))
    mx = tok.amax(-1)
    if lm.shape[-1]:
        mx = torch.maximum(mx, lm.amax(-1))
    mx = mx[..., None]
    pt, pl = torch.exp2(tok - mx), torch.exp2(lm - mx)
    num = torch.einsum("hgn,hnd->hgd", pt, yv) + torch.einsum("hgc,hcd->hgd", pl, fp8_values(mv[:, ns:w0]).to(q.device))
    out = (num / (pt.sum(-1) + pl.sum(-1))[..., None]).reshape(h, d) @ quant.rot.to(q.device).T
    out = out.to(q.dtype)
    if return_selection:
        return out, (idx + ns) * C
    return out


class TurboLayer(DynamicLayer):
    def __init__(self, quant, hk, d, capacity, dtype, device, chunk=65536, stage_on_cpu=False, fused=True,
                 landmark=None):
        super().__init__()
        self.q, self.chunk, self.n, self.fused = quant, chunk, 0, fused
        store = "cpu" if stage_on_cpu else device
        self.kc = torch.empty(hk, capacity, d // 2, dtype=torch.uint8, device=store)
        self.vc = torch.empty_like(self.kc)
        self.kn = torch.empty(hk, capacity, dtype=torch.float16, device=store)
        self.vn = torch.empty_like(self.kn)
        self.dtype, self.device, self.is_initialized = dtype, device, True
        self.keys = self.values = torch.empty(0, device=device)
        self.landmark = landmark_config(landmark) if landmark is not None else None
        if self.landmark is not None:          # fp8 chunk summaries (uint8 bits), always on the decode device
            nc = -(-capacity // self.landmark["C"])
            self.mk = torch.zeros(hk, nc, d, dtype=torch.uint8, device=device)
            self.mv = torch.zeros_like(self.mk)

    def get_seq_length(self):
        return self.n

    def _store(self, x, codes, norms):
        for s in range(0, x.shape[1], self.chunk):           # bound the FP32 temporaries
            c, nrm = self.q.encode(x[:, s:s + self.chunk])
            codes[:, self.n + s:self.n + s + c.shape[1]] = c.to(codes.device)
            norms[:, self.n + s:self.n + s + c.shape[1]] = nrm.to(norms.device)

    def _load(self, codes, norms):
        out = torch.empty(codes.shape[0], self.n, self.q.d, dtype=self.dtype, device=self.device)
        for s in range(0, self.n, self.chunk):
            out[:, s:s + self.chunk] = self.q.decode(codes[:, s:s + self.chunk], norms[:, s:s + self.chunk], self.dtype)
        return out

    def update(self, key_states, value_states, *args, **kwargs):
        t = key_states.shape[-2]
        if self.n + t > self.kc.shape[1]:
            raise ValueError("compressed cache capacity exceeded")
        first = self.n == 0
        self._store(key_states[0], self.kc, self.kn)
        self._store(value_states[0], self.vc, self.vn)
        self.n += t
        if self.landmark is not None:
            self.summarize(self.n - t, self.n)
        if first:                                              # prefill: attend over the exact K/V
            return key_states, value_states
        if self.landmark is not None and t == 1:               # sparse decode needs the handle on every device
            handle = TurboHandle(self, (1, self.kc.shape[0], self.n, self.q.d))
            return handle, handle
        if self.fused and t == 1 and self.kc.is_cuda:
            handle = TurboHandle(self, (1, self.kc.shape[0], self.n, self.q.d))
            return handle, handle
        return self._load(self.kc[:, :self.n], self.kn[:, :self.n])[None], \
            self._load(self.vc[:, :self.n], self.vn[:, :self.n])[None]


    def summarize(self, lo, hi):
        """Refresh the summaries of the chunks holding tokens [lo, hi). Codes staged on the CPU for a CUDA decode
        are summarized by TurboKVCache.after_prefill instead."""
        C = self.landmark["C"]
        if self.kc.device != self.mk.device:
            return
        if self.kc.is_cuda and landmark_summarize is not None:
            landmark_summarize(self.kc, self.kn, self.vc, self.vn, self.mk, self.mv, self.q.c_list, C, lo=lo, hi=hi)
        else:
            landmark_summarize_ref(self.q, self.kc, self.kn, self.vc, self.vn, self.mk, self.mv, C, lo, hi)


class TurboHandle:
    """Stands in for the K / V tensors of one decode step; bigger_bird.attention.attention calls `attend` instead of SDPA."""

    def __init__(self, layer, shape):
        self.turbo, self.shape = layer, shape

    def attend(self, q, scale):
        """q [1, H, 1, d] -> [1, H, 1, d] attention over the layer's whole compressed cache."""
        layer = self.turbo
        n = layer.n
        lm = layer.landmark
        if lm is not None:
            nc = -(-n // lm["C"])
            if layer.fused and layer.kc.is_cuda and turbo_decode_landmark is not None:
                out = turbo_decode_landmark(q[0, :, 0], layer.kc[:, :n], layer.kn[:, :n], layer.vc[:, :n],
                                            layer.vn[:, :n], layer.mk[:, :nc], layer.mv[:, :nc], layer.q.c_list,
                                            layer.q.rot, scale=scale, C=lm["C"], budget=lm["budget"],
                                            sink=lm["sink"], window=lm["window"], tail=lm["tail"])
            else:
                out = landmark_decode_ref(q[0, :, 0], layer.kc, layer.kn, layer.vc, layer.vn, layer.mk, layer.mv,
                                          layer.q, scale, n, lm)
            return out[None, :, None]
        out = turbo_decode(q[0, :, 0], layer.kc[:, :n], layer.kn[:, :n], layer.vc[:, :n], layer.vn[:, :n],
                           layer.q.c_list, layer.q.rot, scale=scale)
        return out[None, :, None]


class TurboKVCache(DynamicCache):
    """Compressed KV cache for every layer; `bits` per coordinate (TurboQuant MSE quantizer)."""

    def __init__(self, model, capacity, bits=4, seed=0, stage_on_cpu=False, fused=True, uniform=True, landmark=None):
        """`landmark`: None (dense decode, default) or a landmark config dict (see `LANDMARK`)."""
        super().__init__(config=model.config)
        cfg = model.config
        hk, d = cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
        dev, dtype = model.lm_head.weight.device, model.lm_head.weight.dtype
        quant = TurboQuantizer(d, bits, dev, seed, uniform=uniform)
        self.layers = [TurboLayer(quant, hk, d, capacity, dtype, dev, stage_on_cpu=stage_on_cpu, fused=fused,
                                  landmark=landmark)
                       for _ in model.model.layers]
        self.bits = bits

    def after_prefill(self):
        """Move codes staged on the CPU during prefill to the GPU (no-op if they are already there), then build any
        landmark summaries that waited for them."""
        for layer in self.layers:
            pending = layer.landmark is not None and layer.kc.device != layer.mk.device
            layer.kc, layer.vc, layer.kn, layer.vn = (x.to(layer.device) for x in (layer.kc, layer.vc, layer.kn, layer.vn))
            if pending:
                layer.summarize(0, layer.n)

    def stored_gb(self, bits=None):
        """Memory the codes + norms would take at `bits` per coordinate (actual storage packs 4 bits)."""
        layer = self.layers[0]
        hk, d = layer.kc.shape[0], layer.q.d
        per_tok = hk * 2 * (d * (bits or self.bits) / 8 + 2)
        return per_tok * layer.n * len(self.layers) / 1e9


def register_attention(name="turbo_sdpa"):
    """Register an HF attention function that sends a TurboHandle (compressed decode) to `attend` and everything else
    to SDPA; set `model.config._attn_implementation = name`. bigger_bird.attention.attention handles TurboHandle itself."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def fn(module, query, key, value, attention_mask, scaling=None, **kw):
        if isinstance(key, TurboHandle):
            return key.attend(query, scaling if scaling is not None else module.scaling).transpose(1, 2), None
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kw)

    AttentionInterface.register(name, fn)
    return name
