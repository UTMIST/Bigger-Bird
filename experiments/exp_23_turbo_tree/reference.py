"""Pure-PyTorch tree / multi-query attention over a TurboKV 4-bit cache (format of bigger_bird/attention/turbo_kv.py).

Setting (one layer, batch 1): T query tokens (a draft tree, or T = 1 for plain decode), each with H query heads, attend to
  - the cached prefix [0, n): K/V stored as TurboKV codes (kc / vc [Hkv, cap, d/2] uint8, 2 codes per byte: coordinate i
    in the low nibble, i + d/2 in the high nibble) plus FP16 norms (kn / vn [Hkv, cap]), and
  - an optional small BF16 tree block (tree_k / tree_v [Hkv, T, d], the tree nodes' own k/v): node t sees node u iff
    tree_mask[t, u] (u is an ancestor of t or t itself).
GQA: query head h uses KV head h // G, G = H / Hkv.

Two implementations:
  - `dequant_sdpa`: ground truth. Rebuild FP32 K/V from the codes, concatenate the tree block, masked softmax.
  - `turbo_tree_reference`: the kernel's algebra in PyTorch (rotate q once, score raw codes with the evenly spaced decode
    folded into per-key scalars, split-K partials with a log-sum-exp merge, un-rotate once). It must equal
    `dequant_sdpa` to FP32 rounding; the Triton kernel (kernel.py) is checked against it.

Also a dependency-free quantizer (`make_quantizer`): bigger_bird.attention.turbo_kv imports the Triton decode kernel, so on a CPU-only
host without Triton the same encode / decode is reproduced here (identical codebook and bit layout).
"""
import functools
import math

import torch


# ----------------------------------------------------------------------------------------------- quantizer helpers
@functools.lru_cache(maxsize=None)
def _uniform_gaussian(bits, grid=200001):
    """Same as bigger_bird.attention.turbo_kv.uniform_gaussian: evenly spaced 2^b levels with the MSE-optimal step for N(0, 1)."""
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


class _Quantizer:
    """Minimal TurboQuantizer (uniform levels only): same rotation, codebook and packing as bigger_bird.attention.turbo_kv."""

    def __init__(self, d, bits, device, seed=0):
        g = torch.Generator().manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
        self.rot = (q * torch.sign(torch.diagonal(r))).float().to(device)
        c = _uniform_gaussian(bits).clone()
        c = (c - c.flip(0)) / 2
        self.c, self.c_list = c.to(device), c.tolist()
        self.edges = (self.c[1:] + self.c[:-1]) / 2
        self.d, self.bits = d, bits

    def encode(self, x):
        y = x.float() @ self.rot
        norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        codes = torch.bucketize(y / norm * math.sqrt(self.d), self.edges).to(torch.uint8)
        h = self.d // 2
        return codes[..., :h] | (codes[..., h:] << 4), norm[..., 0].half()

    def decode(self, packed, norm, dtype):
        return dequantize(packed, norm, self.c, self.rot).to(dtype)


def make_quantizer(d, bits=4, device="cpu", seed=0, uniform=True):
    """bigger_bird.attention.turbo_kv.TurboQuantizer when importable (needs Triton), else the identical local copy (uniform only)."""
    try:
        from bigger_bird.attention.turbo_kv import TurboQuantizer
    except ImportError:
        if not uniform:
            raise
        return _Quantizer(d, bits, device, seed)
    return TurboQuantizer(d, bits, device, seed, uniform=uniform)


# ----------------------------------------------------------------------------------------------- tree helpers
def ancestor_mask(parents):
    """parents[t] < t (parents[0] = -1 for the root) -> bool [T, T]: mask[t, u] iff u is t or an ancestor of t."""
    t = len(parents)
    m = torch.zeros(t, t, dtype=torch.bool)
    for i, p in enumerate(parents):
        if i and not 0 <= p < i:
            raise ValueError("parent must precede its child")
        m[i, i] = True
        if i:
            m[i] |= m[p]
    return m


def mask_to_bits(mask):
    """bool [T, T] (T <= 64) -> int64 [T], bit u of entry t = mask[t, u] (exp 22's ANC layout)."""
    t = mask.shape[0]
    if t > 64:
        raise ValueError("bitmask layout supports at most 64 tree nodes")
    w = torch.zeros(t, dtype=torch.int64, device=mask.device)
    for u in range(t):
        w |= mask[:, u].to(torch.int64) << u
    return w


def random_tree(t, gen=None):
    """Random parent list (parent of node i uniform in [0, i))."""
    return [-1] + [int(torch.randint(0, i, (1,), generator=gen)) for i in range(1, t)]


# ----------------------------------------------------------------------------------------------- references
def dequantize(packed, norm, codebook, rot):
    """[..., d/2] uint8 codes + [...] norms -> FP32 [..., d] (= TurboQuantizer.decode in FP32)."""
    d = packed.shape[-1] * 2
    codes = torch.cat([packed & 15, packed >> 4], -1).long()
    cb = torch.as_tensor(codebook, dtype=torch.float32, device=packed.device)
    y = cb[codes] * (norm.float()[..., None] / math.sqrt(d))
    return y @ rot.float().T


def _as_tq(q):
    return (q[None], True) if q.dim() == 2 else (q, False)


def dequant_sdpa(q, kc, kn, vc, vn, codebook, rot, *, scale, n=None, tree_k=None, tree_v=None, tree_mask=None):
    """Ground truth. q [T, H, d] (or [H, d]); returns FP32 [T, H, d] (or [H, d])."""
    q, squeeze = _as_tq(q)
    t, h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    n = kc.shape[1] if n is None else int(n)
    k = dequantize(kc[:, :n], kn[:, :n], codebook, rot)                      # [hk, n, d]
    v = dequantize(vc[:, :n], vn[:, :n], codebook, rot)
    allow = torch.ones(t, n, dtype=torch.bool, device=q.device)
    if tree_k is not None:
        k = torch.cat([k, tree_k.float()], 1)
        v = torch.cat([v, tree_v.float()], 1)
        allow = torch.cat([allow, tree_mask.to(q.device)], 1)
    k, v = k.repeat_interleave(g, 0), v.repeat_interleave(g, 0)             # [h, L, d]
    s = torch.einsum("thd,hld->htl", q.float(), k) * scale
    s = s.masked_fill(~allow[None], float("-inf"))
    out = torch.einsum("htl,hld->thd", torch.softmax(s, -1), v)
    return out[0] if squeeze else out


def _evenly_spaced(codebook):
    cb = [float(c) for c in codebook]
    steps = [b - a for a, b in zip(cb, cb[1:])]
    if max(steps) - min(steps) < 1e-5 * max(steps):
        return steps[0], (len(cb) - 1) / 2
    return None


def turbo_tree_reference(q, kc, kn, vc, vn, codebook, rot, *, scale, n=None, tree_k=None, tree_v=None,
                         tree_mask=None, split_len=1000, codes_fp16=False):
    """The Triton kernel's algorithm in PyTorch (FP32). Same signature / result as `dequant_sdpa`.

    Rows of a KV head are (node t, group g) pairs, row = t * G + g, so each code tile serves all T x G rows.
    Evenly spaced codebook c[i] = step * (i - off): with raw codes r and per-key norm s_j / sqrt(d),
        q . k_j = step * s_j / sqrt(d) * (q_rot . r_j - off * sum(q_rot)),
        sum_j p_j v_j = step / sqrt(d) * (sum_j (p_j s_j) r_j - off * sum_j p_j s_j),
    so codes are only ever converted to the exact small integers 0..15 (the kernel does that with an FP16 magic-number
    unpack). Other codebooks fall back to a table lookup here. `codes_fp16` rounds q_rot and p_j * s_j to FP16 the
    way the kernel does (for tolerance studies)."""
    q, squeeze = _as_tq(q)
    t, h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    n = kc.shape[1] if n is None else int(n)
    rot = rot.float()
    qr = (q.float() @ rot).reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d)   # rotated rows
    if codes_fp16:
        qr = qr.half().float()
    even = _evenly_spaced(codebook)
    cb = torch.as_tensor(codebook, dtype=torch.float32, device=q.device)
    m_parts, l_parts, o_parts = [], [], []
    for j0 in range(0, n, split_len):                                       # split-K partials
        j1 = min(j0 + split_len, n)
        raw_k = torch.cat([kc[:, j0:j1] & 15, kc[:, j0:j1] >> 4], -1).long()             # [hk, L, d]
        raw_v = torch.cat([vc[:, j0:j1] & 15, vc[:, j0:j1] >> 4], -1).long()
        sk = kn[:, j0:j1].float() / math.sqrt(d)
        sv = vn[:, j0:j1].float() / math.sqrt(d)
        if even:
            step, off = even
            s = (torch.einsum("hrd,hld->hrl", qr, raw_k.float()) - off * qr.sum(-1, keepdim=True)) * (step * sk[:, None])
        else:
            s = torch.einsum("hrd,hld->hrl", qr, cb[raw_k] * sk[..., None])
        s = s * scale
        m = s.amax(-1)
        p = torch.exp(s - m[..., None])
        if even:
            pn = p * vn[:, None, j0:j1].float()
            if codes_fp16:
                pn = pn.half().float()
            o = (torch.einsum("hrl,hld->hrd", pn, raw_v.float()) - off * pn.sum(-1, keepdim=True)) * (step / math.sqrt(d))
        else:
            o = torch.einsum("hrl,hld->hrd", p, cb[raw_v] * sv[..., None])
        m_parts.append(m), l_parts.append(p.sum(-1)), o_parts.append(o)
    if tree_k is not None:                                                  # the BF16 tree block, rotated too
        tk, tv = tree_k.float() @ rot, tree_v.float() @ rot                 # [hk, T, d]
        s = torch.einsum("hrd,hud->hru", qr, tk) * scale
        allow = tree_mask.to(q.device).repeat_interleave(g, 0)              # row t * G + g -> node t
        s = s.masked_fill(~allow[None], float("-inf"))
        m = s.amax(-1)
        p = torch.exp(s - m[..., None])
        m_parts.append(m), l_parts.append(p.sum(-1)), o_parts.append(torch.einsum("hru,hud->hrd", p, tv))
    m = torch.stack(m_parts)                                                # [S, hk, R]
    w = torch.exp(m - m.amax(0, keepdim=True))
    l = (torch.stack(l_parts) * w).sum(0)
    o = (torch.stack(o_parts) * w[..., None]).sum(0) / l[..., None]         # [hk, R, d] rotated
    o = o.reshape(hk, t, g, d).permute(1, 0, 2, 3).reshape(t, h, d) @ rot.T
    return o[0] if squeeze else o
