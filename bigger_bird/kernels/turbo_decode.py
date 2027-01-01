"""Fused one-token decode attention over a TurboQuant-style compressed KV cache (bigger_bird/attention/turbo_kv.py).

The cache stores, per key/value vector x (head dim d): y = x @ R (R a random orthogonal [d, d]) as 4-bit codes
of y / |y| * sqrt(d) plus |y| in FP16 (byte i: coordinate i in the low nibble, i + d/2 in the high nibble, so the
kernel scores the two halves separately and never interleaves codes); decoding gives y_hat = c[code] * |y| / sqrt(d) and
x_hat = y_hat @ R^T. Attention never rebuilds x_hat:
  scores   q . x_hat = (q @ R) . y_hat          -> rotate the query once per layer
  output   sum_j p_j x_hat_j = (sum_j p_j y_hat_j) @ R^T  -> un-rotate the output once per layer
so the kernel reads only codes and norms (~d/2 + 2 bytes per vector) and decodes them in registers.

Code -> value uses no memory lookup: the codebook is symmetric (c[2^b - 1 - i] = -c[i]), so a code gives a sign
and one of 2^(b-1) magnitudes, chosen with a 3-level select tree (exact, same values as a table lookup). An evenly
spaced codebook (bigger_bird.attention.turbo_kv uniform=True) is detected and not decoded per element at all: the kernel
multiplies the raw codes and applies (code - offset) * step and the norms to per-key scalars (see `_partial`).

Split-K flash-decoding layout as bigger_bird/kernels/bigger_bird_decode.py: one program per (KV head, chunk of keys), partial
softmax merged in PyTorch. Two variants for the `groups` query heads of a KV head (4 for Llama-8B): "dot" pads
them to 16 rows for tensor-core tl.dot, "fma" uses plain multiply-adds on the real rows only. `variant="auto"`
times both once per shape and keeps the faster (do that first call outside CUDA-graph capture). `n` may be a
1-element GPU tensor (CUDA-graph safe).

`turbo_decode_landmark` (opt-in, exp 24): sparse decode over sink + window + top chunks with fp8 chunk summaries and a
landmark tail for the skipped chunks; see the section comment below.
"""
import math

import torch
import triton
import triton.language as tl

_ROUND = 128          # split lengths are multiples of every autotuned BN


@triton.jit
def _value(code, HALF: tl.constexpr, M0, M1, M2, M3, M4, M5, M6, M7, MODE: tl.constexpr):
    """Code -> centroid. MODE 0: symmetric codebook (magnitudes M0 < ... < M[HALF-1]) by select tree;
    1: evenly spaced, (code - M1) * M0; 2 (benchmark ablation, wrong values): plain int->float, no codebook."""
    if MODE == 1:
        return (code.to(tl.float32) - M1) * M0
    if MODE == 2:
        return code.to(tl.float32)
    pos = code >= HALF
    idx = tl.where(pos, code - HALF, HALF - 1 - code)
    b0 = (idx & 1) != 0
    b1 = (idx & 2) != 0
    lo = tl.where(b1, tl.where(b0, M3, M2), tl.where(b0, M1, M0))
    hi = tl.where(b1, tl.where(b0, M7, M6), tl.where(b0, M5, M4))
    v = tl.where((idx & 4) != 0, hi, lo)
    return tl.where(pos, v, -v)


@triton.jit
def _decode_tile(C, N_, base_c, base_n, pos, ok, half, sc1,
                 HALF: tl.constexpr, M0, M1, M2, M3, M4, M5, M6, M7, D: tl.constexpr, MODE: tl.constexpr,
                 NO_CODES: tl.constexpr):
    """-> (first half, second half) of the rotated vectors, each [BN, D/2] fp32. NO_CODES (benchmark ablation)
    skips reading the codes."""
    if NO_CODES:
        b = (pos[:, None] + half[None, :]).to(tl.int32) & 255
    else:
        b = tl.load(C + base_c + pos[:, None] * sc1 + half[None, :], ok[:, None], other=0).to(tl.int32)
    norm = tl.load(N_ + base_n + pos, ok, other=0).to(tl.float32) * (1.0 / tl.sqrt(D * 1.0))
    lo = _value(b & 15, HALF, M0, M1, M2, M3, M4, M5, M6, M7, MODE) * norm[:, None]
    hi = _value(b >> 4, HALF, M0, M1, M2, M3, M4, M5, M6, M7, MODE) * norm[:, None]
    return lo, hi


@triton.jit
def _codes_tile(C, N_, base_c, base_n, pos, ok, half, sc1, D: tl.constexpr):
    """-> (low-nibble codes, high-nibble codes) as fp32 [BN, D/2] and norm / sqrt(D) [BN] (evenly spaced path)."""
    b = tl.load(C + base_c + pos[:, None] * sc1 + half[None, :], ok[:, None], other=0).to(tl.int32)
    norm = tl.load(N_ + base_n + pos, ok, other=0).to(tl.float32) * (1.0 / tl.sqrt(D * 1.0))
    return (b & 15).to(tl.float32), (b >> 4).to(tl.float32), norm


# The kernel is occupancy-limited at 128 registers per thread (Nsight Compute on H100): include small tiles and
# register caps so the tuner can trade registers for more resident warps.
_CONFIGS = ([triton.Config({"BN": bn}, num_warps=w, num_stages=s, maxnreg=r)
             for bn in (16, 32, 64) for w in (4, 8) for s in (1, 2) for r in (None, 64, 96)]
            + [triton.Config({"BN": 16}, num_warps=2, num_stages=s, maxnreg=r) for s in (1, 2) for r in (None, 64)])


@triton.autotune(configs=_CONFIGS, key=["G", "D", "DOT", "MODE", "NO_CODES"])     # configs that do not fit in shared memory are skipped
@triton.jit
def _partial(Q, KC, KN, VC, VN, PM, PL, PO, N_PTR,
             skc0, skc1, skn0, svc0, svc1, svn0,
             N, SPLIT_LEN, SPLITS, M0, M1, M2, M3, M4, M5, M6, M7,
             HALF: tl.constexpr, N_FROM_PTR: tl.constexpr, DOT: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
             D: tl.constexpr, SCALE: tl.constexpr, MODE: tl.constexpr, NO_CODES: tl.constexpr, BN: tl.constexpr):
    kv = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    if N_FROM_PTR:
        N = tl.load(N_PTR).to(tl.int64)
    rows = tl.arange(0, GP)
    half = tl.arange(0, D // 2)
    qrow = Q + (kv * G + rows)[:, None] * D
    q_lo = tl.load(qrow + half[None, :], (rows < G)[:, None], other=0)               # rotated query, fp32
    q_hi = tl.load(qrow + D // 2 + half[None, :], (rows < G)[:, None], other=0)
    if DOT:                                                                          # cast once, outside the loop
        q_lo = q_lo.to(tl.bfloat16)
        q_hi = q_hi.to(tl.bfloat16)
    j0 = split * SPLIT_LEN
    j1 = tl.minimum(j0 + SPLIT_LEN, N)
    acc_lo = tl.zeros((GP, D // 2), tl.float32)
    acc_hi = tl.zeros((GP, D // 2), tl.float32)
    denom = tl.zeros((GP,), tl.float32)
    maximum = tl.full((GP,), -1.0e20, tl.float32)
    # MODE 1 (evenly spaced, value = (code - M1) * M0) keeps the decode out of the loop: with c the raw codes,
    # q . x = M0 * norm * (q . c - M1 * sum(q)) and sum_j p_j x_j = M0 * (sum_j (p_j norm_j) c_j - M1 * sum_j p_j norm_j),
    # so the tiles multiply raw codes and only per-key scalars are scaled.
    qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
    psum = tl.zeros((GP,), tl.float32)
    if MODE == 1:
        for j in range(j0, j1, BN):
            pos = (j + tl.arange(0, BN)).to(tl.int64)
            ok = pos < j1
            k_lo, k_hi, kn = _codes_tile(KC, KN, kv * skc0, kv * skn0, pos, ok, half, skc1, D)
            if DOT:
                s = tl.dot(q_lo, tl.trans(k_lo.to(tl.bfloat16)))
                s = tl.dot(q_hi, tl.trans(k_hi.to(tl.bfloat16)), s)
            else:
                s = tl.sum(q_lo[:, None, :] * k_lo[None, :, :], 2) + tl.sum(q_hi[:, None, :] * k_hi[None, :, :], 2)
            s = (s - M1 * qsum[:, None]) * (kn * (M0 * SCALE * 1.4426950408889634))[None, :]
            s = tl.where(ok[None, :], s, -float("inf"))
            new_max = tl.maximum(tl.maximum(maximum, tl.max(s, 1)), -1.0e20)
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(s - new_max[:, None])
            v_lo, v_hi, vn = _codes_tile(VC, VN, kv * svc0, kv * svn0, pos, ok, half, svc1, D)
            pn = p * vn[None, :]
            if DOT:
                pb = pn.to(tl.bfloat16)
                acc_lo = tl.dot(pb, v_lo.to(tl.bfloat16), acc_lo * alpha[:, None])
                acc_hi = tl.dot(pb, v_hi.to(tl.bfloat16), acc_hi * alpha[:, None])
                psum = psum * alpha + tl.sum(pb.to(tl.float32), 1)
            else:
                acc_lo = acc_lo * alpha[:, None] + tl.sum(pn[:, :, None] * v_lo[None, :, :], 1)
                acc_hi = acc_hi * alpha[:, None] + tl.sum(pn[:, :, None] * v_hi[None, :, :], 1)
                psum = psum * alpha + tl.sum(pn, 1)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
        acc_lo = (acc_lo - M1 * psum[:, None]) * M0
        acc_hi = (acc_hi - M1 * psum[:, None]) * M0
    else:
        for j in range(j0, j1, BN):
            pos = (j + tl.arange(0, BN)).to(tl.int64)
            ok = pos < j1
            k_lo, k_hi = _decode_tile(KC, KN, kv * skc0, kv * skn0, pos, ok, half, skc1,
                                      HALF, M0, M1, M2, M3, M4, M5, M6, M7, D, MODE, NO_CODES)
            if DOT:
                s = tl.dot(q_lo, tl.trans(k_lo.to(tl.bfloat16)))
                s = tl.dot(q_hi, tl.trans(k_hi.to(tl.bfloat16)), s)
            else:
                s = tl.sum(q_lo[:, None, :] * k_lo[None, :, :], 2) + tl.sum(q_hi[:, None, :] * k_hi[None, :, :], 2)
            s = s * (SCALE * 1.4426950408889634)
            s = tl.where(ok[None, :], s, -float("inf"))
            new_max = tl.maximum(tl.maximum(maximum, tl.max(s, 1)), -1.0e20)
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(s - new_max[:, None])
            v_lo, v_hi = _decode_tile(VC, VN, kv * svc0, kv * svn0, pos, ok, half, svc1,
                                      HALF, M0, M1, M2, M3, M4, M5, M6, M7, D, MODE, NO_CODES)
            if DOT:
                pb = p.to(tl.bfloat16)
                acc_lo = tl.dot(pb, v_lo.to(tl.bfloat16), acc_lo * alpha[:, None])
                acc_hi = tl.dot(pb, v_hi.to(tl.bfloat16), acc_hi * alpha[:, None])
            else:
                acc_lo = acc_lo * alpha[:, None] + tl.sum(p[:, :, None] * v_lo[None, :, :], 1)
                acc_hi = acc_hi * alpha[:, None] + tl.sum(p[:, :, None] * v_hi[None, :, :], 1)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    out_row = (kv * SPLITS + split) * 16 + rows                                # buffers are laid out 16 rows / program
    tl.store(PM + out_row, maximum)
    tl.store(PL + out_row, denom)
    tl.store(PO + out_row[:, None] * D + half[None, :], acc_lo)
    tl.store(PO + out_row[:, None] * D + D // 2 + half[None, :], acc_hi)


_BEST = {}


def _launch(variant, q, kc, kn, vc, vn, mags, half, scale, n, splits, mode=0, no_codes=False):
    h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    if splits is None:
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = max(1, min(triton.cdiv(cap, 4 * _ROUND), triton.cdiv(4 * sms, hk)))
    split_len = triton.cdiv(triton.cdiv(cap, splits), _ROUND) * _ROUND
    splits = triton.cdiv(cap, split_len)
    dot = variant == "dot"
    gp = max(16, triton.next_power_of_2(g)) if dot else triton.next_power_of_2(g)
    pm = torch.empty(hk * splits * 16, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * splits * 16, d, device=q.device, dtype=torch.float32)
    _partial[(hk, splits)](q, kc, kn, vc, vn, pm, pl, po, n if n is not None else pm,
                           kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0),
                           cap, split_len, splits, *mags, half, n is not None, dot, g, gp, d, scale, mode, no_codes)
    pm, pl = pm.view(hk, splits, 16)[..., :g], pl.view(hk, splits, 16)[..., :g]
    po = po.view(hk, splits, 16, d)[:, :, :g]
    w = torch.exp2(pm - pm.amax(1, keepdim=True))
    return (po * w[..., None]).sum(1) / (pl * w).sum(1)[..., None]            # [hk, g, d], rotated space


def turbo_decode(q, kc, kn, vc, vn, codebook, rot, *, scale, n=None, splits=None, variant="auto", ablate=None):
    """q [H, d] (one token, unrotated); kc / vc [Hkv, cap, d/2] uint8 packed codes; kn / vn [Hkv, cap] FP16 norms;
    codebook: the 2^b symmetric centroids (b <= 4) as a list of floats (a tensor works outside CUDA graphs);
    rot [d, d] FP32. Returns [H, d] in q's dtype."""
    h, d = q.shape
    hk = kc.shape[0]
    if torch.is_tensor(codebook):
        codebook = codebook.tolist()
    if kc.shape[-1] * 2 != d or h % hk or len(codebook) > 16:
        raise ValueError("shape mismatch")
    half = len(codebook) // 2
    steps = [b - a for a, b in zip(codebook, codebook[1:])]
    if max(steps) - min(steps) < 1e-5 * max(steps):                            # evenly spaced: (code - offset) * step
        mode, mags = 1, [steps[0], (len(codebook) - 1) / 2] + [0.0] * 6
    else:
        mode, mags = 0, list(codebook[half:]) + [0.0] * (8 - half)             # positive magnitudes, ascending
    no_codes = ablate == "no-codes"
    if ablate in ("no-decode", "no-codes"):                                    # benchmark only: wrong values
        mode = 2
    qr = (q.float() @ rot).contiguous()                                        # rotate the query
    if variant == "auto":
        key = (h // hk, d, q.device.index)
        if key not in _BEST:
            from triton.testing import do_bench
            times = {v: do_bench(lambda: _launch(v, qr, kc, kn, vc, vn, mags, half, scale, n, splits, mode, no_codes))
                     for v in ("dot", "fma")}
            _BEST[key] = min(times, key=times.get)
        variant = _BEST[key]
    out = _launch(variant, qr, kc, kn, vc, vn, mags, half, scale, n, splits, mode, no_codes)
    return (out.reshape(h, d) @ rot.T).to(q.dtype)                            # un-rotate once


# ---------------------------------------------------------------------------------------------------------------------
# Landmark sparse decode (experiments/exp_24_landmark_sparse): attend to sink + window + the top chunks, plus one
# landmark term for every skipped chunk. Pure-PyTorch reference: bigger_bird.attention.turbo_kv.landmark_decode_ref.
#
# Per KV head the cache is split into chunks of C tokens. Each chunk has an fp8 (e4m3) summary: the mean rotated key
# m_k and mean rotated value m_v of its dequantized vectors (`landmark_summarize`). One decode step:
#   1. `_gather_partial` (ALWAYS): exact attention partials over the sink chunks [0, ceil(sink / C)) and the window
#      chunks [w0, ceil(n / C)), w0 = max(ceil(sink / C), floor((n - window) / C)).
#   2. `_scan`: every candidate chunk c in [ceil(sink / C), w0) gets the estimate est = scale * q . m_k + log C (log2
#      units) per query head, written out, and its landmark term exp(est) (1, m_v) is accumulated as one more
#      attention partial (the tail over all candidates).
#   3. PyTorch: per query head, lse = log(sum exp over the sink / window logits and all estimates); the chunk score is
#      max over the G heads of est - lse (exp 24's "lse" aggregation); fixed-k torch.topk (budget / C chunks).
#   4. `_gather_partial` over the chosen chunk starts (-1 = empty).
#   5. The tail partial minus the chosen chunks' own landmark terms is one extra partial; all partials are merged as
#      in split-K decode. Every shape is fixed and n may be a 1-element GPU tensor: CUDA-graph safe.
# fp8 summaries are stored as uint8 bit patterns and decoded with integer ops (works on sm80 / sm86 too).
# ---------------------------------------------------------------------------------------------------------------------

_LOG2E = 1.4426950408889634


@triton.jit
def _fp8_to_f32(b):
    """uint8 e4m3fn bit patterns -> exact fp32 (s eeee mmm moved into an fp16 pattern, then scaled by 2^8)."""
    b = b.to(tl.int32)
    h = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    return h.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0


@triton.jit
def _f32_to_fp8(x):
    """fp32 -> e4m3fn bit patterns, round to nearest even, saturating at +-448 (torch's cast after a clamp)."""
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    a = tl.minimum(tl.abs(x), 448.0)
    ab = a.to(tl.int32, bitcast=True)
    r = ab + 0x7FFFF + ((ab >> 20) & 1)                                  # round the mantissa to 3 bits
    normal = ((r >> 23) - 120) * 8 + ((r >> 20) & 7)                     # exponent bias 127 -> 7
    t = a * 512.0                                                        # subnormals: multiples of 2^-9
    sub = ((t + 8388608.0) - 8388608.0).to(tl.int32)                     # round half to even
    code = tl.where(a < 0.015625, sub, normal)
    return (code | sign).to(tl.uint8)


@triton.jit
def _f32_to_fp8_kernel(X, Y, NUM, BLOCK: tl.constexpr):
    """Test hook for the fp8 encoder."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < NUM
    tl.store(Y + i, _f32_to_fp8(tl.load(X + i, ok, other=0.0)), ok)


def fp8_encode(x):
    """fp32 CUDA tensor -> uint8 e4m3fn bits via the kernels' encoder (for tests)."""
    x = x.float().contiguous()
    y = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    _f32_to_fp8_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), 1024)
    return y


@triton.jit
def _summarize(KC, KN, VC, VN, MK, MV, N_PTR, skc0, skc1, skn0, svc0, svc1, svn0, smk0, smk1, smv0, smv1,
               N, CHUNK0, M0, M1, M2, M3, M4, M5, M6, M7,
               HALF: tl.constexpr, N_FROM_PTR: tl.constexpr, MODE: tl.constexpr, D: tl.constexpr, C: tl.constexpr):
    """Mean rotated key / value of one chunk (tokens < N) -> fp8 summaries. Chunk CHUNK0 + program_id(1), or with
    N_FROM_PTR the chunk holding token N - 1 (the one a decode step just wrote)."""
    kv = tl.program_id(0).to(tl.int64)
    if N_FROM_PTR:
        N = tl.load(N_PTR).to(tl.int64)
        chunk = (N - 1) // C
    else:
        chunk = (CHUNK0 + tl.program_id(1)).to(tl.int64)
    pos = chunk * C + tl.arange(0, C).to(tl.int64)
    ok = pos < N
    inv = 1.0 / tl.maximum(tl.sum(ok.to(tl.float32), 0), 1.0)
    half = tl.arange(0, D // 2)
    k_lo, k_hi = _decode_tile(KC, KN, kv * skc0, kv * skn0, pos, ok, half, skc1,
                              HALF, M0, M1, M2, M3, M4, M5, M6, M7, D, MODE, False)
    out = MK + kv * smk0 + chunk * smk1
    tl.store(out + half, _f32_to_fp8(tl.sum(k_lo, 0) * inv))
    tl.store(out + D // 2 + half, _f32_to_fp8(tl.sum(k_hi, 0) * inv))
    v_lo, v_hi = _decode_tile(VC, VN, kv * svc0, kv * svn0, pos, ok, half, svc1,
                              HALF, M0, M1, M2, M3, M4, M5, M6, M7, D, MODE, False)
    out = MV + kv * smv0 + chunk * smv1
    tl.store(out + half, _f32_to_fp8(tl.sum(v_lo, 0) * inv))
    tl.store(out + D // 2 + half, _f32_to_fp8(tl.sum(v_hi, 0) * inv))


@triton.jit
def _attend_tile(q_lo, q_hi, qsum, KC, KN, VC, VN, base_kc, base_kn, base_vc, base_vn, pos, ok, half, skc1, svc1,
                 acc_lo, acc_hi, denom, maximum, psum, M0, M1, M2, M3, M4, M5, M6, M7,
                 HALF: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, MODE: tl.constexpr, DOT: tl.constexpr):
    """One online-softmax update over BN keys (same math as `_partial`'s loop bodies)."""
    if MODE == 1:
        k_lo, k_hi, kn = _codes_tile(KC, KN, base_kc, base_kn, pos, ok, half, skc1, D)
    else:
        k_lo, k_hi = _decode_tile(KC, KN, base_kc, base_kn, pos, ok, half, skc1,
                                  HALF, M0, M1, M2, M3, M4, M5, M6, M7, D, MODE, False)
    if DOT:
        s = tl.dot(q_lo, tl.trans(k_lo.to(tl.bfloat16)))
        s = tl.dot(q_hi, tl.trans(k_hi.to(tl.bfloat16)), s)
    else:
        s = tl.sum(q_lo[:, None, :] * k_lo[None, :, :], 2) + tl.sum(q_hi[:, None, :] * k_hi[None, :, :], 2)
    if MODE == 1:
        s = (s - M1 * qsum[:, None]) * (kn * (M0 * SCALE * 1.4426950408889634))[None, :]
    else:
        s = s * (SCALE * 1.4426950408889634)
    s = tl.where(ok[None, :], s, -float("inf"))
    new_max = tl.maximum(tl.maximum(maximum, tl.max(s, 1)), -1.0e20)
    alpha = tl.exp2(maximum - new_max)
    p = tl.exp2(s - new_max[:, None])
    if MODE == 1:                                    # evenly spaced: raw codes, norms folded into the weights
        v_lo, v_hi, vn = _codes_tile(VC, VN, base_vc, base_vn, pos, ok, half, svc1, D)
        pn = p * vn[None, :]
    else:
        v_lo, v_hi = _decode_tile(VC, VN, base_vc, base_vn, pos, ok, half, svc1,
                                  HALF, M0, M1, M2, M3, M4, M5, M6, M7, D, MODE, False)
        pn = p
    if DOT:
        pb = pn.to(tl.bfloat16)
        acc_lo = tl.dot(pb, v_lo.to(tl.bfloat16), acc_lo * alpha[:, None])
        acc_hi = tl.dot(pb, v_hi.to(tl.bfloat16), acc_hi * alpha[:, None])
        psum = psum * alpha + tl.sum(pb.to(tl.float32), 1)
    else:
        acc_lo = acc_lo * alpha[:, None] + tl.sum(pn[:, :, None] * v_lo[None, :, :], 1)
        acc_hi = acc_hi * alpha[:, None] + tl.sum(pn[:, :, None] * v_hi[None, :, :], 1)
        psum = psum * alpha + tl.sum(pn, 1)
    denom = denom * alpha + tl.sum(p, 1)
    return acc_lo, acc_hi, denom, new_max, psum


_GATHER_CONFIGS = [triton.Config({"BN": bn}, num_warps=w, num_stages=s)
                   for bn in (16, 32) for w in (2, 4) for s in (1, 2)]


@triton.autotune(configs=_GATHER_CONFIGS, key=["G", "D", "DOT", "MODE", "C", "ALWAYS"])
@triton.jit
def _gather_partial(Q, KC, KN, VC, VN, PM, PL, PO, IDX, SCORE, N_PTR,
                    skc0, skc1, skn0, svc0, svc1, svn0,
                    N, NLIST, PER, SLOT0, NSLOTS, NSINK, WINDOW, NPAD, M0, M1, M2, M3, M4, M5, M6, M7,
                    HALF: tl.constexpr, N_FROM_PTR: tl.constexpr, ALWAYS: tl.constexpr, DOT: tl.constexpr,
                    G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr, MODE: tl.constexpr,
                    C: tl.constexpr, BN: tl.constexpr):
    """Attention partial over list entries [PER * p, PER * (p + 1)) of whole C-token chunks. ALWAYS: the sink and
    window chunks, computed from N; else chunk indices IDX [Hkv, NLIST] (top-k output), skipped where their
    SCORE [Hkv, NPAD] is -inf."""
    kv = tl.program_id(0).to(tl.int64)
    prog = tl.program_id(1)
    if N_FROM_PTR:
        N = tl.load(N_PTR).to(tl.int64)
    rows = tl.arange(0, GP)
    half = tl.arange(0, D // 2)
    qrow = Q + (kv * G + rows)[:, None] * D
    q_lo = tl.load(qrow + half[None, :], (rows < G)[:, None], other=0)
    q_hi = tl.load(qrow + D // 2 + half[None, :], (rows < G)[:, None], other=0)
    if DOT:
        q_lo = q_lo.to(tl.bfloat16)
        q_hi = q_hi.to(tl.bfloat16)
    qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
    acc_lo = tl.zeros((GP, D // 2), tl.float32)
    acc_hi = tl.zeros((GP, D // 2), tl.float32)
    denom = tl.zeros((GP,), tl.float32)
    maximum = tl.full((GP,), -1.0e20, tl.float32)
    psum = tl.zeros((GP,), tl.float32)
    t = N - WINDOW
    w0 = tl.maximum(tl.where(t > 0, t // C, 0), NSINK)
    i0 = prog * PER
    i1 = tl.minimum(i0 + PER, NLIST)
    for i in range(i0, i1):
        if ALWAYS:
            start = tl.where(i < NSINK, i * C, (w0 + i - NSINK) * C).to(tl.int64)
        else:
            ci = tl.load(IDX + kv * NLIST + i).to(tl.int64)
            start = tl.where(tl.load(SCORE + kv * NPAD + ci) > -float("inf"), ci * C, -1)
        for j in tl.static_range(0, C, BN):
            pos = start + j + tl.arange(0, BN).to(tl.int64)
            ok = (start >= 0) & (pos < N)
            acc_lo, acc_hi, denom, maximum, psum = _attend_tile(
                q_lo, q_hi, qsum, KC, KN, VC, VN, kv * skc0, kv * skn0, kv * svc0, kv * svn0, pos, ok, half,
                skc1, svc1, acc_lo, acc_hi, denom, maximum, psum, M0, M1, M2, M3, M4, M5, M6, M7,
                HALF, D, SCALE, MODE, DOT)
    if MODE == 1:
        acc_lo = (acc_lo - M1 * psum[:, None]) * M0
        acc_hi = (acc_hi - M1 * psum[:, None]) * M0
    out_row = (kv * NSLOTS + SLOT0 + prog) * 16 + rows
    tl.store(PM + out_row, maximum)
    tl.store(PL + out_row, denom)
    tl.store(PO + out_row[:, None] * D + half[None, :], acc_lo)
    tl.store(PO + out_row[:, None] * D + D // 2 + half[None, :], acc_hi)


@triton.jit
def _scan(Q, MK, MV, EST, PM, PL, PO, N_PTR, smk0, smk1, smv0, smv1,
          N, NCCAP, CPER, NSINK, WINDOW, LOG2C,
          N_FROM_PTR: tl.constexpr, TAIL: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
          SCALE: tl.constexpr, C: tl.constexpr, BC: tl.constexpr):
    """Chunk estimates est[kv, g, c] = scale * q . m_k + log2 C (log2 units; -inf outside the candidates) for chunks
    [CPER * p, CPER * (p + 1)), and (TAIL) the attention partial of their landmark terms exp2(est) * m_v."""
    kv = tl.program_id(0).to(tl.int64)
    prog = tl.program_id(1)
    if N_FROM_PTR:
        N = tl.load(N_PTR).to(tl.int64)
    t = N - WINDOW
    w0 = tl.maximum(tl.where(t > 0, t // C, 0), NSINK)
    rows = tl.arange(0, GP)
    dd = tl.arange(0, D)
    q = tl.load(Q + (kv * G + rows)[:, None] * D + dd[None, :], (rows < G)[:, None], other=0).to(tl.float16)
    acc = tl.zeros((GP, D), tl.float32)
    denom = tl.zeros((GP,), tl.float32)
    maximum = tl.full((GP,), -1.0e20, tl.float32)
    c0 = prog * CPER
    c1 = tl.minimum(c0 + CPER, NCCAP)
    for c in range(c0, c1, BC):
        cc = (c + tl.arange(0, BC)).to(tl.int64)
        inb = cc < c1
        valid = inb & (cc >= NSINK) & (cc < w0)
        mk = _fp8_to_f32(tl.load(MK + kv * smk0 + cc[:, None] * smk1 + dd[None, :], valid[:, None], other=0))
        s = tl.dot(q, tl.trans(mk.to(tl.float16))) * (SCALE * 1.4426950408889634) + LOG2C
        s = tl.where(valid[None, :], s, -float("inf"))
        tl.store(EST + (kv * G + rows)[:, None] * NCCAP + cc[None, :], s, (rows < G)[:, None] & inb[None, :])
        if TAIL:
            new_max = tl.maximum(tl.maximum(maximum, tl.max(s, 1)), -1.0e20)
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(s - new_max[:, None])
            mv = _fp8_to_f32(tl.load(MV + kv * smv0 + cc[:, None] * smv1 + dd[None, :], valid[:, None], other=0))
            acc = tl.dot(p.to(tl.float16), mv.to(tl.float16), acc * alpha[:, None])
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    out_row = (kv * tl.num_programs(1) + prog) * 16 + rows
    tl.store(PM + out_row, maximum)
    tl.store(PL + out_row, denom)
    tl.store(PO + out_row[:, None] * D + dd[None, :], acc)


def _codebook_args(codebook):
    """-> (mode, mags, half) for the kernels: mode 1 for an evenly spaced codebook, else 0 (select tree)."""
    if torch.is_tensor(codebook):
        codebook = codebook.tolist()
    if len(codebook) > 16:
        raise ValueError("at most 4-bit codes")
    half = len(codebook) // 2
    steps = [b - a for a, b in zip(codebook, codebook[1:])]
    if max(steps) - min(steps) < 1e-5 * max(steps):
        return 1, [steps[0], (len(codebook) - 1) / 2] + [0.0] * 6, half
    return 0, list(codebook[half:]) + [0.0] * (8 - half), half


def landmark_summarize(kc, kn, vc, vn, mk, mv, codebook, C, *, lo=0, hi=None, n=None):
    """Write fp8 chunk summaries (uint8 bits) of the tokens before `hi` into mk / mv [Hkv, >= ceil(hi / C), d] for
    the chunks holding tokens [lo, hi). With `n` (a 1-element GPU tensor, CUDA-graph safe) instead: the chunk
    holding token n - 1."""
    hk, cap, _ = kc.shape
    d = kc.shape[-1] * 2
    mode, mags, half = _codebook_args(codebook)
    if n is not None:
        grid, chunk0, size = (hk, 1), 0, cap
    else:
        if hi <= lo:
            return
        chunk0 = lo // C
        grid, size = (hk, (hi - 1) // C - chunk0 + 1), hi
    _summarize[grid](kc, kn, vc, vn, mk, mv, n if n is not None else kn,
                     kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0),
                     mk.stride(0), mk.stride(1), mv.stride(0), mv.stride(1), size, chunk0, *mags,
                     half, n is not None, mode, d, C, num_warps=2)


@triton.jit
def _merge_slots(PM, PL, PO, slot0, S, rows, dd, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                 WITH_O: tl.constexpr):
    """Merge S split-K partials (16 rows each, log2-scaled maxima) starting at slot `slot0` -> (max, denom, num)."""
    rok = rows < G
    m = tl.full((GP,), -1.0e30, tl.float32)
    den = tl.zeros((GP,), tl.float32)
    num = tl.zeros((GP, D), tl.float32)
    for s in range(0, S):
        r = (slot0 + s) * 16 + rows
        pm = tl.load(PM + r, rok, other=-1.0e20)
        nm = tl.maximum(m, pm)
        a = tl.exp2(m - nm)
        b = tl.exp2(pm - nm)
        den = den * a + tl.load(PL + r, rok, other=0.0) * b
        if WITH_O:
            num = num * a[:, None] + tl.load(PO + r[:, None] * D + dd[None, :], rok[:, None], other=0.0) * b[:, None]
        m = nm
    return m, den, num


@triton.jit
def _lse_score(PM, PL, PO, TM, TL, TO, EST, SCORE, SA, NSLOTS, SS, NCCAP, NPAD,
               G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BLK: tl.constexpr):
    """score[kv, c] = max_g (est[kv, g, c] - lse_g), lse_g over the sink / window logits and all chunk estimates
    (exp 24's "lse" aggregation); -inf for padding chunks."""
    kv = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, GP)
    dd = tl.arange(0, D)
    am, ad, _ = _merge_slots(PM, PL, PO, kv * NSLOTS, SA, rows, dd, G, GP, D, False)
    tm, td, _ = _merge_slots(TM, TL, TO, kv * SS, SS, rows, dd, G, GP, D, False)
    a1 = am + tl.log2(ad)
    a2 = tm + tl.log2(td)
    mx = tl.maximum(a1, a2)
    lse = tl.where(rows < G, mx + tl.log2(tl.exp2(a1 - mx) + tl.exp2(a2 - mx)), 0.0)
    cc = (tl.program_id(1) * BLK + tl.arange(0, BLK)).to(tl.int64)
    e = tl.load(EST + (kv * G + rows)[:, None] * NCCAP + cc[None, :], (rows < G)[:, None] & (cc < NCCAP)[None, :],
                other=-float("inf"))
    tl.store(SCORE + kv * NPAD + cc, tl.max(e - lse[:, None], 0), cc < NPAD)


@triton.jit
def _finish(PM, PL, PO, TM, TL, TO, EST, SCORE, IDX, MV, OUT, smv0, smv1, SLOTS, SS, K, NCCAP, NPAD,
            TAIL: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BK: tl.constexpr):
    """Merge every attention partial of a KV head and (TAIL) the landmark tail: all candidate chunks' landmark
    terms (scan partials) minus the chosen chunks' own. Writes the rotated output [G, D] in fp32."""
    kv = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, GP)
    rok = rows < G
    dd = tl.arange(0, D)
    m, den, num = _merge_slots(PM, PL, PO, kv * SLOTS, SLOTS, rows, dd, G, GP, D, True)
    if TAIL:
        tm, td, tn = _merge_slots(TM, TL, TO, kv * SS, SS, rows, dd, G, GP, D, True)
        for j in range(0, K, BK):
            jj = j + tl.arange(0, BK)
            ok = jj < K
            ci = tl.load(IDX + kv * K + jj, ok, other=0).to(tl.int64)
            ok = ok & (tl.load(SCORE + kv * NPAD + ci, ok, other=-float("inf")) > -float("inf"))
            e = tl.load(EST + (kv * G + rows)[:, None] * NCCAP + ci[None, :], rok[:, None] & ok[None, :],
                        other=-float("inf"))
            w = tl.exp2(e - tm[:, None])                                         # [GP, BK]
            mv = _fp8_to_f32(tl.load(MV + kv * smv0 + ci[:, None] * smv1 + dd[None, :], ok[:, None], other=0))
            td -= tl.sum(w, 1)
            tn -= tl.sum(w[:, :, None] * mv[None, :, :], 1)
        td = tl.maximum(td, 0.0)
        mx = tl.maximum(m, tm)
        a = tl.exp2(m - mx)
        b = tl.exp2(tm - mx)
        den = den * a + td * b
        num = num * a[:, None] + tn * b[:, None]
    tl.store(OUT + (kv * G + rows)[:, None] * D + dd[None, :], num / den[:, None], rok[:, None])


_SEG = 2048           # two-level exact top-k: per-segment top-k, then top-k of the survivors


def _topk(score, k, seg=_SEG):
    """Exact top-k chunk indices per row of score [Hkv, NPAD] (NPAD a multiple of seg when NPAD > seg). torch.topk
    runs one block per row; splitting rows into segments first spreads the work over the GPU."""
    hk, npad = score.shape
    if not seg or npad <= seg:
        return score.topk(k, -1, sorted=False).indices
    nseg = npad // seg
    k1 = min(k, seg)
    i1 = score.view(hk * nseg, seg).topk(k1, -1, sorted=False).indices.view(hk, nseg, k1)
    i1 = (i1 + torch.arange(0, npad, seg, device=score.device)[:, None]).view(hk, nseg * k1)
    v1 = score.gather(1, i1)
    return i1.gather(1, v1.topk(k, -1, sorted=False).indices)


def turbo_decode_landmark(q, kc, kn, vc, vn, mk, mv, codebook, rot, *, scale, C=32, budget=8192, sink=64,
                          window=4096, tail=True, n=None, variant="dot", return_selection=False, seg=_SEG):
    """Landmark sparse version of `turbo_decode` (see the section comment). mk / mv [Hkv, ceil(cap / C), d] uint8 fp8
    summaries (`landmark_summarize`); keys before the window must have complete summaries. `n`: a 1-element GPU
    tensor (CUDA-graph safe) or None for the whole buffer. Returns [H, d] in q's dtype (with `return_selection`, also
    the chosen chunk starts [Hkv, budget // C], -1 = none). Launches: rotate, sink + window partials, scan, score,
    top-k, chosen-chunk partials, merge + tail, un-rotate."""
    h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    if kc.shape[-1] * 2 != d or h % hk or window < C or C & (C - 1) or C < 16:
        raise ValueError("shape mismatch or bad landmark config")
    nccap = mk.shape[1]
    if nccap * C < cap:
        raise ValueError("summary buffers too small")
    mode, mags, half = _codebook_args(codebook)
    n_val = cap                                                                # ignored when n is a tensor
    n_ptr = n if n is not None else kn
    dev = q.device
    qr = (q.float() @ rot).contiguous()
    dot = variant == "dot"
    gp = max(16, triton.next_power_of_2(g)) if dot else triton.next_power_of_2(g)
    gr = triton.next_power_of_2(g)                                             # rows of the merge kernels
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    nsink = -(-sink // C)
    k = max(1, min(budget // C, nccap))
    la = nsink + window // C + 2                                               # sink + window chunks (upper bound)
    per_a = max(1, triton.cdiv(la * hk, 2 * sms))
    sa = triton.cdiv(la, per_a)
    per_b = max(1, triton.cdiv(k * hk, 4 * sms))
    sb = triton.cdiv(k, per_b)
    slots = sa + sb
    pm = torch.empty(hk * slots * 16, device=dev, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * slots * 16, d, device=dev, dtype=torch.float32)
    npad = nccap if not seg or nccap <= seg else triton.cdiv(nccap, seg) * seg
    score = torch.empty(hk, npad, device=dev, dtype=torch.float32)
    common = (kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0))
    _gather_partial[(hk, sa)](qr, kc, kn, vc, vn, pm, pl, po, kn, kn, n_ptr, *common, n_val, la, per_a, 0, slots,
                              nsink, window, npad, *mags, half, n is not None, True, dot, g, gp, d, scale, mode, C)
    # chunk scan: estimates + the tail partial over every candidate chunk
    bc = 32
    ss = max(1, min(triton.cdiv(nccap, bc), triton.cdiv(4 * sms, hk)))
    cper = triton.cdiv(triton.cdiv(nccap, ss), bc) * bc
    ss = triton.cdiv(nccap, cper)
    est = torch.empty(hk, g, nccap, device=dev, dtype=torch.float32)
    tm = torch.empty(hk * ss * 16, device=dev, dtype=torch.float32)
    tlsum = torch.empty_like(tm)
    to = torch.empty(hk * ss * 16, d, device=dev, dtype=torch.float32)
    _scan[(hk, ss)](qr, mk, mv, est, tm, tlsum, to, n_ptr, mk.stride(0), mk.stride(1), mv.stride(0), mv.stride(1),
                    n_val, nccap, cper, nsink, window, math.log2(C), n is not None, tail, g, 16, d, scale, C, bc,
                    num_warps=4)
    blk = 1024
    _lse_score[(hk, triton.cdiv(npad, blk))](pm, pl, po, tm, tlsum, to, est, score, sa, slots, ss, nccap, npad,
                                             g, gr, d, blk, num_warps=4)
    idx = _topk(score, k, seg).contiguous()
    _gather_partial[(hk, sb)](qr, kc, kn, vc, vn, pm, pl, po, idx, score, n_ptr, *common, n_val, k, per_b, sa, slots,
                              nsink, window, npad, *mags, half, n is not None, False, dot, g, gp, d, scale, mode, C)
    out = torch.empty(h, d, device=dev, dtype=torch.float32)
    _finish[(hk,)](pm, pl, po, tm, tlsum, to, est, score, idx, mv, out, mv.stride(0), mv.stride(1), slots, ss, k,
                   nccap, npad, tail, g, gr, d, 16, num_warps=4)
    out = (out @ rot.T).to(q.dtype)                                            # un-rotate once
    if return_selection:
        starts = torch.where(score.gather(1, idx) > -float("inf"), idx * C, -1).to(torch.int32)
        return out, starts
    return out
