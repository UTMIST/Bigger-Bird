"""Fused Triton kernels for a batch-1 Llama decode step (6 kernels per layer + 2 for the head).

The stock step (bigger_bird/attention/graph_decode.StaticDecoder) launches ~53 kernels per layer: HF RMSNorm alone is 7, RoPE ~12,
the split-K merge ~10. Inside a CUDA graph each still costs a few microseconds, which at batch 1 is a large share of
a layer whose real work (reading ~218-436 MB of weights + the KV cache) takes 65-600 us depending on the GPU.

Per layer:
  qkv_rope     RMSNorm (recomputed per program from the residual stream) -> [q; k; v] GEMV -> RoPE on q, k ->
               q to a buffer, k / v written straight into the cache slot
  attn_partial split-K flash-decoding over the cache (dense: contiguous, vectorised K/V loads; 4 query heads of a
               KV head share each K/V tile), partial (max, sum, acc) per split
  attn_merge   combine splits -> o [H*D]
  o_residual   o_proj GEMV + residual add (in place on the residual stream)
  gate_up      RMSNorm -> gate and up GEMVs -> silu(gate) * up
  down_residual down GEMV + residual add
Head:
  head_argmax  final RMSNorm -> lm_head GEMV -> per-program (max, argmax)
  finish       global argmax, then the step bookkeeping (out[i] = token, position/length/step += 1) and the next
               token's embedding row copied into the residual buffer.

Rounding follows HF where it is cheap to: the normalised activations, RoPE products, SiLU, the gated product and the
residual adds are rounded to BF16 at the same points as HF. GEMV sums are FP32 in a different order than cuBLAS, so
outputs match HF to BF16 rounding, not bit for bit (same as the Triton attention the stock path already uses).
Weights may be BF16/FP16 or FP8 E4M3 with one FP32 scale per output row (`bigger_bird.runtime.fp8`).
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

NATIVE_FP8 = None


def _native_fp8(device):
    global NATIVE_FP8
    if NATIVE_FP8 is None:
        NATIVE_FP8 = torch.cuda.get_device_capability(device) >= (8, 9)
    return NATIVE_FP8


@triton.jit
def _e4m3_to_f32(b):
    b = b.to(tl.int32)
    e = (b >> 3) & 15
    m = (b & 7).to(tl.float32)
    mag = tl.where(e == 0, m * 0.001953125, (m + 8.0) * tl.exp2((e - 10).to(tl.float32)))
    return tl.where((b & 128) != 0, -mag, mag)


@triton.jit
def _wload(ptrs, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """Weights as FP32. FP8 without hardware support (sm80/86): the 7 exponent+mantissa bits shifted into an FP16
    bit pattern give exactly value / 256 for every finite E4M3 code (subnormals included); callers multiply the
    row scale by 256 (_fp8_mul)."""
    w = tl.load(ptrs)
    if FP8:
        if NATIVE:
            return w.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        b = w.to(tl.int16)
        return (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    return w.to(tl.float32)


@triton.jit
def _fp8_mul(NATIVE: tl.constexpr):
    return 1.0 if NATIVE else 256.0


@triton.jit
def _bf(x):
    """Round FP32 -> BF16 -> FP32. Opaque PTX: Triton folds `.to(bf16).to(fp32)` into neighbouring FMAs."""
    return tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True,
                                     pack=1).to(tl.float32)


@triton.jit
def _rms(X, G, K: tl.constexpr, EPS: tl.constexpr, BK: tl.constexpr):
    """1 / rms(x) over K elements, FP32 (as HF: x.float().pow(2).mean())."""
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(X + k0 + tl.arange(0, BK)).to(tl.float32)
        acc += x * x
    return libdevice.rsqrt(tl.sum(acc, 0) / K + EPS)


@triton.jit
def _normed(X, G, k0, r, BK: tl.constexpr):
    """HF RMSNorm output for x[k0:k0+BK]: bf16(weight * bf16(x * r)), returned as FP32."""
    ks = k0 + tl.arange(0, BK)
    x = tl.load(X + ks).to(tl.float32)
    g = tl.load(G + ks).to(tl.float32)
    return _bf(g * _bf(x * r))


# ---------------------------------------------------------------------------------------------------------- qkv_rope
@triton.jit
def _qkv_rope(X, G, W, S, INV, POS, SLOT, QO, KC, VC, skh, skn, svh, svn,
              K: tl.constexpr, EPS: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr,
              ROT_SCALE: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    pid = tl.program_id(0)
    per_head: tl.constexpr = (D // 2) // BH
    head = pid // per_head
    i0 = (pid % per_head) * BH
    ii = i0 + tl.arange(0, BH)                       # first-half dims of this program
    r1 = head * D + ii                               # rows i and i + D/2 of this head in W [(NQ + 2 NKV) * D, K]
    r2 = r1 + D // 2
    r = _rms(X, G, K, EPS, BK)
    a1 = tl.zeros((BH,), tl.float32)
    a2 = tl.zeros((BH,), tl.float32)
    for k0 in range(0, K, BK):
        x = _normed(X, G, k0, r, BK)
        ks = k0 + tl.arange(0, BK)
        w1 = _wload(W + r1[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        w2 = _wload(W + r2[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        a1 += tl.sum(w1 * x[None, :], 1)
        a2 += tl.sum(w2 * x[None, :], 1)
    if FP8:
        a1 = a1 * (tl.load(S + r1) * _fp8_mul(NATIVE))
        a2 = a2 * (tl.load(S + r2) * _fp8_mul(NATIVE))
    y1 = _bf(a1)
    y2 = _bf(a2)
    slot = tl.load(SLOT).to(tl.int64)
    if head < NQ + NKV:                              # q or k: RoPE (HF rotate_half convention)
        pos = tl.load(POS).to(tl.float32)
        f = pos * tl.load(INV + ii)
        c = _bf(libdevice.cos(f) * ROT_SCALE)
        s = _bf(libdevice.sin(f) * ROT_SCALE)
        bf = QO.dtype.element_ty
        o1 = (_bf(y1 * c) - _bf(y2 * s)).to(bf)
        o2 = (_bf(y2 * c) + _bf(y1 * s)).to(bf)
        if head < NQ:
            tl.store(QO + head * D + ii, o1)
            tl.store(QO + head * D + ii + D // 2, o2)
        else:
            kp = KC + (head - NQ) * skh + slot * skn
            tl.store(kp + ii, o1)
            tl.store(kp + ii + D // 2, o2)
    else:
        vp = VC + (head - NQ - NKV) * svh + slot * svn
        tl.store(vp + ii, y1.to(VC.dtype.element_ty))
        tl.store(vp + ii + D // 2, y2.to(VC.dtype.element_ty))


# ------------------------------------------------------------------------------------------------------ attention
@triton.jit
def _attn_partial(Q, KC, VC, LEN, PM, PL, PO, skh, skn, svh, svn, SPLIT_LEN,
                  SPLITS: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                  SCALE: tl.constexpr):
    """Dense split-K decode over the first LEN+1 cache slots (the new token's k/v already written at slot LEN)."""
    kv = tl.program_id(0)
    split = tl.program_id(1)
    n = tl.load(LEN).to(tl.int64) + 1
    rows = tl.arange(0, RP)
    row_ok = rows < G
    ds = tl.arange(0, D)
    q = tl.load(Q + (kv * G + rows)[:, None] * D + ds[None, :], row_ok[:, None], other=0)
    j0 = split * SPLIT_LEN
    j1 = tl.minimum(j0 + SPLIT_LEN, n)
    acc = tl.zeros((RP, D), tl.float32)
    denom = tl.zeros((RP,), tl.float32)
    mx = tl.full((RP,), -1.0e20, tl.float32)
    kb = KC + kv.to(tl.int64) * skh
    vb = VC + kv.to(tl.int64) * svh
    for j in range(j0, j1, BN):
        js = j + tl.arange(0, BN)
        ok = js < j1
        keys = tl.load(kb + js[:, None].to(tl.int64) * skn + ds[None, :], ok[:, None], other=0)
        sc = tl.dot(q, tl.trans(keys)) * (SCALE * 1.4426950408889634)
        sc = tl.where(ok[None, :], sc, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(sc, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(sc - new[:, None])
        vals = tl.load(vb + js[:, None].to(tl.int64) * svn + ds[None, :], ok[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vals.dtype), vals)
        denom = denom * alpha + tl.sum(p, 1)
        mx = new
    o = (kv * SPLITS + split) * G + rows
    tl.store(PM + o, mx, row_ok)
    tl.store(PL + o, denom, row_ok)
    tl.store(PO + o[:, None] * D + ds[None, :], acc, row_ok[:, None])


@triton.jit
def _attn_merge(PM, PL, PO, OUT, SPLITS: tl.constexpr, SP: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)                              # query head
    kv = h // G
    g = h % G
    sp = tl.arange(0, SP)
    ok = sp < SPLITS
    idx = (kv * SPLITS + sp) * G + g
    m = tl.load(PM + idx, ok, other=-float("inf"))
    l = tl.load(PL + idx, ok, other=0)
    w = tl.exp2(m - tl.max(m, 0))
    w = tl.where(ok, w, 0)
    ds = tl.arange(0, D)
    po = tl.load(PO + idx[:, None] * D + ds[None, :], ok[:, None], other=0)
    o = tl.sum(po * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(OUT + h * D + ds, o.to(OUT.dtype.element_ty))


# ---------------------------------------------------------------------------------------------------------- GEMVs
@triton.jit
def _gemv_residual(X, W, S, H, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   FP8: tl.constexpr, NATIVE: tl.constexpr):
    """H[rows] = bf16(H[rows] + bf16(W[rows] @ X)) (o_proj / down_proj + residual add, in place)."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + ks).to(tl.float32)
        w = _wload(W + rows[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        acc += tl.sum(w * x[None, :], 1)
    if FP8:
        acc = acc * (tl.load(S + rows) * _fp8_mul(NATIVE))
    y = _bf(acc)
    h = tl.load(H + rows).to(tl.float32)
    tl.store(H + rows, (h + y).to(H.dtype.element_ty))


@triton.jit
def _gate_up(X, G, W, S, ACT, N: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """ACT[rows] = bf16(bf16(silu(bf16(gate))) * bf16(up)) with W = [gate; up] ([2N, K]) and x = RMSNorm(X)."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    r = _rms(X, G, K, EPS, BK)
    ag = tl.zeros((BN,), tl.float32)
    au = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        x = _normed(X, G, k0, r, BK)
        ks = k0 + tl.arange(0, BK)
        wg = _wload(W + rows[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        wu = _wload(W + (rows + N)[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        ag += tl.sum(wg * x[None, :], 1)
        au += tl.sum(wu * x[None, :], 1)
    if FP8:
        ag = ag * (tl.load(S + rows) * _fp8_mul(NATIVE))
        au = au * (tl.load(S + rows + N) * _fp8_mul(NATIVE))
    g = _bf(ag)
    u = _bf(au)
    act = _bf(g / (1.0 + tl.exp(-g)))
    tl.store(ACT + rows, (act * u).to(ACT.dtype.element_ty))


# ----------------------------------------------------------------------------------------------------------- head
@triton.jit
def _head_argmax(X, G, W, PV, PI, N, K: tl.constexpr, EPS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Per program: max and first argmax of bf16(lm_head(RMSNorm(X))) over its BN vocabulary rows."""
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    ok = rows < N
    r = _rms(X, G, K, EPS, BK)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        x = _normed(X, G, k0, r, BK)
        ks = k0 + tl.arange(0, BK)
        w = tl.load(W + rows[:, None].to(tl.int64) * K + ks[None, :], ok[:, None], other=0).to(tl.float32)
        acc += tl.sum(w * x[None, :], 1)
    y = tl.where(ok, _bf(acc), -float("inf"))
    m = tl.max(y, 0)
    i = tl.min(tl.where(y == m, rows, 2147483647), 0)
    tl.store(PV + pid, m)
    tl.store(PI + pid, i)


@triton.jit
def _finish(PV, PI, P, EMB, H, OUT, TOKEN, POS, LEN, STEP, K: tl.constexpr, PB: tl.constexpr, EMBED: tl.constexpr):
    ps = tl.arange(0, PB)
    ok = ps < P
    v = tl.load(PV + ps, ok, other=-float("inf"))
    idx = tl.load(PI + ps, ok, other=2147483647)
    m = tl.max(v, 0)
    tok = tl.min(tl.where(v == m, idx, 2147483647), 0).to(tl.int64)
    step = tl.load(STEP)
    tl.store(OUT + step, tok)
    tl.store(TOKEN, tok)
    tl.store(STEP, step + 1)
    tl.store(POS, tl.load(POS) + 1)
    tl.store(LEN, tl.load(LEN) + 1)
    if EMBED:
        ks = tl.arange(0, K)
        tl.store(H + ks, tl.load(EMB + tok * K + ks))


# -------------------------------------------------------------------------------------------------- launch helpers
class Launch:
    """Block sizes per kernel; defaults tuned on an RTX 3080 (see bench_kernels.py)."""
    qkv = dict(BH=16, BK=512, num_warps=4)
    attn = dict(BN=64, num_warps=4, num_stages=2, programs_per_sm=4)
    o = dict(BN=16, BK=512, num_warps=4)
    gate_up = dict(BN=16, BK=512, num_warps=4)
    down = dict(BN=16, BK=512, num_warps=4)
    head = dict(BN=32, BK=512, num_warps=4)


def qkv_rope(x, g, w, scale, inv_freq, pos, slot, q_out, kc, vc, *, nq, nkv, d, eps, rot_scale=1.0, fp8=False):
    c = Launch.qkv
    k = x.numel()
    grid = ((nq + 2 * nkv) * (d // 2) // c["BH"],)
    _qkv_rope[grid](x, g, w, scale if fp8 else w, inv_freq, pos, slot, q_out, kc, vc,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
                    k, eps, nq, nkv, d, rot_scale, c["BH"], c["BK"], fp8, _native_fp8(x.device) if fp8 else False,
                    num_warps=c["num_warps"])


def attn_splits(capacity, hk, device):
    c = Launch.attn
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    splits = max(1, min(triton.cdiv(capacity, 2 * c["BN"]), triton.cdiv(c["programs_per_sm"] * sms, hk)))
    split_len = triton.cdiv(triton.cdiv(capacity, splits), c["BN"]) * c["BN"]
    return triton.cdiv(capacity, split_len), split_len


def attention(q, kc, vc, length, pm, pl, po, out, *, splits, split_len, groups, scale):
    c = Launch.attn
    hk, _, d = kc.shape
    _attn_partial[(hk, splits)](q, kc, vc, length, pm, pl, po, kc.stride(0), kc.stride(1), vc.stride(0),
                                vc.stride(1), split_len, splits, groups, max(16, groups), d, c["BN"], scale,
                                num_warps=c["num_warps"], num_stages=c["num_stages"])
    _attn_merge[(hk * groups,)](pm, pl, po, out, splits, triton.next_power_of_2(splits), groups, d, num_warps=4)


def gemv_residual(x, w, scale, h, which="o", fp8=False):
    c = getattr(Launch, which)
    n, k = h.numel(), x.numel()
    _gemv_residual[(n // c["BN"],)](x, w, scale if fp8 else w, h, n, k, c["BN"], c["BK"], fp8,
                                    _native_fp8(x.device) if fp8 else False, num_warps=c["num_warps"])


def gate_up(x, g, w, scale, act, *, eps, fp8=False):
    c = Launch.gate_up
    n, k = act.numel(), x.numel()
    _gate_up[(n // c["BN"],)](x, g, w, scale if fp8 else w, act, n, k, eps, c["BN"], c["BK"], fp8,
                              _native_fp8(x.device) if fp8 else False, num_warps=c["num_warps"])


def head_argmax(x, g, w, pv, pi, *, eps):
    c = Launch.head
    n, k = w.shape
    _head_argmax[(triton.cdiv(n, c["BN"]),)](x, g, w, pv, pi, n, k, eps, c["BN"], c["BK"], num_warps=c["num_warps"])


def finish(pv, pi, emb, h, out, token, pos, length, step, embed=True):
    p = pv.numel()
    _finish[(1,)](pv, pi, p, emb if embed else h, h, out, token, pos, length, step, h.numel(),
                  triton.next_power_of_2(p), embed, num_warps=8)
