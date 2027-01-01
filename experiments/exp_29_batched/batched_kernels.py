"""Triton kernels for a batched (B sequences) Llama decode step with ragged per-sequence KV caches.

Batch 1 (exp 22 fused_kernels.py) reads every weight once per token. Here one step decodes one token for each of B
independent sequences: every weight tile is loaded once and multiplied against all B rows with a tensor-core dot
(rows padded to BP = max(16, next_pow2(B))), so the weight read is shared by the batch. Attention stays per sequence:
each sequence has its own cache, its own length and its own split-K schedule.

Per layer (8 launches):
  rmsnorm        XN[b] = bf16(g * bf16(x[b] * rsqrt(mean x[b]^2 + eps)))           (HF rounding)
  qkv_rope       [q; k; v] = XN @ Wqkv^T, RoPE at position[b], q -> buffer, k / v -> cache row b at slot length[b]
  attn_partial   split-K flash-decoding over cache row b's first length[b] + 1 slots; the split length is chosen per
                 sequence (ceil(n_b / SPLITS) rounded to BN), so a short and a long sequence both use all splits
  attn_merge     log-sum-exp merge of the splits
  o_residual     H += bf16(O @ Wo^T)
  rmsnorm
  gate_up        ACT = bf16(silu(bf16(XN @ Wg^T)) * bf16(XN @ Wu^T))
  down_residual  H += bf16(ACT @ Wd^T)
Head: rmsnorm, head_argmax (per program and row: max / first argmax over its vocabulary rows), finish (global argmax per
row, out / token / position / length / step bookkeeping, next embedding into H[b]).

4-bit TurboKV cache (bigger_bird/attention/turbo_kv.py format, evenly spaced codebook): `turbo_partial` is exp 23's prefix kernel with
a batch dimension and a per-sequence length; q is rotated once, partials merge with the same merge kernel, and the
output is un-rotated once (in PyTorch, see batched_decode.py).

Weights: BF16, or FP8 E4M3 with one FP32 scale per output row (bigger_bird.runtime.fp8). FP8 tiles are converted to BF16 exactly
(E4M3 has 3 mantissa bits) before the dot; on GPUs without FP8 hardware this uses exp 22's bit trick (value / 256).
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_LOG2E = tl.constexpr(1.4426950408889634)
NATIVE_FP8 = None


def _native_fp8(device):
    global NATIVE_FP8
    if NATIVE_FP8 is None:
        NATIVE_FP8 = torch.cuda.get_device_capability(device) >= (8, 9)
    return NATIVE_FP8


@triton.jit
def _bf(x):
    """Round FP32 -> BF16 -> FP32 (opaque PTX, so Triton cannot fold it away)."""
    return tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True,
                                     pack=1).to(tl.float32)


@triton.jit
def _unpack(b):
    """uint8 codes -> (low nibbles, high nibbles) as exact FP16 0..15 (exp 23's FP16 magic-number unpack, copied so this
    module does not depend on exp 23's kernel file)."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t, u, m;
        mov.b32 m, 0x64006400;
        prmt.b32 t, $4, 0, 0x4140;
        prmt.b32 u, $4, 0, 0x4342;
        lop3.b32 $0, t, 0x000F000F, m, 0xEA;
        lop3.b32 $1, u, 0x000F000F, m, 0xEA;
        shr.u32 t, t, 4;
        shr.u32 u, u, 4;
        lop3.b32 $2, t, 0x000F000F, m, 0xEA;
        lop3.b32 $3, u, 0x000F000F, m, 0xEA;
        sub.f16x2 $0, $0, m;
        sub.f16x2 $1, $1, m;
        sub.f16x2 $2, $2, m;
        sub.f16x2 $3, $3, m;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[b],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _wtile(ptrs, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """A weight tile as BF16 (exact for BF16 and FP8 E4M3; FP8 without hardware = value / 256, see _fp8_mul)."""
    w = tl.load(ptrs)
    if FP8:
        if NATIVE:
            return w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        b = w.to(tl.int16)
        return (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True).to(tl.bfloat16)
    return w.to(tl.bfloat16)


@triton.jit
def _fp8_mul(NATIVE: tl.constexpr):
    return 1.0 if NATIVE else 256.0


@triton.jit
def _xtile(X, k0, B, K: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr):
    """Rows [0, B) of the BF16 activations X [B, K], columns k0 .. k0 + BK, padded to BP rows with zeros."""
    rb = tl.arange(0, BP)
    ks = k0 + tl.arange(0, BK)
    return tl.load(X + rb[:, None] * K + ks[None, :], (rb < B)[:, None], other=0).to(tl.bfloat16)


# --------------------------------------------------------------------------------------------------------- rmsnorm
@triton.jit
def _rmsnorm(X, G, XN, K: tl.constexpr, EPS: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(X + b * K + k0 + tl.arange(0, BK)).to(tl.float32)
        acc += x * x
    r = libdevice.rsqrt(tl.sum(acc, 0) / K + EPS)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + b * K + ks).to(tl.float32)
        g = tl.load(G + ks).to(tl.float32)
        tl.store(XN + b * K + ks, _bf(g * _bf(x * r)).to(XN.dtype.element_ty))


# -------------------------------------------------------------------------------------------------------- qkv_rope
@triton.jit
def _qkv_rope(XN, W, S, INV, POS, SLOT, QO, KC, VC, B, skb, skh, skn, svb, svh, svn,
              K: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, ROT_SCALE: tl.constexpr,
              BP: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    pid = tl.program_id(0)
    per_head: tl.constexpr = (D // 2) // BH
    head = pid // per_head
    ii = (pid % per_head) * BH + tl.arange(0, BH)
    r1 = head * D + ii
    r2 = r1 + D // 2
    a1 = tl.zeros((BP, BH), tl.float32)
    a2 = tl.zeros((BP, BH), tl.float32)
    for k0 in range(0, K, BK):
        x = _xtile(XN, k0, B, K, BP, BK)
        ks = k0 + tl.arange(0, BK)
        w1 = _wtile(W + r1[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        w2 = _wtile(W + r2[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        a1 = tl.dot(x, tl.trans(w1), a1)
        a2 = tl.dot(x, tl.trans(w2), a2)
    if FP8:
        a1 = a1 * (tl.load(S + r1) * _fp8_mul(NATIVE))[None, :]
        a2 = a2 * (tl.load(S + r2) * _fp8_mul(NATIVE))[None, :]
    y1 = _bf(a1)
    y2 = _bf(a2)
    rb = tl.arange(0, BP)
    ok = (rb < B)[:, None]
    rb64 = rb.to(tl.int64)
    slot = tl.load(SLOT + rb, rb < B, other=0).to(tl.int64)
    if head < NQ + NKV:                               # q or k: RoPE (HF rotate_half)
        pos = tl.load(POS + rb, rb < B, other=0).to(tl.float32)
        f = pos[:, None] * tl.load(INV + ii)[None, :]
        c = _bf(libdevice.cos(f) * ROT_SCALE)
        s = _bf(libdevice.sin(f) * ROT_SCALE)
        bf = QO.dtype.element_ty
        o1 = (_bf(y1 * c) - _bf(y2 * s)).to(bf)
        o2 = (_bf(y2 * c) + _bf(y1 * s)).to(bf)
        if head < NQ:
            qp = QO + rb64[:, None] * (NQ * D) + head * D + ii[None, :]
            tl.store(qp, o1, ok)
            tl.store(qp + D // 2, o2, ok)
        else:
            kp = KC + rb64[:, None] * skb + (head - NQ) * skh + slot[:, None] * skn + ii[None, :]
            tl.store(kp, o1, ok)
            tl.store(kp + D // 2, o2, ok)
    else:
        vp = VC + rb64[:, None] * svb + (head - NQ - NKV) * svh + slot[:, None] * svn + ii[None, :]
        tl.store(vp, y1.to(VC.dtype.element_ty), ok)
        tl.store(vp + D // 2, y2.to(VC.dtype.element_ty), ok)


# ------------------------------------------------------------------------------------------------------- attention
@triton.jit
def _split_range(LEN, b, split, SPLITS: tl.constexpr, BN: tl.constexpr):
    """[j0, j1) of this split for sequence b: n = length[b] + 1 keys split evenly (multiples of BN)."""
    n = tl.load(LEN + b).to(tl.int32) + 1
    sl = tl.cdiv(tl.cdiv(n, SPLITS), BN) * BN
    j0 = split * sl
    return j0, tl.minimum(j0 + sl, n)


@triton.jit
def _attn_partial(Q, KC, VC, LEN, PM, PL, PO, skb, skh, skn, svb, svh, svn,
                  NKV: tl.constexpr, SPLITS: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr,
                  BN: tl.constexpr, SCALE: tl.constexpr):
    """Program (sequence b, KV head, split): dense BF16 split-K decode, the G query heads of the KV head as rows."""
    pid = tl.program_id(0)
    b = pid // NKV
    kv = pid % NKV
    split = tl.program_id(1)
    j0, j1 = _split_range(LEN, b, split, SPLITS, BN)
    rows = tl.arange(0, RP)
    row_ok = rows < G
    ds = tl.arange(0, D)
    b64 = b.to(tl.int64)
    q = tl.load(Q + b64 * (NKV * G * D) + (kv * G + rows)[:, None] * D + ds[None, :], row_ok[:, None], other=0)
    acc = tl.zeros((RP, D), tl.float32)
    denom = tl.zeros((RP,), tl.float32)
    mx = tl.full((RP,), -1.0e20, tl.float32)
    kb = KC + b64 * skb + kv * skh
    vb = VC + b64 * svb + kv * svh
    for j in range(j0, j1, BN):
        js = j + tl.arange(0, BN)
        ok = js < j1
        keys = tl.load(kb + js[:, None].to(tl.int64) * skn + ds[None, :], ok[:, None], other=0)
        sc = tl.dot(q, tl.trans(keys)) * (SCALE * _LOG2E)
        sc = tl.where(ok[None, :], sc, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(sc, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(sc - new[:, None])
        vals = tl.load(vb + js[:, None].to(tl.int64) * svn + ds[None, :], ok[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vals.dtype), vals)
        denom = denom * alpha + tl.sum(p, 1)
        mx = new
    o = (pid * SPLITS + split) * G + rows
    tl.store(PM + o, mx, row_ok)
    tl.store(PL + o, denom, row_ok)
    tl.store(PO + o[:, None].to(tl.int64) * D + ds[None, :], acc, row_ok[:, None])


@triton.jit
def _turbo_partial(Q, KC, KN, VC, VN, LEN, PM, PL, PO, skb, skh, skn, snb, snh, STEP, OFF,
                   NKV: tl.constexpr, SPLITS: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr,
                   BN: tl.constexpr, SCALE: tl.constexpr):
    """Program (sequence b, KV head, split) over the 4-bit codes: exp 23's prefix kernel with a batch dimension.
    Q: rotated FP16 [B, NKV, RP, D] (rows >= G are zero). K and V codes share strides, as do their norms."""
    pid = tl.program_id(0)
    b = pid // NKV
    kv = pid % NKV
    split = tl.program_id(1)
    j0, j1 = _split_range(LEN, b, split, SPLITS, BN)
    rows = tl.arange(0, RP)
    half = tl.arange(0, D // 2)
    qrow = Q + (pid.to(tl.int64) * RP + rows)[:, None] * D
    q_lo = tl.load(qrow + half[None, :])
    q_hi = tl.load(qrow + D // 2 + half[None, :])
    qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
    kscale = STEP * (SCALE * _LOG2E) / tl.sqrt(D * 1.0)
    acc_lo = tl.zeros((RP, D // 2), tl.float32)
    acc_hi = tl.zeros((RP, D // 2), tl.float32)
    denom = tl.zeros((RP,), tl.float32)
    psum = tl.zeros((RP,), tl.float32)
    mx = tl.full((RP,), -1.0e20, tl.float32)
    b64 = b.to(tl.int64)
    cb = b64 * skb + kv * skh
    nb = b64 * snb + kv * snh
    for j in range(j0, j1, BN):
        pos = j + tl.arange(0, BN)
        ok = pos < j1
        kb = tl.load(KC + cb + pos[:, None].to(tl.int64) * skn + half[None, :], ok[:, None], other=0)
        kn = tl.load(KN + nb + pos, ok, other=0).to(tl.float32)
        k_lo, k_hi = _unpack(kb)
        s = tl.dot(q_lo, tl.trans(k_lo))
        s = tl.dot(q_hi, tl.trans(k_hi), s)
        s = (s - OFF * qsum[:, None]) * (kn * kscale)[None, :]
        s = tl.where(ok[None, :], s, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(s, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(s - new[:, None])
        vb = tl.load(VC + cb + pos[:, None].to(tl.int64) * skn + half[None, :], ok[:, None], other=0)
        vn = tl.load(VN + nb + pos, ok, other=0).to(tl.float32)
        v_lo, v_hi = _unpack(vb)
        pn = (p * vn[None, :]).to(tl.float16)
        acc_lo = tl.dot(pn, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(pn, v_hi, acc_hi * alpha[:, None])
        psum = psum * alpha + tl.sum(pn.to(tl.float32), 1)
        denom = denom * alpha + tl.sum(p, 1)
        mx = new
    vscale = STEP / tl.sqrt(D * 1.0)
    acc_lo = (acc_lo - OFF * psum[:, None]) * vscale
    acc_hi = (acc_hi - OFF * psum[:, None]) * vscale
    o = (pid * SPLITS + split) * RP + rows
    tl.store(PM + o, mx)
    tl.store(PL + o, denom)
    tl.store(PO + o[:, None].to(tl.int64) * D + half[None, :], acc_lo)
    tl.store(PO + o[:, None].to(tl.int64) * D + D // 2 + half[None, :], acc_hi)


@triton.jit
def _turbo_prep(Q, KNEW, VNEW, ROT, EDGES, SLOT, QR, KC, KN, VC, VN, skb, skh, skn, snb, snh,
                NKV: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, NE: tl.constexpr,
                SQRT_D: tl.constexpr, KB: tl.constexpr):
    """Program (sequence b, KV head): rotate the G query heads into QR (FP16) and quantize this step's k and v into the
    4-bit cache at slot[b] (bigger_bird.attention.turbo_kv.TurboQuantizer.encode: y = x @ rot, norm = |y|, code = #edges below
    y / norm * sqrt(d), byte i = code[i] | code[i + d/2] << 4). Rows 0..G-1 are q, row G is k, row G + 1 is v.
    ROT must be row-major [D, D]."""
    pid = tl.program_id(0)
    b = pid // NKV
    kv = pid % NKV
    b64 = b.to(tl.int64)
    rows = tl.arange(0, RP)
    half = tl.arange(0, D // 2)
    is_q = (rows < G)[:, None]
    is_k = (rows == G)[:, None]
    is_v = (rows == G + 1)[:, None]
    qbase = Q + b64 * (NKV * G * D) + (kv * G + rows)[:, None] * D
    kvo = (b64 * NKV + kv) * D
    y_lo = tl.zeros((RP, D // 2), tl.float32)
    y_hi = tl.zeros((RP, D // 2), tl.float32)
    for k0 in tl.static_range(0, D, KB):                     # x[:, k0:k0+KB] @ rot[k0:k0+KB, :]
        ks = k0 + tl.arange(0, KB)
        x = tl.load(qbase + ks[None, :], is_q, other=0).to(tl.float32)
        kx = tl.load(KNEW + kvo + ks).to(tl.float32)
        vx = tl.load(VNEW + kvo + ks).to(tl.float32)
        x = tl.where(is_k, kx[None, :], x)
        x = tl.where(is_v, vx[None, :], x)
        r_lo = tl.load(ROT + ks[:, None] * D + half[None, :])
        r_hi = tl.load(ROT + ks[:, None] * D + D // 2 + half[None, :])
        y_lo = tl.dot(x, r_lo, y_lo, input_precision="ieee")
        y_hi = tl.dot(x, r_hi, y_hi, input_precision="ieee")
    qr = QR + (pid.to(tl.int64) * RP + rows)[:, None] * D
    tl.store(qr + half[None, :], y_lo.to(tl.float16), is_q)
    tl.store(qr + D // 2 + half[None, :], y_hi.to(tl.float16), is_q)
    norm = tl.maximum(tl.sqrt(tl.sum(y_lo * y_lo, 1) + tl.sum(y_hi * y_hi, 1)), 1e-12)
    z_lo = y_lo / norm[:, None] * SQRT_D
    z_hi = y_hi / norm[:, None] * SQRT_D
    c_lo = tl.zeros((RP, D // 2), tl.int32)
    c_hi = tl.zeros((RP, D // 2), tl.int32)
    for i in tl.static_range(NE):
        e = tl.load(EDGES + i)
        c_lo += (z_lo > e).to(tl.int32)
        c_hi += (z_hi > e).to(tl.int32)
    byte = (c_lo | (c_hi << 4)).to(tl.uint8)
    slot = tl.load(SLOT + b).to(tl.int64)
    cp = b64 * skb + kv * skh + slot * skn + rows[:, None] * 0 + half[None, :]
    npos = b64 * snb + kv * snh + slot + rows * 0
    tl.store(KC + cp, byte, is_k)
    tl.store(VC + cp, byte, is_v)
    tl.store(KN + npos, norm.to(tl.float16), rows == G)
    tl.store(VN + npos, norm.to(tl.float16), rows == G + 1)


@triton.jit
def _unrot(X, ROT, OUT, NKV: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, KB: tl.constexpr):
    """Program (sequence b, KV head): OUT rows = X rows @ rot^T for its G heads (X: merged FP32 [B, H, D], rotated
    space), accumulated over KB-wide column chunks (keeps the [D, D] rotation out of registers)."""
    pid = tl.program_id(0)
    rows = tl.arange(0, RP)
    ds = tl.arange(0, D)
    ok = (rows < G)[:, None]
    base = (pid.to(tl.int64) * G + rows)[:, None] * D
    out = tl.zeros((RP, D), tl.float32)
    for k0 in tl.static_range(0, D, KB):
        ks = k0 + tl.arange(0, KB)
        x = tl.load(X + base + ks[None, :], ok, other=0)
        rot_t = tl.load(ROT + ds[None, :] * D + ks[:, None])            # [i, j] = rot[j, k0 + i]
        out = tl.dot(x, rot_t, out, input_precision="ieee")
    tl.store(OUT + base + ds[None, :], out.to(OUT.dtype.element_ty), ok)


@triton.jit
def _attn_merge(PM, PL, PO, OUT, H: tl.constexpr, SPLITS: tl.constexpr, SP: tl.constexpr, G: tl.constexpr,
                RS: tl.constexpr, D: tl.constexpr):
    """Program (sequence b, query head h) -> OUT[b, h]. Partials are [B, NKV, SPLITS, RS] rows (RS = G or padded)."""
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    sp = tl.arange(0, SP)
    ok = sp < SPLITS
    idx = ((b * (H // G) + h // G) * SPLITS + sp) * RS + h % G
    m = tl.load(PM + idx, ok, other=-float("inf"))
    l = tl.load(PL + idx, ok, other=0)
    w = tl.where(ok, tl.exp2(m - tl.max(m, 0)), 0)
    ds = tl.arange(0, D)
    po = tl.load(PO + idx[:, None].to(tl.int64) * D + ds[None, :], ok[:, None], other=0)
    o = tl.sum(po * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(OUT + pid.to(tl.int64) * D + ds, o.to(OUT.dtype.element_ty))


# --------------------------------------------------------------------------------------------------------- GEMMs
@triton.jit
def _gemm_residual(X, W, S, H, B, N: tl.constexpr, K: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """H[b, rows] = bf16(H[b, rows] + bf16(X[b] @ W[rows]^T)) for all b (o_proj / down_proj + residual, in place)."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BP, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = _xtile(X, k0, B, K, BP, BK)
        ks = k0 + tl.arange(0, BK)
        w = _wtile(W + rows[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        acc = tl.dot(x, tl.trans(w), acc)
    if FP8:
        acc = acc * (tl.load(S + rows) * _fp8_mul(NATIVE))[None, :]
    rb = tl.arange(0, BP)
    hp = H + rb[:, None].to(tl.int64) * N + rows[None, :]
    ok = (rb < B)[:, None]
    h = tl.load(hp, ok, other=0).to(tl.float32)
    tl.store(hp, (h + _bf(acc)).to(H.dtype.element_ty), ok)


@triton.jit
def _gate_up(XN, W, S, ACT, B, N: tl.constexpr, K: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """ACT[b, rows] = bf16(bf16(silu(bf16(gate))) * bf16(up)), W = [gate; up] ([2N, K])."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    ag = tl.zeros((BP, BN), tl.float32)
    au = tl.zeros((BP, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = _xtile(XN, k0, B, K, BP, BK)
        ks = k0 + tl.arange(0, BK)
        wg = _wtile(W + rows[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        wu = _wtile(W + (rows + N)[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        ag = tl.dot(x, tl.trans(wg), ag)
        au = tl.dot(x, tl.trans(wu), au)
    if FP8:
        ag = ag * (tl.load(S + rows) * _fp8_mul(NATIVE))[None, :]
        au = au * (tl.load(S + rows + N) * _fp8_mul(NATIVE))[None, :]
    g = _bf(ag)
    u = _bf(au)
    act = _bf(g / (1.0 + tl.exp(-g)))
    rb = tl.arange(0, BP)
    tl.store(ACT + rb[:, None].to(tl.int64) * N + rows[None, :], (act * u).to(ACT.dtype.element_ty),
             (rb < B)[:, None])


# ---------------------------------------------------------------------------------------------------------- head
@triton.jit
def _head_argmax(XN, W, PV, PI, B, N, K: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Per program and row b: max and first argmax of bf16(XN[b] @ W[rows]^T) over its BN vocabulary rows."""
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    ok = rows < N
    acc = tl.zeros((BP, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = _xtile(XN, k0, B, K, BP, BK)
        ks = k0 + tl.arange(0, BK)
        w = tl.load(W + rows[:, None].to(tl.int64) * K + ks[None, :], ok[:, None], other=0).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    y = tl.where(ok[None, :], _bf(acc), -float("inf"))
    m = tl.max(y, 1)
    i = tl.min(tl.where(y == m[:, None], rows[None, :], 2147483647), 1)
    rb = tl.arange(0, BP)
    tl.store(PV + pid * BP + rb, m)
    tl.store(PI + pid * BP + rb, i)


@triton.jit
def _finish(PV, PI, P, EMB, H, OUT, TOKEN, POS, LEN, STEP, OUT_CAP, K: tl.constexpr, BP: tl.constexpr,
            PB: tl.constexpr, EMBED: tl.constexpr):
    b = tl.program_id(0)
    ps = tl.arange(0, PB)
    ok = ps < P
    v = tl.load(PV + ps * BP + b, ok, other=-float("inf"))
    idx = tl.load(PI + ps * BP + b, ok, other=2147483647)
    m = tl.max(v, 0)
    tok = tl.min(tl.where(v == m, idx, 2147483647), 0).to(tl.int64)
    step = tl.load(STEP + b)
    tl.store(OUT + b.to(tl.int64) * OUT_CAP + tl.minimum(step, OUT_CAP - 1), tok)
    tl.store(TOKEN + b, tok)
    tl.store(STEP + b, step + 1)
    tl.store(POS + b, tl.load(POS + b) + 1)
    tl.store(LEN + b, tl.load(LEN + b) + 1)
    if EMBED:
        ks = tl.arange(0, K)
        tl.store(H + b.to(tl.int64) * K + ks, tl.load(EMB + tok * K + ks))


# -------------------------------------------------------------------------------------------------- launch helpers
class Launch:
    """Block sizes from `bench.py --tune` on an RTX 3080 (CUDA-graph timing, Llama-8B shapes, B = 1 / 4 / 16):
    qkv 74 us, o 49 us, gate_up 332 us, down 167 us, lm_head 1527 us at every B (680-710 GB/s, ~92% of peak)."""
    qkv = dict(BH=32, BK=128, num_warps=4, num_stages=3)
    o = dict(BN=64, BK=256, num_warps=4, num_stages=3)
    gate_up = dict(BN=32, BK=128, num_warps=4, num_stages=2)
    down = dict(BN=32, BK=128, num_warps=4, num_stages=3)
    head = dict(BN=64, BK=128, num_warps=4, num_stages=4)
    attn = dict(BN=64, num_warps=4, num_stages=2, programs_per_sm=4)
    turbo = dict(BN=128, num_warps=4, num_stages=3)


def bp(b):
    """Rows of a dot tile for a batch of b (tensor-core M >= 16)."""
    return max(16, triton.next_power_of_2(b))


def _k_tile(k, bk):
    return min(bk, triton.next_power_of_2(k))


def rmsnorm(x, g, out, *, eps):
    b, k = x.shape
    _rmsnorm[(b,)](x, g, out, k, eps, min(1024, triton.next_power_of_2(k)), num_warps=4)


def qkv_rope(xn, w, scale, inv_freq, pos, slot, q_out, kc, vc, *, nq, nkv, d, rot_scale=1.0, fp8=False):
    """kc / vc: [B, Hkv, cap, D] (any strides on the first three dims); row b's k / v go to slot[b]."""
    c = Launch.qkv
    b, k = xn.shape
    bh = min(c["BH"], d // 2)
    grid = ((nq + 2 * nkv) * (d // 2) // bh,)
    _qkv_rope[grid](xn, w, scale if fp8 else w, inv_freq, pos, slot, q_out, kc, vc, b,
                    kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2),
                    k, nq, nkv, d, rot_scale, bp(b), bh, _k_tile(k, c["BK"]), fp8,
                    _native_fp8(xn.device) if fp8 else False, num_warps=c["num_warps"], num_stages=c["num_stages"])


def attn_splits(capacity, batch, hk, device, bn=None):
    """Splits per (sequence, KV head): enough programs to fill the GPU, at least 2 BN-tiles of keys each."""
    c = Launch.attn
    bn = bn or c["BN"]
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(triton.cdiv(capacity, 2 * bn), triton.cdiv(c["programs_per_sm"] * sms, batch * hk)))


def attention(q, kc, vc, length, pm, pl, po, out, *, splits, groups, scale):
    """q [B, H*D]; kc / vc [B, Hkv, cap, D]; out [B, H*D]."""
    c = Launch.attn
    b, hk, _, d = kc.shape
    _attn_partial[(b * hk, splits)](q, kc, vc, length, pm, pl, po, kc.stride(0), kc.stride(1), kc.stride(2),
                                    vc.stride(0), vc.stride(1), vc.stride(2), hk, splits, groups, max(16, groups), d,
                                    c["BN"], scale, num_warps=c["num_warps"], num_stages=c["num_stages"])
    _attn_merge[(b * hk * groups,)](pm, pl, po, out, hk * groups, splits, triton.next_power_of_2(splits), groups,
                                    groups, d, num_warps=4)


def turbo_prep(q, knew, vnew, rot, edges, slot, qr, kc, kn, vc, vn):
    """q [B, H*D]; knew / vnew [B, Hkv, 1, D] (this step's k / v); qr [B, Hkv, RP, D] FP16 (rotated q, written);
    kc / vc [B, Hkv, cap, D/2], kn / vn [B, Hkv, cap]: slot[b] written."""
    b, hk, rp, d = qr.shape
    assert kc.stride() == vc.stride() and kn.stride() == vn.stride() and rp >= q.shape[1] // (hk * d) + 2
    assert rot.is_contiguous() and edges.is_contiguous()
    _turbo_prep[(b * hk,)](q, knew, vnew, rot, edges, slot, qr, kc, kn, vc, vn, kc.stride(0), kc.stride(1),
                           kc.stride(2), kn.stride(0), kn.stride(1), hk, q.shape[1] // (hk * d), rp, d, edges.numel(),
                           float(d) ** 0.5, min(32, d), num_warps=4)


def turbo_attention(qr, kc, kn, vc, vn, rot, length, pm, pl, po, orot, out, *, splits, groups, scale, step, off):
    """qr: rotated FP16 [B, Hkv, RP, D]; kc / vc [B, Hkv, cap, D/2] uint8; kn / vn [B, Hkv, cap] FP16;
    orot: FP32 [B, H, D] scratch (merged, rotated space); out [B, H*D] (un-rotated, model dtype)."""
    c = Launch.turbo
    b, hk, rp, d = qr.shape
    assert kc.stride() == vc.stride() and kn.stride() == vn.stride()
    _turbo_partial[(b * hk, splits)](qr, kc, kn, vc, vn, length, pm, pl, po, kc.stride(0), kc.stride(1),
                                     kc.stride(2), kn.stride(0), kn.stride(1), step, off, hk, splits, groups, rp, d,
                                     c["BN"], scale, num_warps=c["num_warps"], num_stages=c["num_stages"])
    _attn_merge[(b * hk * groups,)](pm, pl, po, orot, hk * groups, splits, triton.next_power_of_2(splits), groups,
                                    rp, d, num_warps=4)
    _unrot[(b * hk,)](orot, rot, out, hk, groups, max(16, groups), d, min(32, d), num_warps=4)


def gemm_residual(x, w, scale, h, which="o", fp8=False):
    c = getattr(Launch, which)
    b, k = x.shape
    n = h.shape[1]
    bn = min(c["BN"], n)
    _gemm_residual[(n // bn,)](x, w, scale if fp8 else w, h, b, n, k, bp(b), bn, _k_tile(k, c["BK"]), fp8,
                               _native_fp8(x.device) if fp8 else False, num_warps=c["num_warps"],
                               num_stages=c["num_stages"])


def gate_up(xn, w, scale, act, *, fp8=False):
    c = Launch.gate_up
    b, k = xn.shape
    n = act.shape[1]
    bn = min(c["BN"], n)
    _gate_up[(n // bn,)](xn, w, scale if fp8 else w, act, b, n, k, bp(b), bn, _k_tile(k, c["BK"]), fp8,
                         _native_fp8(xn.device) if fp8 else False, num_warps=c["num_warps"],
                         num_stages=c["num_stages"])


def head_programs(vocab):
    return triton.cdiv(vocab, Launch.head["BN"])


def head_argmax(xn, w, pv, pi):
    """pv / pi: [head_programs(vocab), bp(B)]."""
    c = Launch.head
    b, k = xn.shape
    n = w.shape[0]
    _head_argmax[(triton.cdiv(n, c["BN"]),)](xn, w, pv, pi, b, n, k, bp(b), c["BN"], _k_tile(k, c["BK"]),
                                             num_warps=c["num_warps"], num_stages=c["num_stages"])


def finish(pv, pi, emb, h, out, token, pos, length, step, embed=True):
    p, bpad = pv.shape
    b, k = h.shape
    _finish[(b,)](pv, pi, p, emb if embed else h, h, out, token, pos, length, step, out.shape[1], k, bpad,
                  triton.next_power_of_2(p), embed, num_warps=4)
