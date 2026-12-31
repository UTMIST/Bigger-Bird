"""Decode attention over a bit-plane TurboKV cache: read the hi plane only (2-bit draft view) or both planes (4-bit).

Cache format (bitplane.py): per K or V vector, a hi plane and a lo plane of d/4 bytes each (2 bits per rotated
coordinate; byte i holds coordinates i, i + d/4, i + d/2, i + 3d/4 in bits 0-1, 2-3, 4-5, 6-7) and an FP16 norm.
Same algebra as experiments/exp_23_turbo_tree/kernel.py: rotate the queries once, score raw codes with the affine
decode folded into per-key scalars, un-rotate the output once. Per element the kernel builds
    C = R * hi + lo  (PLANES = 2)       or       C = hi  (PLANES = 1)
in FP16 (exact for R = 4, the evenly spaced codebook) and the value is STEP * (C - OFF) * norm / sqrt(d).

Unpack, hi plane only (PLANES = 1, the draft): `_unpack2_biased` gives 1024 + 4^k * hi exactly with 2 prmt + 8 lop3
per 16 codes (no shifts, no subtractions); the bias and the per-quarter 4^k are removed algebraically (q's quarter k
is pre-scaled by 4^-k, 1024 * sum(q) and 1024 * sum(p) are subtracted per row). Both planes (PLANES = 2): FP16 magic
number as exp 23, adapted to 2-bit fields. Inline PTX per 4 bytes: prmt spreads bytes 0,1 and
2,3 into 16-bit lanes, then for each of the 4 fields lop3 computes ((x >> 2k) & 0x00030003) | 0x64006400 = the FP16
bit patterns of 1024 + code, and sub.f16x2 removes the 1024. Four tiles [BN, d/4] per plane, 4 tensor-core dots per
score and per output (d/4 = 32 at d = 128).

Rows of a program are (query token t, query head g) pairs as exp 23 (T = 1: plain decode; T > 1: verify a draft
block's queries over the prefix; the block's own causal part is not handled here). Split-K partials are merged with
exp 23's `_merge`.
"""
import os

import torch
import triton
import triton.language as tl

from experiments.exp_23_turbo_tree.kernel import _merge, plan

_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _unpack2(b):
    """uint8 tensor -> the 4 two-bit fields (bits 0-1, 2-3, 4-5, 6-7) as exact FP16 0..3."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t, u, m, x, y;
        mov.b32 m, 0x64006400;
        prmt.b32 t, $8, 0, 0x4140;
        prmt.b32 u, $8, 0, 0x4342;
        lop3.b32 $0, t, 0x00030003, m, 0xEA;
        lop3.b32 $1, u, 0x00030003, m, 0xEA;
        shr.u32 x, t, 2;
        shr.u32 y, u, 2;
        lop3.b32 $2, x, 0x00030003, m, 0xEA;
        lop3.b32 $3, y, 0x00030003, m, 0xEA;
        shr.u32 x, t, 4;
        shr.u32 y, u, 4;
        lop3.b32 $4, x, 0x00030003, m, 0xEA;
        lop3.b32 $5, y, 0x00030003, m, 0xEA;
        shr.u32 x, t, 6;
        shr.u32 y, u, 6;
        lop3.b32 $6, x, 0x00030003, m, 0xEA;
        lop3.b32 $7, y, 0x00030003, m, 0xEA;
        sub.f16x2 $0, $0, m;
        sub.f16x2 $1, $1, m;
        sub.f16x2 $2, $2, m;
        sub.f16x2 $3, $3, m;
        sub.f16x2 $4, $4, m;
        sub.f16x2 $5, $5, m;
        sub.f16x2 $6, $6, m;
        sub.f16x2 $7, $7, m;
        }
        """,
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,r",
        args=[b],
        dtype=(tl.float16, tl.float16, tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _unpack2_biased(b):
    """uint8 tensor -> 1024 + 4^k * field_k (k = 0..3) as exact FP16, with no shifts or subtractions: each byte is
    spread to the low byte of a 16-bit lane (prmt) and one lop3 per pair keeps field k in place and ORs in the FP16
    exponent of 1024 (spacing 1 in [1024, 2048), so 1024 + 4^k * field is exact). 10 instructions per 16 codes vs
    22 for `_unpack2`. The caller removes the bias and the 4^k scales algebraically (`_plane_partial`, PLANES = 1)."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t, u, m;
        mov.b32 m, 0x64006400;
        prmt.b32 t, $8, 0, 0x4140;
        prmt.b32 u, $8, 0, 0x4342;
        lop3.b32 $0, t, 0x00030003, m, 0xEA;
        lop3.b32 $1, u, 0x00030003, m, 0xEA;
        lop3.b32 $2, t, 0x000C000C, m, 0xEA;
        lop3.b32 $3, u, 0x000C000C, m, 0xEA;
        lop3.b32 $4, t, 0x00300030, m, 0xEA;
        lop3.b32 $5, u, 0x00300030, m, 0xEA;
        lop3.b32 $6, t, 0x00C000C0, m, 0xEA;
        lop3.b32 $7, u, 0x00C000C0, m, 0xEA;
        }
        """,
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,r",
        args=[b],
        dtype=(tl.float16, tl.float16, tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _unpack_biased_kernel(B, OUT, NUM, BLOCK: tl.constexpr):
    """Test hook: OUT[k * NUM + i] = 1024 + 4^k * field k of byte i."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < NUM
    f0, f1, f2, f3 = _unpack2_biased(tl.load(B + i, ok, other=0))
    tl.store(OUT + i, f0, ok)
    tl.store(OUT + NUM + i, f1, ok)
    tl.store(OUT + 2 * NUM + i, f2, ok)
    tl.store(OUT + 3 * NUM + i, f3, ok)


def unpack_fields_biased(b):
    out = torch.empty(4, b.numel(), dtype=torch.float16, device=b.device)
    _unpack_biased_kernel[(triton.cdiv(b.numel(), 1024),)](b, out, b.numel(), 1024)
    return out


@triton.jit
def _unpack_kernel(B, OUT, NUM, BLOCK: tl.constexpr):
    """Test hook: OUT[k * NUM + i] = field k of byte i."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < NUM
    f0, f1, f2, f3 = _unpack2(tl.load(B + i, ok, other=0))
    tl.store(OUT + i, f0, ok)
    tl.store(OUT + NUM + i, f1, ok)
    tl.store(OUT + 2 * NUM + i, f2, ok)
    tl.store(OUT + 3 * NUM + i, f3, ok)


def unpack_fields(b):
    """uint8 [n] CUDA tensor -> FP16 [4, n] via the kernel's unpack (for tests)."""
    out = torch.empty(4, b.numel(), dtype=torch.float16, device=b.device)
    _unpack_kernel[(triton.cdiv(b.numel(), 1024),)](b, out, b.numel(), 1024)
    return out


@triton.jit
def _codes(HI, LO, base, pos, ok, qd, s1, R, PLANES: tl.constexpr, BIASED: tl.constexpr):
    """-> 4 FP16 tiles [BN, D/4]: R * hi + lo (PLANES = 2), hi (PLANES = 1), or 1024 + 4^k * hi for quarter k
    (BIASED, hi plane only)."""
    off = base + pos[:, None].to(tl.int64) * s1 + qd[None, :]
    if BIASED:                                            # 1024 + 4^k * hi (see _unpack2_biased)
        h0, h1, h2, h3 = _unpack2_biased(tl.load(HI + off, ok[:, None], other=0))
    elif PLANES == 1:
        h0, h1, h2, h3 = _unpack2(tl.load(HI + off, ok[:, None], other=0))
    else:
        h0, h1, h2, h3 = _unpack2(tl.load(HI + off, ok[:, None], other=0))
        l0, l1, l2, l3 = _unpack2(tl.load(LO + off, ok[:, None], other=0))
        r = R.to(tl.float16)
        h0 = h0 * r + l0
        h1 = h1 * r + l1
        h2 = h2 * r + l2
        h3 = h3 * r + l3
    return h0, h1, h2, h3


def _configs():
    if os.environ.get("EXP28_ONE_CONFIG"):                     # tests: skip autotuning (one compile per shape)
        return [triton.Config({"BN": 64}, num_warps=4, num_stages=2)]
    return [triton.Config({"BN": bn}, num_warps=w, num_stages=s)
            for bn in (64, 128, 256) for w in (4, 8) for s in (2, 3, 4)]


@triton.autotune(configs=_configs(), key=["RB", "D", "RP", "PLANES", "KB", "VB"])
@triton.jit
def _plane_partial(Q, KH, KL, KN, VH, VL, VN, PM, PL, PO,
                   sk0, sk1, skn0, sv0, sv1, svn0,
                   N, R, SPLIT_LEN, NS, STEP, OFF, RATIO,
                   PLANES: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr,
                   D: tl.constexpr,
                   SCALE: tl.constexpr, BN: tl.constexpr):
    """Program (KV head, split, row block). Q: rotated FP16 rows [Hkv, R, D]."""
    kv = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    rows = tl.program_id(2) * RB + tl.arange(0, RB)
    Q4: tl.constexpr = D // 4
    qd = tl.arange(0, Q4)
    rok = rows < R
    qrow = Q + (kv * R + rows)[:, None] * D + qd[None, :]
    q0 = tl.load(qrow, rok[:, None], other=0)
    q1 = tl.load(qrow + Q4, rok[:, None], other=0)
    q2 = tl.load(qrow + 2 * Q4, rok[:, None], other=0)
    q3 = tl.load(qrow + 3 * Q4, rok[:, None], other=0)
    qsum = (tl.sum(q0.to(tl.float32), 1) + tl.sum(q1.to(tl.float32), 1) + tl.sum(q2.to(tl.float32), 1)
            + tl.sum(q3.to(tl.float32), 1))
    if KB:
        # tiles hold 1024 + 4^k c: scale quarter k of q by 4^-k (exact) so the 4 dots sum to q . c + 1024 * qb
        q1 = (q1.to(tl.float32) * 0.25).to(tl.float16)
        q2 = (q2.to(tl.float32) * 0.0625).to(tl.float16)
        q3 = (q3.to(tl.float32) * 0.015625).to(tl.float16)
        qb = (tl.sum(q0.to(tl.float32), 1) + tl.sum(q1.to(tl.float32), 1) + tl.sum(q2.to(tl.float32), 1)
              + tl.sum(q3.to(tl.float32), 1)) * 1024.0
    else:
        qb = tl.zeros((RB,), tl.float32)
    kscale = STEP * (SCALE * _LOG2E) / tl.sqrt(D * 1.0)
    j0 = split * SPLIT_LEN
    j1 = tl.minimum(j0 + SPLIT_LEN, N)
    a0 = tl.zeros((RB, Q4), tl.float32)
    a1 = tl.zeros((RB, Q4), tl.float32)
    a2 = tl.zeros((RB, Q4), tl.float32)
    a3 = tl.zeros((RB, Q4), tl.float32)
    denom = tl.zeros((RB,), tl.float32)
    psum = tl.zeros((RB,), tl.float32)
    mx = tl.full((RB,), -1.0e20, tl.float32)
    for j in range(j0, j1, BN):
        pos = j + tl.arange(0, BN)
        ok = pos < j1
        k0, k1, k2, k3 = _codes(KH, KL, kv * sk0, pos, ok, qd, sk1, RATIO, PLANES, KB)
        kn = tl.load(KN + kv * skn0 + pos, ok, other=0).to(tl.float32)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        s = tl.dot(q2, tl.trans(k2), s)
        s = tl.dot(q3, tl.trans(k3), s)
        s = (s - qb[:, None] - OFF * qsum[:, None]) * (kn * kscale)[None, :]
        s = tl.where(ok[None, :], s, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(s, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(s - new[:, None])
        v0, v1, v2, v3 = _codes(VH, VL, kv * sv0, pos, ok, qd, sv1, RATIO, PLANES, VB)
        vn = tl.load(VN + kv * svn0 + pos, ok, other=0).to(tl.float32)
        pn = (p * vn[None, :]).to(tl.float16)
        a0 = tl.dot(pn, v0, a0 * alpha[:, None])
        a1 = tl.dot(pn, v1, a1 * alpha[:, None])
        a2 = tl.dot(pn, v2, a2 * alpha[:, None])
        a3 = tl.dot(pn, v3, a3 * alpha[:, None])
        psum = psum * alpha + tl.sum(pn.to(tl.float32), 1)
        denom = denom * alpha + tl.sum(p, 1)
        mx = new
    vscale = STEP / tl.sqrt(D * 1.0)
    o = (kv * NS + split) * RP + rows
    tl.store(PM + o, mx)
    tl.store(PL + o, denom)
    po = PO + o[:, None] * D + qd[None, :]
    if VB:                                                # a_k = 1024 psum + 4^k (p . c)
        a0 = a0 - 1024.0 * psum[:, None]
        a1 = (a1 - 1024.0 * psum[:, None]) * 0.25
        a2 = (a2 - 1024.0 * psum[:, None]) * 0.0625
        a3 = (a3 - 1024.0 * psum[:, None]) * 0.015625
    tl.store(po, (a0 - OFF * psum[:, None]) * vscale)
    tl.store(po + Q4, (a1 - OFF * psum[:, None]) * vscale)
    tl.store(po + 2 * Q4, (a2 - OFF * psum[:, None]) * vscale)
    tl.store(po + 3 * Q4, (a3 - OFF * psum[:, None]) * vscale)


def kernel_params(codebook, bits):
    """NestedCodebook -> (STEP, OFF, RATIO) with value = STEP * (C - OFF), C = hi (bits 2) or RATIO * hi + lo."""
    if bits == 2:
        return codebook.step[2], 1.5, 0.0
    if bits == 4:
        if codebook.a is None:
            raise NotImplementedError("4-bit planes need an affine-per-plane codebook (uniform or residual)")
        r = codebook.a / codebook.b
        return codebook.b, 1.5 * (r + 1), r
    raise ValueError("bits must be 2 or 4")


def bitplane_decode(q, khi, klo, kn, vhi, vlo, vn, codebook, rot, *, bits, scale, n=None, splits=None, rb=None,
                    biased="k"):
    """Attention of T query tokens over a bit-plane prefix [0, n).

    q [T, H, d] or [H, d] (unrotated, post-RoPE). khi / klo / vhi / vlo [Hkv, cap, d/4] uint8 planes (klo / vlo unused
    and may be None when bits = 2), kn / vn [Hkv, cap] FP16 norms. Every query sees the whole prefix (no causal part).
    `biased` (bits = 2 only): which of "k" / "v" use the cheaper biased unpack. Keys only by default: for values the
    1024 * sum(p) term sits in the tensor-core accumulator across all tiles and costs ~1% output error (3080),
    for keys each score is one tile's dot and the error stays at the 4-bit path's ~0.2%.
    Returns q.shape in q's dtype."""
    squeeze = q.dim() == 2
    if squeeze:
        q = q[None]
    t, h, d = q.shape
    hk, cap, _ = khi.shape
    if khi.shape[-1] * 4 != d or h % hk or d & (d - 1) or d < 64:
        raise ValueError("shape mismatch")
    planes = 1 if bits == 2 else 2
    if planes == 2 and (klo is None or vlo is None):
        raise ValueError("4-bit view needs the lo planes")
    step, off, ratio = kernel_params(codebook, bits)
    g = h // hk
    n = cap if n is None else n
    ns, split_len, rp, rb = plan(n, hk, t, g, q.device, splits, rb)
    rot = rot.float()
    qr = (q.float() @ rot).reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d).to(torch.float16).contiguous()
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    klo = khi if klo is None else klo
    vlo = vhi if vlo is None else vlo
    _plane_partial[(hk, ns, rp // rb)](
        qr, khi, klo, kn, vhi, vlo, vn, pm, pl, po,
        khi.stride(0), khi.stride(1), kn.stride(0), vhi.stride(0), vhi.stride(1), vn.stride(0),
        n, t * g, split_len, ns, step, off, ratio, planes, planes == 1 and "k" in biased,
        planes == 1 and "v" in biased, rp, rb, d, scale)
    out = torch.empty(t, h, d, device=q.device, dtype=torch.float32)
    _merge[(t * h,)](pm, pl, po, out, ns, h, g, rp, triton.next_power_of_2(ns), d, num_warps=4)
    out = (out @ rot.T).to(q.dtype)
    return out[0] if squeeze else out


def reference(q, codes_k, kn, codes_v, vn, quant, *, bits, scale, n=None):
    """Dequantize-then-attend in PyTorch (fp32): q [T, H, d], codes [Hkv, cap, d] (0..15) -> [T, H, d]."""
    n = codes_k.shape[1] if n is None else n
    k = quant.decode(codes_k[:, :n], kn[:, :n], bits).float()
    v = quant.decode(codes_v[:, :n], vn[:, :n], bits).float()
    t, h, d = q.shape
    hk = k.shape[0]
    qq = q.float().view(t, hk, h // hk, d)
    p = torch.softmax(torch.einsum("tkgd,knd->tkgn", qq, k) * scale, -1)
    return torch.einsum("tkgn,knd->tkgd", p, v).reshape(t, h, d)
