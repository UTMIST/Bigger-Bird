"""Multi-query (tree) decode attention over a TurboKV 4-bit cache: `turbo_tree_decode`.

Same cache format and math as bigger_bird/kernels/turbo_decode.py (rotate q once, score raw codes with the evenly spaced decode
folded into per-key scalars, un-rotate the output once), restructured along the lines of the H100 profile review:

1. FP16 magic-number unpack. A byte b holds two 4-bit codes. `_unpack` takes 4 bytes per 32-bit register (inline PTX,
   pack=4): prmt spreads bytes into 16-bit lanes, lop3 computes (x & 0x000F000F) | 0x64006400, i.e. the FP16 bit
   patterns of 1024 + code for two codes at once, and sub.f16x2 removes the 1024. Codes 0..15 are exact in FP16, so
   the tiles go straight into FP16 tensor-core dots: no int -> fp32 -> bf16 conversions (3 instructions per pair of
   codes instead of ~4 per code). Offset, step and the per-key norm stay folded into per-key / per-row scalars.
2. Rows of a program are (tree node t, query head g of the KV head) pairs, row = t * G + g, so T nodes x G heads fill
   the MMA M dimension (T >= 4 at G = 4: no padding) and each code tile is read once for all of them. T = 1 is the
   ordinary one-token decode (4 rows padded to 16, as before).
3. Larger key tiles (64-256 keys) and 2-4 pipeline stages, autotuned.
4. The tree block (the T nodes' own BF16 k/v, rotated once in PyTorch) is one extra split with the ancestor mask
   (64-bit masks, exp 22's ANC layout); a Triton merge kernel combines all splits.

Only the evenly spaced codebook (bigger_bird.attention.turbo_kv default, uniform=True) is supported; Lloyd-Max raises.
"""
import math

import torch
import triton
import triton.language as tl

from experiments.exp_23_turbo_tree.reference import mask_to_bits

_ROUND = 256          # split lengths are multiples of every autotuned BN
_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _unpack(b):
    """uint8 tensor -> (low nibbles, high nibbles) as exact FP16 0..15, 4 bytes per inline-asm instance."""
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
def _unpack_kernel(B, LO, HI, NUM, BLOCK: tl.constexpr):
    """Test hook: unpack NUM bytes."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < NUM
    lo, hi = _unpack(tl.load(B + i, ok, other=0))
    tl.store(LO + i, lo, ok)
    tl.store(HI + i, hi, ok)


def unpack_nibbles(b):
    """uint8 [n] CUDA tensor -> (low, high) FP16 [n] via the kernel's unpack (for tests)."""
    lo, hi = torch.empty(b.numel(), dtype=torch.float16, device=b.device), torch.empty(b.numel(), dtype=torch.float16,
                                                                                      device=b.device)
    _unpack_kernel[(triton.cdiv(b.numel(), 1024),)](b, lo, hi, b.numel(), 1024)
    return lo, hi


def _configs():
    return [triton.Config({"BN": bn}, num_warps=w, num_stages=s)
            for bn in (64, 128, 256) for w in (4, 8) for s in (2, 3, 4)]


@triton.autotune(configs=_configs(), key=["RB", "D", "RP"])      # configs that do not fit in shared memory are skipped
@triton.jit
def _prefix_partial(Q, KC, KN, VC, VN, PM, PL, PO, N_PTR,
                    skc0, skc1, skn0, svc0, svc1, svn0,
                    N, R, SPLIT_LEN, NS, STEP, OFF,
                    N_FROM_PTR: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr, D: tl.constexpr,
                    SCALE: tl.constexpr, BN: tl.constexpr):
    """Program (KV head, split, row block). Q: rotated FP16 rows [Hkv, R, D]. Writes split `split` of the partials."""
    kv = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    rows = tl.program_id(2) * RB + tl.arange(0, RB)
    if N_FROM_PTR:
        N = tl.load(N_PTR).to(tl.int32)
    half = tl.arange(0, D // 2)
    rok = rows < R
    qrow = Q + (kv * R + rows)[:, None] * D
    q_lo = tl.load(qrow + half[None, :], rok[:, None], other=0)                     # FP16
    q_hi = tl.load(qrow + D // 2 + half[None, :], rok[:, None], other=0)
    qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
    kscale = STEP * (SCALE * _LOG2E) / tl.sqrt(D * 1.0)                              # log2 domain
    j0 = split * SPLIT_LEN
    j1 = tl.minimum(j0 + SPLIT_LEN, N)
    acc_lo = tl.zeros((RB, D // 2), tl.float32)
    acc_hi = tl.zeros((RB, D // 2), tl.float32)
    denom = tl.zeros((RB,), tl.float32)
    psum = tl.zeros((RB,), tl.float32)
    mx = tl.full((RB,), -1.0e20, tl.float32)
    kcb = KC + kv * skc0
    vcb = VC + kv * svc0
    for j in range(j0, j1, BN):
        pos = j + tl.arange(0, BN)
        ok = pos < j1
        kb = tl.load(kcb + pos[:, None].to(tl.int64) * skc1 + half[None, :], ok[:, None], other=0)
        kn = tl.load(KN + kv * skn0 + pos, ok, other=0).to(tl.float32)
        k_lo, k_hi = _unpack(kb)
        s = tl.dot(q_lo, tl.trans(k_lo))
        s = tl.dot(q_hi, tl.trans(k_hi), s)
        s = (s - OFF * qsum[:, None]) * (kn * kscale)[None, :]
        s = tl.where(ok[None, :], s, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(s, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(s - new[:, None])
        vb = tl.load(vcb + pos[:, None].to(tl.int64) * svc1 + half[None, :], ok[:, None], other=0)
        vn = tl.load(VN + kv * svn0 + pos, ok, other=0).to(tl.float32)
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
    o = (kv * NS + split) * RP + rows
    tl.store(PM + o, mx)
    tl.store(PL + o, denom)
    tl.store(PO + o[:, None] * D + half[None, :], acc_lo)
    tl.store(PO + o[:, None] * D + D // 2 + half[None, :], acc_hi)


@triton.jit
def _tree_partial(Q, TK, TV, ANC, PM, PL, PO, R, T, SLOT, NS,
                  G: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr, NB: tl.constexpr, D: tl.constexpr,
                  SCALE: tl.constexpr):
    """Program (KV head, row block): the tree block (rotated FP32 k/v [Hkv, T, D]) under the ancestor mask, into
    split SLOT of the partials."""
    kv = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * RB + tl.arange(0, RB)
    rok = rows < R
    ds = tl.arange(0, D)
    q = tl.load(Q + (kv * R + rows)[:, None] * D + ds[None, :], rok[:, None], other=0).to(tl.float32)
    u = tl.arange(0, NB)
    uok = u < T
    k = tl.load(TK + (kv * T + u)[:, None] * D + ds[None, :], uok[:, None], other=0)
    s = tl.dot(q, tl.trans(k), input_precision="ieee") * (SCALE * _LOG2E)
    anc = tl.load(ANC + rows // G, rok, other=0)
    bit = (anc[:, None] >> u[None, :].to(tl.int64)) & 1
    s = tl.where(uok[None, :] & (bit != 0), s, -float("inf"))
    mx = tl.maximum(tl.max(s, 1), -1.0e20)
    p = tl.exp2(s - mx[:, None])
    v = tl.load(TV + (kv * T + u)[:, None] * D + ds[None, :], uok[:, None], other=0)
    acc = tl.dot(p, v, input_precision="ieee")
    o = (kv * NS + SLOT) * RP + rows
    tl.store(PM + o, mx)
    tl.store(PL + o, tl.sum(p, 1))
    tl.store(PO + o[:, None] * D + ds[None, :], acc)


@triton.jit
def _merge(PM, PL, PO, OUT, NS, H, G: tl.constexpr, RP: tl.constexpr, SP: tl.constexpr, D: tl.constexpr):
    """Program (node t, query head h) -> OUT[t, h] (rotated, FP32)."""
    pid = tl.program_id(0)
    t = pid // H
    h = pid % H
    row = t * G + h % G
    sp = tl.arange(0, SP)
    ok = sp < NS
    idx = ((h // G) * NS + sp) * RP + row
    m = tl.load(PM + idx, ok, other=-float("inf"))
    l = tl.load(PL + idx, ok, other=0)
    w = tl.where(ok, tl.exp2(m - tl.max(m, 0)), 0)
    ds = tl.arange(0, D)
    po = tl.load(PO + idx[:, None].to(tl.int64) * D + ds[None, :], ok[:, None], other=0)
    tl.store(OUT + pid.to(tl.int64) * D + ds, tl.sum(po * w[:, None], 0) / tl.sum(l * w, 0))


def evenly_spaced(codebook):
    """-> (step, offset) with codebook[i] = step * (i - offset), or raise for other codebooks."""
    cb = codebook.tolist() if torch.is_tensor(codebook) else [float(c) for c in codebook]
    steps = [b - a for a, b in zip(cb, cb[1:])]
    if len(cb) > 16 or max(steps) - min(steps) >= 1e-5 * max(steps):
        raise NotImplementedError("turbo_tree_decode supports only the evenly spaced codebook (uniform=True), <= 4 bits")
    return steps[0], (len(cb) - 1) / 2


def plan(cap, hk, t, g, device, splits=None, rb=None):
    """-> (splits, split_len, RP, RB). Row blocks of up to 64 rows (T * G rows padded to >= 16)."""
    r = t * g
    rp_min = max(16, triton.next_power_of_2(r))
    rb = rb or min(rp_min, 64)
    rp = triton.cdiv(r, rb) * rb
    nrb = rp // rb
    if splits is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        splits = max(1, min(triton.cdiv(cap, 2 * _ROUND), triton.cdiv(4 * sms, hk * nrb)))
    split_len = triton.cdiv(triton.cdiv(max(cap, 1), splits), _ROUND) * _ROUND
    return triton.cdiv(max(cap, 1), split_len), split_len, rp, rb


def turbo_tree_decode(q, kc, kn, vc, vn, codebook, rot, *, scale, n=None, tree_k=None, tree_v=None, tree_mask=None,
                      anc=None, splits=None, rb=None, tree_rotated=False):
    """Attention of T query tokens over a TurboKV prefix plus an optional BF16 tree block.

    q [T, H, d] (or [H, d] for T = 1), unrotated, post-RoPE. kc / vc [Hkv, cap, d/2] uint8, kn / vn [Hkv, cap] FP16
    (the prefix is [0, n); n = cap by default, or an int, or a 1-element int CUDA tensor for CUDA graphs).
    tree_k / tree_v [Hkv, T, d]: the nodes' own k/v; node t attends to node u iff tree_mask[t, u] (bool [T, T]) or bit
    u of anc[t] (int64 [T], CUDA-graph friendly). T <= 64 with a tree block. `tree_rotated`: tree_k / tree_v are
    already in the rotated space, FP32 contiguous (quant_tree's output), and are used as they are.
    Returns q.shape in q's dtype."""
    squeeze = q.dim() == 2
    if squeeze:
        q = q[None]
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    if kc.shape[-1] * 2 != d or h % hk or d & (d - 1):
        raise ValueError("shape mismatch")
    g = h // hk
    step, off = evenly_spaced(codebook)
    rot = rot.float()
    n_ptr = None
    if torch.is_tensor(n):
        n_ptr, n = n, cap
    elif n is None:
        n = cap
    ns_prefix, split_len, rp, rb = plan(n, hk, t, g, q.device, splits, rb)
    tree = tree_k is not None
    ns = ns_prefix + int(tree)
    qr = (q.float() @ rot).reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d).to(torch.float16).contiguous()
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    _prefix_partial[(hk, ns_prefix, rp // rb)](
        qr, kc, kn, vc, vn, pm, pl, po, n_ptr if n_ptr is not None else pm,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0),
        n, t * g, split_len, ns, step, off, n_ptr is not None, rp, rb, d, scale)
    if tree:
        if t > 64:
            raise ValueError("tree block supports at most 64 nodes")
        if anc is None:
            anc = mask_to_bits(tree_mask.to(q.device))
        if tree_rotated:
            tk, tv = tree_k, tree_v
        else:
            tk = (tree_k.float() @ rot).contiguous()
            tv = (tree_v.float() @ rot).contiguous()
        _tree_partial[(hk, rp // rb)](qr, tk, tv, anc, pm, pl, po, t * g, t, ns_prefix, ns, g, rp, rb,
                                      max(16, triton.next_power_of_2(t)), d, scale, num_warps=4)
    out = torch.empty(t, h, d, device=q.device, dtype=torch.float32)
    _merge[(t * h,)](pm, pl, po, out, ns, h, g, rp, triton.next_power_of_2(ns), d, num_warps=4)
    out = (out @ rot.T).to(q.dtype)
    return out[0] if squeeze else out


# ------------------------------------------------------------------------------------------- tree-block quantizer
@triton.jit
def _quant_tree(K, V, ROT, EDGES, CB, CODES, NORM, YR, T, skh, skt, svh, svt,
                NE: tl.constexpr, NEP: tl.constexpr, D: tl.constexpr, BI: tl.constexpr, SQRTD: tl.constexpr):
    """Program (KV head, node, k|v): TurboQuantizer.encode of one BF16 vector, plus its decode in the rotated space.

    y = x @ R; |y| -> FP16 norm; codes = bucketize(y / |y| * sqrt(D), edges) (= number of edges < value, as
    torch.bucketize); YR = c[code] * fp16(|y|) / sqrt(D), the rotated vector the prefix kernel would decode from the
    stored codes. Layouts: CODES [2, Hkv, T, D/2] uint8 (byte i: coordinate i low, i + D/2 high), NORM [2, Hkv, T]
    FP16, YR [2, Hkv, T, D] FP32 (index 0: k, 1: v)."""
    h = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    w = tl.program_id(2)
    half = tl.arange(0, D // 2)
    y_lo = tl.zeros((D // 2,), tl.float32)
    y_hi = tl.zeros((D // 2,), tl.float32)
    for i0 in range(0, D, BI):
        ii = i0 + tl.arange(0, BI)
        if w == 0:
            x = tl.load(K + h * skh + t * skt + ii).to(tl.float32)
        else:
            x = tl.load(V + h * svh + t * svt + ii).to(tl.float32)
        r_lo = tl.load(ROT + ii[:, None] * D + half[None, :])
        r_hi = tl.load(ROT + ii[:, None] * D + D // 2 + half[None, :])
        y_lo += tl.sum(x[:, None] * r_lo, 0)
        y_hi += tl.sum(x[:, None] * r_hi, 0)
    norm = tl.maximum(tl.sqrt_rn(tl.sum(y_lo * y_lo, 0) + tl.sum(y_hi * y_hi, 0)), 1e-12)
    nh = norm.to(tl.float16)
    z_lo = tl.math.div_rn(y_lo, norm) * SQRTD
    z_hi = tl.math.div_rn(y_hi, norm) * SQRTD
    es = tl.arange(0, NEP)
    e = tl.load(EDGES + es, es < NE, other=float("inf"))
    c_lo = tl.sum((e[None, :] < z_lo[:, None]).to(tl.int32), 1)
    c_hi = tl.sum((e[None, :] < z_hi[:, None]).to(tl.int32), 1)
    row = (w * tl.num_programs(0) + h) * T + t
    tl.store(CODES + row * (D // 2) + half, (c_lo | (c_hi << 4)).to(tl.uint8))
    tl.store(NORM + row, nh)
    s = nh.to(tl.float32) / SQRTD
    tl.store(YR + row * D + half, tl.load(CB + c_lo) * s)
    tl.store(YR + row * D + D // 2 + half, tl.load(CB + c_hi) * s)


def quant_tree(k, v, rot, edges, cb, codes, norms, yr):
    """Quantize a tree block: k / v [Hkv, T, D] (last dim contiguous) -> codes [2, Hkv, T, D/2] uint8, norms
    [2, Hkv, T] FP16 (the TurboKV storage format) and yr [2, Hkv, T, D] FP32 (decoded, rotated space; pass yr[0] /
    yr[1] to turbo_tree_decode with tree_rotated=True). rot [D, D] FP32, edges [2^b - 1] / cb [2^b] FP32 contiguous."""
    hk, t, d = k.shape
    ne = edges.numel()
    _quant_tree[(hk, t, 2)](k, v, rot, edges, cb, codes, norms, yr, t, k.stride(0), k.stride(1), v.stride(0),
                            v.stride(1), ne, triton.next_power_of_2(ne), d, min(16, d), math.sqrt(d), num_warps=4)
