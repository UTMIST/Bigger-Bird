"""Fused kernels for verifying a T-token draft tree in one decode step (speculative decoding, batch 1).

Node 0 is the current input token (the root); node t > 0 has a parent with a smaller index and depth = parent's + 1.
Node t sits at position POS + depth[t] and its k/v are written to cache slot LEN + t; it attends to the cached
prefix [0, LEN) and to the tree slots of its ancestors (incl. itself), given as a 64-bit mask ANC[t].

The kernels mirror fused_kernels.py with a T dimension: every weight tile is read once for all T nodes (tl.dot,
T padded to >= 16), and attention reads each K/V tile once for all T nodes x G query heads of a KV head. At batch 1
the step stays memory-bound up to tens of nodes, so verifying T tokens costs about one decode step.
Rounding follows HF exactly where fused_kernels does (opaque BF16 rounding, see _bf).
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.exp_22_decode_speed.fused_kernels import _bf, _fp8_mul, _native_fp8


@triton.jit
def _wtile(ptrs, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """Weight tile for tl.dot: BF16, or for FP8 without hardware support the FP16 bit pattern value / 256 (exact, see
    fused_kernels._wload), multiplied with FP16 activations (_xcast)."""
    w = tl.load(ptrs)
    if FP8:
        if NATIVE:
            w = w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        else:
            b = w.to(tl.int16)
            w = (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True)
    else:
        w = w.to(tl.bfloat16)
    return w


@triton.jit
def _xcast(x, FP8: tl.constexpr, NATIVE: tl.constexpr):
    """Activations in the dtype of _wtile's tiles. BF16 -> FP16 is exact for |x| in [6e-5, 65504] (FP16 has more
    mantissa bits); smaller magnitudes round to FP16 subnormals (relative error < 2^-14 of the row's large terms)."""
    if FP8 and not NATIVE:
        x = x.to(tl.float16)
    return x


@triton.jit
def _rms_t(X, T, K: tl.constexpr, EPS: tl.constexpr, TP: tl.constexpr, BK: tl.constexpr):
    """[TP] 1 / rms of the rows of X [T, K] (rows >= T: 0)."""
    ts = tl.arange(0, TP)
    acc = tl.zeros((TP, BK), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + ts[:, None] * K + ks[None, :], (ts < T)[:, None], other=0).to(tl.float32)
        acc += x * x
    return tl.where(ts < T, libdevice.rsqrt(tl.sum(acc, 1) / K + EPS), 0)


@triton.jit
def _normed_t(X, G, T, k0, r, K: tl.constexpr, TP: tl.constexpr, BK: tl.constexpr):
    ts = tl.arange(0, TP)
    ks = k0 + tl.arange(0, BK)
    x = tl.load(X + ts[:, None] * K + ks[None, :], (ts < T)[:, None], other=0).to(tl.float32)
    g = tl.load(G + ks).to(tl.float32)
    return _bf(g[None, :] * _bf(x * r[:, None])).to(tl.bfloat16)


@triton.jit
def _qkv_rope_t(X, G, W, S, INV, POS, LEN, DEPTH, QO, KC, VC, T, skh, skn, svh, svn,
                K: tl.constexpr, EPS: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr,
                ROT_SCALE: tl.constexpr, TP: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
                FP8: tl.constexpr, NATIVE: tl.constexpr):
    pid = tl.program_id(0)
    per_head: tl.constexpr = (D // 2) // BH
    head = pid // per_head
    ii = (pid % per_head) * BH + tl.arange(0, BH)
    r1 = head * D + ii
    r2 = r1 + D // 2
    ts = tl.arange(0, TP)
    tok = ts < T
    r = _rms_t(X, T, K, EPS, TP, BK)
    a1 = tl.zeros((TP, BH), tl.float32)
    a2 = tl.zeros((TP, BH), tl.float32)
    for k0 in range(0, K, BK):
        x = _normed_t(X, G, T, k0, r, K, TP, BK)
        ks = k0 + tl.arange(0, BK)
        w1 = _wtile(W + r1[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        w2 = _wtile(W + r2[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        x = _xcast(x, FP8, NATIVE)
        a1 += tl.dot(x, tl.trans(w1))
        a2 += tl.dot(x, tl.trans(w2))
    if FP8:
        a1 = a1 * (tl.load(S + r1) * _fp8_mul(NATIVE))[None, :]
        a2 = a2 * (tl.load(S + r2) * _fp8_mul(NATIVE))[None, :]
    y1 = _bf(a1)
    y2 = _bf(a2)
    slot = tl.load(LEN).to(tl.int64) + ts.to(tl.int64)                  # [TP]
    bf = QO.dtype.element_ty
    if head < NQ + NKV:
        pos = (tl.load(POS) + tl.load(DEPTH + ts, tok, other=0)).to(tl.float32)
        f = pos[:, None] * tl.load(INV + ii)[None, :]
        c = _bf(libdevice.cos(f) * ROT_SCALE)
        s = _bf(libdevice.sin(f) * ROT_SCALE)
        o1 = (_bf(y1 * c) - _bf(y2 * s)).to(bf)
        o2 = (_bf(y2 * c) + _bf(y1 * s)).to(bf)
        if head < NQ:
            qp = QO + ts[:, None] * (NQ * D) + head * D + ii[None, :]
            tl.store(qp, o1, tok[:, None])
            tl.store(qp + D // 2, o2, tok[:, None])
        else:
            kp = KC + (head - NQ) * skh + slot[:, None] * skn + ii[None, :]
            tl.store(kp, o1, tok[:, None])
            tl.store(kp + D // 2, o2, tok[:, None])
    else:
        vp = VC + (head - NQ - NKV) * svh + slot[:, None] * svn + ii[None, :]
        tl.store(vp, y1.to(bf), tok[:, None])
        tl.store(vp + D // 2, y2.to(bf), tok[:, None])


@triton.jit
def _attn_partial_t(Q, KC, VC, LEN, ANC, PM, PL, PO, T, skh, skn, svh, svn, SPLIT_LEN,
                    SPLITS: tl.constexpr, NQ: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr,
                    D: tl.constexpr, BN: tl.constexpr, SCALE: tl.constexpr):
    """Rows = (node t, group g) pairs, row = t * G + g, RB rows per program (axis 2) out of RP.
    Keys [0, LEN) for all rows; tree slot LEN + u if u in ANC[t]."""
    kv = tl.program_id(0)
    split = tl.program_id(1)
    length = tl.load(LEN).to(tl.int64)
    n = length + T
    rows = tl.program_id(2) * RB + tl.arange(0, RB)
    t = rows // G
    row_ok = t < T
    head = kv * G + rows % G
    ds = tl.arange(0, D)
    q = tl.load(Q + (t * NQ + head)[:, None] * D + ds[None, :], row_ok[:, None], other=0)
    anc = tl.load(ANC + t, row_ok, other=0)
    j0 = split * SPLIT_LEN
    j1 = tl.minimum(j0 + SPLIT_LEN, n)
    acc = tl.zeros((RB, D), tl.float32)
    denom = tl.zeros((RB,), tl.float32)
    mx = tl.full((RB,), -1.0e20, tl.float32)
    kb = KC + kv.to(tl.int64) * skh
    vb = VC + kv.to(tl.int64) * svh
    for j in range(j0, j1, BN):
        js = j + tl.arange(0, BN)
        ok = js < j1
        keys = tl.load(kb + js[:, None].to(tl.int64) * skn + ds[None, :], ok[:, None], other=0)
        sc = tl.dot(q, tl.trans(keys)) * (SCALE * 1.4426950408889634)
        rel = js - length
        bit = (anc[:, None] >> tl.minimum(tl.maximum(rel, 0), 63)[None, :]) & 1
        allow = ok[None, :] & ((rel < 0)[None, :] | ((rel < T)[None, :] & (bit != 0)))
        sc = tl.where(allow, sc, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(sc, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(sc - new[:, None])
        vals = tl.load(vb + js[:, None].to(tl.int64) * svn + ds[None, :], ok[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vals.dtype), vals)
        denom = denom * alpha + tl.sum(p, 1)
        mx = new
    o = (kv * SPLITS + split) * RP + rows
    tl.store(PM + o, mx)
    tl.store(PL + o, denom)
    tl.store(PO + o[:, None] * D + ds[None, :], acc)


@triton.jit
def _attn_merge_t(PM, PL, PO, OUT, SPLITS: tl.constexpr, SP: tl.constexpr, NQ: tl.constexpr, G: tl.constexpr,
                  RP: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)                      # (node t, query head h): pid = t * NQ + h
    t = pid // NQ
    h = pid % NQ
    row = t * G + h % G
    sp = tl.arange(0, SP)
    ok = sp < SPLITS
    idx = ((h // G) * SPLITS + sp) * RP + row
    m = tl.load(PM + idx, ok, other=-float("inf"))
    l = tl.load(PL + idx, ok, other=0)
    w = tl.where(ok, tl.exp2(m - tl.max(m, 0)), 0)
    ds = tl.arange(0, D)
    po = tl.load(PO + idx[:, None] * D + ds[None, :], ok[:, None], other=0)
    o = tl.sum(po * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(OUT + pid * D + ds, o.to(OUT.dtype.element_ty))


@triton.jit
def _gemv_residual_t(X, W, S, H, T, N: tl.constexpr, K: tl.constexpr, TP: tl.constexpr, BN: tl.constexpr,
                     BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    ts = tl.arange(0, TP)
    tok = ts < T
    acc = tl.zeros((TP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = _xcast(tl.load(X + ts[:, None] * K + ks[None, :], tok[:, None], other=0).to(tl.bfloat16), FP8, NATIVE)
        w = _wtile(W + rows[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)
        acc += tl.dot(x, tl.trans(w))
    if FP8:
        acc = acc * (tl.load(S + rows) * _fp8_mul(NATIVE))[None, :]
    hp = H + ts[:, None] * N + rows[None, :]
    h = tl.load(hp, tok[:, None], other=0).to(tl.float32)
    tl.store(hp, (h + _bf(acc)).to(H.dtype.element_ty), tok[:, None])


@triton.jit
def _gate_up_t(X, G, W, S, ACT, T, N: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr, TP: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    ts = tl.arange(0, TP)
    r = _rms_t(X, T, K, EPS, TP, BK)
    ag = tl.zeros((TP, BN), tl.float32)
    au = tl.zeros((TP, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = _xcast(_normed_t(X, G, T, k0, r, K, TP, BK), FP8, NATIVE)
        ks = k0 + tl.arange(0, BK)
        ag += tl.dot(x, tl.trans(_wtile(W + rows[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)))
        au += tl.dot(x, tl.trans(_wtile(W + (rows + N)[:, None].to(tl.int64) * K + ks[None, :], FP8, NATIVE)))
    if FP8:
        ag = ag * (tl.load(S + rows) * _fp8_mul(NATIVE))[None, :]
        au = au * (tl.load(S + rows + N) * _fp8_mul(NATIVE))[None, :]
    g = _bf(ag)
    u = _bf(au)
    act = _bf(g / (1.0 + tl.exp(-g)))
    tl.store(ACT + ts[:, None] * N + rows[None, :], (act * u).to(ACT.dtype.element_ty), (ts < T)[:, None])


@triton.jit
def _head_t(X, G, W, PV, PI, T, N, K: tl.constexpr, EPS: tl.constexpr, TP: tl.constexpr, BN: tl.constexpr,
            BK: tl.constexpr, KTOP: tl.constexpr):
    """Per program and node: the KTOP largest bf16-rounded logits of its BN vocabulary rows, largest first, ties to
    the smaller token id (so entry 0 reduces to HF's argmax). PV / PI: [T, programs, KTOP]."""
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    ok = rows < N
    ts = tl.arange(0, TP)
    tok = ts < T
    r = _rms_t(X, T, K, EPS, TP, BK)
    acc = tl.zeros((TP, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = _normed_t(X, G, T, k0, r, K, TP, BK)
        ks = k0 + tl.arange(0, BK)
        w = tl.load(W + rows[:, None].to(tl.int64) * K + ks[None, :], ok[:, None], other=0)
        acc += tl.dot(x, tl.trans(w))
    y = tl.where(ok[None, :], _bf(acc), -float("inf"))
    np_ = tl.num_programs(0)
    for k in range(KTOP):
        m = tl.max(y, 1)
        i = tl.min(tl.where(y == m[:, None], rows[None, :], 2147483647), 1)
        o = (ts * np_ + pid) * KTOP + k
        tl.store(PV + o, m, tok)
        tl.store(PI + o, i, tok)
        y = tl.where(rows[None, :] == i[:, None], -float("inf"), y)


@triton.jit
def _topk_t(PV, PI, PRED, TOPK, P, KTOP: tl.constexpr, PB: tl.constexpr):
    """Per node: global top-KTOP over the programs' candidates; PRED = entry 0 (greedy token)."""
    t = tl.program_id(0)
    cs = tl.arange(0, PB)
    ok = cs < P * KTOP
    v = tl.load(PV + t * P * KTOP + cs, ok, other=-float("inf"))
    idx = tl.load(PI + t * P * KTOP + cs, ok, other=2147483647)
    for k in range(KTOP):
        m = tl.max(v, 0)
        i = tl.min(tl.where(v == m, idx, 2147483647), 0)
        tl.store(TOPK + t * KTOP + k, i.to(tl.int64))
        if k == 0:
            tl.store(PRED + t, i.to(tl.int64))
        v = tl.where(idx == i, -float("inf"), v)


@triton.jit
def _accept(TOK, PARENT, PRED, T, PATH, NACC, OUT, STEP, HIST, HLEN, MAXDEPTH: tl.constexpr, TP: tl.constexpr):
    """Greedy tree acceptance (one program). A child is acceptable when its token equals the model's prediction at its
    parent; the longest acceptable root path is taken (duplicate siblings, e.g. a Token Recycling node and the same
    token in the prompt-lookup chain, are resolved by depth, then by index). Emits the path's tokens plus the
    prediction after its last node to OUT[STEP...] and HIST[HLEN...]. PATH[i] = tree index of the i-th accepted node
    (PATH[0] = 0, the root); NACC = accepted nodes incl. the root = tokens emitted."""
    ts = tl.arange(0, TP)
    ok = ts < T
    tok = tl.load(TOK + ts, ok, other=-1)
    par = tl.load(PARENT + ts, ok, other=-2)
    pred = tl.load(PRED + ts, ok, other=-3)
    best = tl.zeros((TP,), tl.int32)                         # accepted depth below each node
    for jj in range(0, T):
        i = T - 1 - jj
        pi = tl.sum(tl.where(ts == i, pred, 0), 0)
        m = (par == i) & (tok == pi) & ok
        b = tl.max(tl.where(m, best + 1, 0), 0)
        best = tl.where(ts == i, b, best)
    step = tl.load(STEP)
    hlen = tl.load(HLEN)
    node = 0
    n = 1
    tl.store(PATH, 0)
    for _ in range(MAXDEPTH):
        pn = tl.sum(tl.where(ts == node, pred, 0), 0)
        m = (par == node) & (tok == pn) & ok
        bm = tl.max(tl.where(m, best, -1), 0)
        c = tl.min(tl.where(m & (best == bm), ts, TP), 0)
        if c < TP:
            tl.store(PATH + n, c)
            tl.store(OUT + step + n - 1, pn)
            tl.store(HIST + hlen + n - 1, pn)
            node = c
            n += 1
    last = tl.sum(tl.where(ts == node, pred, 0), 0)
    tl.store(OUT + step + n - 1, last)
    tl.store(HIST + hlen + n - 1, last)
    tl.store(NACC, n)


@triton.jit
def _compact(KC, VC, LEN, PATH, NACC, sl, sh, sn, MAXDEPTH: tl.constexpr, D: tl.constexpr):
    """Move the accepted nodes' k/v (slot LEN + PATH[i]) to slot LEN + i, for one (layer, kv head) per program.
    PATH is increasing and PATH[i] >= i, so in-order copies never overwrite a pending source."""
    pid = tl.program_id(0).to(tl.int64)
    length = tl.load(LEN).to(tl.int64)
    n = tl.load(NACC)
    ds = tl.arange(0, D)
    base_k = KC + pid * sh
    base_v = VC + pid * sh
    for i in range(1, MAXDEPTH + 1):
        if i < n:
            src = tl.load(PATH + i).to(tl.int64)
            if src != i:
                tl.store(base_k + (length + i) * sn + ds, tl.load(base_k + (length + src) * sn + ds))
                tl.store(base_v + (length + i) * sn + ds, tl.load(base_v + (length + src) * sn + ds))


# ------------------------------------------------------------------------------------------------- launch helpers
class LaunchT:
    qkv = dict(BH=16, BK=256, num_warps=4)
    attn = dict(BN=64, num_warps=4, num_stages=2, programs_per_sm=4)
    o = dict(BN=16, BK=256, num_warps=4)
    gate_up = dict(BN=16, BK=256, num_warps=4)
    down = dict(BN=16, BK=256, num_warps=4)
    head = dict(BN=64, BK=256, num_warps=4)


def tp_of(t):
    return max(16, triton.next_power_of_2(t))


def _bk(c, t):
    """K-tile shrinks as the node count grows (the [TP, BK] activation tile + weight tiles fit shared memory)."""
    tp = tp_of(t)
    return min(c["BK"], 256 if tp <= 16 else 128 if tp <= 32 else 64)


def qkv_rope_t(x, g, w, scale, inv, pos, length, depth, q_out, kc, vc, t, *, nq, nkv, d, eps, rot_scale=1.0,
               fp8=False):
    c = LaunchT.qkv
    grid = ((nq + 2 * nkv) * (d // 2) // c["BH"],)
    _qkv_rope_t[grid](x, g, w, scale if fp8 else w, inv, pos, length, depth, q_out, kc, vc, t,
                      kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), x.shape[-1], eps, nq, nkv, d,
                      rot_scale, tp_of(t), c["BH"], _bk(c, t), fp8, _native_fp8(x.device) if fp8 else False,
                      num_warps=c["num_warps"], num_stages=2)


def attn_splits_t(capacity, hk, device):
    c = LaunchT.attn
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    splits = max(1, min(triton.cdiv(capacity, 2 * c["BN"]), triton.cdiv(c["programs_per_sm"] * sms, hk)))
    split_len = triton.cdiv(triton.cdiv(capacity, splits), c["BN"]) * c["BN"]
    return triton.cdiv(capacity, split_len), split_len


def attention_t(q, kc, vc, length, anc, pm, pl, po, out, t, *, splits, split_len, groups, scale):
    c = LaunchT.attn
    hk, _, d = kc.shape
    nq = hk * groups
    rp = max(16, triton.next_power_of_2(groups * t))
    rb = min(rp, 64)
    _attn_partial_t[(hk, splits, rp // rb)](q, kc, vc, length, anc, pm, pl, po, t, kc.stride(0), kc.stride(1),
                                  vc.stride(0), vc.stride(1), split_len, splits, nq, groups, rp, rb, d, c["BN"], scale,
                                  num_warps=c["num_warps"], num_stages=c["num_stages"])
    _attn_merge_t[(t * nq,)](pm, pl, po, out, splits, triton.next_power_of_2(splits), nq, groups, rp, d,
                             num_warps=4)


def gemv_residual_t(x, w, scale, h, t, which="o", fp8=False):
    c = getattr(LaunchT, which)
    n, k = h.shape[-1], x.shape[-1]
    _gemv_residual_t[(n // c["BN"],)](x, w, scale if fp8 else w, h, t, n, k, tp_of(t), c["BN"], _bk(c, t), fp8,
                                      _native_fp8(x.device) if fp8 else False, num_warps=c["num_warps"], num_stages=2)


def gate_up_t(x, g, w, scale, act, t, *, eps, fp8=False):
    c = LaunchT.gate_up
    n, k = act.shape[-1], x.shape[-1]
    _gate_up_t[(n // c["BN"],)](x, g, w, scale if fp8 else w, act, t, n, k, eps, tp_of(t), c["BN"], _bk(c, t), fp8,
                                _native_fp8(x.device) if fp8 else False, num_warps=c["num_warps"], num_stages=2)


def head_t(x, g, w, pv, pi, pred, topk, t, *, eps):
    """pv / pi: [T * programs * KTOP] scratch; pred [T]; topk [T, KTOP] int64 (KTOP = topk.shape[1])."""
    c = LaunchT.head
    n, k = w.shape
    p = triton.cdiv(n, c["BN"])
    ktop = topk.shape[1]
    _head_t[(p,)](x, g, w, pv, pi, t, n, k, eps, tp_of(t), c["BN"], _bk(c, t), ktop, num_warps=c["num_warps"],
                  num_stages=2)
    _topk_t[(t,)](pv, pi, pred, topk, p, ktop, triton.next_power_of_2(p * ktop), num_warps=8)


def accept(tok, parent, pred, t, path, nacc, out, step, hist, hlen, maxdepth):
    _accept[(1,)](tok, parent, pred, t, path, nacc, out, step, hist, hlen, maxdepth, tp_of(t), num_warps=1)


def compact(kc_all, vc_all, length, path, nacc, maxdepth):
    """kc_all / vc_all: [L, Hkv, cap, D] (one tensor for all layers)."""
    L, hk, cap, d = kc_all.shape
    _compact[(L * hk,)](kc_all, vc_all, length, path, nacc, kc_all.stride(0), kc_all.stride(1), kc_all.stride(2),
                        maxdepth, d, num_warps=1)


@triton.jit
def _advance(TOK, TOPK, A, T, NACC, OUT, STEP, LEN, POS, HLEN, KTOP: tl.constexpr, TP: tl.constexpr,
             RECYCLE: tl.constexpr):
    """After accept: recycle every verified node's top-k into A[token] (in node order, later nodes win), advance
    step / cache length / position by the emitted count, and make the bonus token the next root."""
    n = tl.load(NACC)
    step = tl.load(STEP)
    if RECYCLE:
        ks = tl.arange(0, KTOP)
        for t in range(0, T):
            tok = tl.load(TOK + t).to(tl.int64)
            if tok >= 0:                                    # -1 = empty prompt-lookup slot
                tl.store(A + tok * KTOP + ks, tl.load(TOPK + t * KTOP + ks).to(tl.int32))
    tl.store(TOK, tl.load(OUT + step + n - 1))
    tl.store(STEP, step + n)
    tl.store(LEN, tl.load(LEN) + n)
    tl.store(POS, tl.load(POS) + n)
    tl.store(HLEN, tl.load(HLEN) + n)


@triton.jit
def _pld_search(HIST, HLEN, BEST, NMAX: tl.constexpr, BJ: tl.constexpr):
    """Prompt lookup: for every earlier position j, the length m <= NMAX of the common suffix of HIST[..j] and the
    whole history; BEST = max of (m << 32 | j) over m >= 1 (longest match, then latest), via atomic max."""
    hlen = tl.load(HLEN)
    js = tl.program_id(0) * BJ + tl.arange(0, BJ)
    alive = js < hlen - 1
    m = tl.zeros((BJ,), tl.int64)
    for k in range(NMAX):
        src = js - k
        okk = alive & (src >= 0) & (hlen - 1 - k >= 0)
        a = tl.load(HIST + src, okk, other=-1)
        b = tl.load(HIST + hlen - 1 - k)
        alive = okk & (a == b)
        m += alive.to(tl.int64)
    key = tl.where(m > 0, (m << 32) | js.to(tl.int64), 0)
    tl.atomic_max(BEST, tl.max(key, 0))


@triton.jit
def _draft(TOK, PARENT, RANK, A, T, HIST, HLEN, BEST, CHAIN0, GAMMA: tl.constexpr, KTOP: tl.constexpr):
    """Token Recycling draft: node t's token = A[token of its parent][rank t] (template order = parents first), for the
    template nodes t < CHAIN0. Nodes CHAIN0 .. CHAIN0 + GAMMA - 1 are the prompt-lookup chain: the GAMMA tokens that
    followed the best match found by _pld_search (-1 = none, never accepted)."""
    for t in range(1, CHAIN0):
        p = tl.load(PARENT + t)
        r = tl.load(RANK + t)
        pt = tl.load(TOK + p).to(tl.int64)
        tl.store(TOK + t, tl.load(A + pt * KTOP + r).to(tl.int64))
    if GAMMA > 0:
        key = tl.load(BEST)
        j = key & 0xFFFFFFFF
        hlen = tl.load(HLEN)
        gs = tl.arange(0, GAMMA)
        src = j + 1 + gs
        ok = (key > 0) & (src < hlen)
        tl.store(TOK + CHAIN0 + gs, tl.where(ok, tl.load(HIST + src, ok, other=-1), -1))
        tl.store(BEST, 0)


@triton.jit
def _embed_t(TOK, EMB, H, K: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    ks = tl.program_id(1) * BK + tl.arange(0, BK)
    tok = tl.maximum(tl.load(TOK + t), 0).to(tl.int64)            # -1 (empty chain slot): any valid row
    tl.store(H + t * K + ks, tl.load(EMB + tok * K + ks))


def advance(tok, topk, A, t, nacc, out, step, length, pos, hlen, recycle=True):
    k = A.shape[1]
    _advance[(1,)](tok, topk, A, t, nacc, out, step, length, pos, hlen, k, tp_of(t), recycle, num_warps=1)


def pld_search(hist, hlen, best, nmax=4, bj=4096):
    """Grid covers the whole history buffer (programs past the current length exit early)."""
    _pld_search[(triton.cdiv(hist.numel(), bj),)](hist, hlen, best, nmax, bj, num_warps=4)


def draft(tok, parent, rank, A, t, hist, hlen, best, chain0, gamma):
    _draft[(1,)](tok, parent, rank, A, t, hist, hlen, best, chain0, gamma, A.shape[1], num_warps=1)


def embed_t(tok, emb, h, t):
    k = emb.shape[1]
    bk = min(1024, k)
    _embed_t[(t, k // bk)](tok, emb, h, k, bk, num_warps=4)
