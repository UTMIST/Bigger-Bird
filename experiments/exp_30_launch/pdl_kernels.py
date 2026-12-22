"""exp 22 fused decode kernels with Programmatic Dependent Launch (PDL) and two fewer-kernel fusions.

The math of every kernel is copied unchanged from experiments/exp_22_decode_speed/fused_kernels.py (the jit helpers
are imported from there). Three compile-time switches are added:

  PDL    (sm90+) every kernel starts with `griddepcontrol.wait` (gdc_wait) before it touches anything a previous
         kernel wrote, and `griddepcontrol.launch_dependents` so the next kernel in the stream / CUDA graph can be
         launched while this one is still running. Kernels are launched with `launch_pdl=True` (the
         cudaLaunchAttributeProgrammaticStreamSerialization attribute; stream capture turns it into a programmatic
         graph edge). The next kernel's launch, CTA rasterisation and prologue then overlap this kernel's body and
         tail. On sm < 90 `griddepcontrol` does not assemble (ptxas: "requires .target sm_90"), so PDL is a constexpr:
         with PDL=False the kernels compile to exactly the exp 22 code and launch without the attribute.
         Correctness of the chain: every kernel waits (all programs, unconditionally) before its first read of
         activations or its first store, so kernel N+1 starts its real work only after kernel N completed and
         flushed; N completed only after its own wait returned, so N-1 is complete too (transitive).
  EARLY  (with PDL) trigger the dependents before the wait instead of after it. Default: after, which bounds the
         overlap to one kernel ahead. EARLY lets a chain of kernels become resident and wait in hardware.
  PF     (with PDL) before the wait, prefetch this program's first weight tile to L2 (`prefetch.global.L2`, one per
         128-byte line). Weights are never written during decode, so this is safe before the wait; it is the part of
         the next kernel's DRAM traffic that can overlap the previous kernel's tail. Compiles on sm80+ (tested on
         sm86 for exactness), only useful with PDL.

Fusions (fewer kernels per token, same arithmetic):
  attn_fused   split-K attention + merge in one kernel: each split program stores its partial (max, sum, acc), then
               takes a ticket from a per-KV-head atomic counter; the program that draws the last ticket merges the
               partials of its KV head's G query heads (the exp 22 _attn_merge code, per head) and resets the counter
               to 0 for the next layer / step. 6 -> 5 kernels per layer.
  head_finish  lm_head + per-program argmax + the global argmax / step bookkeeping of _finish in one kernel, with the
               same last-program pattern. 2 -> 1 kernel per token.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.exp_22_decode_speed import fused_kernels as fk
from experiments.exp_22_decode_speed.fused_kernels import (Launch, _bf, _fp8_mul, _native_fp8, _normed, _rms,
                                                           _wload)

from experiments.exp_30_launch.launch_policy import HAVE_GDC, Opts, pdl_supported  # noqa: F401

if HAVE_GDC:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
else:
    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass


@triton.jit
def _enter(PDL: tl.constexpr, EARLY: tl.constexpr):
    if PDL:
        if EARLY:
            gdc_launch_dependents()
            gdc_wait()
        else:
            gdc_wait()
            gdc_launch_dependents()


@triton.jit
def _prefetch_l2(ptrs):
    tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _prefetch_rows(W, rows, K: tl.constexpr, BK: tl.constexpr):
    """L2-prefetch W[rows, 0:BK] (one address per 128-byte line)."""
    LINE: tl.constexpr = 1024 // W.dtype.element_ty.primitive_bitwidth          # elements per 128 bytes
    NL: tl.constexpr = BK // LINE
    cols = tl.arange(0, NL) * LINE
    _prefetch_l2(W + rows[:, None].to(tl.int64) * K + cols[None, :])


# ---------------------------------------------------------------------------------------------------------- qkv_rope
@triton.jit
def _qkv_rope(X, G, W, S, INV, POS, SLOT, QO, KC, VC, skh, skn, svh, svn,
              K: tl.constexpr, EPS: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr,
              ROT_SCALE: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr,
              PDL: tl.constexpr, EARLY: tl.constexpr, PF: tl.constexpr):
    pid = tl.program_id(0)
    per_head: tl.constexpr = (D // 2) // BH
    head = pid // per_head
    i0 = (pid % per_head) * BH
    ii = i0 + tl.arange(0, BH)
    r1 = head * D + ii
    r2 = r1 + D // 2
    if PF:
        _prefetch_rows(W, r1, K, BK)
        _prefetch_rows(W, r2, K, BK)
    _enter(PDL, EARLY)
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
    if head < NQ + NKV:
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
def _partial_body(Q, KC, VC, LEN, PM, PL, PO, skh, skn, svh, svn, SPLIT_LEN, kv, split,
                  SPLITS: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                  SCALE: tl.constexpr):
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
def _merge_value(PM, PL, PO, h, SPLITS: tl.constexpr, SP: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                 CG: tl.constexpr):
    """exp 22 _attn_merge for query head h, FP32 [D]. CG: load the partials through L2 only (.cg), as the in-kernel
    merge reads partials other SMs wrote in the same kernel."""
    kv = h // G
    g = h % G
    sp = tl.arange(0, SP)
    ok = sp < SPLITS
    idx = (kv * SPLITS + sp) * G + g
    ds = tl.arange(0, D)
    if CG:
        m = tl.load(PM + idx, ok, other=-float("inf"), cache_modifier=".cg")
        l = tl.load(PL + idx, ok, other=0, cache_modifier=".cg")
        po = tl.load(PO + idx[:, None] * D + ds[None, :], ok[:, None], other=0, cache_modifier=".cg")
    else:
        m = tl.load(PM + idx, ok, other=-float("inf"))
        l = tl.load(PL + idx, ok, other=0)
        po = tl.load(PO + idx[:, None] * D + ds[None, :], ok[:, None], other=0)
    w = tl.exp2(m - tl.max(m, 0))
    w = tl.where(ok, w, 0)
    return tl.sum(po * w[:, None], 0) / tl.sum(l * w, 0)


@triton.jit
def _merge_head(PM, PL, PO, OUT, h, SPLITS: tl.constexpr, SP: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                CG: tl.constexpr):
    o = _merge_value(PM, PL, PO, h, SPLITS, SP, G, D, CG)
    tl.store(OUT + h * D + tl.arange(0, D), o.to(OUT.dtype.element_ty))


@triton.jit
def _attn_partial(Q, KC, VC, LEN, PM, PL, PO, skh, skn, svh, svn, SPLIT_LEN,
                  SPLITS: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                  SCALE: tl.constexpr, PDL: tl.constexpr, EARLY: tl.constexpr):
    _enter(PDL, EARLY)
    _partial_body(Q, KC, VC, LEN, PM, PL, PO, skh, skn, svh, svn, SPLIT_LEN, tl.program_id(0), tl.program_id(1),
                  SPLITS, G, RP, D, BN, SCALE)


@triton.jit
def _attn_merge(PM, PL, PO, OUT, SPLITS: tl.constexpr, SP: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                PDL: tl.constexpr, EARLY: tl.constexpr):
    _enter(PDL, EARLY)
    _merge_head(PM, PL, PO, OUT, tl.program_id(0), SPLITS, SP, G, D, False)


@triton.jit
def _attn_fused(Q, KC, VC, LEN, PM, PL, PO, CNT, OUT, skh, skn, svh, svn, SPLIT_LEN,
                SPLITS: tl.constexpr, SP: tl.constexpr, G: tl.constexpr, RP: tl.constexpr, D: tl.constexpr,
                BN: tl.constexpr, SCALE: tl.constexpr, PDL: tl.constexpr, EARLY: tl.constexpr, DEFER: tl.constexpr):
    """Split-K attention; the last split program of each KV head to finish merges that head's G query heads.
    DEFER: keep the G merged rows in registers and store them together at the end, so the loads of head g + 1 need
    not wait behind the store of head g (the compiler cannot prove PO and OUT do not alias)."""
    kv = tl.program_id(0)
    _enter(PDL, EARLY)
    _partial_body(Q, KC, VC, LEN, PM, PL, PO, skh, skn, svh, svn, SPLIT_LEN, kv, tl.program_id(1),
                  SPLITS, G, RP, D, BN, SCALE)
    tl.debug_barrier()                                # every thread's partial stores precede the release below
    ticket = tl.atomic_add(CNT + kv, 1, sem="acq_rel", scope="gpu")
    if ticket == SPLITS - 1:
        if DEFER:
            rows = tl.arange(0, RP)
            ds = tl.arange(0, D)
            res = tl.zeros((RP, D), tl.float32)
            for g in tl.static_range(G):
                o = _merge_value(PM, PL, PO, kv * G + g, SPLITS, SP, G, D, True)
                res = tl.where(rows[:, None] == g, o[None, :], res)
            tl.store(OUT + (kv * G + rows)[:, None] * D + ds[None, :], res.to(OUT.dtype.element_ty),
                     rows[:, None] < G)
        else:
            for g in tl.static_range(G):
                _merge_head(PM, PL, PO, OUT, kv * G + g, SPLITS, SP, G, D, True)
        tl.store(CNT + kv, 0)                         # ready for the next layer / step (kernels are serialised)


# ---------------------------------------------------------------------------------------------------------- GEMVs
@triton.jit
def _gemv_residual(X, W, S, H, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   FP8: tl.constexpr, NATIVE: tl.constexpr, PDL: tl.constexpr, EARLY: tl.constexpr,
                   PF: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    if PF:
        _prefetch_rows(W, rows, K, BK)
    _enter(PDL, EARLY)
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
             BK: tl.constexpr, FP8: tl.constexpr, NATIVE: tl.constexpr, PDL: tl.constexpr, EARLY: tl.constexpr,
             PF: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    if PF:
        _prefetch_rows(W, rows, K, BK)
        _prefetch_rows(W, rows + N, K, BK)
    _enter(PDL, EARLY)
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
def _head_body(X, G, W, PV, PI, N, pid, K: tl.constexpr, EPS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
def _finish_body(PV, PI, P, EMB, H, OUT, TOKEN, POS, LEN, STEP, K: tl.constexpr, PB: tl.constexpr,
                 EMBED: tl.constexpr, CG: tl.constexpr):
    ps = tl.arange(0, PB)
    ok = ps < P
    if CG:
        v = tl.load(PV + ps, ok, other=-float("inf"), cache_modifier=".cg")
        idx = tl.load(PI + ps, ok, other=2147483647, cache_modifier=".cg")
    else:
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


@triton.jit
def _head_argmax(X, G, W, PV, PI, N, K: tl.constexpr, EPS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 PDL: tl.constexpr, EARLY: tl.constexpr, PF: tl.constexpr):
    pid = tl.program_id(0)
    if PF:
        _prefetch_rows(W, tl.minimum(pid * BN + tl.arange(0, BN), N - 1), K, BK)
    _enter(PDL, EARLY)
    _head_body(X, G, W, PV, PI, N, pid, K, EPS, BN, BK)


@triton.jit
def _finish(PV, PI, P, EMB, H, OUT, TOKEN, POS, LEN, STEP, K: tl.constexpr, PB: tl.constexpr, EMBED: tl.constexpr,
            PDL: tl.constexpr, EARLY: tl.constexpr):
    _enter(PDL, EARLY)
    _finish_body(PV, PI, P, EMB, H, OUT, TOKEN, POS, LEN, STEP, K, PB, EMBED, False)


@triton.jit
def _head_finish(X, G, W, PV, PI, CNT, EMB, OUT, TOKEN, POS, LEN, STEP, N, P, K: tl.constexpr, EPS: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, PB: tl.constexpr, EMBED: tl.constexpr, PDL: tl.constexpr,
                 EARLY: tl.constexpr, PF: tl.constexpr):
    """lm_head argmax; the last program to finish does the global argmax and the step bookkeeping (exp 22 _finish).

    X (the residual stream) is only overwritten by the last program, after every program has read it (ticket)."""
    pid = tl.program_id(0)
    if PF:
        _prefetch_rows(W, tl.minimum(pid * BN + tl.arange(0, BN), N - 1), K, BK)
    _enter(PDL, EARLY)
    _head_body(X, G, W, PV, PI, N, pid, K, EPS, BN, BK)
    tl.debug_barrier()
    ticket = tl.atomic_add(CNT, 1, sem="acq_rel", scope="gpu")
    if ticket == P - 1:
        _finish_body(PV, PI, P, EMB, X, OUT, TOKEN, POS, LEN, STEP, K, PB, EMBED, True)
        tl.store(CNT, 0)


# -------------------------------------------------------------------------------------------------- launch helpers
def qkv_rope(x, g, w, scale, inv_freq, pos, slot, q_out, kc, vc, *, nq, nkv, d, eps, rot_scale=1.0, fp8=False,
             opts=Opts()):
    c = Launch.qkv
    k = x.numel()
    grid = ((nq + 2 * nkv) * (d // 2) // c["BH"],)
    _qkv_rope[grid](x, g, w, scale if fp8 else w, inv_freq, pos, slot, q_out, kc, vc,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
                    k, eps, nq, nkv, d, rot_scale, c["BH"], c["BK"], fp8, _native_fp8(x.device) if fp8 else False,
                    opts.pdl, opts.early, opts.prefetch, num_warps=c["num_warps"], **opts.kw())


def attention(q, kc, vc, length, pm, pl, po, out, *, splits, split_len, groups, scale, opts=Opts(), cnt=None,
              defer=True):
    """cnt: int32 [Hkv] zeros -> one fused kernel (last-split merge); None -> partial + merge (exp 22)."""
    c = Launch.attn
    hk, _, d = kc.shape
    sp = triton.next_power_of_2(splits)
    if cnt is not None:
        _attn_fused[(hk, splits)](q, kc, vc, length, pm, pl, po, cnt, out, kc.stride(0), kc.stride(1), vc.stride(0),
                                  vc.stride(1), split_len, splits, sp, groups, max(16, groups), d, c["BN"], scale,
                                  opts.pdl, opts.early, defer, num_warps=c["num_warps"], num_stages=c["num_stages"],
                                  **opts.kw())
        return
    _attn_partial[(hk, splits)](q, kc, vc, length, pm, pl, po, kc.stride(0), kc.stride(1), vc.stride(0),
                                vc.stride(1), split_len, splits, groups, max(16, groups), d, c["BN"], scale,
                                opts.pdl, opts.early, num_warps=c["num_warps"], num_stages=c["num_stages"],
                                **opts.kw())
    _attn_merge[(hk * groups,)](pm, pl, po, out, splits, sp, groups, d, opts.pdl, opts.early, num_warps=4,
                                **opts.kw())


def gemv_residual(x, w, scale, h, which="o", fp8=False, opts=Opts()):
    c = getattr(Launch, which)
    n, k = h.numel(), x.numel()
    _gemv_residual[(n // c["BN"],)](x, w, scale if fp8 else w, h, n, k, c["BN"], c["BK"], fp8,
                                    _native_fp8(x.device) if fp8 else False, opts.pdl, opts.early, opts.prefetch,
                                    num_warps=c["num_warps"], **opts.kw())


def gate_up(x, g, w, scale, act, *, eps, fp8=False, opts=Opts()):
    c = Launch.gate_up
    n, k = act.numel(), x.numel()
    _gate_up[(n // c["BN"],)](x, g, w, scale if fp8 else w, act, n, k, eps, c["BN"], c["BK"], fp8,
                              _native_fp8(x.device) if fp8 else False, opts.pdl, opts.early, opts.prefetch,
                              num_warps=c["num_warps"], **opts.kw())


def head_argmax(x, g, w, pv, pi, *, eps, opts=Opts()):
    c = Launch.head
    n, k = w.shape
    _head_argmax[(triton.cdiv(n, c["BN"]),)](x, g, w, pv, pi, n, k, eps, c["BN"], c["BK"], opts.pdl, opts.early,
                                             opts.prefetch, num_warps=c["num_warps"], **opts.kw())


def finish(pv, pi, emb, h, out, token, pos, length, step, embed=True, opts=Opts()):
    p = pv.numel()
    _finish[(1,)](pv, pi, p, emb if embed else h, h, out, token, pos, length, step, h.numel(),
                  triton.next_power_of_2(p), embed, opts.pdl, opts.early, num_warps=8, **opts.kw())


def head_finish(x, g, w, pv, pi, cnt, emb, out, token, pos, length, step, *, eps, embed=True, opts=Opts()):
    """head_argmax + finish in one kernel (cnt: int32 [1] zeros)."""
    c = Launch.head
    n, k = w.shape
    p = pv.numel()
    _head_finish[(p,)](x, g, w, pv, pi, cnt, emb if embed else x, out, token, pos, length, step, n, p, k, eps,
                       c["BN"], c["BK"], triton.next_power_of_2(p), embed, opts.pdl, opts.early, opts.prefetch,
                       num_warps=c["num_warps"], **opts.kw())


__all__ = ["HAVE_GDC", "pdl_supported", "Opts", "qkv_rope", "attention", "gemv_residual", "gate_up", "head_argmax",
           "finish", "head_finish", "fk"]
