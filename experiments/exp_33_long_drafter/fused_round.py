"""Exp 33: fused drafter round. Same interface and semantics as runtime.DraftRuntime (advance / tree / chain, state
Kc / Vc / slot_pos / n / last, static shapes, graph-safe), with each tree level in 11 kernels instead of ~100:

  _xin      embedding gather + input_layernorm + (beam-parent gather of the state) + hidden_norm + concat     1
  qkv       exp 31 fused_linear (FP8 or BF16)                                                                    1
  _attn     RoPE of q / k in-kernel (float64 angles, bf16 rounding as torch), new k / v -> node buffer, ring
            (window keys, slot_pos mask) + ancestors / causal new rows + self, online softmax                  1
  o / post-norm / gate-up-silu / down                                                                          4
  norm + lm_head                                                                                               2
  _topk1    per (row, vocab chunk): max, sum-exp, local top-8                                                  1
  _beam     merge chunks -> log-softmax top-k per beam, candidate scores / tokens / parents into the round's
            candidate list, next beams (top-k of k*k), parent pointers, ancestor table                           1

advance = fc + one layer (causal over the new rows) + one commit kernel (ring write, slot_pos, last, n += valid);
the final ancestor-closed top-`total` selection (+ sort + parent remap) is one kernel (_select).
Numerics follow runtime.py (RMSNorm as exp 25's _rms, RoPE rounded like torch bf16 ops, fp32 softmax); the
attention's P @ V runs on tensor cores in tf32 and sums in a different order, so tokens agree with runtime.py except
at near-ties (tests/test_exp33_fused.py).
"""
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from experiments.exp_33_long_drafter.runtime import DraftRuntime

KMAX, DMAX, RMAX = 8, 16, 16
NCH = 16                      # vocab chunks for the two-stage top-k


@triton.jit
def _xin(TOK, E, S, PAR, X, HID, WIN, WHN, H, eps_in, eps_hn, HAS_PAR: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    ok = i < H
    t = tl.load(TOK + r).to(tl.int64)
    e = tl.load(E + t * H + i, ok, other=0).to(tl.float32)
    if HAS_PAR:
        src = tl.load(PAR + r).to(tl.int64)
    else:
        src = r
    sraw = tl.load(S + src * H + i, ok, other=0)
    if HAS_PAR:
        tl.store(HID + r * H + i, sraw, ok)
    s = sraw.to(tl.float32)
    inv_e = 1.0 / tl.sqrt(tl.sum(e * e, 0) / H + eps_in)
    ye = (e * inv_e).to(tl.bfloat16).to(tl.float32)
    we = tl.load(WIN + i, ok, other=0).to(tl.float32)
    tl.store(X + r * 2 * H + i, (we * ye).to(tl.bfloat16), ok)
    inv_s = 1.0 / tl.sqrt(tl.sum(s * s, 0) / H + eps_hn)
    ys = (s * inv_s).to(tl.bfloat16).to(tl.float32)
    ws = tl.load(WHN + i, ok, other=0).to(tl.float32)
    tl.store(X + r * 2 * H + H + i, (ws * ys).to(tl.bfloat16), ok)


@triton.jit
def _bf(x):
    """fp32 -> nearest-even bf16 value, kept in fp32 (bit ops: the compiler folds a plain fp32 -> bf16 -> fp32
    round trip away)."""
    u = x.to(tl.uint32, bitcast=True)
    u = (u + (((u >> 16) & 1) + 0x7FFF)) & 0xFFFF0000
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _rope_bf16(lo, hi, c, sn):
    """torch bf16: t * cos + cat(-t_hi, t_lo) * sin, every op rounded to bf16 (cos / sin halves are equal)."""
    a_lo = _bf(lo * c)
    b_lo = _bf(-hi * sn)
    a_hi = _bf(hi * c)
    b_hi = _bf(lo * sn)
    return (a_lo + b_lo).to(tl.bfloat16), (a_hi + b_hi).to(tl.bfloat16)


@triton.jit
def _q_rows(QKV, sq, INV, n, R, s_lvl, h, NH: tl.constexpr, HD: tl.constexpr, G: tl.constexpr, M: tl.constexpr,
            CAUSAL: tl.constexpr):
    """Query vectors m = row * G + g of KV head h, RoPE'd at their positions -> (q_lo, q_hi bf16 [M, HD / 2], cos,
    sin [M, HD / 2] fp32 (bf16 values), pos [M], row [M], valid rows [M])."""
    HALF: tl.constexpr = HD // 2
    m = tl.arange(0, M)
    row = m // G
    qh = h * G + m % G
    rok = row < R
    d = tl.arange(0, HALF)
    inv = tl.load(INV + d)                                               # float64 inverse frequencies
    if CAUSAL:
        pos = n + row
    else:
        pos = n + s_lvl + row * 0
    ang = pos.to(tl.float64)[:, None] * inv[None, :]
    c = tl.cos(ang).to(tl.float32).to(tl.bfloat16).to(tl.float32)        # torch: double -> float -> bf16
    sn = tl.sin(ang).to(tl.float32).to(tl.bfloat16).to(tl.float32)
    qp = QKV + row[:, None].to(tl.int64) * sq + qh[:, None] * HD + d[None, :]
    q_lo, q_hi = _rope_bf16(tl.load(qp, rok[:, None], other=0).to(tl.float32),
                            tl.load(qp + HALF, rok[:, None], other=0).to(tl.float32), c, sn)
    return q_lo, q_hi, c, sn, pos, row, rok


@triton.jit
def _attn_ring(QKV, sq, INV, NPTR, KC, VC, SP, PM, PLS, PACC, R, s_lvl, W, scale, SPLIT,
               NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, G: tl.constexpr, RP: tl.constexpr,
               CAUSAL: tl.constexpr, BN: tl.constexpr):
    """Program (h, j): ring slots [j * SPLIT, (j + 1) * SPLIT) of KV head h for all query vectors -> partial
    (max, sum, acc). CAUSAL (advance): row i at position n + i sees ring positions (n + i - W, n); otherwise (tree
    level s) every row sees [n - W, n)."""
    HALF: tl.constexpr = HD // 2
    M: tl.constexpr = RP * G
    h = tl.program_id(0)
    sj = tl.program_id(1)
    NS = tl.num_programs(1)
    n = tl.load(NPTR)
    q_lo, q_hi, c, sn, pos, row, rok = _q_rows(QKV, sq, INV, n, R, s_lvl, h, NH, HD, G, M, CAUSAL)
    m = tl.arange(0, M)
    d = tl.arange(0, HALF)
    m_i = tl.full((M,), float("-inf"), tl.float32)
    l_i = tl.zeros((M,), tl.float32)
    acc_lo = tl.zeros((M, HALF), tl.float32)
    acc_hi = tl.zeros((M, HALF), tl.float32)
    j = tl.arange(0, BN)
    for st in range(sj * SPLIT, sj * SPLIT + SPLIT, BN):
        sp = tl.load(SP + st + j)
        if CAUSAL:
            vis = (sp[None, :] >= 0) & (sp[None, :] > pos[:, None] - W) & (sp[None, :] < n)
        else:
            vis = (sp[None, :] >= 0) & (sp[None, :] >= n - W) & (sp[None, :] < n) & (m[:, None] >= 0)
        kt = KC + (st + j)[None, :].to(tl.int64) * (NKV * HD) + h * HD + d[:, None]          # [HALF, BN]
        s = tl.dot(q_lo, tl.load(kt)) + tl.dot(q_hi, tl.load(kt + HALF))
        s = tl.where(vis, s * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        vt = VC + (st + j)[:, None].to(tl.int64) * (NKV * HD) + h * HD + d[None, :]          # [BN, HALF]
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p, tl.load(vt).to(tl.float32))
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p, tl.load(vt + HALF).to(tl.float32))
        m_i = m_new
    base = (h * NS + sj) * M
    tl.store(PM + base + m, m_i)
    tl.store(PLS + base + m, l_i)
    ap = PACC + (base + m)[:, None].to(tl.int64) * HD + d[None, :]
    tl.store(ap, acc_lo)
    tl.store(ap + HALF, acc_hi)


@triton.jit
def _attn_fin(QKV, sq, INV, NPTR, NK, NV, ANC, PM, PLS, PACC, O, R, s_lvl, base_node, n_anc, scale, NS,
              NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, G: tl.constexpr, RP: tl.constexpr,
              DP: tl.constexpr, CAUSAL: tl.constexpr):
    """Program h: this call's rows' rotated k / v of head h -> node buffer; merge the ring partials; then the extra
    keys: CAUSAL - new rows 0..i; tree - the row's n_anc ancestors (ANC [RP, DP] node ids) + itself; -> O."""
    HALF: tl.constexpr = HD // 2
    M: tl.constexpr = RP * G
    h = tl.program_id(0)
    n = tl.load(NPTR)
    q_lo, q_hi, c, sn, pos, row, rok = _q_rows(QKV, sq, INV, n, R, s_lvl, h, NH, HD, G, M, CAUSAL)
    m = tl.arange(0, M)
    qh = h * G + m % G
    d = tl.arange(0, HALF)
    wok = rok & ((m % G) == 0)
    kp = QKV + row[:, None].to(tl.int64) * sq + (NH + h) * HD + d[None, :]
    k_lo, k_hi = _rope_bf16(tl.load(kp, wok[:, None], other=0).to(tl.float32),
                            tl.load(kp + HALF, wok[:, None], other=0).to(tl.float32), c, sn)
    vp = QKV + row[:, None].to(tl.int64) * sq + (NH + NKV + h) * HD + d[None, :]
    node = (base_node + row).to(tl.int64)
    npt = node[:, None] * (NKV * HD) + h * HD + d[None, :]
    tl.store(NK + npt, k_lo, wok[:, None])
    tl.store(NK + npt + HALF, k_hi, wok[:, None])
    tl.store(NV + npt, tl.load(vp, wok[:, None], other=0), wok[:, None])
    tl.store(NV + npt + HALF, tl.load(vp + HALF, wok[:, None], other=0), wok[:, None])
    # merge the ring partials
    m_i = tl.full((M,), float("-inf"), tl.float32)
    for sj in range(0, NS):
        m_i = tl.maximum(m_i, tl.load(PM + (h * NS + sj) * M + m))
    m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
    l_i = tl.zeros((M,), tl.float32)
    acc_lo = tl.zeros((M, HALF), tl.float32)
    acc_hi = tl.zeros((M, HALF), tl.float32)
    for sj in range(0, NS):
        base = (h * NS + sj) * M
        w = tl.exp(tl.load(PM + base + m) - m_safe)
        l_i += w * tl.load(PLS + base + m)
        ap = PACC + (base + m)[:, None].to(tl.int64) * HD + d[None, :]
        acc_lo += w[:, None] * tl.load(ap)
        acc_hi += w[:, None] * tl.load(ap + HALF)
    tl.debug_barrier()                                                    # node writes above are visible below
    qf_lo = q_lo.to(tl.float32)
    qf_hi = q_hi.to(tl.float32)
    if CAUSAL:
        n_extra = RP
    else:
        n_extra = n_anc + 1
    for e in range(0, n_extra):
        if CAUSAL:
            nid = base_node + e + row * 0
            ok = rok & (e <= row) & (e < R)
        else:
            if e < n_anc:
                nid = tl.load(ANC + row * DP + e, rok, other=0)
            else:
                nid = base_node + row
            ok = rok
        ep = nid[:, None].to(tl.int64) * (NKV * HD) + h * HD + d[None, :]
        ke_lo = tl.load(NK + ep, ok[:, None], other=0).to(tl.float32)
        ke_hi = tl.load(NK + ep + HALF, ok[:, None], other=0).to(tl.float32)
        se = (tl.sum(qf_lo * ke_lo, 1) + tl.sum(qf_hi * ke_hi, 1)) * scale
        se = tl.where(ok, se, float("-inf"))
        m_new = tl.maximum(m_i, se)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(se - m_safe)
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + p
        acc_lo = acc_lo * alpha[:, None] + p[:, None] * tl.load(NV + ep, ok[:, None], other=0).to(tl.float32)
        acc_hi = acc_hi * alpha[:, None] + p[:, None] * tl.load(NV + ep + HALF, ok[:, None], other=0).to(tl.float32)
        m_i = m_new
    l_i = tl.where(l_i > 0, l_i, 1.0)
    op = O + row[:, None].to(tl.int64) * (NH * HD) + qh[:, None] * HD + d[None, :]
    tl.store(op, (acc_lo / l_i[:, None]).to(tl.bfloat16), rok[:, None])
    tl.store(op + HALF, (acc_hi / l_i[:, None]).to(tl.bfloat16), rok[:, None])


@triton.jit
def _commit(NPTR, VALID, NK, NV, KC, VC, SP, HROWS, LAST, R, W, H, NKVHD: tl.constexpr, RP: tl.constexpr,
            HB: tl.constexpr):
    """advance epilogue (one program): rows j < valid -> ring slot (n + j) % W, slot_pos; last = h[valid - 1];
    n += valid."""
    n = tl.load(NPTR)
    valid = tl.load(VALID)
    j = tl.arange(0, RP)
    c = tl.arange(0, NKVHD)
    ok = (j < R) & (j < valid)
    pos = n + j
    slot = (pos % W).to(tl.int64)
    src = j[:, None].to(tl.int64) * NKVHD + c[None, :]
    dst = slot[:, None] * NKVHD + c[None, :]
    tl.store(KC + dst, tl.load(NK + src, ok[:, None], other=0), ok[:, None])
    tl.store(VC + dst, tl.load(NV + src, ok[:, None], other=0), ok[:, None])
    tl.store(SP + slot, pos, ok)
    i = tl.arange(0, HB)
    tl.store(LAST + i, tl.load(HROWS + (valid - 1).to(tl.int64) * H + i, i < H), i < H)
    tl.debug_barrier()
    tl.store(NPTR, n + valid)


@triton.jit
def _topk1(LG, V, CH, PV, PI, PM, PL, NCH: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cidx = tl.program_id(1)
    i = tl.arange(0, BLOCK)
    col = cidx * CH + i
    ok = (i < CH) & (col < V)
    x = tl.load(LG + r.to(tl.int64) * V + col, ok, other=float("-inf")).to(tl.float32)
    mx = tl.max(x, 0)
    tl.store(PM + r * NCH + cidx, mx)
    tl.store(PL + r * NCH + cidx, tl.sum(tl.where(ok, tl.exp(x - mx), 0.0), 0))
    base = (r * NCH + cidx) * K
    for kk in range(K):
        v = tl.max(x, 0)
        a = tl.minimum(tl.min(tl.where(x == v, i, BLOCK), 0), CH - 1)     # NaN rows: stay in range
        tl.store(PV + base + kk, v)
        tl.store(PI + base + kk, cidx * CH + a)
        x = tl.where(i == a, float("-inf"), x)


@triton.jit
def _beam(PV, PI, PM, PL, D2T, SC, BID, TOK, PAR, ANC, CS, CT, CP, CL, k, s_lvl, do_sel, node0,
          ROOT: tl.constexpr, NCH: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, DP: tl.constexpr):
    """One program. Merge the vocab chunks of each beam row into log-softmax top-k (cv, ci), then
    ROOT: candidates 0..k-1 = the root's children (parent -1, depth 1); beams = them.
    level s: candidates k + s k^2 + b k + j = beam b's child j (score sc_b + min(cv, 0), parent cand BID_b, depth
    s + 2); if do_sel, the next beams = top-k of those k^2 (scores, tokens, parent beam PAR, candidate ids BID) and
    ANC[b] = ANC[PAR_b][:s] + [node0 + PAR_b] (node ids of the ancestors of the next level's rows)."""
    NC: tl.constexpr = NCH * K
    b = tl.arange(0, KP)
    jj = tl.arange(0, NC)
    jk = tl.arange(0, K)
    if ROOT:
        rows_ok = b < 1
    else:
        rows_ok = b < k
    ch = tl.arange(0, NCH)
    pm = tl.load(PM + b[:, None] * NCH + ch[None, :], rows_ok[:, None], other=float("-inf"))
    pl = tl.load(PL + b[:, None] * NCH + ch[None, :], rows_ok[:, None], other=0.0)
    mrow = tl.max(pm, 1)
    msafe = tl.where(rows_ok, mrow, 0.0)
    lrow = tl.sum(pl * tl.exp(pm - msafe[:, None]), 1)
    lse = tl.log(tl.where(rows_ok, lrow, 1.0))
    vals = tl.load(PV + b[:, None] * NC + jj[None, :], rows_ok[:, None], other=float("-inf"))
    idxs = tl.load(PI + b[:, None] * NC + jj[None, :], rows_ok[:, None], other=0)
    cv = tl.zeros((KP, K), tl.float32)
    ci = tl.zeros((KP, K), tl.int32)
    for t in range(K):
        v = tl.max(vals, 1)
        a = tl.min(tl.where(vals == v[:, None], jj[None, :], NC), 1)
        hit = jj[None, :] == a[:, None]
        sel_i = tl.sum(tl.where(hit, idxs, 0), 1)
        cv = tl.where(jk[None, :] == t, ((v - msafe) - lse)[:, None], cv)
        ci = tl.where(jk[None, :] == t, sel_i[:, None], ci)
        vals = tl.where(hit, float("-inf"), vals)
    ct = ci + tl.load(D2T + ci, mask=ci >= 0, other=0).to(tl.int32)
    if ROOT:
        ok0 = (b[:, None] == 0) & (jk[None, :] < k)
        sc0 = tl.minimum(cv, 0.0)
        # row 0 holds the root's children; store them as candidates 0..k-1 and as the beams
        tl.store(CS + jk[None, :] + b[:, None] * 0, sc0, ok0)
        tl.store(CT + jk[None, :] + b[:, None] * 0, ct.to(tl.int64), ok0)
        tl.store(CP + jk[None, :] + b[:, None] * 0, tl.full((KP, K), -1, tl.int64), ok0)
        tl.store(CL + jk[None, :] + b[:, None] * 0, tl.full((KP, K), 1.0, tl.float32), ok0)
        tl.store(SC + jk[None, :] + b[:, None] * 0, sc0, ok0)
        tl.store(TOK + jk[None, :] + b[:, None] * 0, ct.to(tl.int64), ok0)
        tl.store(BID + jk[None, :] + b[:, None] * 0, jk[None, :].to(tl.int64) + b[:, None] * 0, ok0)
        tl.store(PAR + jk[None, :] + b[:, None] * 0, tl.zeros((KP, K), tl.int64), ok0)
    else:
        okc = (b[:, None] < k) & (jk[None, :] < k)
        sc = tl.load(SC + b, b < k, other=0.0)
        bid = tl.load(BID + b, b < k, other=0)
        cs = sc[:, None] + tl.minimum(cv, 0.0)
        off = k + s_lvl * k * k
        f = b[:, None] * k + jk[None, :]
        tl.store(CS + off + f, cs, okc)
        tl.store(CT + off + f, ct.to(tl.int64), okc)
        tl.store(CP + off + f, bid[:, None] + jk[None, :] * 0, okc)
        tl.store(CL + off + f, tl.full((KP, K), 1.0, tl.float32) * (s_lvl + 2), okc)
        if do_sel != 0:
            x = tl.where(okc, cs, float("-inf"))
            BIG: tl.constexpr = KP * K
            fl = b[:, None] * K + jk[None, :]                              # dense flat id for tie-breaks
            nsc = tl.zeros((KP,), tl.float32)
            ntk = tl.zeros((KP,), tl.int64)
            npar = tl.zeros((KP,), tl.int64)
            nbid = tl.zeros((KP,), tl.int64)
            for t in range(K):
                v = tl.max(tl.max(x, 1), 0)
                a = tl.min(tl.min(tl.where(x == v, fl, BIG), 1), 0)
                hit = fl == a
                pb = a // K
                pj = a % K
                tk = tl.sum(tl.sum(tl.where(hit, ct, 0), 1), 0)
                use = (b == t) & (t < k)
                nsc = tl.where(use, v, nsc)
                ntk = tl.where(use, tk.to(tl.int64), ntk)
                npar = tl.where(use, pb.to(tl.int64), npar)
                nbid = tl.where(use, (off + pb * k + pj).to(tl.int64), nbid)
                x = tl.where(hit, float("-inf"), x)
            dd = tl.arange(0, DP)
            anc_old = tl.load(ANC + npar[:, None] * DP + dd[None, :], (b[:, None] < k) & (dd[None, :] < s_lvl),
                              other=0)
            anc_new = tl.where(dd[None, :] == s_lvl, node0 + npar[:, None].to(tl.int32), anc_old.to(tl.int32))
            tl.debug_barrier()
            okb = b < k
            tl.store(SC + b, nsc, okb)
            tl.store(TOK + b, ntk, okb)
            tl.store(PAR + b, npar, okb)
            tl.store(BID + b, nbid, okb)
            tl.store(ANC + b[:, None] * DP + dd[None, :], anc_new, (b[:, None] < k) & (dd[None, :] <= s_lvl))


@triton.jit
def _select(CS, CT, CP, CL, Nc, total, OT, OP, OD, SC, FLAG, k, log_tau, NCP: tl.constexpr, TP: tl.constexpr,
            KP: tl.constexpr, CHECK: tl.constexpr):
    """The `total` best of the Nc candidates by score - 1e-6 depth (ancestor-closed: a child never outranks its
    parent), sorted by candidate id, parents remapped to 1-based positions (0 = root). CHECK: also the adaptive-depth
    stop flag FLAG[0] = 1 iff no next-level beam (SC[:k]) beats the total-th selected key (branch and bound: no
    descendant can enter the selection) or the best beam's cumulative log-prob is below log_tau."""
    i = tl.arange(0, NCP)
    ok = i < Nc
    key = tl.where(ok, tl.load(CS + i, ok, other=0.0) - 1e-6 * tl.load(CL + i, ok, other=0.0), float("-inf"))
    t = tl.arange(0, TP)
    sel = tl.full((TP,), NCP, tl.int32)
    s_t = tl.max(tl.full((NCP,), float("-inf"), tl.float32), 0)
    for r in range(TP):
        if r < total:
            v = tl.max(key, 0)
            a = tl.min(tl.where(key == v, i, NCP), 0)
            sel = tl.where(t == r, a, sel)
            key = tl.where(i == a, float("-inf"), key)
            s_t = v
    if CHECK:
        b = tl.arange(0, KP)
        f = tl.load(SC + b, b < k, other=float("-inf"))
        n_act = tl.sum((f > s_t).to(tl.int32), 0)
        stop = (n_act == 0) | (tl.max(f, 0) < log_tau)
        tl.store(FLAG, stop.to(tl.int32))
    sel = tl.sort(sel, 0)
    tok_ok = t < total
    tok = tl.load(CT + sel, tok_ok, other=0)
    pc = tl.load(CP + sel, tok_ok, other=-1)
    dep = tl.load(CL + sel, tok_ok, other=0.0)
    eq = (sel[None, :].to(tl.int64) == pc[:, None]) & tok_ok[None, :]
    par = tl.sum(tl.where(eq, t[None, :] + 1, 0), 1)
    tl.store(OT + t, tok, tok_ok)
    tl.store(OP + t, par.to(tl.int64), tok_ok)
    tl.store(OD + t, dep.to(tl.int64), tok_ok)


class FusedDraftRuntime(DraftRuntime):
    """runtime.DraftRuntime with the fused kernels above (same constructor, state and interface)."""

    def __init__(self, m, window, fp8=False, max_rows=16):
        super().__init__(m, window, fp8=fp8, max_rows=max_rows)
        if window % 128 and window != 64:
            raise ValueError("fused runtime: window must be a multiple of 128 (or 64)")
        dev, nkv, hd, H = self.dev, m.nkv, m.hd, m.cfg.hidden_size
        self.H = H
        self.G = m.nh // m.nkv
        # exactly drafter.rope_cos_sin's inverse frequencies (same device math)
        self.inv = 1.0 / (m.cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float64, device=dev) / hd))
        self.ns = max(1, window // 128)                     # ring split: 128 slots per program
        mmax = max(RMAX, triton.cdiv(16, self.G)) * self.G
        self.pm_a = torch.zeros(nkv, self.ns, mmax, dtype=torch.float32, device=dev)
        self.pl_a = torch.zeros_like(self.pm_a)
        self.pacc = torch.zeros(nkv, self.ns, mmax, hd, dtype=torch.float32, device=dev)
        self.nodes = RMAX + KMAX * DMAX
        self.NK = torch.zeros(self.nodes, nkv, hd, dtype=torch.bfloat16, device=dev)
        self.NV = torch.zeros_like(self.NK)
        self.anc = torch.zeros(KMAX, DMAX, dtype=torch.int32, device=dev)
        self.sc = torch.zeros(KMAX, dtype=torch.float32, device=dev)
        self.bid = torch.zeros(KMAX, dtype=torch.long, device=dev)
        self.tok = torch.zeros(KMAX, dtype=torch.long, device=dev)
        self.par = torch.zeros(KMAX, dtype=torch.long, device=dev)
        nc = KMAX + (DMAX - 1) * KMAX * KMAX
        self.cs = torch.zeros(nc, dtype=torch.float32, device=dev)
        self.ct = torch.zeros(nc, dtype=torch.long, device=dev)
        self.cp = torch.zeros(nc, dtype=torch.long, device=dev)
        self.cl = torch.zeros(nc, dtype=torch.float32, device=dev)
        V = m.cfg.draft_vocab_size
        self.V, self.CH = V, triton.cdiv(V, NCH)
        self.pv = torch.zeros(KMAX, NCH, KMAX, dtype=torch.float32, device=dev)
        self.pi = torch.zeros(KMAX, NCH, KMAX, dtype=torch.int32, device=dev)
        self.pm = torch.zeros(KMAX, NCH, dtype=torch.float32, device=dev)
        self.pl = torch.zeros(KMAX, NCH, dtype=torch.float32, device=dev)
        self.hid = torch.zeros(KMAX, H, dtype=torch.bfloat16, device=dev)
        self.ot = torch.zeros(16, dtype=torch.long, device=dev)
        self.op = torch.zeros(16, dtype=torch.long, device=dev)
        self.od = torch.zeros(16, dtype=torch.long, device=dev)
        ml = m.midlayer
        self.w_in, self.w_hn = ml.input_layernorm.weight.detach().contiguous(), ml.hidden_norm.weight.detach().contiguous()
        self.eps_in, self.eps_hn = float(ml.input_layernorm.eps), float(ml.hidden_norm.eps)
        self.E = m._embed.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
        self.d2t = m.d2t.contiguous()

    # ------------------------------------------------------------------------------------------------ pieces
    def _x(self, tok, state, par, r):
        x = torch.empty(r, 2 * self.H, dtype=torch.bfloat16, device=self.dev)
        _xin[(r,)](tok, self.E, state, par if par is not None else tok, x, self.hid, self.w_in, self.w_hn, self.H,
                   self.eps_in, self.eps_hn, par is not None, triton.next_power_of_2(self.H), num_warps=8)
        return x

    def _layer(self, x, res, r, causal, s_lvl=0, base_node=0, n_anc=0):
        m = self.m
        qkv = self.lin(x, "qkv")
        o = torch.empty(r, m.nh * m.hd, dtype=torch.bfloat16, device=self.dev)
        rp = max(triton.next_power_of_2(r), triton.cdiv(16, self.G))
        _attn_ring[(m.nkv, self.ns)](qkv, qkv.stride(0), self.inv, self.n, self.Kc, self.Vc, self.slot_pos, self.pm_a,
                                     self.pl_a, self.pacc, r, s_lvl, self.W, m.scale, self.W // self.ns, m.nh, m.nkv,
                                     m.hd, self.G, rp, causal, 64, num_warps=4)
        _attn_fin[(m.nkv,)](qkv, qkv.stride(0), self.inv, self.n, self.NK, self.NV, self.anc, self.pm_a, self.pl_a,
                            self.pacc, o, r, s_lvl, base_node, n_anc, m.scale, self.ns, m.nh, m.nkv, m.hd, self.G, rp,
                            DMAX, causal, num_warps=4)
        h = self.lin(o, "o", res=res)
        xm = self.rms(m.midlayer.post_attention_layernorm, h)
        if self.fp8:
            (wg, sg), (wu, su) = self.w["g"], self.w["u"]
            mid = self.gu_fp8(xm, wg, sg, wu, su)
        else:
            mid = F.silu(self.lin(xm, "g")) * self.lin(xm, "u")
        return self.lin(mid, "d", res=h)

    def _topk(self, lg, r):
        _topk1[(r, NCH)](lg, self.V, self.CH, self.pv, self.pi, self.pm, self.pl, NCH, KMAX,
                         triton.next_power_of_2(self.CH), num_warps=4)

    # ------------------------------------------------------------------------------------------------ interface
    def advance(self, taps, ids_next, valid):
        r = ids_next.shape[0]
        state = self.lin(taps.reshape(r, -1).to(torch.bfloat16), "fc")
        x = self._x(ids_next, state, None, r)
        h = self._layer(x, state, r, True, base_node=0)
        nkvhd = self.m.nkv * self.m.hd
        _commit[(1,)](self.n, valid, self.NK, self.NV, self.Kc, self.Vc, self.slot_pos, h, self.last, r, self.W,
                      self.H, nkvhd, triton.next_power_of_2(r), triton.next_power_of_2(self.H), num_warps=8)

    def tree(self, k, depth, total):
        if not (1 <= k <= KMAX and 1 <= depth <= DMAX and total <= 16):
            raise ValueError("fused tree: k <= 8, depth <= 16, total <= 16")
        self.root_step(self.logits(self.last), k)
        src = self.last
        for s in range(depth - 1):
            x = self._x(self.tok, src, self.par, k)                     # also hid = src[par] (dense)
            node0 = RMAX + s * KMAX
            hn = self._layer(x, self.hid[:k], k, False, s_lvl=s, base_node=node0, n_anc=s)
            self.level_step(self.logits(hn), k, s, depth)
            src = hn
        return self.select(k, depth, total)

    # tree bookkeeping (also driven directly by tests/test_exp33_fused.py)
    def root_step(self, lg, k):
        """lg [1, V] root logits -> candidates 0..k-1 and the first beams."""
        self._topk(lg, 1)
        _beam[(1,)](self.pv, self.pi, self.pm, self.pl, self.d2t, self.sc, self.bid, self.tok, self.par, self.anc,
                    self.cs, self.ct, self.cp, self.cl, k, 0, 1, 0, True, NCH, KMAX, KMAX, DMAX, num_warps=4)

    def level_step(self, lg, k, s, depth):
        """lg [k, V] logits of expansion s's beams -> their k^2 candidates and (unless last) the next beams."""
        self._topk(lg, k)
        _beam[(1,)](self.pv, self.pi, self.pm, self.pl, self.d2t, self.sc, self.bid, self.tok, self.par, self.anc,
                    self.cs, self.ct, self.cp, self.cl, k, s, int(s < depth - 2), RMAX + s * KMAX, False, NCH, KMAX,
                    KMAX, DMAX, num_warps=4)

    def select(self, k, depth, total, flag=None, log_tau=float("-inf")):
        """Top-`total` candidates of depths 1..depth -> ot / op / od. flag [1] int32: also write the adaptive stop
        flag (_select CHECK) for a tree that stopped at this depth; its next beams must be in sc."""
        nc = k + (depth - 1) * k * k
        _select[(1,)](self.cs, self.ct, self.cp, self.cl, nc, total, self.ot, self.op, self.od, self.sc,
                      self.ot if flag is None else flag, k, log_tau, triton.next_power_of_2(max(nc, 16)), 16, KMAX,
                      flag is not None, num_warps=4)
        return self.ot[:total], self.op[:total], self.od[:total]

    def chain(self, gamma):
        return self.tree(1, gamma, gamma)[0]


class AdaptiveTree:
    """Adaptive-depth tree rounds on a FusedDraftRuntime (dyn_tree.py's `beam_k{k}_maxp{tau}_D{d_max}_T{total}`,
    drafter.tree_accept(stop=(tau, d_min)) in the simulator): beams of width k expand level by level; after candidate
    level d in [d_min, d_max) the tree stops when no next beam beats the total-th ranked candidate (exact branch and
    bound) or the best next beam's cumulative probability is below tau. The `total` drafted nodes are the best
    candidates of depths 1..d. Lossless either way: the drafter only chooses what to verify.

    CUDA graphs: head = root + levels up to depth d_min; one graph per further level. Every graph ending at a depth
    < d_max ends with _select(CHECK): it writes that depth's tree to ot / op / od and the stop flag, so stopping
    costs no extra launch; the host reads the flag (one sync) between graphs. Level inputs go through the static
    buffer `hs` (graphs share one memory pool). draft() -> (ot, op, od) views [total]; `depths` logs each round's
    depth."""

    def __init__(self, rt, k, d_max, total, tau, d_min=2, graph=True, force_depth=None):
        if not isinstance(rt, FusedDraftRuntime):
            raise TypeError("AdaptiveTree needs a FusedDraftRuntime")
        if not (1 <= k <= KMAX and 1 <= d_min <= d_max <= DMAX and 1 <= total <= 15):
            raise ValueError("adaptive tree: k <= 8, 1 <= d_min <= d_max <= 16, total <= 15")
        if k + (d_min - 1) * k * k < total:
            raise ValueError("adaptive tree: fewer than `total` candidates at depth d_min")
        self.rt, self.k, self.d_max, self.total, self.tau, self.d_min = rt, k, d_max, total, tau, d_min
        self.log_tau = math.log(tau) if tau > 0 else float("-inf")
        self.graph, self.force = graph, force_depth
        self.flag = torch.zeros(1, dtype=torch.int32, device=rt.dev)
        self.hs = torch.zeros(KMAX, rt.H, dtype=torch.bfloat16, device=rt.dev)
        self.g = None
        self.depths = []

    def _level(self, s, src):
        rt, k = self.rt, self.k
        x = rt._x(rt.tok, src, rt.par, k)
        hn = rt._layer(x, rt.hid[:k], k, False, s_lvl=s, base_node=RMAX + s * KMAX, n_anc=s)
        rt.level_step(rt.logits(hn), k, s, self.d_max)
        return hn

    def _end(self, d, hn):
        """After candidate level d: tree + stop flag (d < d_max) or the final tree (d == d_max)."""
        rt = self.rt
        if d < self.d_max:
            if hn is not None:
                self.hs[:self.k].copy_(hn)
            rt.select(self.k, d, self.total, flag=self.flag, log_tau=self.log_tau)
        else:
            rt.select(self.k, d, self.total)

    def _head(self):
        rt = self.rt
        rt.root_step(rt.logits(rt.last), self.k)
        src, hn = rt.last, None
        for s in range(self.d_min - 1):
            hn = self._level(s, src)
            src = hn
        self._end(self.d_min, hn)

    def _step(self, d):
        """Candidate level d (> d_min) from the beams of level d - 1."""
        s = d - 2
        src = self.rt.last if s == 0 else self.hs[:self.k]
        hn = self._level(s, src)
        self._end(d, hn)

    def _fns(self):
        return [self._head] + [(lambda d=d: self._step(d)) for d in range(self.d_min + 1, self.d_max + 1)]

    @torch.inference_mode()
    def capture(self):
        fns = self._fns()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for f in fns:
                    f()
        torch.cuda.current_stream().wait_stream(s)
        pool = torch.cuda.graph_pool_handle()
        self.g = []
        for f in fns:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                f()
            self.g.append(g)

    @torch.inference_mode()
    def draft(self):
        if self.graph and self.g is None:
            self.capture()
        run = (lambda i: self.g[i].replay()) if self.graph else (lambda i: self._fns()[i]())
        run(0)
        d = self.d_min
        while d < self.d_max:
            stop = bool(self.flag.item())
            if (stop if self.force is None else d >= self.force):
                break
            run(d - self.d_min + 1)
            d += 1
        self.depths.append(d)
        rt = self.rt
        return rt.ot[:self.total], rt.op[:self.total], rt.od[:self.total]


class AdaptiveExt:
    """exp 31 external-drafter adapter for AdaptiveTree (no change to exp 31): attach this with
    FastSpecDecoder.attach_drafter and run generate_adaptive. Its tree() launches nothing and returns the static
    buffers that AdaptiveTree.draft() fills right before each round graph replays (so exp 31's round graph = verify +
    accept + K/V compaction + drafter advance); everything else (advance, n, Kc, ...) is the runtime's."""

    def __init__(self, ad):
        self.ad = ad

    def tree(self, k, depth, total):
        rt = self.ad.rt
        return rt.ot[:total], rt.op[:total], rt.od[:total]

    def __getattr__(self, name):
        return getattr(self.ad.rt, name)


def generate_adaptive(dec, ad, max_tokens, eos=(), n_lookup=0, graph=True):
    """FastSpecDecoder.generate(ext=(k, d_max, total[, n_lookup])) with adaptive-depth drafting: each round is
    AdaptiveTree.draft() (per-level graphs + host stop checks) then exp 31's round graph. The decoder must have an
    AdaptiveExt(ad) attached. Same return as generate; info["depths"] = the drafted depth of every round."""
    if not isinstance(getattr(dec, "_rt", None), AdaptiveExt) or dec._rt.ad is not ad:
        raise ValueError("attach_drafter(AdaptiveExt(ad), taps) first")
    orig = dec.run

    def run(n, key, graph=True):
        for _ in range(n):
            ad.draft()
            orig(1, key, graph)
    n0 = len(ad.depths)
    dec.run = run
    try:
        toks, info = dec.generate(max_tokens, eos, ext=(ad.k, ad.d_max, ad.total, n_lookup), graph=graph)
    finally:
        del dec.run
    info["depths"] = ad.depths[n0:]
    return toks, info
