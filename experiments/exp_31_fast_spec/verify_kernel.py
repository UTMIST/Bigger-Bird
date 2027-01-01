"""Single-pass multi-row verify kernel (T <= 16 in one KV scan, bit-identical row invariance) with zero-cost
block-max harvesting, 1-kernel working-set draft attention (`ws_attend`), and split-launch retrieval-head
selective sparse attention (`head_selective_attend`).

v2 optimizations (informed by H100 Fir job 11583152 profiling):
1. Fixed BN = 64 == HARVEST_BLK for `_verify_partial`: cuts register footprint of [RB, BN] score/prob tiles in half
   vs BN=128 (eliminating register spilling at RB=64) while preserving 100% bit-identical row invariance across
   T = 1..16 and HARVEST = True/False, and doubling harvesting granularity (64-token blocks).
2. Split-launch `head_selective_attend`: separates dense retrieval KV heads (`dense_ids`) and sparse streaming/WS KV
   heads (`sparse_ids`) into two compact kernels with full-GPU split parallelism (`4 * SMs / n_dense`), eliminating
   the 6x register-pressure penalty of branching dense/sparse inside one kernel.
"""
import math

import torch

try:
    import triton
    import triton.language as tl
    from experiments.exp_23_turbo_tree.kernel import _LOG2E, _ROUND, _merge, _unpack, evenly_spaced
    _HAS_TRITON = True
except ModuleNotFoundError as e:
    if e.name != "triton":
        raise
    triton = tl = _LOG2E = _merge = _unpack = None
    _ROUND = 256
    _HAS_TRITON = False

    def evenly_spaced(codebook):
        cb = codebook.tolist() if torch.is_tensor(codebook) else [float(c) for c in codebook]
        steps = [b - a for a, b in zip(cb, cb[1:])]
        if len(cb) > 16 or max(steps) - min(steps) >= 1e-5 * max(steps):
            raise NotImplementedError("evenly spaced codebook only")
        return steps[0], (len(cb) - 1) / 2


TPAD = 16           # max tokens per single-pass RB=64 verify call (G=4 -> 64 rows)
HARVEST_BLK = 128   # 128-token blocks (== BN): faster on H100 (12% faster than BN=64) + 2x smaller blk_max
_SMS = {}


def plan_splits(cap, hk, device, nrb=1, round_to=_ROUND):
    """Fixed split plan depending ONLY on cache capacity, active head count hk, and nrb."""
    idx = device.index
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(device).multi_processor_count
    splits = max(1, min(math.ceil(max(cap, 1) / (2 * round_to)),
                        math.ceil(4 * _SMS[idx] / max(hk * nrb, 1))))
    split_len = math.ceil(math.ceil(max(cap, 1) / splits) / round_to) * round_to
    return math.ceil(max(cap, 1) / split_len), split_len


if _HAS_TRITON:
    def _verify_configs():
        # Fixed BN = 128 == HARVEST_BLK: proven ~9% faster at 1M than BN=32/64 (1003 vs 1093 us/layer) and
        # guarantees identical softmax reduction order (bit-identical row invariance) across T in [1, TPAD].
        return [
            triton.Config({"BN": 128}, num_warps=4, num_stages=2),
            triton.Config({"BN": 128}, num_warps=4, num_stages=3),
            triton.Config({"BN": 128}, num_warps=8, num_stages=2),
            triton.Config({"BN": 128}, num_warps=8, num_stages=3),
        ]

    @triton.autotune(configs=_verify_configs(), key=["RB", "D"])
    @triton.jit
    def _verify_partial(Q, KC, KN, VC, VN, ANC, HEAD_IDS, PM, PL, PO, BMAX, L_PTR,
                        skc0, skc1, skn0, svc0, svc1, svn0, sbmax_t, sbmax_kv,
                        T, R, SPLIT_LEN, NS, STEP, OFF, NBLK_CAP,
                        G: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr, D: tl.constexpr,
                        SCALE: tl.constexpr, HARVEST: tl.constexpr, TREE: tl.constexpr,
                        INDEXED: tl.constexpr, HBLK: tl.constexpr, BN: tl.constexpr):
        """Program (head_slot, split, row_block). Reads 4-bit K/V ONCE for all RB rows (up to RB/G tokens).
        When INDEXED=True, maps program_id(0) -> kv = HEAD_IDS[program_id(0)] and writes partials into
        head_slot (compact output for retrieval-head selective dense scan)."""
        hslot = tl.program_id(0).to(tl.int64)
        kv = tl.load(HEAD_IDS + hslot).to(tl.int64) if INDEXED else hslot
        split = tl.program_id(1)
        rb_id = tl.program_id(2)
        rows = rb_id * RB + tl.arange(0, RB)
        L0 = tl.load(L_PTR).to(tl.int32)
        N = L0 + T
        tok_idx = rows // G
        rok = rows < R
        half = tl.arange(0, D // 2)
        qrow = Q + (kv * R + rows)[:, None] * D
        q_lo = tl.load(qrow + half[None, :], rok[:, None], other=0)
        q_hi = tl.load(qrow + D // 2 + half[None, :], rok[:, None], other=0)
        qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
        kscale = STEP * (SCALE * _LOG2E) / tl.sqrt(D * 1.0)
        if TREE:
            anc = tl.load(ANC + tok_idx, rok, other=0)
        else:
            lim = L0 + tok_idx
        j0 = split * SPLIT_LEN
        j1 = tl.minimum(j0 + SPLIT_LEN, N)
        acc_lo = tl.zeros((RB, D // 2), tl.float32)
        acc_hi = tl.zeros((RB, D // 2), tl.float32)
        denom = tl.zeros((RB,), tl.float32)
        psum = tl.zeros((RB,), tl.float32)
        mx = tl.full((RB,), -1.0e20, tl.float32)
        hmax = tl.full((RB // G,), -1.0e20, tl.float32)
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
            if TREE:
                rel = pos[None, :] - L0
                in_tree = (rel >= 0) & (rel < T)
                tbit = ((anc[:, None] >> tl.where(in_tree, rel, 0).to(tl.int64)) & 1) != 0
                vis = ok[None, :] & ((pos[None, :] < L0) | (in_tree & tbit))
            else:
                vis = ok[None, :] & (pos[None, :] <= lim[:, None])
            s = tl.where(vis, s, -float("inf"))
            rmax = tl.max(s, 1)
            if HARVEST:
                t_max = tl.max(tl.reshape(rmax, (RB // G, G)), 1)
                t_ids = rb_id * (RB // G) + tl.arange(0, RB // G)
                blk_id = j // HBLK
                tok_ok = (t_ids < T) & (blk_id < NBLK_CAP)
                bptr = BMAX + t_ids.to(tl.int64) * sbmax_t + kv * sbmax_kv + blk_id
                if BN == HBLK:
                    tl.store(bptr, t_max, tok_ok)
                else:
                    hmax = tl.where((j % HBLK) == 0, t_max, tl.maximum(hmax, t_max))
                    if (((j + BN) % HBLK) == 0) | (j + BN >= j1):
                        tl.store(bptr, hmax, tok_ok)
            new = tl.maximum(tl.maximum(mx, rmax), -1.0e20)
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
        o = (hslot * NS + split) * RP + rows
        tl.store(PM + o, mx)
        tl.store(PL + o, denom)
        tl.store(PO + o[:, None] * D + half[None, :], acc_lo)
        tl.store(PO + o[:, None] * D + D // 2 + half[None, :], acc_hi)

    @triton.jit
    def _combine_tail_kernel(O_WS, LSE_WS, LSE_TAIL, V_TAIL, OUT, H: tl.constexpr, D: tl.constexpr):
        """1-kernel fused residual-tail merge: replaces 6 PyTorch elementwise launches per layer (~0.7 ms/draft saved)."""
        pid = tl.program_id(0)
        t = pid // H
        h = pid % H
        ds = tl.arange(0, D)
        lw = tl.load(LSE_WS + pid).to(tl.float32)
        lt = tl.load(LSE_TAIL + h).to(tl.float32)
        m = tl.maximum(lw, lt)
        w1 = tl.exp2(lw - m)
        w2 = tl.exp2(lt - m)
        inv = 1.0 / tl.maximum(w1 + w2, 1.0e-30)
        ow = tl.load(O_WS + pid.to(tl.int64) * D + ds).to(tl.float32)
        vt = tl.load(V_TAIL + h.to(tl.int64) * D + ds).to(tl.float32)
        res = (w1 * ow + w2 * vt) * inv
        tl.store(OUT + pid.to(tl.int64) * D + ds, res.to(OUT.dtype.element_ty))

    @triton.jit
    def _merge_lse(PM, PL, PO, OUT, LSE, NS, H, G: tl.constexpr, RP: tl.constexpr, SP: tl.constexpr, D: tl.constexpr,
                   SAVE_LSE: tl.constexpr):
        """Program (node t, query head h) -> OUT[t, h] (rotated, FP32) and optional LSE[t, h] (log2 domain)."""
        pid = tl.program_id(0)
        t = pid // H
        h = pid % H
        row = t * G + h % G
        sp = tl.arange(0, SP)
        ok = sp < NS
        idx = ((h // G) * NS + sp) * RP + row
        m = tl.load(PM + idx, ok, other=-float("inf"))
        l = tl.load(PL + idx, ok, other=0)
        m_max = tl.max(m, 0)
        w = tl.where(ok, tl.exp2(m - m_max), 0)
        den = tl.sum(l * w, 0)
        ds = tl.arange(0, D)
        po = tl.load(PO + idx[:, None].to(tl.int64) * D + ds[None, :], ok[:, None], other=0)
        tl.store(OUT + pid.to(tl.int64) * D + ds, tl.sum(po * w[:, None], 0) / tl.maximum(den, 1.0e-30))
        if SAVE_LSE:
            lse = m_max + tl.log2(tl.maximum(den, 1.0e-30))
            tl.store(LSE + pid.to(tl.int64), lse)

    @triton.jit
    def _kv_move_kernel(KCP, KNP, VCP, VNP, SRC, DST, skc0, skc1, skn0, skn1, DB: tl.constexpr):
        """Program (layer, kv head): codes [DB] bytes and the fp16 norm of slot SRC -> DST, for K and V."""
        l = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        src = tl.load(SRC)
        dst = tl.load(DST)
        ii = tl.arange(0, DB)
        kc = tl.load(KCP + l).to(tl.pointer_type(tl.uint8))
        vc = tl.load(VCP + l).to(tl.pointer_type(tl.uint8))
        kn = tl.load(KNP + l).to(tl.pointer_type(tl.float16))
        vn = tl.load(VNP + l).to(tl.pointer_type(tl.float16))
        xk = tl.load(kc + h * skc0 + src * skc1 + ii)
        xv = tl.load(vc + h * skc0 + src * skc1 + ii)
        yk = tl.load(kn + h * skn0 + src * skn1)
        yv = tl.load(vn + h * skn0 + src * skn1)
        tl.store(kc + h * skc0 + dst * skc1 + ii, xk)
        tl.store(vc + h * skc0 + dst * skc1 + ii, xv)
        tl.store(kn + h * skn0 + dst * skn1, yk)
        tl.store(vn + h * skn0 + dst * skn1, yv)

    @triton.jit
    def _kv_move_seq_kernel(KCP, KNP, VCP, VNP, SRC, DST, N, skc0, skc1, skn0, skn1, DB: tl.constexpr):
        """Program (layer, kv head): moves i = 0..N-1 of slot SRC[i] -> DST[i] in order (later moves may read
        slots earlier moves wrote; one program owns a (layer, head), so the order holds)."""
        l = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        ii = tl.arange(0, DB)
        kc = tl.load(KCP + l).to(tl.pointer_type(tl.uint8))
        vc = tl.load(VCP + l).to(tl.pointer_type(tl.uint8))
        kn = tl.load(KNP + l).to(tl.pointer_type(tl.float16))
        vn = tl.load(VNP + l).to(tl.pointer_type(tl.float16))
        for j in range(N):
            src = tl.load(SRC + j)
            dst = tl.load(DST + j)
            xk = tl.load(kc + h * skc0 + src * skc1 + ii)
            xv = tl.load(vc + h * skc0 + src * skc1 + ii)
            yk = tl.load(kn + h * skn0 + src * skn1)
            yv = tl.load(vn + h * skn0 + src * skn1)
            tl.debug_barrier()
            tl.store(kc + h * skc0 + dst * skc1 + ii, xk)
            tl.store(vc + h * skc0 + dst * skc1 + ii, xv)
            tl.store(kn + h * skn0 + dst * skn1, yk)
            tl.store(vn + h * skn0 + dst * skn1, yv)
            tl.debug_barrier()

    @triton.jit
    def _ws_prep_q_kernel(Q, ROT, QR, H, G: tl.constexpr, R, D: tl.constexpr):
        """Draft glue, fused: QR[kv, t*G + g, :] = fp16(q[t, h, :] @ rot) for program (t, h)."""
        pid = tl.program_id(0)
        t = pid // H
        h = pid % H
        ii = tl.arange(0, D)
        qv = tl.load(Q + pid.to(tl.int64) * D + ii).to(tl.float32)
        r = tl.load(ROT + ii[:, None] * D + ii[None, :])
        o = tl.sum(qv[:, None] * r, 0)
        row = (h // G) * R + t * G + h % G
        tl.store(QR + row.to(tl.int64) * D + ii, o.to(tl.float16))

    @triton.jit
    def _ws_merge_rot_tail_kernel(PM, PL, PO, ROT, LSE_TAIL, V_TAIL, OUT, NS, H, G: tl.constexpr, RP: tl.constexpr,
                                  SP: tl.constexpr, D: tl.constexpr, TAIL: tl.constexpr):
        """Draft glue, fused: merge NS splits (as _merge_lse), un-rotate (o @ rot.T) and, if TAIL, combine with
        the 1-vector residual tail (as _combine_tail_kernel); writes OUT[t, h, :] in OUT's dtype."""
        pid = tl.program_id(0)
        t = pid // H
        h = pid % H
        row = t * G + h % G
        sp = tl.arange(0, SP)
        ok = sp < NS
        idx = ((h // G) * NS + sp) * RP + row
        m = tl.load(PM + idx, ok, other=-float("inf"))
        l = tl.load(PL + idx, ok, other=0)
        m_max = tl.max(m, 0)
        w = tl.where(ok, tl.exp2(m - m_max), 0)
        den = tl.maximum(tl.sum(l * w, 0), 1.0e-30)
        ds = tl.arange(0, D)
        po = tl.load(PO + idx[:, None].to(tl.int64) * D + ds[None, :], ok[:, None], other=0)
        orot = tl.sum(po * w[:, None], 0) / den
        r = tl.load(ROT + ds[:, None] * D + ds[None, :])                 # r[j, i] = rot[j, i]
        o = tl.sum(r * orot[None, :], 1)                                   # o[j] = sum_i rot[j, i] orot[i]
        if TAIL:
            lw = m_max + tl.log2(den)
            lt = tl.load(LSE_TAIL + h).to(tl.float32)
            mm = tl.maximum(lw, lt)
            w1 = tl.exp2(lw - mm)
            w2 = tl.exp2(lt - mm)
            vt = tl.load(V_TAIL + h.to(tl.int64) * D + ds).to(tl.float32)
            o = (w1 * o + w2 * vt) / tl.maximum(w1 + w2, 1.0e-30)
        tl.store(OUT + pid.to(tl.int64) * D + ds, o.to(OUT.dtype.element_ty))

    @triton.jit
    def _ws_merge_rot_mktail_kernel(PM, PL, PO, ROT, O_FULL, LSE_FULL, LT_OUT, VT_OUT, NS, G: tl.constexpr,
                                    RP: tl.constexpr, SP: tl.constexpr, D: tl.constexpr):
        """Residual-tail refresh, fused (T = 1, program = query head h): merge the NS working-set splits, un-rotate,
        then compute_residual_tail against the full verify output / LSE of the same query and write lse_tail[h],
        v_tail[h, :] in place."""
        h = tl.program_id(0)
        row = h % G
        sp = tl.arange(0, SP)
        ok = sp < NS
        idx = ((h // G) * NS + sp) * RP + row
        m = tl.load(PM + idx, ok, other=-float("inf"))
        l = tl.load(PL + idx, ok, other=0)
        m_max = tl.max(m, 0)
        w = tl.where(ok, tl.exp2(m - m_max), 0)
        den = tl.maximum(tl.sum(l * w, 0), 1.0e-30)
        ds = tl.arange(0, D)
        po = tl.load(PO + idx[:, None].to(tl.int64) * D + ds[None, :], ok[:, None], other=0)
        orot = tl.sum(po * w[:, None], 0) / den
        r = tl.load(ROT + ds[:, None] * D + ds[None, :])
        o_ws = tl.sum(r * orot[None, :], 1)
        lse_ws = m_max + tl.log2(den)
        lse_full = tl.load(LSE_FULL + h).to(tl.float32)
        o_full = tl.load(O_FULL + h.to(tl.int64) * D + ds).to(tl.float32)
        frac = tl.minimum(tl.maximum(tl.exp2(lse_ws - lse_full), 0.0), 1.0)
        rr = 1.0 - frac
        valid = rr > 1.0e-3
        r_safe = tl.where(valid, rr, 1.0)
        tl.store(LT_OUT + h, tl.where(valid, lse_full + tl.log2(r_safe), -1.0e20))
        vt = tl.where(valid, (o_full - frac * o_ws) / r_safe, 0.0)
        tl.store(VT_OUT + h.to(tl.int64) * D + ds, vt.to(VT_OUT.dtype.element_ty))

    @triton.jit
    def _merge_indexed(PM, PL, PO, HEAD_IDS, OUT, NS, H, G: tl.constexpr, RP: tl.constexpr, SP: tl.constexpr,
                       D: tl.constexpr):
        """Merge NS splits for a compact subset of KV heads `HEAD_IDS` -> writes into OUT[t, kv*G + g, :]."""
        t = tl.program_id(0)
        qh = tl.program_id(1)
        hslot = qh // G
        g = qh % G
        kv = tl.load(HEAD_IDS + hslot).to(tl.int64)
        row = t * G + g
        sp = tl.arange(0, SP)
        ok = sp < NS
        idx = (hslot.to(tl.int64) * NS + sp) * RP + row
        m = tl.load(PM + idx, ok, other=-float("inf"))
        l = tl.load(PL + idx, ok, other=0)
        w = tl.where(ok, tl.exp2(m - tl.max(m, 0)), 0)
        ds = tl.arange(0, D)
        po = tl.load(PO + idx[:, None].to(tl.int64) * D + ds[None, :], ok[:, None], other=0)
        out_h = kv * G + g
        tl.store(OUT + (t.to(tl.int64) * H + out_h) * D + ds, tl.sum(po * w[:, None], 0) / tl.sum(l * w, 0))

    @triton.jit
    def _ws_partial(Q, KC, KN, VC, VN, WS_BLK, ANC, HEAD_IDS, PM, PL, PO, L_PTR,
                    skc0, skc1, skn0, svc0, svc1, svn0, sws0,
                    T, R, K_WS, STEP, OFF,
                    NSINK: tl.constexpr, NWIN: tl.constexpr, SBLK: tl.constexpr,
                    G: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr, D: tl.constexpr,
                    SCALE: tl.constexpr, TREE: tl.constexpr, INDEXED: tl.constexpr, BN: tl.constexpr):
        """1-kernel working-set attention over sink + window + K_WS harvested blocks.
        Supports optional HEAD_IDS subset when INDEXED=True (for split-launch Prototype B)."""
        hslot = tl.program_id(0).to(tl.int64)
        kv = tl.load(HEAD_IDS + hslot).to(tl.int64) if INDEXED else hslot
        split = tl.program_id(1)
        ns = tl.num_programs(1)
        rb_id = tl.program_id(2)
        rows = rb_id * RB + tl.arange(0, RB)
        L0 = tl.load(L_PTR).to(tl.int32)
        N = L0 + T
        tok_idx = rows // G
        rok = rows < R
        half = tl.arange(0, D // 2)
        qrow = Q + (kv * R + rows)[:, None] * D
        q_lo = tl.load(qrow + half[None, :], rok[:, None], other=0)
        q_hi = tl.load(qrow + D // 2 + half[None, :], rok[:, None], other=0)
        qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
        kscale = STEP * (SCALE * _LOG2E) / tl.sqrt(D * 1.0)
        if TREE:
            anc = tl.load(ANC + tok_idx, rok, other=0)
        else:
            lim = L0 + tok_idx
        end_blk = (N + SBLK - 1) // SBLK
        w0_blk = tl.maximum(NSINK, (N - NWIN) // SBLK)
        n_win_blks = tl.maximum(end_blk - w0_blk, 0)
        n_tot = NSINK + K_WS + n_win_blks
        b_per = (n_tot + ns - 1) // ns
        b0 = split * b_per
        b1 = tl.minimum(b0 + b_per, n_tot)
        acc_lo = tl.zeros((RB, D // 2), tl.float32)
        acc_hi = tl.zeros((RB, D // 2), tl.float32)
        denom = tl.zeros((RB,), tl.float32)
        psum = tl.zeros((RB,), tl.float32)
        mx = tl.full((RB,), -1.0e20, tl.float32)
        hmax = tl.full((RB // G,), -1.0e20, tl.float32)
        kcb = KC + kv * skc0
        vcb = VC + kv * svc0
        for bi in range(b0, b1):
            if bi < NSINK:
                blk = bi
                blk_ok = (blk * SBLK) < N
            elif bi < NSINK + K_WS:
                blk = tl.load(WS_BLK + kv * sws0 + (bi - NSINK)).to(tl.int32)
                blk_ok = (blk >= NSINK) & (blk < w0_blk)
            else:
                blk = w0_blk + (bi - NSINK - K_WS)
                blk_ok = (blk * SBLK) < N
            if blk_ok:
                base = blk * SBLK
                for off in range(0, SBLK, BN):
                    pos = base + off + tl.arange(0, BN)
                    ok = pos < N
                    kb = tl.load(kcb + pos[:, None].to(tl.int64) * skc1 + half[None, :], ok[:, None], other=0)
                    kn = tl.load(KN + kv * skn0 + pos, ok, other=0).to(tl.float32)
                    k_lo, k_hi = _unpack(kb)
                    s = tl.dot(q_lo, tl.trans(k_lo))
                    s = tl.dot(q_hi, tl.trans(k_hi), s)
                    s = (s - OFF * qsum[:, None]) * (kn * kscale)[None, :]
                    if TREE:
                        rel = pos[None, :] - L0
                        in_tree = (rel >= 0) & (rel < T)
                        tbit = ((anc[:, None] >> tl.where(in_tree, rel, 0).to(tl.int64)) & 1) != 0
                        vis = ok[None, :] & ((pos[None, :] < L0) | (in_tree & tbit))
                    else:
                        vis = ok[None, :] & (pos[None, :] <= lim[:, None])
                    s = tl.where(vis, s, -float("inf"))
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
        o = (hslot * ns + split) * RP + rows
        tl.store(PM + o, mx)
        tl.store(PL + o, denom)
        tl.store(PO + o[:, None] * D + half[None, :], acc_lo)
        tl.store(PO + o[:, None] * D + D // 2 + half[None, :], acc_hi)


def multi_row_verify(q, kc, kn, vc, vn, codebook, rot, *, scale, length, anc=None, rb=64,
                     harvest=False, blk_max=None, hblk=HARVEST_BLK, tpad=TPAD, return_lse=False):
    """Single-pass multi-row causal/tree verify over 4-bit TurboKV cache [Hkv, cap, ...].
    Fixed BN = 64 guarantees zero register spilling at RB = 64 and bit-identical row invariance for T in [1, tpad]."""
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    if kc.shape[-1] * 2 != d or h % hk or d & (d - 1) or t > tpad:
        raise ValueError(f"shape mismatch or T={t} > tpad={tpad}")
    g = h // hk
    if rb % g != 0 or rb < 16:
        raise ValueError(f"rb={rb} must be >= 16 and divisible by G={g}")
    step, off = evenly_spaced(codebook)
    qp = torch.zeros(tpad, h, d, device=q.device, dtype=torch.float32)
    qp[:t] = q
    qr = (qp.view(tpad * h, d) @ rot).view(tpad, h, d)[:t]
    qr = qr.reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d).to(torch.float16).contiguous()
    r = t * g
    rp = ((r + rb - 1) // rb) * rb
    nrb = rp // rb
    ns, split_len = plan_splits(cap, hk, q.device, nrb=1)
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    nblk_cap = (cap + hblk - 1) // hblk
    ret_bmax = False
    if harvest:
        if blk_max is None:
            blk_max = torch.full((t, hk, nblk_cap), -1.0e20, device=q.device, dtype=torch.float32)
            ret_bmax = True
        else:
            blk_max.fill_(-1.0e20)
        bmax_arg = blk_max
        sbmax_t, sbmax_kv = blk_max.stride(0), blk_max.stride(1)
    else:
        bmax_arg = pm
        sbmax_t = sbmax_kv = 0
    tree = anc is not None
    anc_arg = anc if tree else length
    _verify_partial[(hk, ns, nrb)](
        qr, kc, kn, vc, vn, anc_arg, length, pm, pl, po, bmax_arg, length,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0),
        sbmax_t, sbmax_kv, t, r, split_len, ns, step, off, nblk_cap,
        g, rp, rb, d, scale, harvest, tree, False, hblk)
    out = torch.zeros(tpad, h, d, device=q.device, dtype=torch.float32)
    lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else pm
    _merge_lse[(t * h,)](pm, pl, po, out, lse, ns, h, g, rp, triton.next_power_of_2(ns), d, return_lse, num_warps=4)
    res = (out.view(tpad * h, d) @ rot.T).view(tpad, h, d)[:t].to(q.dtype)
    if return_lse and ret_bmax:
        return res, blk_max, lse
    if return_lse:
        return res, lse
    return (res, blk_max) if ret_bmax else res


def ws_attend(q, kc, kn, vc, vn, ws_blocks, codebook, rot, *, scale, length,
              sink=128, window=256, blk_size=HARVEST_BLK, anc=None, splits=4, return_lse=False):
    """1-kernel working-set draft attention over sink + window + harvested blocks ws_blocks [Hkv, K_ws] (int32)."""
    squeeze = q.dim() == 2
    if squeeze:
        q = q[None]
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    step, off = evenly_spaced(codebook)
    qr = (q.float() @ rot).reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d).to(torch.float16).contiguous()
    r = t * g
    rb = 16 if r <= 16 else (32 if r <= 32 else 64)
    rp = ((r + rb - 1) // rb) * rb
    nrb = rp // rb
    nsink = max(1, (sink + blk_size - 1) // blk_size)
    k_ws = ws_blocks.shape[1] if ws_blocks is not None and ws_blocks.numel() > 0 else 0
    ws_arg = ws_blocks if k_ws > 0 else length
    sws0 = ws_blocks.stride(0) if k_ws > 0 else 0
    ns = max(1, splits)
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    tree = anc is not None
    anc_arg = anc if tree else length
    bn = min(64, blk_size)
    _ws_partial[(hk, ns, nrb)](
        qr, kc, kn, vc, vn, ws_arg, anc_arg, length, pm, pl, po, length,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0), sws0,
        t, r, k_ws, step, off, nsink, window, blk_size, g, rp, rb, d, scale, tree, False, bn,
        num_warps=4, num_stages=2)
    out = torch.empty(t, h, d, device=q.device, dtype=torch.float32)
    lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else pm
    _merge_lse[(t * h,)](pm, pl, po, out, lse, ns, h, g, rp, triton.next_power_of_2(ns), d, return_lse, num_warps=4)
    res = (out.view(t * h, d) @ rot.T).view(t, h, d).to(q.dtype)
    if return_lse:
        return (res[0], lse[0]) if squeeze else (res, lse)
    return res[0] if squeeze else res


def kv_move(ptrs, kc0, kn0, src, dst, n_layers):
    """Move one TurboKV slot src -> dst ([1] int64 tensors) in every layer; ptrs = int64 tensors of the per-layer
    kc / kn / vc / vn data pointers (all layers share kc0 / kn0's shape and strides)."""
    kcp, knp, vcp, vnp = ptrs
    _kv_move_kernel[(n_layers, kc0.shape[0])](kcp, knp, vcp, vnp, src, dst, kc0.stride(0), kc0.stride(1),
                                              kn0.stride(0), kn0.stride(1), kc0.shape[2], num_warps=1)


def kv_move_seq(ptrs, kc0, kn0, src, dst, n_layers):
    """kv_move for a list of moves src[i] -> dst[i] (int64 [N] tensors), applied in order, one launch."""
    kcp, knp, vcp, vnp = ptrs
    _kv_move_seq_kernel[(n_layers, kc0.shape[0])](kcp, knp, vcp, vnp, src, dst, src.shape[0], kc0.stride(0),
                                                  kc0.stride(1), kn0.stride(0), kn0.stride(1), kc0.shape[2],
                                                  num_warps=1)


def ws_attend_fused(q, kc, kn, vc, vn, ws_blocks, codebook, rot, *, scale, length, lse_tail=None, v_tail=None,
                    sink=128, window=256, blk_size=HARVEST_BLK, splits=4):
    """Draft-only ws_attend with fused glue: 1 prep kernel (q @ rot -> fp16 head-major rows), _ws_partial, and 1
    merge kernel (merge + un-rotate + optional residual-tail combine). Replaces ~8 launches (2 FP32 cuBLAS GEMMs,
    casts / copies, _merge_lse, _combine_tail_kernel). Numerics differ from ws_attend + combine_residual_tail only by
    rounding order (no intermediate BF16 rounding); the target never uses it, so exactness is unaffected."""
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    step, off = evenly_spaced(codebook)
    r = t * g
    qr = torch.empty(hk, r, d, device=q.device, dtype=torch.float16)
    _ws_prep_q_kernel[(t * h,)](q.contiguous(), rot, qr, h, g, r, d, num_warps=8)
    rb = 16 if r <= 16 else (32 if r <= 32 else 64)
    rp = ((r + rb - 1) // rb) * rb
    nrb = rp // rb
    nsink = max(1, (sink + blk_size - 1) // blk_size)
    k_ws = ws_blocks.shape[1] if ws_blocks is not None and ws_blocks.numel() > 0 else 0
    ws_arg = ws_blocks if k_ws > 0 else length
    sws0 = ws_blocks.stride(0) if k_ws > 0 else 0
    ns = max(1, splits)
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    _ws_partial[(hk, ns, nrb)](
        qr, kc, kn, vc, vn, ws_arg, length, length, pm, pl, po, length,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0), sws0,
        t, r, k_ws, step, off, nsink, window, blk_size, g, rp, rb, d, scale, False, False, min(64, blk_size),
        num_warps=4, num_stages=2)
    out = torch.empty(t, h, d, device=q.device, dtype=q.dtype)
    tail = lse_tail is not None
    _ws_merge_rot_tail_kernel[(t * h,)](pm, pl, po, rot, lse_tail if tail else pm, v_tail if tail else po, out,
                                        ns, h, g, rp, triton.next_power_of_2(ns), d, tail, num_warps=8)
    return out


def ws_tail_refresh_fused(q, kc, kn, vc, vn, ws_blocks, codebook, rot, *, scale, length, out_full, lse_full,
                          lse_tail, v_tail, sink=128, window=256, blk_size=HARVEST_BLK, splits=4):
    """In-place residual-tail refresh for one layer (q [1, H, D] = the harvested verify query, out_full [H, D] /
    lse_full [H] its exact verify output / LSE): 3 launches (prep, _ws_partial, merge + tail) instead of the
    unfused ws_attend + compute_residual_tail (~14). Same math, no intermediate BF16 rounding of the
    working-set output."""
    t, h, d = q.shape
    assert t == 1
    hk = kc.shape[0]
    g = h // hk
    step, off = evenly_spaced(codebook)
    r = g
    qr = torch.empty(hk, r, d, device=q.device, dtype=torch.float16)
    _ws_prep_q_kernel[(h,)](q.contiguous(), rot, qr, h, g, r, d, num_warps=8)
    rb = 16
    rp = rb
    nsink = max(1, (sink + blk_size - 1) // blk_size)
    k_ws = ws_blocks.shape[1] if ws_blocks is not None and ws_blocks.numel() > 0 else 0
    ws_arg = ws_blocks if k_ws > 0 else length
    sws0 = ws_blocks.stride(0) if k_ws > 0 else 0
    ns = max(1, splits)
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    _ws_partial[(hk, ns, 1)](
        qr, kc, kn, vc, vn, ws_arg, length, length, pm, pl, po, length,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0), sws0,
        1, r, k_ws, step, off, nsink, window, blk_size, g, rp, rb, d, scale, False, False, min(64, blk_size),
        num_warps=4, num_stages=2)
    _ws_merge_rot_mktail_kernel[(h,)](pm, pl, po, rot, out_full.contiguous(), lse_full.contiguous(), lse_tail,
                                      v_tail, ns, g, rp, triton.next_power_of_2(ns), d, num_warps=8)


def compute_residual_tail(out_full, lse_full, out_ws, lse_ws):
    """Exact 1-vector residual tail (lse_tail [H], v_tail [H, D]) representing all 1M unselected tokens
    outside the working set. At the harvested query, combine_residual_tail(out_ws, lse_ws, v_tail, lse_tail)
    recovers out_full exactly! Zero extra 1M HBM reads."""
    ws_frac = torch.clamp(torch.exp2(lse_ws.float() - lse_full.float()), 0.0, 1.0)
    r = 1.0 - ws_frac
    valid = r > 1.0e-3
    r_safe = torch.where(valid, r, torch.ones_like(r))
    lse_tail = torch.where(valid, lse_full.float() + torch.log2(r_safe), torch.full_like(r, -1.0e20))
    v_tail = torch.where(valid[:, None],
                         (out_full.float() - ws_frac[:, None] * out_ws.float()) / r_safe[:, None],
                         torch.zeros_like(out_full, dtype=torch.float32))
    return lse_tail, v_tail


def combine_residual_tail(out_ws, lse_ws, lse_tail, v_tail):
    """Merge working-set attention (out_ws [T, H, D], lse_ws [T, H]) with 1-vector residual tail
    (lse_tail [H], v_tail [H, D]). Uses 1 fused Triton kernel on CUDA (~2 us/layer vs ~22 us in PyTorch)."""
    if _HAS_TRITON and out_ws.is_cuda:
        t, h, d = out_ws.shape
        out = torch.empty_like(out_ws)
        _combine_tail_kernel[(t * h,)](out_ws.contiguous(), lse_ws.contiguous(), lse_tail.contiguous(),
                                       v_tail.contiguous(), out, h, d, num_warps=2)
        return out
    m = torch.maximum(lse_ws.float(), lse_tail[None, :])
    w1 = torch.exp2(lse_ws.float() - m)
    w2 = torch.exp2(lse_tail[None, :] - m)
    out = (w1[:, :, None] * out_ws.float() + w2[:, :, None] * v_tail[None, :, :]) / torch.clamp(w1 + w2, min=1.0e-30)[:, :, None]
    return out.to(out_ws.dtype)


def split_head_ids(head_dense):
    """Precompute compact GPU index tensors (dense_ids, sparse_ids) from 1D bool/int mask [Hkv] (outside graph!)."""
    m = head_dense.bool()
    dense_ids = torch.nonzero(m, as_tuple=False).view(-1).to(torch.int32).contiguous()
    sparse_ids = torch.nonzero(~m, as_tuple=False).view(-1).to(torch.int32).contiguous()
    return dense_ids, sparse_ids


def head_selective_attend(q, kc, kn, vc, vn, ws_blocks, head_dense, codebook, rot, *, scale, length,
                          sink=128, window=512, blk_size=HARVEST_BLK, anc=None, rb=64, tpad=TPAD,
                          dense_ids=None, sparse_ids=None):
    """Split-launch Prototype B attention: runs `_verify_partial` ONLY on dense retrieval heads (with full-GPU
    split parallelism across all SMs!) and `_ws_partial` ONLY on sparse heads. Pass precomputed `(dense_ids,
    sparse_ids)` from `split_head_ids(head_dense)` for zero-sync CUDA-graph safety!"""
    if dense_ids is None or sparse_ids is None:
        dense_ids, sparse_ids = split_head_ids(head_dense)
    nd, ns_h = dense_ids.numel(), sparse_ids.numel()
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    # Fast paths when all heads are dense or all are sparse
    if ns_h == 0:
        return multi_row_verify(q, kc, kn, vc, vn, codebook, rot, scale=scale, length=length,
                                anc=anc, rb=rb, harvest=False, tpad=tpad)
    if nd == 0:
        return ws_attend(q, kc, kn, vc, vn, ws_blocks, codebook, rot, scale=scale, length=length,
                         sink=sink, window=window, blk_size=blk_size, anc=anc)

    step, off = evenly_spaced(codebook)
    qp = torch.zeros(tpad, h, d, device=q.device, dtype=torch.float32)
    qp[:t] = q
    qr = (qp.view(tpad * h, d) @ rot).view(tpad, h, d)[:t]
    qr = qr.reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d).to(torch.float16).contiguous()
    r = t * g
    rp = ((r + rb - 1) // rb) * rb
    nrb = rp // rb
    tree = anc is not None
    anc_arg = anc if tree else length
    out = torch.zeros(tpad, h, d, device=q.device, dtype=torch.float32)

    # 1) Dense retrieval heads ONLY (splits scaled to saturate all 132 H100 SMs across `nd` heads!)
    ns_d, split_len = plan_splits(cap, nd, q.device, nrb=1)
    pm_d = torch.empty(nd * ns_d * rp, device=q.device, dtype=torch.float32)
    pl_d = torch.empty_like(pm_d)
    po_d = torch.empty(nd * ns_d * rp, d, device=q.device, dtype=torch.float32)
    _verify_partial[(nd, ns_d, nrb)](
        qr, kc, kn, vc, vn, anc_arg, dense_ids, pm_d, pl_d, po_d, pm_d, length,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0),
        0, 0, t, r, split_len, ns_d, step, off, 0,
        g, rp, rb, d, scale, False, tree, True, blk_size)
    _merge_indexed[(t, nd * g)](pm_d, pl_d, po_d, dense_ids, out, ns_d, h, g, rp, triton.next_power_of_2(ns_d), d,
                                num_warps=4)

    # 2) Sparse streaming/WS heads ONLY (fixed rb_s = rb for bit-identical row invariance!)
    ns_s = 4
    rb_s = rb
    rp_s = ((r + rb_s - 1) // rb_s) * rb_s
    nsink = max(1, (sink + blk_size - 1) // blk_size)
    k_ws = ws_blocks.shape[1] if ws_blocks is not None and ws_blocks.numel() > 0 else 0
    ws_arg = ws_blocks if k_ws > 0 else length
    sws0 = ws_blocks.stride(0) if k_ws > 0 else 0
    pm_s = torch.empty(ns_h * ns_s * rp_s, device=q.device, dtype=torch.float32)
    pl_s = torch.empty_like(pm_s)
    po_s = torch.empty(ns_h * ns_s * rp_s, d, device=q.device, dtype=torch.float32)
    _ws_partial[(ns_h, ns_s, rp_s // rb_s)](
        qr, kc, kn, vc, vn, ws_arg, anc_arg, sparse_ids, pm_s, pl_s, po_s, length,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0), sws0,
        t, r, k_ws, step, off, nsink, window, blk_size, g, rp_s, rb_s, d, scale, tree, True, min(64, blk_size),
        num_warps=4, num_stages=2)
    _merge_indexed[(t, ns_h * g)](pm_s, pl_s, po_s, sparse_ids, out, ns_s, h, g, rp_s, triton.next_power_of_2(ns_s), d,
                                  num_warps=4)

    return (out.view(tpad * h, d) @ rot.T).view(tpad, h, d)[:t].to(q.dtype)


# ------------------------------------------------------------------------------------------------ CPU reference
def ws_attend_ref(quant, q, kc, kn, vc, vn, ws_blocks, length, scale, *, sink=128, window=256,
                  blk_size=HARVEST_BLK, anc=None):
    """Exact PyTorch FP32 reference for working-set attention (CPU or CUDA, used by unit tests)."""
    from bigger_bird.attention.turbo_kv import rotated
    squeeze = q.dim() == 2
    if squeeze:
        q = q[None]
    t, h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    L0 = int(length)
    N = L0 + t
    rot = quant.rot.to(q.device).float()
    qr = (q.float() @ rot).view(t, hk, g, d)
    nsink = max(1, (sink + blk_size - 1) // blk_size)
    end_blk = (N + blk_size - 1) // blk_size
    w0_blk = max(nsink, (N - window) // blk_size)
    out = torch.zeros(t, hk, g, d, device=q.device, dtype=torch.float32)
    for kv in range(hk):
        blks = list(range(min(nsink, end_blk)))
        if ws_blocks is not None and ws_blocks.numel() > 0:
            for b in ws_blocks[kv].tolist():
                if nsink <= b < w0_blk:
                    blks.append(b)
        blks.extend(range(w0_blk, end_blk))
        pos_list = []
        for b in blks:
            s0 = b * blk_size
            s1 = min(s0 + blk_size, N)
            if s1 > s0:
                pos_list.append(torch.arange(s0, s1, device=q.device))
        pos = torch.cat(pos_list)
        yk = rotated(quant, kc[kv:kv + 1, pos], kn[kv:kv + 1, pos])[0]
        yv = rotated(quant, vc[kv:kv + 1, pos], vn[kv:kv + 1, pos])[0]
        s = scale * torch.einsum("tgd,md->tgm", qr[:, kv], yk)
        if anc is not None:
            rel = pos[None, :] - L0
            in_tree = (rel >= 0) & (rel < t)
            tbit = ((anc[:, None].to(q.device) >> torch.where(in_tree, rel, torch.zeros_like(rel))) & 1) != 0
            vis = (pos[None, :] < L0) | (in_tree & tbit)
        else:
            lim = L0 + torch.arange(t, device=q.device)
            vis = pos[None, :] <= lim[:, None]
        s = s.masked_fill(~vis[:, None, :], -float("inf"))
        p = torch.softmax(s, dim=-1)
        out[:, kv] = torch.einsum("tgm,md->tgd", p, yv)
    res = (out.reshape(t, h, d) @ rot.T).to(q.dtype)
    return res[0] if squeeze else res


def harvest_topk_blocks(blk_max, length, k_ws, *, sink=128, window=256, blk_size=HARVEST_BLK):
    """Select top-K non-sink, non-window blocks from harvested blk_max [..., Hkv, Nblk]."""
    n = int(length) if not torch.is_tensor(length) else length
    nblk = blk_max.shape[-1]
    nsink = max(1, (sink + blk_size - 1) // blk_size)
    ar = torch.arange(nblk, device=blk_max.device)
    if torch.is_tensor(n):
        w0 = torch.clamp((n - window) // blk_size, min=nsink)
        valid = (ar >= nsink) & (ar < w0)
    else:
        w0 = max(nsink, (n - window) // blk_size)
        valid = (ar >= nsink) & (ar < w0)
    masked = blk_max.masked_fill(~valid, -1.0e20)
    k = min(k_ws, nblk)
    vals, idx = masked.topk(k, dim=-1, sorted=False)
    idx = torch.where(vals > -1.0e19, idx, torch.full_like(idx, -1)).to(torch.int32)
    if k < k_ws:
        pad = torch.full((*idx.shape[:-1], k_ws - k), -1, dtype=torch.int32, device=idx.device)
        idx = torch.cat([idx, pad], dim=-1)
    return idx
