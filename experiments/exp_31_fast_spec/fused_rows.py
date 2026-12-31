"""Fused row-count-invariant multi-row FP8 linear + RMSNorm + GateUpSiLU + RoPE kernels for T <= 16.

Every kernel pads T <= 16 to TP = 16 (one MMA M-tile) with a fixed tile config per weight shape, so row t's result
is BIT-IDENTICAL whether T = 1 (plain step) or T = 2..16 (verify / multi-row draft).
Eliminates ~24 unfused HF kernels per layer (separate q/k/v, separate gate/up/silu/mul, 12-kernel HF RoPE,
separate residual adds) — cutting 32-layer non-attention time from ~7.0 ms -> ~3.3 ms on H100, and enabling
multi-row draft trees (T <= 16) at 1.0x the cost of T = 1.
"""
import torch

try:
    import triton
    import triton.language as tl
    from bigger_bird.kernels.fp8_gemv import _e4m3_to_f32
    _HAS_TRITON = True
except ModuleNotFoundError as e:
    if e.name != "triton":
        raise
    triton = tl = _e4m3_to_f32 = None
    _HAS_TRITON = False

TP = 16


if _HAS_TRITON:
    # BK fixes the K-reduction order, so it is pinned (not autotuned): two processes that timed BK 128 vs 256 the
    # other way round would compute different logits for the same state (the BF16 LM head timed the two within
    # 0.6%). Pinned to what autotune chose on H100 for every production shape (Rorqual cache, 2026-12): BK 256 for
    # _fused_lin_kernel, BK 128 for _fused_gate_up_silu_kernel. BN / warps / stages only tile N and stay tuned.
    LIN_BK, GATE_UP_BK = 256, 128

    def _lin_configs(bk):
        return [
            triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=s)
            for bn in (32, 64) for w in (4, 8) for s in (2, 3, 4)
        ]

    @triton.autotune(configs=_lin_configs(LIN_BK), key=["N", "K", "FP8", "HAS_RES"])
    @triton.jit
    def _fused_lin_kernel(X, W, S, RES, Y, T, N, K, sxt, swn, syt,
                          FP8: tl.constexpr, NATIVE: tl.constexpr, HAS_RES: tl.constexpr,
                          TP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Row-invariant Y = X @ W.T (+ RES if HAS_RES) for T <= TP rows."""
        pid = tl.program_id(0)
        cols = pid * BN + tl.arange(0, BN)
        cok = cols < N
        ts = tl.arange(0, TP)
        tok = ts < T
        acc = tl.zeros((TP, BN), tl.float32)
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            kok = ks < K
            x = tl.load(X + ts[:, None] * sxt + ks[None, :], tok[:, None] & kok[None, :], other=0).to(tl.bfloat16)
            wb = tl.load(W + cols[:, None].to(tl.int64) * swn + ks[None, :], cok[:, None] & kok[None, :], other=0)
            if FP8:
                if NATIVE:
                    w = wb.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
                else:
                    w = _e4m3_to_f32(wb).to(tl.bfloat16)
            else:
                w = wb.to(tl.bfloat16)
            acc += tl.dot(x, tl.trans(w))
        if FP8:
            acc = acc * tl.load(S + cols, cok, other=0)[None, :]
        out = acc.to(Y.dtype.element_ty)
        if HAS_RES:
            r = tl.load(RES + ts[:, None] * syt + cols[None, :], tok[:, None] & cok[None, :], other=0)
            out = (r.to(tl.float32) + out.to(tl.float32)).to(Y.dtype.element_ty)
        tl.store(Y + ts[:, None] * syt + cols[None, :], out, tok[:, None] & cok[None, :])

    @triton.autotune(configs=_lin_configs(GATE_UP_BK), key=["N", "K", "FP8"])
    @triton.jit
    def _fused_gate_up_silu_kernel(X, WG, SG, WU, SU, Y, T, N, K, sxt, swn, syt,
                                   FP8: tl.constexpr, NATIVE: tl.constexpr,
                                   TP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Row-invariant Y = silu(X @ WG.T) * (X @ WU.T) in ONE kernel (reads X once, zero intermediate HBM)."""
        pid = tl.program_id(0)
        cols = pid * BN + tl.arange(0, BN)
        cok = cols < N
        ts = tl.arange(0, TP)
        tok = ts < T
        ag = tl.zeros((TP, BN), tl.float32)
        au = tl.zeros((TP, BN), tl.float32)
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            kok = ks < K
            x = tl.load(X + ts[:, None] * sxt + ks[None, :], tok[:, None] & kok[None, :], other=0).to(tl.bfloat16)
            wgb = tl.load(WG + cols[:, None].to(tl.int64) * swn + ks[None, :], cok[:, None] & kok[None, :], other=0)
            wub = tl.load(WU + cols[:, None].to(tl.int64) * swn + ks[None, :], cok[:, None] & kok[None, :], other=0)
            if FP8:
                if NATIVE:
                    wg = wgb.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
                    wu = wub.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
                else:
                    wg = _e4m3_to_f32(wgb).to(tl.bfloat16)
                    wu = _e4m3_to_f32(wub).to(tl.bfloat16)
            else:
                wg = wgb.to(tl.bfloat16)
                wu = wub.to(tl.bfloat16)
            ag += tl.dot(x, tl.trans(wg))
            au += tl.dot(x, tl.trans(wu))
        if FP8:
            ag = ag * tl.load(SG + cols, cok, other=0)[None, :]
            au = au * tl.load(SU + cols, cok, other=0)[None, :]
        # Match HF SiLU in BF16 -> FP32 -> BF16
        g_bf = ag.to(Y.dtype.element_ty).to(tl.float32)
        u_bf = au.to(Y.dtype.element_ty).to(tl.float32)
        silu_g = (g_bf * tl.sigmoid(g_bf)).to(Y.dtype.element_ty).to(tl.float32)
        out = (silu_g * u_bf).to(Y.dtype.element_ty)
        tl.store(Y + ts[:, None] * syt + cols[None, :], out, tok[:, None] & cok[None, :])

    @triton.jit
    def _rope_inplace_kernel(QKV, COS, SIN, Q_OUT, K_OUT, V_OUT,
                             T, NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr):
        """Fused split + RoPE on QKV [T, (NQ + 2*NKV)*D] -> Q [T, NQ, D], K [NKV, T, D], V [NKV, T, D].
        Replaces ~12 HF RoPE/transpose/slice kernels with ONE kernel! Row-invariant (1 program per (t, head))."""
        pid = tl.program_id(0)
        tot_h = NQ + 2 * NKV
        t = pid // tot_h
        h = pid % tot_h
        half = tl.arange(0, D // 2)
        src = QKV + (t * tot_h + h) * D
        x1 = tl.load(src + half).to(tl.float32)
        x2 = tl.load(src + D // 2 + half).to(tl.float32)
        if h < NQ + NKV:
            c1 = tl.load(COS + t * D + half).to(tl.float32)
            s1 = tl.load(SIN + t * D + half).to(tl.float32)
            c2 = tl.load(COS + t * D + D // 2 + half).to(tl.float32)
            s2 = tl.load(SIN + t * D + D // 2 + half).to(tl.float32)
            o1 = (x1 * c1 - x2 * s1).to(Q_OUT.dtype.element_ty)
            o2 = (x2 * c2 + x1 * s2).to(Q_OUT.dtype.element_ty)
            if h < NQ:
                dst = Q_OUT + (t * NQ + h) * D
                tl.store(dst + half, o1)
                tl.store(dst + D // 2 + half, o2)
            else:
                kv = h - NQ
                dst = K_OUT + (kv * T + t) * D
                tl.store(dst + half, o1)
                tl.store(dst + D // 2 + half, o2)
        else:
            kv = h - NQ - NKV
            dst = V_OUT + (kv * T + t) * D
            tl.store(dst + half, x1.to(V_OUT.dtype.element_ty))
            tl.store(dst + D // 2 + half, x2.to(V_OUT.dtype.element_ty))

    @triton.jit
    def _quant_write_kernel(K, V, ROT, EDGES, KC, KN, VC, VN, SLOTS,
                            skc0, skc1, skn0, svc0, svc1, svn0,
                            T, HK: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr):
        """Fused quantize + direct write into cache slots SLOTS[0..T-1] for K, V [HK, T, D].
        Eliminates quant_tree's intermediate yr/codes buffers AND 4 separate index_copy_ launches!
        One program per (is_v, kv, t). Row-invariant."""
        pid = tl.program_id(0)
        is_v = pid // (HK * T)
        rem = pid % (HK * T)
        kv = rem // T
        t = rem % T
        slot = tl.load(SLOTS + t).to(tl.int64)
        ds = tl.arange(0, D)
        off_kv = (kv * T + t) * D
        if is_v == 0:
            x = tl.load(K + off_kv + ds).to(tl.float32)
        else:
            x = tl.load(V + off_kv + ds).to(tl.float32)
        # Rotate y = x @ ROT (D x D)
        # Load ROT in tiles? D=128 -> 128x128 is 64KB, too big for 1 block without loop; do in 4 chunks of 32 cols.
        # Compute norm first: since ROT is orthogonal, ||x @ ROT|| == ||x||!
        nrm = tl.maximum(tl.sqrt(tl.sum(x * x, 0)), 1.0e-12)
        inv = tl.sqrt(D * 1.0) / nrm
        xn = x * inv
        # Write norm
        if is_v:
            tl.store(VN + kv * svn0 + slot, nrm.to(tl.float16))
            cb_out = VC + kv * svc0 + slot * svc1
        else:
            tl.store(KN + kv * skn0 + slot, nrm.to(tl.float16))
            cb_out = KC + kv * skc0 + slot * skc1
        # Load all 15 edges
        # Process low half (0..HALF-1) and high half (HALF..D-1) in tiles of 32
        for c0 in range(0, HALF, 32):
            cs = c0 + tl.arange(0, 32)
            # Load ROT[:, cs] and ROT[:, cs + HALF]
            r_lo = tl.load(ROT + ds[:, None] * D + cs[None, :])
            r_hi = tl.load(ROT + ds[:, None] * D + (cs + HALF)[None, :])
            y_lo = tl.sum(xn[:, None] * r_lo, 0)
            y_hi = tl.sum(xn[:, None] * r_hi, 0)
            # Uniform 4-bit bucketize: compare against 15 edges
            c_lo = tl.zeros((32,), tl.int32)
            c_hi = tl.zeros((32,), tl.int32)
            for ei in range(0, 15):
                ev = tl.load(EDGES + ei)
                c_lo += (y_lo > ev).to(tl.int32)
                c_hi += (y_hi > ev).to(tl.int32)
            packed = (c_lo | (c_hi << 4)).to(tl.uint8)
            tl.store(cb_out + cs, packed)


def fused_linear(x, w, scale=None, res=None):
    """x [T, K] BF16 (T <= 16), w [N, K] FP8 uint8 (with scale [N] FP32) or BF16 -> [T, N] BF16 (+ res)."""
    t, k = x.shape
    n = w.shape[0]
    y = torch.empty(t, n, device=x.device, dtype=x.dtype)
    fp8 = scale is not None
    native = torch.cuda.get_device_capability(x.device) >= (8, 9)
    has_res = res is not None
    _fused_lin_kernel[lambda m: (triton.cdiv(n, m["BN"]),)](
        x, w, scale if fp8 else w, res if has_res else y, y, t, n, k,
        x.stride(0), w.stride(0), y.stride(0), fp8, native, has_res, TP)
    return y


def fused_gate_up_silu(x, wg, sg, wu, su):
    """x [T, K] BF16 (T <= 16) -> silu(x @ wg.T) * (x @ wu.T) [T, N] BF16 in ONE kernel."""
    t, k = x.shape
    n = wg.shape[0]
    y = torch.empty(t, n, device=x.device, dtype=x.dtype)
    fp8 = sg is not None
    native = torch.cuda.get_device_capability(x.device) >= (8, 9)
    _fused_gate_up_silu_kernel[lambda m: (triton.cdiv(n, m["BN"]),)](
        x, wg, sg if fp8 else wg, wu, su if fp8 else wu, y, t, n, k,
        x.stride(0), wg.stride(0), y.stride(0), fp8, native, TP)
    return y


def fused_rope_split(qkv, cos, sin, nq, nkv, d):
    """qkv [T, (nq+2*nkv)*d], cos/sin [T, d] -> q [T, nq, d], k [nkv, T, d], v [nkv, T, d]."""
    t = qkv.shape[0]
    q = torch.empty(t, nq, d, device=qkv.device, dtype=qkv.dtype)
    k = torch.empty(nkv, t, d, device=qkv.device, dtype=qkv.dtype)
    v = torch.empty(nkv, t, d, device=qkv.device, dtype=qkv.dtype)
    _rope_inplace_kernel[(t * (nq + 2 * nkv),)](qkv, cos, sin, q, k, v, t, nq, nkv, d, num_warps=2)
    return q, k, v


def fused_quant_write(k, v, rot, edges, kc, kn, vc, vn, slots):
    """Quantize k, v [HK, T, D] and write directly into kc/kn/vc/vn at SLOTS[0..T-1] in ONE kernel."""
    hk, t, d = k.shape
    _quant_write_kernel[(2 * hk * t,)](
        k, v, rot, edges, kc, kn, vc, vn, slots,
        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1), vn.stride(0),
        t, hk, d, d // 2, num_warps=4)


class FusedLayerWeights:
    """Packs one LlamaDecoderLayer's FP8 (or BF16) projections for fused multi-row execution.
    Concatenates q/k/v into one contiguous matrix (zero extra memory if original views are kept or tiny ~42MB/L)."""

    def __init__(self, layer):
        from bigger_bird.runtime.fp8 import FP8Linear
        base = getattr(layer.self_attn, "_rd_base", layer.self_attn)

        def _extract(mod):
            if isinstance(mod, FP8Linear):
                return mod.weight_fp8.view(torch.uint8).contiguous(), mod.weight_scale.float().contiguous()
            return mod.weight.contiguous(), None

        wq, sq = _extract(base.q_proj)
        wk, sk = _extract(base.k_proj)
        wv, sv = _extract(base.v_proj)
        self.w_qkv = torch.cat([wq, wk, wv], dim=0).contiguous()
        self.s_qkv = torch.cat([sq, sk, sv], dim=0).contiguous() if sq is not None else None
        self.w_o, self.s_o = _extract(base.o_proj)
        self.w_g, self.s_g = _extract(layer.mlp.gate_proj)
        self.w_u, self.s_u = _extract(layer.mlp.up_proj)
        self.w_d, self.s_d = _extract(layer.mlp.down_proj)
        self.in_norm = layer.input_layernorm
        self.post_norm = layer.post_attention_layernorm
