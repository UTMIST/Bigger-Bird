"""INT4 (W4A16, group 128, asymmetric) multi-row linears for the FastSpec DRAFT forward (T <= 16 rows).

Weights use exp 26's `Int4Weight` layout (uint8 codes [N, K/2]; inside each 128-channel group byte i holds channel i
in the low nibble and channel 64 + i in the high nibble; fp16 scale / zero [N, K/128]; w = (code - zero) * scale).
They are quantized RTN from the decoder's own FP8 weights (dequantized), so no BF16 checkpoint copy is needed.

Same epilogues as fused_rows.py's FP8 kernels: plain, + residual, and gate/up + SiLU * mul in one kernel. Per group:
    y[t, n] += s[n, g] * (sum_k code[n, k] x[t, k] - z[n, g] * sum_k x[t, k])
so the MMA runs on raw codes (exact 0..15 in FP16). Only the draft uses these weights; the FP8 target verifies every
token, so the decoder's output is unchanged (lossless).
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ModuleNotFoundError as e:
    if e.name != "triton":
        raise
    triton = tl = None
    _HAS_TRITON = False

from experiments.exp_26_int4_draft.quant import GROUP, Int4Weight, rtn_quantize

TP = 16


if _HAS_TRITON:
    from experiments.exp_26_int4_draft.kernel import _unpack

    def _cfgs():
        return [triton.Config({"BN": bn, "GPI": gpi}, num_warps=w, num_stages=s)
                for bn in (32, 64, 128) for gpi in (1, 2) for w in (4, 8) for s in (3, 4, 5)]

    @triton.jit
    def _grp(X, C, S, Z, g, ts, tok, cols, cok, ii, sxt, NG: tl.constexpr, K: tl.constexpr):
        """Contribution [TP, BN] (FP32) of group g."""
        b = tl.load(C + cols[:, None].to(tl.int64) * (K // 2) + g * 64 + ii[None, :], cok[:, None], other=0)
        lo, hi = _unpack(b)                                                       # [BN, 64] fp16 0..15
        xl = tl.load(X + ts[:, None] * sxt + g * 128 + ii[None, :], tok[:, None], other=0).to(tl.float16)
        xh = tl.load(X + ts[:, None] * sxt + g * 128 + 64 + ii[None, :], tok[:, None], other=0).to(tl.float16)
        xs = tl.sum(xl.to(tl.float32), 1) + tl.sum(xh.to(tl.float32), 1)          # [TP]
        d = tl.dot(xl, tl.trans(lo)) + tl.dot(xh, tl.trans(hi))                   # [TP, BN]
        s = tl.load(S + cols * NG + g, cok, other=0).to(tl.float32)
        z = tl.load(Z + cols * NG + g, cok, other=0).to(tl.float32)
        return (d - xs[:, None] * z[None, :]) * s[None, :]

    @triton.autotune(configs=_cfgs(), key=["N", "K", "MODE"])
    @triton.jit
    def _w4_rows_kernel(X, C, S, Z, C2, S2, Z2, RES, Y, T, N, sxt, syt,
                        K: tl.constexpr, MODE: tl.constexpr, TP: tl.constexpr, BN: tl.constexpr, GPI: tl.constexpr):
        """MODE 0: Y = X W^T; 1: Y = RES + X W^T; 2: Y = silu(X W^T) * (X W2^T) (W = gate, W2 = up)."""
        pid = tl.program_id(0)
        cols = pid * BN + tl.arange(0, BN)
        cok = cols < N
        ts = tl.arange(0, TP)
        tok = ts < T
        ii = tl.arange(0, 64)
        NG: tl.constexpr = K // 128
        acc = tl.zeros((TP, BN), tl.float32)
        acc2 = tl.zeros((TP, BN), tl.float32)
        for g0 in range(0, NG, GPI):
            for j in tl.static_range(GPI):
                acc += _grp(X, C, S, Z, g0 + j, ts, tok, cols, cok, ii, sxt, NG, K)
                if MODE == 2:
                    acc2 += _grp(X, C2, S2, Z2, g0 + j, ts, tok, cols, cok, ii, sxt, NG, K)
        msk = tok[:, None] & cok[None, :]
        if MODE == 2:
            gb = acc.to(Y.dtype.element_ty).to(tl.float32)
            ub = acc2.to(Y.dtype.element_ty).to(tl.float32)
            out = ((gb * tl.sigmoid(gb)).to(Y.dtype.element_ty).to(tl.float32) * ub).to(Y.dtype.element_ty)
        elif MODE == 1:
            r = tl.load(RES + ts[:, None] * syt + cols[None, :], msk, other=0)
            out = (r.to(tl.float32) + acc.to(Y.dtype.element_ty).to(tl.float32)).to(Y.dtype.element_ty)
        else:
            out = acc.to(Y.dtype.element_ty)
        tl.store(Y + ts[:, None] * syt + cols[None, :], out, msk)


if _HAS_TRITON:
    def _cfgs2():
        return [triton.Config({"BN": bn, "GPI": gpi}, num_warps=w, num_stages=st)
                for bn in (16, 32, 64) for gpi in (2, 4) for w in (4, 8) for st in (3, 4, 5)]

    @triton.jit
    def _deq(C, SM, g0, rows, rok, N, K: tl.constexpr, GPI: tl.constexpr, BN: tl.constexpr):
        """[BN, GPI*64] codes of groups g0..g0+GPI-1 -> FP16 (lo, hi) weights = code * s + m (m = -zero * s)."""
        cc = tl.arange(0, GPI * 64)
        b = tl.load(C + rows[:, None].to(tl.int64) * (K // 2) + g0 * 64 + cc[None, :], rok[:, None], other=0)
        lo, hi = _unpack(b)
        gj = tl.arange(0, GPI)
        so = (g0 + gj)[None, :] * N + rows[:, None]                               # [BN, GPI], group-major
        sc = tl.load(SM + 2 * so, rok[:, None], other=0)
        mm = tl.load(SM + 2 * so + 1, rok[:, None], other=0)
        sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (BN, GPI, 64)), (BN, GPI * 64))
        mm = tl.reshape(tl.broadcast_to(mm[:, :, None], (BN, GPI, 64)), (BN, GPI * 64))
        return lo * sc + mm, hi * sc + mm

    @triton.autotune(configs=_cfgs2(), key=["N", "K", "MODE"])
    @triton.jit
    def _w4_rows_v2(X, C, SM, C2, SM2, RES, Y, T, N, sxt, syt,
                    K: tl.constexpr, MODE: tl.constexpr, TP: tl.constexpr, BN: tl.constexpr, GPI: tl.constexpr):
        """Dequantize-in-registers variant: one K = 64 * GPI FP16 dot per half per iteration, FP32 accumulation."""
        pid = tl.program_id(0)
        rows = pid * BN + tl.arange(0, BN)
        rok = rows < N
        ts = tl.arange(0, TP)
        tok = ts < T
        cc = tl.arange(0, GPI * 64)
        xoff = (cc // 64) * 128 + cc % 64
        NG: tl.constexpr = K // 128
        acc = tl.zeros((TP, BN), tl.float32)
        acc2 = tl.zeros((TP, BN), tl.float32)
        for g0 in tl.range(0, NG, GPI):
            xp = X + ts[:, None] * sxt + g0 * 128 + xoff[None, :]
            xl = tl.load(xp, tok[:, None], other=0).to(tl.float16)
            xh = tl.load(xp + 64, tok[:, None], other=0).to(tl.float16)
            wl, wh = _deq(C, SM, g0, rows, rok, N, K, GPI, BN)
            acc = tl.dot(xl, tl.trans(wl), acc)
            acc = tl.dot(xh, tl.trans(wh), acc)
            if MODE == 2:
                ul, uh = _deq(C2, SM2, g0, rows, rok, N, K, GPI, BN)
                acc2 = tl.dot(xl, tl.trans(ul), acc2)
                acc2 = tl.dot(xh, tl.trans(uh), acc2)
        msk = tok[:, None] & rok[None, :]
        if MODE == 2:
            gb = acc.to(Y.dtype.element_ty).to(tl.float32)
            ub = acc2.to(Y.dtype.element_ty).to(tl.float32)
            out = ((gb * tl.sigmoid(gb)).to(Y.dtype.element_ty).to(tl.float32) * ub).to(Y.dtype.element_ty)
        elif MODE == 1:
            r = tl.load(RES + ts[:, None] * syt + rows[None, :], msk, other=0)
            out = (r.to(tl.float32) + acc.to(Y.dtype.element_ty).to(tl.float32)).to(Y.dtype.element_ty)
        else:
            out = acc.to(Y.dtype.element_ty)
        tl.store(Y + ts[:, None] * syt + rows[None, :], out, msk)


class W4Mat:
    """Int4Weight + group-major interleaved FP16 (scale, -zero * scale) [K/128, N, 2] for _w4_rows_v2."""

    def __init__(self, w: Int4Weight):
        self.w = w
        self.codes = w.codes
        self.shape = w.shape
        s = w.scale.float()
        self.sm = torch.stack([s, -w.zero.float() * s], -1).transpose(0, 1).contiguous().half()

    @property
    def nbytes(self):
        return self.codes.numel() + 2 * self.sm.numel()

    def dequantize(self, dtype=torch.float16):
        """What the v2 kernel computes: FP16 code * s + m."""
        n, k = self.shape
        from experiments.exp_26_int4_draft.quant import unpack
        q = unpack(self.codes).half().view(n, k // GROUP, GROUP)
        sm = self.sm.transpose(0, 1)                                       # [N, NG, 2]
        return (q * sm[..., 0:1] + sm[..., 1:2]).view(n, k).to(dtype)


VERSION = 2


def _launch(x, w, res=None, w2=None):
    t, k = x.shape
    n = w.shape[0]
    assert t <= TP and k == w.shape[1] and k % GROUP == 0 and x.stride(-1) == 1
    y = torch.empty(t, n, device=x.device, dtype=x.dtype)
    mode = 2 if w2 is not None else (1 if res is not None else 0)
    o = w2 if w2 is not None else w
    if isinstance(w, W4Mat):
        _w4_rows_v2[lambda m: (triton.cdiv(n, m["BN"]),)](
            x, w.codes, w.sm, o.codes, o.sm, res if res is not None else y, y, t, n, x.stride(0), y.stride(0),
            k, mode, TP)
        return y
    _w4_rows_kernel[lambda m: (triton.cdiv(n, m["BN"]),)](
        x, w.codes, w.scale, w.zero, o.codes, o.scale, o.zero, res if res is not None else y, y, t, n,
        x.stride(0), y.stride(0), k, mode, TP)
    return y


def w4_linear(x, w: Int4Weight, res=None):
    """x [T, K] BF16 (T <= 16) -> x @ dequant(w)^T (+ res) [T, N] BF16."""
    return _launch(x, w, res=res)


def w4_gate_up_silu(x, wg: Int4Weight, wu: Int4Weight):
    return _launch(x, wg, w2=wu)


def w4_reference(x, w, res=None):
    y = x.to(torch.float16).float() @ w.dequantize(torch.float32).float().t()
    if res is not None:
        y = res.float() + y.to(x.dtype).float()
    return y.to(x.dtype)


def _dense(w, s):
    """FP8 uint8 [N, K] + per-row scale [N] (or BF16 weight, s None) -> FP32 [N, K] on the same device."""
    if s is None:
        return w.float()
    return w.view(torch.float8_e4m3fn).float() * s.float()[:, None]


def quantize_fp8(w, s, chunk=4096, mat=False):
    """RTN g128 INT4 of the dequantized FP8 weight, in row chunks (bounded FP32 scratch). mat: W4Mat (v2 kernel)."""
    parts = [rtn_quantize(_dense(w[i:i + chunk], None if s is None else s[i:i + chunk]))
             for i in range(0, w.shape[0], chunk)]
    q = Int4Weight(torch.cat([p.codes for p in parts]), torch.cat([p.scale for p in parts]),
                   torch.cat([p.zero for p in parts]), (w.shape[0], w.shape[1]))
    return W4Mat(q) if mat else q


class W4DraftLayer:
    """INT4 copies of one layer's linears for the draft. mlp_only=True keeps q/k/v/o FP8 (from `fw`)."""

    def __init__(self, fw, mlp_only=False, mat=VERSION == 2):
        self.mlp_only = mlp_only
        if not mlp_only:
            self.qkv = quantize_fp8(fw.w_qkv, fw.s_qkv, mat=mat)
            self.o = quantize_fp8(fw.w_o, fw.s_o, mat=mat)
        self.g = quantize_fp8(fw.w_g, fw.s_g, mat=mat)
        self.u = quantize_fp8(fw.w_u, fw.s_u, mat=mat)
        self.d = quantize_fp8(fw.w_d, fw.s_d, mat=mat)

    @property
    def nbytes(self):
        ws = [self.g, self.u, self.d] + ([] if self.mlp_only else [self.qkv, self.o])
        return sum(w.nbytes for w in ws)
