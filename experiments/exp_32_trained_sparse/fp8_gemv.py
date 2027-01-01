"""Row-invariant split-K FP8 (W8A16) skinny GEMM for M = 1..16 rows: drop-in for exp 31 fused_rows' fused_linear /
fused_gate_up_silu, built to stream FP8 weights closer to H100 HBM bandwidth.

y[t, n] = bf16(scale[n] * sum_k x[t, k] * w[n, k])  (+ res[t, n] in fp32, then bf16), x BF16 [T, K], w FP8 E4M3 [N, K]
gate_up: y = bf16(bf16(silu(bf16(g))) * bf16(u)) with g, u as above (the exact exp 31 epilogue).

Why it is faster: exp 31's kernels launch N / BN CTAs that each stream a full K row block, so o_proj / down_proj /
qkv (N = 4096-6144) run only 64-96 CTAs on 132 SMs (~1.6 TB/s measured). Here each column tile's K range is split
over SPLIT CTAs. Each split stores its fp32 partial, bumps a per-tile counter, and the CTA that arrives last sums the
SPLIT partials in split order 0..SPLIT-1 and runs the epilogue: deterministic, one launch, no reduce kernel.

Row invariance (exp 31's lossless guarantee): rows are padded to one 16-row MMA tile, a row's products never mix
with other rows, and the tile config (BN, BK, SPLIT, warps, stages) is a fixed function of the weight shape, never
of T, so row t of a T-row call is bit-identical to the 1-row call on that row for every T in 1..16.

  y = fp8_linear(x, w_u8, scale, res=None)
  y = fp8_gate_up_silu(x, wg_u8, sg, wu_u8, su)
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

# (kind, N, K) -> (BN, BK, SPLIT, num_warps, num_stages). From the H100 sweep (bench_fp8_gemv.py, Fir job 11655742):
# Nemotron-8B qkv, o, gate_up, down, lm_head.
CONFIGS = {
    ("lin", 6144, 4096): (32, 256, 4, 4, 3),
    ("lin", 4096, 4096): (32, 256, 4, 4, 3),
    ("gate_up", 14336, 4096): (64, 128, 1, 4, 4),
    ("lin", 4096, 14336): (32, 128, 6, 4, 3),
    ("lin", 128256, 4096): (32, 256, 1, 4, 3),
}
DEFAULT_LIN = (64, 256, 0, 4, 4)      # SPLIT 0 = pick so that tiles * SPLIT ~ 2 waves of the SMs
DEFAULT_GU = (32, 256, 0, 4, 4)


if _HAS_TRITON:
    @triton.jit
    def _w_to_bf16(wb, NATIVE: tl.constexpr):
        if NATIVE:
            return wb.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        return _e4m3_to_f32(wb).to(tl.bfloat16)

    @triton.jit
    def _splitk_kernel(X, W, S, W2, S2, RES, Y, WS, WS2, CNT, G, EPS, T, N, K, KCH, SPLIT, sxt, swn, syt,
                       NATIVE: tl.constexpr, HAS_RES: tl.constexpr, GATE_UP: tl.constexpr,
                       TP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, EVEN: tl.constexpr,
                       HAS_NORM: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        cols = pid_n * BN + tl.arange(0, BN)
        cok = cols < N
        ts = tl.arange(0, TP)
        tok = ts < T
        k_lo = pid_k * KCH
        k_hi = tl.minimum(k_lo + KCH, K)
        acc = tl.zeros((TP, BN), tl.float32)
        acc2 = tl.zeros((TP, BN), tl.float32)
        if HAS_NORM:                         # fused RMSNorm prologue: each CTA reduces its rows' full sum of squares
            ss = tl.zeros((TP,), tl.float32)
            for n0 in range(0, K, BK):
                kn = n0 + tl.arange(0, BK)
                xv = tl.load(X + ts[:, None] * sxt + kn[None, :], tok[:, None] & (kn < K)[None, :],
                             other=0).to(tl.float32)
                ss += tl.sum(xv * xv, 1)
            inv = 1.0 / tl.sqrt(ss / K + EPS)
        for k0 in range(k_lo, k_hi, BK):
            ks = k0 + tl.arange(0, BK)
            kok = ks < k_hi
            woff = cols[:, None].to(tl.int64) * swn + ks[None, :]
            if EVEN:                                               # N % BN == 0 and the K chunks tile K exactly:
                x = tl.load(X + ts[:, None] * sxt + ks[None, :], tok[:, None], other=0).to(tl.bfloat16)
                wb = tl.load(W + woff)                             # unmasked -> 16-byte vector loads
                if GATE_UP:
                    wb2 = tl.load(W2 + woff)
            else:
                x = tl.load(X + ts[:, None] * sxt + ks[None, :], tok[:, None] & kok[None, :], other=0).to(tl.bfloat16)
                wmask = cok[:, None] & kok[None, :]
                wb = tl.load(W + woff, wmask, other=0)
                if GATE_UP:
                    wb2 = tl.load(W2 + woff, wmask, other=0)
            if HAS_NORM:                     # HF LlamaRMSNorm numerics: normalize in fp32, cast, then * weight
                g = tl.load(G + ks, kok, other=0).to(tl.float32)
                xn = (x.to(tl.float32) * inv[:, None]).to(tl.bfloat16).to(tl.float32)
                x = (g[None, :] * xn).to(tl.bfloat16)
            acc += tl.dot(x, tl.trans(_w_to_bf16(wb, NATIVE)))
            if GATE_UP:
                acc2 += tl.dot(x, tl.trans(_w_to_bf16(wb2, NATIVE)))
        last = pid_k >= 0                                         # tensor bool (True) on every path
        if SPLIT > 1:
            off = (pid_k * TP + ts[:, None]) * N + cols[None, :]
            tl.store(WS + off, acc, mask=cok[None, :])
            if GATE_UP:
                tl.store(WS2 + off, acc2, mask=cok[None, :])
            tl.debug_barrier()                                   # every warp's partial is written ...
            done = tl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu")   # ... before this release
            last = done == SPLIT - 1
            if last:
                tl.debug_barrier()
                acc = tl.zeros((TP, BN), tl.float32)
                acc2 = tl.zeros((TP, BN), tl.float32)
                for s in range(0, SPLIT):                        # fixed split order: deterministic sum
                    o = (s * TP + ts[:, None]) * N + cols[None, :]
                    acc += tl.load(WS + o, mask=cok[None, :], other=0.0, cache_modifier=".cg")
                    if GATE_UP:
                        acc2 += tl.load(WS2 + o, mask=cok[None, :], other=0.0, cache_modifier=".cg")
                tl.atomic_xchg(CNT + pid_n, 0, sem="relaxed", scope="gpu")   # re-arm for the next call
        if last:
            omask = tok[:, None] & cok[None, :]
            if GATE_UP:
                g = (acc * tl.load(S + cols, cok, other=0)[None, :]).to(Y.dtype.element_ty).to(tl.float32)
                u = (acc2 * tl.load(S2 + cols, cok, other=0)[None, :]).to(Y.dtype.element_ty).to(tl.float32)
                sg = (g * tl.sigmoid(g)).to(Y.dtype.element_ty).to(tl.float32)
                out = (sg * u).to(Y.dtype.element_ty)
            else:
                out = (acc * tl.load(S + cols, cok, other=0)[None, :]).to(Y.dtype.element_ty)
                if HAS_RES:
                    r = tl.load(RES + ts[:, None] * syt + cols[None, :], omask, other=0)
                    out = (r.to(tl.float32) + out.to(tl.float32)).to(Y.dtype.element_ty)
            tl.store(Y + ts[:, None] * syt + cols[None, :], out, omask)


_SMS = {}
_DEFAULT_CNT = {}


class SplitKCounters:
    """Tile semaphores for the split-K reduction. Each launch bumps one int32 counter per column tile and the CTA
    that arrives last resets it to 0, so the buffer is all-zero between launches.

    Contract: launches that share one SplitKCounters must be stream-ordered (one CUDA stream, or one linear chain of
    graph nodes). Two launches running concurrently on the same counters would mix their tickets. Give each
    concurrent user (each decoder, each stream, each graph that may replay concurrently with another) its own
    instance. A kernel that dies mid-flight leaves a sticky CUDA error, so the context, counters included, is
    unusable anyway; `clean()` / `reset()` are there for checks and for recovering from a host-side abort between
    launches."""

    def __init__(self, device, n=1 << 15):
        self.buf = torch.zeros(n, dtype=torch.int32, device=device)

    def get(self, n):
        if self.buf.numel() < n:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("fp8_gemv: counter buffer too small; grow it before CUDA graph capture")
            self.buf = torch.zeros(max(n, 2 * self.buf.numel()), dtype=torch.int32, device=self.buf.device)
        return self.buf

    def clean(self):
        return bool((self.buf == 0).all())

    def reset(self):
        self.buf.zero_()


def default_counters(dev):
    """Counters private to (device, current stream): launches on different streams never share them. Graph
    captures use the capture stream's own instance (created inside the capture if needed: its zero-fill is then a
    graph node). Graphs captured on the SAME capture stream that may replay concurrently must pass their own
    SplitKCounters instead."""
    dev = torch.device(dev)
    key = (dev.index if dev.index is not None else torch.cuda.current_device(),
           torch.cuda.current_stream(dev).cuda_stream)
    c = _DEFAULT_CNT.get(key)
    if c is None:
        c = _DEFAULT_CNT[key] = SplitKCounters(dev)
    return c


def _sms(dev):
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _SMS[dev]


def plan(kind, n, k, dev):
    """Fixed tile config for a weight shape (never depends on T): (BN, BK, SPLIT, warps, stages, KCH)."""
    bn, bk, split, warps, stages = CONFIGS.get((kind, n, k), DEFAULT_GU if kind == "gate_up" else DEFAULT_LIN)
    tiles = triton.cdiv(n, bn)
    if split == 0:
        split = max(1, min(16, (2 * _sms(dev)) // max(tiles, 1), triton.cdiv(k, 4 * bk)))
    kch = triton.cdiv(triton.cdiv(k, split), bk) * bk
    split = triton.cdiv(k, kch)
    return bn, bk, split, warps, stages, kch


def _launch(kind, x, w, s, w2, s2, res, cfg=None, counters=None, norm=None):
    t, k = x.shape
    n = w.shape[0]
    if t > TP:
        raise ValueError(f"fp8_gemv handles T <= {TP} rows, got {t}")
    if x.stride(1) != 1 or w.stride(1) != 1:
        raise ValueError("x and w must be row-major contiguous in K")
    dev = x.device
    bn, bk, split, warps, stages, kch = cfg or plan(kind, n, k, dev)
    y = torch.empty(t, n, device=dev, dtype=x.dtype)
    tiles = triton.cdiv(n, bn)
    gu = kind == "gate_up"
    if split > 1:
        ws = torch.empty(split * TP * n, device=dev, dtype=torch.float32)
        ws2 = torch.empty(split * TP * n, device=dev, dtype=torch.float32) if gu else ws
        cnt = (counters or default_counters(dev)).get(tiles)
    else:
        ws = ws2 = y
        cnt = (counters or default_counters(dev)).buf        # SPLIT == 1 never touches the counters
    native = torch.cuda.get_device_capability(dev) >= (8, 9)
    even = n % bn == 0 and k % kch == 0 and kch % bk == 0 and w.stride(0) % 16 == 0
    has_res = res is not None
    if norm is not None and (x.dtype != torch.bfloat16 or norm[0].shape != (k,)):
        raise ValueError("fused RMSNorm needs BF16 x and a [K] norm weight")
    g, eps = norm if norm is not None else (x, 0.0)
    _splitk_kernel[(tiles, split)](
        x, w, s, w2 if gu else w, s2 if gu else s, res if has_res else y, y, ws, ws2, cnt, g, float(eps),
        t, n, k, kch, split, x.stride(0), w.stride(0), y.stride(0),
        NATIVE=native, HAS_RES=has_res, GATE_UP=gu, TP=TP, BN=bn, BK=bk, EVEN=even, HAS_NORM=norm is not None,
        num_warps=warps, num_stages=stages)
    return y


def fp8_linear(x, w, scale, res=None, cfg=None, counters=None, norm=None):
    """x [T, K] BF16 (T <= 16), w [N, K] FP8 bits (uint8), scale [N] fp32 -> [T, N] BF16 (+ res [T, N]).
    `counters`: a SplitKCounters owned by the caller (see its contract); default: one per (device, stream).
    `norm` = (weight [K] BF16, eps): apply LlamaRMSNorm to x inside the kernel (replaces rms_rows + this call)."""
    return _launch("lin", x, w, scale, None, None, res, cfg, counters, norm)


def fp8_gate_up_silu(x, wg, sg, wu, su, cfg=None, counters=None, norm=None):
    """x [T, K] BF16 (T <= 16) -> silu(x @ wg.T) * (x @ wu.T) [T, N] BF16, one launch."""
    if wg.shape != wu.shape or wg.stride() != wu.stride():
        raise ValueError("gate and up weights must have the same shape and layout")
    return _launch("gate_up", x, wg, sg, wu, su, None, cfg, counters, norm)
