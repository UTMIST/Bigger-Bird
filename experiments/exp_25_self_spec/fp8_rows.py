"""Row-count-invariant linears and RMSNorm for a few rows (the T = gamma + 1 rows of a self-speculative verify).

Two uses:
1. Speed. bigger_bird.runtime.fp8.FP8Linear reads FP8 weights directly for one token (bigger_bird/kernels/fp8_gemv.py) but, for more rows,
   converts the whole weight to BF16 and runs a BF16 GEMM: a verify of 3-5 rows then moves ~3x the bytes of a
   one-token step (H100, 128K: verify of 3 rows 19.6 ms vs 13.7 ms for a plain step). `rows_linear` reads each weight
   tile once for all T <= 16 rows.
2. Losslessness. cuBLAS / FP8 GEMV / torch reductions pick different kernels for 1 row and for T rows, so the verify's
   k / v and logits differ from the plain step's in the last BF16 bits; through the 4-bit codes that drifts the cache
   (8-14% of codes differ after a few dozen tokens on Nemotron-8B) and can flip a later argmax by ~0.5 logits.
   `rows_linear` always pads the rows to 16 and runs one fixed tile configuration per weight shape (autotuned once per
   (N, K), not per T), and `rms_rows` reduces each row in one program, so a row's result does not depend on how many
   other rows share the call: the plain step (1 row) and the verify (T rows) compute bit-identical linears / norms.

Weights: FP8Linear (E4M3 bits + row scales, converted to BF16 in registers: exact) or a plain BF16 / FP16 nn.Linear.
"""
import torch
import triton
import triton.language as tl

from bigger_bird.kernels.fp8_gemv import _e4m3_to_f32

TP = 16                 # rows are always padded to one 16-row MMA tile


@triton.autotune(configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=s)
                          for bn in (16, 32, 64) for bk in (128, 256) for s in (2, 3, 4)],
                 key=["N", "K", "FP8"])
@triton.jit
def _rows(X, W, S, Y, T, N, K, sxt, swn, syt, FP8: tl.constexpr, NATIVE: tl.constexpr, TP: tl.constexpr,
          BN: tl.constexpr, BK: tl.constexpr):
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
    tl.store(Y + ts[:, None] * syt + cols[None, :], acc.to(Y.dtype.element_ty), tok[:, None] & cok[None, :])


def rows_linear(x, w, scale=None):
    """x [..., T, K] (T <= 16, BF16), w [N, K]: FP8 E4M3 bits as uint8 with `scale` [N] FP32, or BF16 / FP16 ->
    [..., T, N] in x's dtype. Autotuned per (N, K) on first use: call once outside CUDA-graph capture."""
    n, k = w.shape
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    t = x2.shape[0]
    if t > TP or w.stride(1) != 1:
        raise ValueError("rows_linear: <= 16 rows and row-major weights")
    fp8 = scale is not None
    y = torch.empty(t, n, device=x.device, dtype=x.dtype)
    native = torch.cuda.get_device_capability(x.device) >= (8, 9)
    _rows[lambda meta: (triton.cdiv(n, meta["BN"]),)](x2, w, scale if fp8 else w, y, t, n, k, x2.stride(0),
                                                      w.stride(0), y.stride(0), fp8, native, TP)
    return y.view(*lead, n)


def fp8_rows(x, w_u8, scale):
    """FP8 weights: see rows_linear."""
    return rows_linear(x, w_u8, scale)


def _rows_of(x):
    return x.numel() // x.shape[-1]


def linear(mod, x, invariant=False):
    """mod(x) for a decoder projection / lm_head. invariant: route FP8Linear and BF16 / FP16 nn.Linear through
    rows_linear for any 1..16 rows (row-count invariant); otherwise only FP8Linear on 2..16 rows (speed)."""
    from bigger_bird.runtime.fp8 import FP8Linear
    t = _rows_of(x)
    if x.is_cuda and t <= TP and (invariant or t > 1):
        if isinstance(mod, FP8Linear):
            y = rows_linear(x, mod.weight_fp8.view(torch.uint8), mod.weight_scale)
            return y if mod.bias is None else y + mod.bias
        if invariant and type(mod) is torch.nn.Linear and mod.weight.dtype in (torch.bfloat16, torch.float16):
            y = rows_linear(x, mod.weight)
            return y if mod.bias is None else y + mod.bias
    return mod(x)


def mlp(m, x, invariant=False):
    """LlamaMLP forward through `linear` (when its projections are FP8Linear, or with `invariant`)."""
    from bigger_bird.runtime.fp8 import FP8Linear
    if x.is_cuda and (invariant or isinstance(getattr(m, "gate_proj", None), FP8Linear)) and hasattr(m, "act_fn"):
        return linear(m.down_proj, m.act_fn(linear(m.gate_proj, x, invariant)) * linear(m.up_proj, x, invariant),
                      invariant)
    return m(x)


@triton.jit
def _rms(X, W, Y, H, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    ok = i < H
    x = tl.load(X + r * H + i, ok, other=0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, 0) / H + eps)
    y = (x * inv).to(Y.dtype.element_ty).to(tl.float32)            # HF: normalize in FP32, cast, then * weight
    w = tl.load(W + i, ok, other=0).to(tl.float32)
    tl.store(Y + r * H + i, (w * y).to(Y.dtype.element_ty), ok)


def rms_rows(norm, x):
    """HF LlamaRMSNorm(x) with one program per row (row-count invariant). x [..., H] BF16 / FP16, H <= 16384."""
    h = x.shape[-1]
    x2 = x.reshape(-1, h).contiguous()
    y = torch.empty_like(x2)
    eps = getattr(norm, "variance_epsilon", None) or getattr(norm, "eps", 1e-6)
    _rms[(x2.shape[0],)](x2, norm.weight, y, h, float(eps), triton.next_power_of_2(h), num_warps=8)
    return y.view(x.shape)
