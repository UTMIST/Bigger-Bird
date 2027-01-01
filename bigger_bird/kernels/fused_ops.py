"""Fused Triton kernels for the memory-bound parts of a Llama layer at long-context prefill.

The prefill profile at ~127K tokens (experiments/prefill/prefill_profile.py, H100) spent 1.26 s of 5.73 s in elementwise work
done as chains of separate PyTorch kernels: RMSNorm (FP32 upcast, pow, mean, rsqrt, two multiplies), RoPE
(`x * cos + rotate_half(x) * sin`: a cat, a negation and four products/sums) and SiLU(gate) * up. Each kernel here
reads its inputs once and writes its output once.

Each kernel follows HF's BF16 rounding steps: every intermediate HF rounds to the input dtype is rounded at the same
point, with FP32 arithmetic in between, IEEE division (div_rn) and libdevice exp / rsqrt. The only possible difference
is the summation order of RMSNorm's mean of squares, so outputs are equal to HF or differ by one BF16 ulp in rare
elements (tests/test_fused_ops.py checks this).

  rmsnorm(x, weight, eps)            -> new tensor, = LlamaRMSNorm
  rope_(x, cos, sin)                 -> x rotated in place, = apply_rotary_pos_emb on one tensor (x [b, h, t, d] view)
  silu_mul_(gate, up)                -> gate := silu(gate) * up in place, = LlamaMLP's act_fn(gate) * up
  quant_rows_fp8(x)                  -> (FP8 E4M3 [m, k], FP32 scales [m, 1]): per-row absmax scaling for
                                        torch._scaled_mm (bigger_bird/runtime/fp8.py, W8A8 prefill)
"""
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:                                     # older Triton
    from triton.language.extra.cuda import libdevice

FP8_MAX = 448.0


@triton.jit
def _rmsnorm(X, W, Y, sx, sy, N, inv_n, eps, BLOCK: tl.constexpr, BF16: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + row * sx + cols, m, other=0.).to(tl.float32)
    var = tl.sum(x * x, 0) * inv_n                       # torch's mean: sum * (1 / N)
    y = _round(x * libdevice.rsqrt(var + eps), BF16)
    w = tl.load(W + cols, m, other=0.)
    tl.store(Y + row * sy + cols, (w.to(tl.float32) * y).to(Y.dtype.element_ty), m)


def rmsnorm(x, weight, eps):
    """LlamaRMSNorm on the last dim of x (BF16/FP16, last dim contiguous); weight in x's dtype."""
    n = x.shape[-1]
    x2 = x.reshape(-1, n)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    block = triton.next_power_of_2(n)
    _rmsnorm[(x2.shape[0],)](x2, weight, y, x2.stride(0), n, n, 1.0 / n, eps, block, x.dtype == torch.bfloat16,
                             num_warps=8 if block >= 4096 else 4)
    return y


@triton.jit
def _round(x, BF16: tl.constexpr):
    """FP32 -> the nearest-even value of the input dtype, kept as FP32. For BF16 this is done on the bits: a plain
    `.to(bf16).to(fp32)` round trip can be folded away by the compiler, which leaves the FP32 value."""
    if BF16:
        b = x.to(tl.int32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
        return b.to(tl.float32, bitcast=True)
    else:
        return x.to(tl.float16).to(tl.float32)


@triton.jit
def _rope(X, C, S, sxt, sxh, sct, H, HALF: tl.constexpr, BH: tl.constexpr, BF16: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BH)[:, None]
    j = tl.arange(0, HALF)[None, :]
    hm = h < H
    p = X + t * sxt + h * sxh + j
    x1 = tl.load(p, hm, other=0.)
    x2 = tl.load(p + HALF, hm, other=0.)
    c1 = tl.load(C + t * sct + j).to(tl.float32)
    c2 = tl.load(C + t * sct + HALF + j).to(tl.float32)
    s1 = tl.load(S + t * sct + j).to(tl.float32)
    s2 = tl.load(S + t * sct + HALF + j).to(tl.float32)
    f1, f2 = x1.to(tl.float32), x2.to(tl.float32)
    # HF: x * cos + cat(-x2, x1) * sin, every product and the sum rounded to the input dtype.
    o1 = _round(f1 * c1, BF16) + _round(-f2 * s1, BF16)
    o2 = _round(f2 * c2, BF16) + _round(f1 * s2, BF16)
    tl.store(p, o1.to(x1.dtype), hm)
    tl.store(p + HALF, o2.to(x1.dtype), hm)


def rope_(x, cos, sin):
    """x [1, h, t, d] (any strides with a contiguous last dim, e.g. the transposed projection output) rotated in
    place; cos / sin [1, t, d] in x's dtype, as LlamaRotaryEmbedding returns them. Returns x."""
    b, h, t, d = x.shape
    if b != 1 or x.stride(-1) != 1 or d & (d - 1):
        raise ValueError("rope_ needs batch 1, a contiguous last dim and a power-of-two head dim")
    c, s = cos.reshape(t, d), sin.reshape(t, d)
    if c.stride(-1) != 1 or s.stride() != c.stride():
        c, s = c.contiguous(), s.contiguous()
    _rope[(t,)](x, c, s, x.stride(2), x.stride(1), c.stride(0), h, d // 2, triton.next_power_of_2(h),
                x.dtype == torch.bfloat16, num_warps=4)
    return x


@triton.jit
def _silu_mul(G, U, NUMEL, BLOCK: tl.constexpr, BF16: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < NUMEL
    g = tl.load(G + i, m, other=0.)
    u = tl.load(U + i, m, other=0.)
    gf = g.to(tl.float32)
    a = _round(libdevice.div_rn(gf, 1.0 + libdevice.exp(-gf)), BF16)          # torch silu, rounded
    tl.store(G + i, (a * u.to(tl.float32)).to(g.dtype), m)


def silu_mul_(gate, up):
    """gate := silu(gate) * up, in place (same shapes, both contiguous). Returns gate."""
    if gate.shape != up.shape or not (gate.is_contiguous() and up.is_contiguous()):
        raise ValueError("silu_mul_ needs contiguous tensors of one shape")
    n = gate.numel()
    block = 4096
    _silu_mul[(triton.cdiv(n, block),)](gate, up, n, block, gate.dtype == torch.bfloat16, num_warps=8)
    return gate


@triton.jit
def _quant_rows(X, Q, S, sx, sq, K, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = tl.zeros((BLOCK,), tl.float32)
    for k0 in range(0, K, BLOCK):
        ks = k0 + tl.arange(0, BLOCK)
        x = tl.load(X + row * sx + ks, ks < K, other=0.).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(x))
    scale = tl.maximum(tl.max(amax, 0), 1e-12) / 448.0
    inv = 1.0 / scale
    for k0 in range(0, K, BLOCK):
        ks = k0 + tl.arange(0, BLOCK)
        x = tl.load(X + row * sx + ks, ks < K, other=0.).to(tl.float32)
        q = tl.minimum(tl.maximum(x * inv, -448.0), 448.0)
        tl.store(Q + row * sq + ks, q.to(Q.dtype.element_ty), ks < K)
    tl.store(S + row, scale)


def quant_rows_fp8(x):
    """x [m, k] (last dim contiguous) -> (FP8 E4M3 [m, k] row-major, FP32 scales [m, 1]) with x ~= q * scale."""
    m, k = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    q = torch.empty(m, k, device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(m, 1, device=x.device, dtype=torch.float32)
    block = min(triton.next_power_of_2(k), 4096)
    _quant_rows[(m,)](x, q, s, x.stride(0), q.stride(0), k, block, num_warps=8)
    return q, s
