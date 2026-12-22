"""Triton W4A16 (group 128, asymmetric) GEMV / small GEMM: Y[M, N] = X[M, K] @ dequant(W)^T, M = 1..64.

Weights in the `quant.Int4Weight` layout: uint8 codes [N, K/2] (inside each 128-channel group, byte i holds channel
i low and channel 64 + i high), fp16 scale / zero [N, K/128].

Per group g:  y[m, n] += s[n, g] * (sum_k code[n, k] x[m, k] - z[n, g] * sum_k x[m, k])
so the inner product runs on raw codes (exact 0..15 in FP16), and the zero point costs one multiply per (row, group).

Unpack: FP16 magic-number trick (as exp 23's TurboKV kernel): prmt spreads 4 bytes into 16-bit lanes, lop3 computes
(x & 0x000F000F) | 0x64006400 = FP16 bit patterns of 1024 + code for two codes at once, sub.f16x2 removes the 1024.
3 instructions per pair of codes, no int -> float conversions.

Two paths (`w4_matmul` picks by M, Cfg.gemv_max_m):
  M <= 2 (`_w4_gemv`): CUDA-core multiply + reduce, like exp 22's fused BF16 / FP8 GEMVs. Each program owns BN output
      rows and loops over K in tiles of GB groups; [BN, GB, 64] code tiles unpacked once and reused for every row,
      FP32 accumulation. 600-710 GB/s at M = 1 on the 3080 (= the BF16 / FP8 GEMVs), 430-640 at M = 2.
  M >= 3 (`_w4_gemm`): tensor-core swap-AB: tl.dot([BN, 64] codes, [64, BM] activations) per half group,
      BM = 16 / 32 / 64. Covers the drafter's tree widths and small verify batches. Weaker (see README).
Both optionally split K across programs (SPLIT_K > 1, FP32 atomics into a zeroed buffer) for shapes with few rows.
Activations are BF16 or FP16 and are converted to FP16 in-register (exact for |x| < 65504 except below ~6e-5).
"""
import torch
import triton
import triton.language as tl

from experiments.exp_26_int4_draft.quant import GROUP, Int4Weight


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


# ------------------------------------------------------------------------------------------------- M = 1..MR (CUDA cores)
@triton.jit
def _w4_gemv(X, C, S, Z, Y, M, N, sxm, sym, K: tl.constexpr, MR: tl.constexpr, MRP: tl.constexpr, BN: tl.constexpr,
             GB: tl.constexpr, SPLIT_K: tl.constexpr, ATOMIC: tl.constexpr):
    """Each code tile is unpacked once and reused for all M <= MR activation rows (multiply + reduce)."""
    pid = tl.program_id(0)
    sk = tl.program_id(1)
    NG: tl.constexpr = K // 128
    G_PER: tl.constexpr = NG // SPLIT_K                 # groups of this split (host checks divisibility)
    rows = pid * BN + tl.arange(0, BN)
    rok = rows < N
    gi = tl.arange(0, GB)
    ii = tl.arange(0, 64)
    cols = tl.arange(0, MRP)
    acc = tl.zeros((BN, MRP), tl.float32)
    cbase = C + rows[:, None, None].to(tl.int64) * (K // 2)
    for g0 in range(sk * G_PER, (sk + 1) * G_PER, GB):
        gs = g0 + gi                                                       # [GB]
        gok = gs < (sk + 1) * G_PER
        b = tl.load(cbase + gs[None, :, None] * 64 + ii[None, None, :], rok[:, None, None] & gok[None, :, None],
                    other=0)                                               # [BN, GB, 64] uint8
        lo, hi = _unpack(b)
        lo = lo.to(tl.float32)
        hi = hi.to(tl.float32)
        so = rows[:, None] * NG + gs[None, :]
        m2 = rok[:, None] & gok[None, :]
        s = tl.load(S + so, m2, other=0).to(tl.float32)
        z = tl.load(Z + so, m2, other=0).to(tl.float32)
        xo = gs[:, None] * 128 + ii[None, :]
        for r in tl.static_range(MR):
            rk = gok[:, None] & (r < M)
            xl = tl.load(X + r * sxm + xo, rk, other=0).to(tl.float16).to(tl.float32)      # [GB, 64]
            xh = tl.load(X + r * sxm + xo + 64, rk, other=0).to(tl.float16).to(tl.float32)
            d = tl.sum(lo * xl[None, :, :] + hi * xh[None, :, :], 2)                       # [BN, GB]
            xs = tl.sum(xl + xh, 1)                                                          # [GB]
            part = tl.sum(s * (d - z * xs[None, :]), 1)                                      # [BN]
            acc += tl.where(cols[None, :] == r, part[:, None], 0.0)
    yp = Y + cols[None, :].to(tl.int64) * sym + rows[:, None]
    ok = rok[:, None] & (cols[None, :] < M)
    if ATOMIC:
        tl.atomic_add(yp, acc, ok)
    else:
        tl.store(yp, acc.to(Y.dtype.element_ty), ok)


# --------------------------------------------------------------------------------------------------------- M > 1
@triton.jit
def _w4_gemm(X, C, S, Z, Y, M, N, sxm, sym, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             SPLIT_K: tl.constexpr, ATOMIC: tl.constexpr, STAGES: tl.constexpr):
    """Swap-AB, one group per iteration: the raw codes (exact FP16 0..15, [BN, 64] K-contiguous as loaded) are the
    MMA A operand and the activations the B operand; zero point and scale are applied per (row, group) in FP32.
    (Dequantizing to FP16 first and running one dot over several groups measured 1.5-3x slower on the 3080.)"""
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    sk = tl.program_id(2)
    NG: tl.constexpr = K // 128
    G_PER: tl.constexpr = NG // SPLIT_K
    rows = pn * BN + tl.arange(0, BN)
    rok = rows < N
    ms = pm * BM + tl.arange(0, BM)
    mok = ms < M
    ii = tl.arange(0, 64)
    acc = tl.zeros((BN, BM), tl.float32)
    cbase = C + rows[:, None].to(tl.int64) * (K // 2) + ii[None, :]
    xbase = X + ms[:, None].to(tl.int64) * sxm + ii[None, :]
    for g in tl.range(sk * G_PER, (sk + 1) * G_PER, num_stages=STAGES):
        b = tl.load(cbase + g * 64, rok[:, None], other=0)                    # [BN, 64]
        lo, hi = _unpack(b)
        xl = tl.load(xbase + g * 128, mok[:, None], other=0).to(tl.float16)     # [BM, 64]
        xh = tl.load(xbase + g * 128 + 64, mok[:, None], other=0).to(tl.float16)
        xs = tl.sum(xl.to(tl.float32) + xh.to(tl.float32), 1)                 # [BM]
        s = tl.load(S + rows * NG + g, rok, other=0).to(tl.float32)
        z = tl.load(Z + rows * NG + g, rok, other=0).to(tl.float32)
        d = tl.dot(lo, tl.trans(xl)) + tl.dot(hi, tl.trans(xh))               # [BN, BM]
        acc += (d - z[:, None] * xs[None, :]) * s[:, None]
    out = tl.trans(acc)                                                       # [BM, BN]
    yp = Y + ms[:, None].to(tl.int64) * sym + rows[None, :]
    ok = mok[:, None] & rok[None, :]
    if ATOMIC:
        tl.atomic_add(yp, out, ok)
    else:
        tl.store(yp, out.to(Y.dtype.element_ty), ok)


# ------------------------------------------------------------------------------------------------------- launch
class Cfg:
    """Defaults tuned on the RTX 3080 (bench.py); override per call."""
    gemv = dict(BN=16, GB=4, num_warps=4)
    gemv_max_m = 2                 # M = 2 on CUDA cores (468-619 GB/s), M >= 3 on tensor cores
    gemm = dict(BN=32, num_warps=2, STAGES=4)      # bench.py --tune on the 3080: 370-420 GB/s at M = 4-16


def _split_k(ng, programs, sms, want=None):
    if want is not None:
        assert ng % want == 0, "split_k must divide K / 128"
        return want
    sk = 1
    while programs * sk < 2 * sms and ng % (sk * 2) == 0 and ng // (sk * 2) >= 4:
        sk *= 2
    return sk


def w4_matmul(x, qw: Int4Weight, out_dtype=None, split_k=None, path=None, **cfg):
    """x [..., K] (bf16/fp16, CUDA) -> [..., N] = x @ dequant(qw)^T. path: None (by M), "gemv" (CUDA cores, one
    kernel specialisation per M) or "gemm" (tensor cores)."""
    n, k = qw.shape
    assert k % GROUP == 0 and x.shape[-1] == k
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    out_dtype = out_dtype or x.dtype
    ng = k // GROUP
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    if path is None:
        path = "gemv" if m <= Cfg.gemv_max_m else "gemm"
    if path == "gemv":
        c = {**Cfg.gemv, **cfg}
        progs = triton.cdiv(n, c["BN"])
        sk = _split_k(ng, progs, sms, split_k)
        y = torch.zeros(m, n, device=x.device, dtype=torch.float32) if sk > 1 else torch.empty(m, n, device=x.device,
                                                                                               dtype=out_dtype)
        gb = min(c["GB"], triton.next_power_of_2(ng // sk))
        _w4_gemv[(progs, sk)](x2, qw.codes, qw.scale, qw.zero, y, m, n, x2.stride(0), y.stride(0), k, m,
                              max(2, triton.next_power_of_2(m)), c["BN"], gb, sk, sk > 1, num_warps=c["num_warps"])
    else:
        c = {**Cfg.gemm, **cfg}
        bm = c.get("BM") or (16 if m <= 16 else 32 if m <= 32 else 64)
        progs = triton.cdiv(n, c["BN"]) * triton.cdiv(m, bm)
        sk = _split_k(ng, progs, sms, split_k)
        y = torch.zeros(m, n, device=x.device, dtype=torch.float32) if sk > 1 else torch.empty(m, n, device=x.device,
                                                                                               dtype=out_dtype)
        _w4_gemm[(triton.cdiv(n, c["BN"]), triton.cdiv(m, bm), sk)](
            x2, qw.codes, qw.scale, qw.zero, y, m, n, x2.stride(0), y.stride(0), k, bm, c["BN"], sk, sk > 1,
            c["STAGES"], num_warps=c["num_warps"])
    return y.to(out_dtype).view(*lead, n)


def w4_reference(x, qw: Int4Weight):
    """Dequantize + matmul in FP32 (activations rounded to FP16 as the kernel does)."""
    w = qw.dequantize(torch.float32)
    return x.to(torch.float16).float() @ w.t()
