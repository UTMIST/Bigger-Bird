"""Exp 26: INT4 (W4A16, g128, asymmetric) quantizer and Triton GEMV / GEMM.

CPU: pack / unpack round trip, the group-half byte layout, RTN error bounds, AWQ scale search never worse than RTN,
clip search. CUDA: the magic-number unpack, `w4_matmul` vs dequantize + matmul for M in 1..64 (tree widths), odd N,
K not a power of two, split-K, BF16 and FP16 activations, strided inputs."""
import pytest
import torch

from experiments.exp_26_int4_draft.quant import (GROUP, awq_scales, dequantize, fake_quant, pack, rtn_quantize,
                                                 search_clip, unpack)

CUDA = torch.cuda.is_available()
try:
    import triton  # noqa: F401
    TRITON = True
except ImportError:
    TRITON = False
needs_cuda = pytest.mark.skipif(not (CUDA and TRITON), reason="Triton kernel needs CUDA")


def _w(n, k, seed=0, outliers=True):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    if outliers:
        w[:, 5] *= 20                                              # an outlier input channel
    return w


# ------------------------------------------------------------------------------------------------------- CPU
def test_pack_layout_and_roundtrip():
    q = torch.randint(0, 16, (3, 256), dtype=torch.uint8)
    b = pack(q)
    assert b.shape == (3, 128) and b.dtype == torch.uint8
    # group 1, byte 5: channel 128 + 5 low, channel 128 + 64 + 5 high
    assert int(b[1, 64 + 5]) == int(q[1, 133]) | (int(q[1, 197]) << 4)
    assert torch.equal(unpack(b), q)


@pytest.mark.parametrize("shape", [(64, 128), (33, 384), (1, 4096)])
def test_rtn_error_bound(shape):
    w = _w(*shape)
    qw = rtn_quantize(w)
    deq = dequantize(qw, torch.float32)
    assert qw.codes.shape == (shape[0], shape[1] // 2)
    assert qw.scale.shape == (shape[0], shape[1] // GROUP)
    step = qw.scale.float().repeat_interleave(GROUP, 1)
    # within half a step (+ fp16 scale rounding) everywhere, zero point an exact integer in 0..15
    assert ((deq - w).abs() <= 0.5 * step * 1.01 + 1e-6).all()
    assert torch.equal(qw.zero.float(), qw.zero.float().round()) and qw.zero.min() >= 0 and qw.zero.max() <= 15
    assert torch.allclose(fake_quant(w), deq, atol=1e-6)
    assert qw.nbytes * 8 / w.numel() == pytest.approx(4.25)


def test_rtn_preserves_group_extremes():
    w = _w(8, 256, outliers=False)
    deq = dequantize(rtn_quantize(w), torch.float32).view(8, 2, 128)
    g = w.view(8, 2, 128)
    step = (g.amax(-1) - g.amin(-1)) / 15
    assert ((deq.amax(-1) - g.amax(-1)).abs() <= step).all()


def test_awq_scales_not_worse_than_rtn():
    torch.manual_seed(0)
    k = 256
    x = torch.randn(512, k)
    x[:, :8] *= 30                                                # salient input channels
    ws = [_w(96, k, seed=1, outliers=False), _w(64, k, seed=2, outliers=False)]
    s, alpha, base, best = awq_scales(ws, x, grid=10)
    assert s.shape == (k,) and best <= base
    assert alpha > 0 and best < 0.8 * base                        # activation outliers: scaling helps clearly


def test_search_clip_reduces_error():
    torch.manual_seed(0)
    w = _w(32, 256, outliers=False)
    w[:, 3] = 0.5                                                 # one large weight per group: clipping helps others
    x = torch.randn(256, 256)
    ratio = search_clip(w, x, grid=10)
    assert ratio.shape == (32, 2) and (ratio <= 1).all() and (ratio >= 0.5).all()
    err = lambda wq: (x @ (wq - w).t()).pow(2).sum()
    from experiments.exp_26_int4_draft.quant import dequantize as dq, rtn_quantize as rq
    assert err(dq(rq(w, ratio), torch.float32)) <= err(dq(rq(w), torch.float32)) * 1.001


# ------------------------------------------------------------------------------------------------------ CUDA
@needs_cuda
def test_unpack_kernel_exact():
    from experiments.exp_26_int4_draft import kernel  # noqa: F401
    from experiments.exp_23_turbo_tree.kernel import unpack_nibbles   # same PTX, independent test hook
    b = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(5)
    lo, hi = unpack_nibbles(b)
    assert torch.equal(lo.float().cpu(), (b & 15).float().cpu()) and torch.equal(hi.float().cpu(), (b >> 4).float().cpu())


@needs_cuda
@pytest.mark.parametrize("m", [1, 2, 3, 7, 16, 17, 24, 33, 64])
@pytest.mark.parametrize("nk", [(4096, 4096), (1000, 384), (6144, 4096), (4096, 14336), (37, 128)])
def test_w4_matmul_matches_reference(m, nk):
    from experiments.exp_26_int4_draft.kernel import w4_matmul, w4_reference
    n, k = nk
    if m > 17 and n * k > 30e6:
        pytest.skip("large shape covered at smaller M")
    qw = rtn_quantize(_w(n, k, seed=m)).to("cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    y = w4_matmul(x, qw, out_dtype=torch.float32)
    ref = w4_reference(x, qw)
    assert y.shape == (m, n)
    err = (y - ref).abs().max().item()
    assert err <= 2e-3 * ref.abs().max().item() + 1e-4, err


@needs_cuda
@pytest.mark.parametrize("split_k", [1, 2, 4])
@pytest.mark.parametrize("m", [1, 8])
def test_w4_split_k(split_k, m):
    from experiments.exp_26_int4_draft.kernel import w4_matmul, w4_reference
    qw = rtn_quantize(_w(512, 1024)).to("cuda")
    x = torch.randn(m, 1024, device="cuda", dtype=torch.float16)
    y = w4_matmul(x, qw, out_dtype=torch.float32, split_k=split_k)
    ref = w4_reference(x, qw)
    assert torch.allclose(y, ref, atol=2e-3 * ref.abs().max().item())


@needs_cuda
def test_w4_strided_and_batched_input():
    from experiments.exp_26_int4_draft.kernel import w4_matmul, w4_reference
    qw = rtn_quantize(_w(256, 512)).to("cuda")
    big = torch.randn(2, 5, 1024, device="cuda", dtype=torch.bfloat16)
    x = big[..., :512]                                            # row stride 1024
    y = w4_matmul(x, qw, out_dtype=torch.float32)
    assert y.shape == (2, 5, 256)
    ref = w4_reference(x.reshape(-1, 512), qw).view(2, 5, 256)
    assert torch.allclose(y, ref, atol=2e-3 * ref.abs().max().item())


@needs_cuda
@pytest.mark.parametrize("path", ["gemv", "gemm"])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("nk", [(1000, 384), (4096, 14336)])
def test_w4_both_paths(path, m, nk):
    from experiments.exp_26_int4_draft.kernel import w4_matmul, w4_reference
    n, k = nk
    qw = rtn_quantize(_w(n, k, seed=3)).to("cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    ref = w4_reference(x, qw)
    for sk in (None, 1):
        y = w4_matmul(x, qw, out_dtype=torch.float32, path=path, split_k=sk)
        assert (y - ref).abs().max().item() <= 2e-3 * ref.abs().max().item() + 1e-4
