"""Exp 28: bit-plane (hi 2 bits / lo 2 bits) TurboKV codes.

CPU: plane split / merge round-trips exactly; the encoder matches bigger_bird.attention.turbo_kv's 4-bit codes; the hi plane of an
evenly spaced 4-bit code is the evenly spaced 2-bit quantizer with step 4 s (edges -4s, 0, 4s) and its midpoint
reconstruction is 4 s (hi - 1.5); coarse views and residual codebooks are nested. CUDA: the 2-bit field unpack and
the Triton kernel (hi plane only, and both planes) match dequantize-then-attend."""
import math
import os

import pytest
import torch

from experiments.exp_24_landmark_sparse.quant import quantizer
from experiments.exp_28_kv_bitplane.bitplane import (BitplaneQuantizer, NestedCodebook, codebook_tradeoff,
                                                     from_turbo, merge_planes, pack2, split_planes, unpack2,
                                                     view_codes)

os.environ.setdefault("EXP28_ONE_CONFIG", "1")                  # no autotuning in tests
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="Triton kernel needs CUDA")


@pytest.mark.parametrize("d", [4, 64, 128])
def test_plane_split_merge_round_trip(d):
    codes = torch.randint(0, 16, (3, 50, d), dtype=torch.uint8)
    hi, lo = split_planes(codes)
    assert hi.shape == (3, 50, d // 4) and hi.dtype == torch.uint8
    assert torch.equal(merge_planes(hi, lo), codes)
    assert torch.equal(unpack2(hi), codes >> 2)
    assert torch.equal(unpack2(lo), codes & 3)


def test_pack2_layout():
    x = torch.tensor([[0, 1, 2, 3, 3, 2, 1, 0]], dtype=torch.uint8)        # d = 8: byte i = x[i], x[i+2], x[i+4], x[i+6]
    p = pack2(x)
    assert p.tolist() == [[0 | 2 << 2 | 3 << 4 | 1 << 6, 1 | 3 << 2 | 2 << 4 | 0 << 6]]
    assert torch.equal(unpack2(p), x)


def test_pack2_exhaustive_bytes():
    every = torch.arange(256, dtype=torch.uint8)[:, None]
    fields = unpack2(every.expand(256, 1).contiguous())                     # d = 4 from one byte
    assert torch.equal(pack2(fields), every)


def test_encoder_matches_turbo_kv():
    d = 64
    x = torch.randn(4, 300, d) * 3
    codes, norm = BitplaneQuantizer(d).encode(x)
    packed, tnorm = quantizer(d).encode(x)
    assert torch.equal(from_turbo(packed), codes)
    assert torch.equal(norm, tnorm)


def test_uniform_hi_plane_is_uniform_2bit_quantizer():
    cb = NestedCodebook("uniform")
    s = float(cb.c4[1] - cb.c4[0])
    assert torch.allclose(cb.c4, s * (torch.arange(16, dtype=torch.float64) - 7.5), atol=1e-6)
    edges2 = torch.tensor([-4 * s, 0.0, 4 * s], dtype=torch.float64)
    torch.testing.assert_close(cb.coarse_edges(2), edges2)
    z = torch.randn(200000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 1.5
    z = z[((z[:, None] - edges2).abs() > 1e-6).all(1)]                    # off the edges (float32 levels)
    assert torch.equal(torch.bucketize(z, cb.edges4) >> 2, torch.bucketize(z, edges2))
    assert torch.equal(torch.bucketize(z, cb.edges4) >> 2, torch.bucketize(z, cb.coarse_edges(2).contiguous()))
    torch.testing.assert_close(cb.levels[2]["mid"], 4 * s * (torch.arange(4, dtype=torch.float64) - 1.5))
    # MSE-fitted reconstruction: smaller step than 4 s, nearly all of the centroid gain
    assert 1.17 < cb.step[2] < 1.20 < 4 * s
    assert cb.mse(2, "centroid") <= cb.mse(2, "affine") < cb.mse(2, "mid")
    assert cb.mse(2, "affine") < cb.mse(2, "centroid") * 1.01


def test_centroids_match_monte_carlo():
    cb = NestedCodebook("uniform")
    z = torch.randn(2_000_000, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    hi = torch.bucketize(z, cb.edges4) >> 2
    mc = torch.stack([z[hi == j].mean() for j in range(4)])
    torch.testing.assert_close(mc, cb.levels[2]["centroid"], atol=5e-3, rtol=0)


@pytest.mark.parametrize("kind", ["uniform", "lloyd"])
def test_views_are_nested(kind):
    cb = NestedCodebook(kind)
    for bits in (1, 2, 3):
        g = 2 ** (4 - bits)
        lv = cb.levels[bits]["centroid"]
        assert bool((lv[1:] > lv[:-1]).all())
        # each coarse level lies inside its group of fine levels
        grp = cb.c4.view(-1, g)
        assert bool(((lv >= grp[:, 0] - 1e-9) & (lv <= grp[:, -1] + 1e-9)).all())
    assert cb.mse(4) < cb.mse(3) < cb.mse(2) < cb.mse(1)


def test_residual_codebook():
    cb = NestedCodebook("residual", 1.26, 0.325)
    k = torch.arange(4, dtype=torch.float64) - 1.5
    hi, lo = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
    torch.testing.assert_close(cb.c4, (1.26 * k[hi] + 0.325 * k[lo]).flatten())
    assert cb.mse(2) < NestedCodebook("uniform").mse(2)
    with pytest.raises(ValueError):
        NestedCodebook("residual", 1.0, 0.4)                               # groups overlap: not nested
    front = codebook_tradeoff(torch.arange(1.2, 1.35, 0.02), torch.arange(0.3, 0.36, 0.01))
    assert all(f[1] > g[1] and f[0] < g[0] for f, g in zip(front, front[1:]))


def test_dequantized_views():
    d = 64
    bq = BitplaneQuantizer(d)
    x = torch.randn(2, 500, d)
    codes, norm = bq.encode(x)
    y4 = bq.rotated(codes, norm, 4)
    y_turbo = quantizer(d).decode(*quantizer(d).encode(x), torch.float32) @ bq.rot
    torch.testing.assert_close(y4, y_turbo, atol=1e-5, rtol=1e-5)
    y2 = bq.rotated(codes, norm, 2)
    lv = bq.cb.levels[2]["affine"].float()
    torch.testing.assert_close(y2, lv[(codes >> 2).long()] * norm.float()[..., None] / math.sqrt(d))
    y25 = bq.rotated(codes, norm, 2.5)
    torch.testing.assert_close(y25[..., :d // 2], bq.rotated(codes, norm, 3)[..., :d // 2])
    torch.testing.assert_close(y25[..., d // 2:], y2[..., d // 2:])
    assert torch.equal(view_codes(codes, 3), codes >> 1)
    err = {b: ((bq.decode(codes, norm, b) - x).norm(dim=-1) / x.norm(dim=-1)).pow(2).mean() for b in (2, 2.5, 3, 4)}
    assert err[4] < err[3] < err[2.5] < err[2]
    torch.testing.assert_close(err[2], torch.tensor(bq.cb.mse(2)).float(), rtol=0.1, atol=0)   # Gaussian model holds


# ------------------------------------------------------------------------------------------------- CUDA kernel
@needs_cuda
def test_unpack_fields_exhaustive():
    from experiments.exp_28_kv_bitplane.kernel import unpack_fields
    b = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(9)[:2051]          # odd length
    out = unpack_fields(b)
    ref = torch.stack([(b >> s) & 3 for s in (0, 2, 4, 6)]).half()
    assert torch.equal(out, ref)


@needs_cuda
def test_unpack_fields_biased_exhaustive():
    from experiments.exp_28_kv_bitplane.kernel import unpack_fields_biased
    b = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(9)[:2051]
    out = unpack_fields_biased(b)
    ref = torch.stack([1024 + 4 ** k * ((b.long() >> (2 * k)) & 3) for k in range(4)]).half()
    assert torch.equal(out, ref)


@needs_cuda
@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("n,t", [(1, 1), (300, 1), (4097, 1), (4096, 4), (10000, 5), (777, 16)])
@pytest.mark.parametrize("d", [64, 128])
def test_kernel_matches_reference(bits, n, t, d):
    from experiments.exp_28_kv_bitplane.kernel import bitplane_decode, reference
    dev, hk, h = "cuda", 2, 8
    g = torch.Generator().manual_seed(n + t + d)
    bq = BitplaneQuantizer(d, device=dev)
    k = (torch.randn(hk, n + 37, d, generator=g) * 2).to(dev)
    k[..., 3] += 4
    v = torch.randn(hk, n + 37, d, generator=g).to(dev)
    ck, kn = bq.encode(k)
    cv, vn = bq.encode(v)
    (khi, klo), (vhi, vlo) = split_planes(ck), split_planes(cv)
    q = torch.randn(t, h, d, generator=g).to(dev, torch.bfloat16) * 2
    ref = reference(q, ck, kn, cv, vn, bq, bits=bits, scale=d ** -0.5, n=n)
    for biased, tol in ([("k", 1e-2), ("", 1e-2), ("kv", 5e-2)] if bits == 2 else [("k", 1e-2)]):
        out = bitplane_decode(q, khi, klo if bits == 4 else None, kn, vhi, vlo if bits == 4 else None, vn, bq.cb,
                              bq.rot, bits=bits, scale=d ** -0.5, n=n, biased=biased)
        assert out.shape == q.shape
        err = (out.float() - ref).norm(dim=-1) / ref.norm(dim=-1)
        assert err.max() < tol, (biased, err.max())


@needs_cuda
def test_kernel_residual_codebook():
    from experiments.exp_28_kv_bitplane.kernel import bitplane_decode, reference
    dev, hk, h, d, n = "cuda", 2, 8, 128, 3000
    bq = BitplaneQuantizer(d, codebook=NestedCodebook("residual", 1.26, 0.325), device=dev)
    k, v = torch.randn(hk, n, d, device=dev) * 2, torch.randn(hk, n, d, device=dev)
    ck, kn = bq.encode(k)
    cv, vn = bq.encode(v)
    (khi, klo), (vhi, vlo) = split_planes(ck), split_planes(cv)
    q = torch.randn(1, h, d, device=dev, dtype=torch.bfloat16)
    for bits in (2, 4):
        out = bitplane_decode(q, khi, klo, kn, vhi, vlo, vn, bq.cb, bq.rot, bits=bits, scale=d ** -0.5)
        ref = reference(q, ck, kn, cv, vn, bq, bits=bits, scale=d ** -0.5)
        assert ((out.float() - ref).norm(dim=-1) / ref.norm(dim=-1)).max() < 2e-2
