"""Exp 23: tree / multi-query decode attention over the TurboKV 4-bit cache.

CPU: the PyTorch reference (rotated space, folded evenly spaced decode, split-K + merge, ancestor mask) equals
dequantize-then-attend. CUDA: the Triton kernel (magic-number FP16 unpack, T x G rows per code tile) matches the
reference, for T in {1, 4, 16, 32}, odd lengths and lengths at split boundaries."""
import pytest
import torch

from experiments.exp_23_turbo_tree.reference import (ancestor_mask, dequant_sdpa, dequantize, make_quantizer,
                                                     mask_to_bits, random_tree, turbo_tree_reference)

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="Triton kernel needs CUDA")


def setup(n, t, *, h=8, hk=2, d=64, bits=4, tree=True, seed=0, device="cpu", cap_extra=37, uniform=True):
    """Random q / K / V, encoded prefix in buffers larger than n, a random tree of t nodes."""
    gen = torch.Generator().manual_seed(seed)
    tq = make_quantizer(d, bits, device, seed=seed, uniform=uniform)
    k = (torch.randn(hk, n, d, generator=gen) * 2).to(device)
    v = torch.randn(hk, n, d, generator=gen).to(device)
    k[..., 3] += 4                                                     # an outlier channel, as in real keys
    (kc, kn), (vc, vn) = tq.encode(k), tq.encode(v)
    pad = lambda x: torch.cat([x, torch.zeros(hk, cap_extra, *x.shape[2:], dtype=x.dtype, device=device)], 1)
    kc, kn, vc, vn = map(pad, (kc, kn, vc, vn))
    q = torch.randn(t, h, d, generator=gen).to(device, torch.bfloat16)
    kw = dict(scale=d ** -0.5, n=n)
    if tree:
        kw.update(tree_k=torch.randn(hk, t, d, generator=gen).to(device, torch.bfloat16) * 2,
                  tree_v=torch.randn(hk, t, d, generator=gen).to(device, torch.bfloat16),
                  tree_mask=ancestor_mask(random_tree(t, gen)).to(device))
    return q, (kc, kn, vc, vn, tq.c_list, tq.rot), kw


# ------------------------------------------------------------------------------------------------ CPU: reference
def test_ancestor_mask_and_bits():
    m = ancestor_mask([-1, 0, 0, 1, 3, 2])
    assert m[4].tolist() == [True, True, False, True, True, False]
    assert m[5].tolist() == [True, False, True, False, False, True]
    assert not m.triu(1).any() and m.diagonal().all()
    bits = mask_to_bits(m)
    assert bits[4].item() == 0b11011 and bits[5].item() == 0b100101
    big = ancestor_mask(list(range(-1, 63)))                           # 64-node chain uses the sign bit
    assert mask_to_bits(big)[63].item() == -1


def test_local_quantizer_matches_layout():
    """Quantizer round trip: TurboQuantizer's bit layout (byte i = coord i low, i + d/2 high) and low distortion."""
    tq = make_quantizer(128, 4, "cpu")
    x = torch.randn(3, 500, 128)
    codes, norm = tq.encode(x)
    assert codes.dtype == torch.uint8 and codes.shape == (3, 500, 64)
    y = tq.decode(codes, norm, torch.float32)
    assert ((y - x) ** 2).sum() / (x ** 2).sum() < 0.015
    torch.testing.assert_close(dequantize(codes, norm, tq.c_list, tq.rot), y)


@pytest.mark.parametrize("t", [1, 4, 16, 32])
@pytest.mark.parametrize("n,split_len", [(1, 1000), (777, 256), (1024, 256), (1025, 256), (1023, 256), (513, 1000)])
@pytest.mark.parametrize("tree", [True, False])
def test_reference_equals_dequant_sdpa(t, n, split_len, tree):
    q, cache, kw = setup(n, t, tree=tree, seed=n + t)
    ref = dequant_sdpa(q, *cache, **kw)
    out = turbo_tree_reference(q, *cache, split_len=split_len, **kw)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)


def test_reference_two_dim_query_and_gqa_layout():
    """[H, d] query = T = 1; GQA head h reads KV head h // G (permuted heads would change the answer)."""
    q, cache, kw = setup(300, 1, h=12, hk=3, tree=False, seed=5)
    ref = dequant_sdpa(q[0], *cache, **kw)
    assert ref.shape == (12, 64)
    torch.testing.assert_close(turbo_tree_reference(q[0], *cache, split_len=128, **kw), ref, atol=2e-5, rtol=2e-5)
    kc, kn, vc, vn, cb, rot = cache
    swapped = dequant_sdpa(q[0], kc.flip(0), kn.flip(0), vc.flip(0), vn.flip(0), cb, rot, **kw)
    assert (swapped - ref).abs().max() > 1e-2


def test_tree_mask_is_respected():
    """Changing the k/v of a node outside t's ancestor set leaves row t unchanged; an ancestor changes it."""
    t = 6
    q, cache, kw = setup(200, t, seed=9)
    kw["tree_mask"] = ancestor_mask([-1, 0, 0, 1, 3, 2])
    base = turbo_tree_reference(q, *cache, split_len=64, **kw)
    kw2 = dict(kw, tree_v=kw["tree_v"].clone())
    kw2["tree_v"][:, 2] += 5                                           # node 2: ancestor of 5, not of 1, 3, 4
    out = turbo_tree_reference(q, *cache, split_len=64, **kw2)
    unaffected = [0, 1, 3, 4]
    torch.testing.assert_close(out[unaffected], base[unaffected], atol=1e-6, rtol=0)
    assert (out[[2, 5]] - base[[2, 5]]).abs().amax((1, 2)).min() > 1e-2


def test_reference_lloyd_max_fallback():
    """Non-evenly spaced codebooks take the table path and still equal dequant-then-attend."""
    try:
        q, cache, kw = setup(400, 4, seed=2, uniform=False)
    except ImportError:
        pytest.skip("Lloyd-Max quantizer needs bigger_bird.attention.turbo_kv (Triton)")
    torch.testing.assert_close(turbo_tree_reference(q, *cache, split_len=128, **kw), dequant_sdpa(q, *cache, **kw),
                               atol=2e-5, rtol=2e-5)


def test_reference_fp16_rounding_is_small():
    """The kernel's FP16 rounding of q_rot and p * norm (codes are exact) stays far inside the CUDA test tolerance."""
    q, cache, kw = setup(3000, 16, seed=4)
    ref = dequant_sdpa(q, *cache, **kw)
    out = turbo_tree_reference(q, *cache, split_len=512, codes_fp16=True, **kw)
    assert (out - ref).abs().max() < 2e-3


# ------------------------------------------------------------------------------------------------ CUDA: kernel
@needs_cuda
def test_magic_unpack_exact():
    from experiments.exp_23_turbo_tree.kernel import unpack_nibbles
    b = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(9)[: 256 * 9 - 3]       # every byte, every lane
    b = b[torch.randperm(b.numel(), device="cuda")]
    lo, hi = unpack_nibbles(b)
    assert torch.equal(lo, (b & 15).half()) and torch.equal(hi, (b >> 4).half())


@needs_cuda
def test_quantizer_copy_matches_turbo_kv():
    pytest.importorskip("triton")
    from experiments.exp_23_turbo_tree.reference import _Quantizer
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    a, b = _Quantizer(128, 4, "cuda"), TurboQuantizer(128, 4, "cuda")
    assert torch.equal(a.rot, b.rot) and torch.equal(a.c, b.c)
    x = torch.randn(2, 300, 128, device="cuda")
    assert all(torch.equal(u, w) for u, w in zip(a.encode(x), b.encode(x)))


TOL = dict(atol=2e-2, rtol=2e-2)                                      # as tests/test_turbo_kv.py (fused vs dequantized)


@needs_cuda
@pytest.mark.parametrize("t", [1, 4, 16, 32])
@pytest.mark.parametrize("n,splits", [(3001, None), (1, None), (777, 3), (2048, 4), (2049, 4), (2047, 4), (20001, None)])
def test_kernel_matches_reference(t, n, splits):
    from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
    q, cache, kw = setup(n, t, h=32, hk=8, d=128, device="cuda", seed=n * 7 + t)
    ref = dequant_sdpa(q, *cache, **kw)
    out = turbo_tree_decode(q, *cache, splits=splits, **kw)
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out.float(), ref, **TOL)
    tight = turbo_tree_reference(q, *cache, split_len=512, codes_fp16=True, **kw)
    torch.testing.assert_close(out.float(), tight, atol=1e-2, rtol=1e-2)        # BF16 output rounding dominates


@needs_cuda
@pytest.mark.parametrize("t", [1, 4, 16, 32])
def test_kernel_without_tree_block_matches_turbo_decode(t):
    """No tree block: every node attends to the whole prefix; T = 1 equals the existing one-token kernel."""
    from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
    from bigger_bird.kernels.turbo_decode import turbo_decode
    q, cache, kw = setup(5003, t, h=32, hk=8, d=128, device="cuda", tree=False, seed=t)
    out = turbo_tree_decode(q, *cache, **kw)
    torch.testing.assert_close(out.float(), dequant_sdpa(q, *cache, **kw), **TOL)
    kc, kn, vc, vn, cb, rot = cache
    n = kw["n"]
    old = turbo_decode(q[0], kc[:, :n], kn[:, :n], vc[:, :n], vn[:, :n], cb, rot, scale=kw["scale"], variant="dot")
    torch.testing.assert_close(out[0].float(), old.float(), **TOL)


@needs_cuda
def test_kernel_device_length_anc_bits_and_2d_query():
    """CUDA-graph inputs: n as a 1-element tensor (buffers longer than n), precomputed ANC bits; [H, d] query."""
    from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
    q, cache, kw = setup(4097, 16, h=32, hk=8, d=128, device="cuda", seed=11, cap_extra=3000)
    ref = dequant_sdpa(q, *cache, **kw)
    anc = mask_to_bits(kw["tree_mask"])
    kw_dev = dict(kw, n=torch.tensor([kw["n"]], device="cuda"), anc=anc, tree_mask=None)
    torch.testing.assert_close(turbo_tree_decode(q, *cache, **kw_dev).float(), ref, **TOL)
    q1, cache1, kw1 = setup(999, 1, h=32, hk=8, d=128, device="cuda", tree=False, seed=12)
    out = turbo_tree_decode(q1[0], *cache1, **kw1)
    assert out.shape == (32, 128)
    torch.testing.assert_close(out.float(), dequant_sdpa(q1[0], *cache1, **kw1), **TOL)


@needs_cuda
def test_kernel_cuda_graph_replay():
    from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
    q, cache, kw = setup(6000, 4, h=32, hk=8, d=128, device="cuda", seed=13, cap_extra=2000)
    n_dev = torch.tensor([3000], device="cuda")
    anc = mask_to_bits(kw["tree_mask"])
    call = lambda: turbo_tree_decode(q, *cache, **dict(kw, n=n_dev, anc=anc, tree_mask=None))
    call()                                                             # autotune outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    for n in (3000, 6000, 1):
        n_dev.fill_(n)
        graph.replay()
        torch.testing.assert_close(out.float(), dequant_sdpa(q, *cache, **dict(kw, n=n)), **TOL)


@needs_cuda
def test_kernel_rejects_lloyd_max():
    from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
    q, cache, kw = setup(100, 1, h=32, hk=8, d=128, device="cuda", tree=False, uniform=False)
    with pytest.raises(NotImplementedError):
        turbo_tree_decode(q, *cache, **kw)
