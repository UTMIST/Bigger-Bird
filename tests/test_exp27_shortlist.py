"""exp 27: the certified lm_head shortlist always returns the full BF16 argmax (CPU, property tests).

Random heads and hidden states, many seeds, plus adversarial cases: exact duplicate rows (ties: lowest index wins),
rows one BF16 ulp apart, logits straddling BF16 rounding boundaries, h aligned with a row's quantization error
(the Cauchy-Schwarz bound is then nearly tight), outlier hidden dimensions, and per-row tree batches.
"""
import math

import pytest
import torch

from experiments.exp_27_lm_head.shortlist import (argmax_lowest, bounds, certified_argmax, full_argmax, plane2,
                                                  quantize, rbf, shortlist)


def head(v, k, seed, outlier=False):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(v, k, generator=g) * 0.02).bfloat16()
    if outlier:
        w[:, :4] *= 20
    return w


def hid(n, k, seed, scale=60.0, outlier=False):
    g = torch.Generator().manual_seed(seed + 1000)
    h = torch.randn(n, k, generator=g)
    if outlier:
        h[:, 1] *= 30
    return (h / h.norm(dim=-1, keepdim=True) * scale).bfloat16()


def exact_logits(w, h):
    """Order-free logits: every BF16 product is exact in FP64 and math.fsum is correctly rounded."""
    wd, hd = w.double(), h.double()
    return torch.tensor([[math.fsum((wd[i] * hd[n]).tolist()) for i in range(w.shape[0])]
                         for n in range(h.shape[0])], dtype=torch.float64)


def check(w, h, bits=4, group=32, blockwise=False, probe=0):
    """Shortlist argmax == full argmax with a shared logit evaluation; returns kept counts."""
    qh = quantize(w, bits=bits, group=group, with_groups=blockwise)
    z = h.float() @ w.float().T                                   # the reference evaluation
    want = argmax_lowest(rbf(z))
    got, kept = certified_argmax(w, qh, h, blockwise=blockwise, logit_fn=lambda n, rows: z[n, rows], probe=probe)
    assert torch.equal(got, want), (got, want)
    return kept


@pytest.mark.parametrize("bits,group", [(4, 32), (4, 128), (8, 128)])
@pytest.mark.parametrize("blockwise", [False, True])
@pytest.mark.parametrize("probe", [0, 1, 8])
def test_random_heads(bits, group, blockwise, probe):
    for seed in range(12):
        w = head(1500, 256, seed, outlier=seed % 3 == 0)
        h = hid(6, 256, seed, scale=[5.0, 60.0, 400.0][seed % 3], outlier=seed % 2 == 0)
        kept = check(w, h, bits, group, blockwise, probe)
        assert (kept >= 1).all()


def test_bound_is_sound_any_order():
    """L <= z <= U for z from FP32 matmul, reversed-order FP32 sums, chunked sums and the exact value."""
    w = head(400, 256, 7, outlier=True)
    h = hid(3, 256, 7, scale=300.0, outlier=True)
    for bits, blockwise in [(4, False), (4, True), (8, False)]:
        qh = quantize(w, bits=bits, group=32, with_groups=blockwise)
        q, r = bounds(qh, h, blockwise)
        lo, hi = (q - r).double(), (q + r).double()
        zs = [h.float() @ w.float().T,
              (w.float().flip(1)[None] * h.float().flip(1)[:, None]).cumsum(-1)[..., -1],
              (w.float().view(400, 8, 32)[None] * h.float().view(3, 1, 8, 32)).sum(-1).sum(-1),
              exact_logits(w, h)]
        for z in zs:
            z = z.double()
            assert (lo <= z).all() and (z <= hi).all()


def test_exact_ties_lowest_index_wins():
    k = 128
    w = head(600, k, 3)
    h = hid(4, k, 3, scale=80.0)
    top = full_argmax(w, h)
    before = []
    for n in range(4):
        b = max(0, int(top[n]) - 7 - n)
        w[top[n] + 5 + n] = w[top[n]]            # duplicate after the winner
        w[b] = w[top[n]]                         # duplicate before it: this one must win now
        before.append(b)
    z = rbf(h.float() @ w.float().T)
    for n in range(4):
        if z[n, before[n]] == z[n].max():
            assert argmax_lowest(z)[n] <= before[n]
    check(w, h)


def test_one_ulp_and_rounding_boundary_near_ties():
    """Rows whose FP32 logits straddle a BF16 rounding boundary by a few FP32 ulps."""
    torch.manual_seed(0)
    k = 64
    for trial in range(30):
        w = head(300, k, 100 + trial)
        h = hid(1, k, 100 + trial, scale=float(torch.randint(10, 500, (1,))))
        z = (h.float() @ w.float().T)[0]
        i = int(z.argmax())
        # copies of row i with one coordinate nudged by +-1 BF16 ulp: logits differ by ~|h_j| * ulp(w_ij)
        for d, j in enumerate(torch.randperm(k)[:12].tolist()):
            r = w[i].clone()
            step = torch.nextafter(r[j:j + 1].float(), torch.tensor([1e9 if d % 2 else -1e9])).bfloat16()
            if step.float() == r[j].float():
                step = torch.nextafter(r[j:j + 1].bfloat16(), torch.tensor([1e9], dtype=torch.bfloat16))
            r[j] = step[0]
            w[(i + 1 + 17 * d) % 300] = r
        check(w, h, bits=4, group=32)
        check(w, h, bits=4, group=32, probe=1)
        check(w, h, bits=8, group=64, probe=8)


def test_h_aligned_with_quant_error():
    """h along a competitor row's quantization error: that row's true logit moves by ~||e|| ||h||."""
    k = 128
    for seed in range(10):
        w = head(500, k, 200 + seed)
        qh = quantize(w, bits=4, group=32)
        e = w.float() - qh.dequant()
        i = seed * 37 % 500
        h = (e[i] / e[i].norm() * 0.7 + w[i].float() / w[i].float().norm() * 0.3)
        h = (h / h.norm() * 200).bfloat16()[None]
        check(w, h, bits=4, group=32)
        check(w, h, bits=4, group=32, probe=1)


def test_exact_logits_end_to_end():
    """Reference and rescore both use order-free exact logits rounded to FP32 then BF16."""
    w = head(300, 64, 11)
    h = hid(5, 64, 11, scale=150.0)
    zx = exact_logits(w, h).float()
    qh = quantize(w, bits=4, group=32)
    got, _ = certified_argmax(w, qh, h, logit_fn=lambda n, rows: zx[n, rows])
    assert torch.equal(got, argmax_lowest(rbf(zx)))


def test_tree_rows_independent():
    """N hidden rows (tree verification): each row gets its own threshold and shortlist."""
    w = head(2000, 128, 5)
    h = hid(24, 128, 5, scale=120.0)
    h[3] = h[7]                                  # identical rows -> identical answers
    kept = check(w, h, bits=4, group=32)
    qh = quantize(w, bits=4, group=32)
    q, r = bounds(qh, h)
    keep = shortlist(q, r)
    assert torch.equal(keep[3], keep[7]) and kept.shape == (24,)
    for n in range(24):                          # single-row calls give the same mask as the batch
        q1, r1 = bounds(qh, h[n:n + 1])
        assert torch.equal(shortlist(q1, r1)[0], keep[n])


def test_topk_certified():
    w = head(1200, 128, 9)
    h = hid(4, 128, 9, scale=200.0)
    qh = quantize(w, bits=4, group=32)
    q, r = bounds(qh, h)
    keep = shortlist(q, r, k=8)
    z = rbf(h.float() @ w.float().T)
    for n in range(4):
        t8 = z[n].topk(8).values[-1]
        assert keep[n][z[n] >= t8].all()


def test_plane2_bound_sound_and_tighter():
    w = head(800, 128, 13)
    h = hid(3, 128, 13, scale=100.0)
    qh = quantize(w, bits=4, group=32)
    q2 = plane2(w, qh)
    z = exact_logits(w, h)
    q = (h.float() @ qh.dequant().T) + (h.float() @ q2.dequant().T)
    r = h.float().norm(dim=-1, keepdim=True) * (1 + 2.0 ** -10) * q2.coef[None] * (1 + 2.0 ** -18) + q.abs() * 2.0 ** -20
    assert ((q - r).double() <= z).all() and (z <= (q + r).double()).all()
    assert (q2.coef < qh.coef / 4).float().mean() > 0.95


def test_full_argmax_matches_torch():
    w = head(700, 64, 21)
    h = hid(5, 64, 21)
    assert torch.equal(full_argmax(w, h), rbf(h.float() @ w.float().T).argmax(-1))


def test_bf16_tie_with_tight_bounds():
    """Row 0 has the smaller FP32 logit (100.0 < 100.125) but both round to BF16 100.0, so row 0 is the argmax.
    The rows are exactly representable in int4, so the bounds are tight (radius ~1e-2): a selection by U >= T
    without the BF16 rounding would drop row 0 and return row 1."""
    k = 64
    w = torch.zeros(50, k)
    w[2:, 2:] = torch.randn(48, k - 2) * 0.01
    w[:2, 0] = 1.0
    w[1, 1] = 0.25
    w[:, -1] = 1.75                               # absmax 1.75 -> fp16 scale 0.25, every value a multiple of it
    w = w.bfloat16()
    h = torch.zeros(1, k)
    h[0, 0], h[0, 1] = 100.0, 0.5
    h = h.bfloat16()
    z = (h.float() @ w.float().T)[0]
    assert z[0] == 100.0 and z[1] == 100.125 and rbf(z)[0] == rbf(z)[1]
    qh = quantize(w, bits=4, group=k)
    assert torch.equal(qh.dequant()[:2], w[:2].float())
    q, r = bounds(qh, h)
    assert (q + r)[0, 0] < (q - r)[0, 1]          # strictly separated before rounding
    for probe in (0, 1, 2):
        got, kept = certified_argmax(w, qh, h, probe=probe)
        assert got.item() == 0 and full_argmax(w, h).item() == 0


def test_probe_shrinks_shortlist():
    """Probing the best-q row replaces T = q_best - r_best by its exact logit: never more rows kept."""
    w = head(3000, 256, 31)
    h = hid(8, 256, 31, scale=150.0)
    qh = quantize(w, bits=4, group=128)
    _, k0 = certified_argmax(w, qh, h)
    _, k1 = certified_argmax(w, qh, h, probe=1)
    assert (k1 <= k0).all() and (k1 < k0).any()
