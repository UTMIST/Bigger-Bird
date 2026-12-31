"""exp 27 Triton shortlist head vs exp 22's full BF16 head kernel and the torch reference (CUDA only)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need CUDA")


def setup(v, k, n, seed, dup=False, group=128):
    from experiments.exp_27_lm_head.shortlist import quantize
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(v, k, device="cuda", generator=g) * 0.02).bfloat16()
    x = (torch.randn(n, k, device="cuda", generator=g) * 3).bfloat16()
    gam = (1 + 0.3 * torch.randn(k, device="cuda", generator=g)).bfloat16()
    if dup:
        w[: v // 2] = w[v // 2: 2 * (v // 2)]          # every row of the top half has an exact twin below it
    return w, x, gam, quantize(w, bits=4, group=group)


@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize("v,n,dup", [(5000, 1, False), (32001, 1, False), (5000, 8, False), (32001, 4, True)])
def test_matches_fused_head(v, n, dup, probe, group):
    from experiments.exp_27_lm_head.kernels import Shortlist, full_argmax
    k, eps = 1024, 1e-5
    for seed in range(4):
        w, x, gam, qh = setup(v, k, n, seed, dup, group)
        sl = Shortlist(w, gam, eps, qh=qh, n_max=n, probe=probe)
        got = sl(x)
        want = full_argmax(x, gam, w, eps)
        assert torch.equal(got, want), (seed, got, want)
        assert (sl.cnt[:n] >= 1).all()
        if dup:
            assert ((got < v // 2) | (got >= 2 * (v // 2))).all()   # the lower-index twin wins the tie


def test_prenormed_matches_torch_and_bound_holds():
    from experiments.exp_27_lm_head.kernels import Shortlist
    from experiments.exp_27_lm_head.shortlist import argmax_lowest, rbf
    v, k, n = 20000, 4096, 6
    w, _, gam, qh = setup(v, k, n, 9, group=32)
    h = (torch.randn(n, k, device="cuda") * 2).bfloat16()
    h[:, 7] *= 40                                       # an outlier channel, like real final hidden states
    sl = Shortlist(w, gam, 1e-5, qh=qh, n_max=n, norm=False)
    got = sl(h)
    z = h.float() @ w.float().T
    assert torch.equal(got, argmax_lowest(rbf(z)))
    assert (sl.tx[:n] <= rbf(z).amax(-1)).all()           # the probe threshold never exceeds the max
    assert (sl.u[:n] >= z).all()                        # upper bounds hold for every row
    q = h.float() @ qh.dequant().cuda().T
    assert ((sl.u[:n] - q) > 0).all()


def test_probe_keeps_fewer_rows_on_peaked_logits():
    """Logits with one clear winner (as real LM heads): the probe threshold prunes far more than max L."""
    from experiments.exp_27_lm_head.kernels import Shortlist
    v, k, n = 30000, 4096, 4
    w, _, gam, qh = setup(v, k, n, 5)
    d = w[[11, 222, 3333, 29999]].float()
    noise = torch.randn(n, k, device="cuda") / k ** 0.5           # ~unit norm, ~orthogonal to every row
    h = ((0.3 * d / d.norm(dim=-1, keepdim=True) + noise) * 100).bfloat16()   # cos(h, winner) ~ 0.3
    counts = {}
    for probe in (False, True):
        sl = Shortlist(w, gam, 1e-5, qh=qh, n_max=n, norm=False, probe=probe)
        assert torch.equal(sl(h).cpu(), torch.tensor([11, 222, 3333, 29999]))
        counts[probe] = sl.cnt[:n].clone()
    assert (counts[True] <= counts[False]).all() and (counts[True] < counts[False]).any()
