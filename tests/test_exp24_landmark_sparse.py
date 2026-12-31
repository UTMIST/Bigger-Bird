"""Exp 24 landmark / bound chunk selection over the 4-bit TurboKV cache (CPU)."""
import math

import pytest
import torch

from experiments.exp_24_landmark_sparse.landmark import (attend, attend_tail, build_summaries, chunk_scores, select,
                                                         step_bytes, summary_bytes, value_means)
from experiments.exp_24_landmark_sparse.quant import compress, quantizer

HK, G, D = 2, 4, 64


def cache(n, seed=0):
    """Rotated 4-bit keys / values with uneven norms and a few large-score tokens."""
    g = torch.Generator().manual_seed(seed)
    quant = quantizer(D)
    k = torch.randn(HK, n, D, generator=g) * (0.5 + torch.rand(HK, n, 1, generator=g) * 2)
    v = torch.randn(HK, n, D, generator=g)
    return compress(quant, k)[2], compress(quant, v)[2]


def query(seed=1):
    return torch.randn(HK, G, D, generator=torch.Generator().manual_seed(seed)) * 2


@pytest.mark.parametrize("n,C", [(1, 32), (31, 32), (100, 32), (257, 64), (1000, 128)])
def test_chunking_odd_lengths(n, C):
    yk, _ = cache(n)
    s = build_summaries(yk, C)
    assert s.chunks == math.ceil(n / C)
    assert int(s.lens.sum()) == n and int(s.lens[-1]) == n - (s.chunks - 1) * C
    last = yk[:, (s.chunks - 1) * C:].mean(1)
    torch.testing.assert_close(s.mean[:, -1], last.half().float())


@pytest.mark.parametrize("variant", ["mean", "bound", "lowrank"])
@pytest.mark.parametrize("n", [500, 1001])
def test_sink_and_window_always_kept_and_budget(variant, n):
    yk, _ = cache(n)
    s = build_summaries(yk, 32, rank=4 if variant == "lowrank" else 0)
    for budget in (0, 64, 100, 200):
        keep = select(query(), yk, n, s, variant=variant, budget=budget, sink=16, window=64)
        assert keep[:, :16].all() and keep[:, n - 64:].all()
        extra = keep[:, 16:n - 64].sum(-1)
        assert (extra <= budget).all()
        assert (extra >= min(budget // 32 * 32 - 32, n - 80)).all()      # whole chunks, at most one partial
        top = select(query(), yk, n, s, variant=variant, budget=budget, sink=16, window=64, rescore=4)
        assert (top[:, 16:n - 64].sum(-1) <= budget).all()


@pytest.mark.parametrize("variant,rank,store", [("bound", 0, "fp16"), ("bound", 0, "fp8"),
                                                ("lowrank", 2, "fp16"), ("lowrank", 8, "fp8")])
@pytest.mark.parametrize("seed", range(5))
def test_bound_is_upper_bound(variant, rank, store, seed):
    """Property: the bound summary's score >= max_i q . k_i for every chunk and query head."""
    n = 700 + seed * 37
    yk, _ = cache(n, seed)
    for C in (32, 64, 128):
        s = build_summaries(yk, C, rank=rank, store=store)
        for qs in range(3):
            q = query(100 * seed + qs) * (1 + qs)
            ub = chunk_scores(s, q, variant)
            exact = torch.einsum("hgd,hnd->hgn", q, yk)
            exact = torch.nn.functional.pad(exact, (0, s.chunks * C - n), value=-float("inf"))
            true = exact.view(HK, G, s.chunks, C).amax(-1)
            assert (ub >= true - 1e-4 * true.abs().clamp(min=1)).all()


def test_lowrank_tighter_than_radius_bound():
    """Keys with a few dominant directions (as real keys have): the rank-r bound is tighter than the radius bound."""
    g = torch.Generator().manual_seed(0)
    yk = (torch.randn(HK, 2048, 8, generator=g) * torch.linspace(4, 0.5, 8)) @ torch.randn(8, D, generator=g)
    yk = yk + 0.1 * torch.randn(HK, 2048, D, generator=g)
    q = query()
    gaps = []
    for r in (0, 2, 8):
        s = build_summaries(yk, 64, rank=r)
        ub = chunk_scores(s, q, "lowrank" if r else "bound")
        true = torch.einsum("hgd,hnd->hgn", q, yk).view(HK, G, -1, 64).amax(-1)
        gaps.append(float((ub - true).mean()))
    assert gaps[0] > gaps[1] > gaps[2] > 0


@pytest.mark.parametrize("variant", ["mean", "bound", "lowrank", "oracle_chunk", "oracle_token"])
@pytest.mark.parametrize("rescore", [1, 2])
def test_exact_when_budget_covers_everything(variant, rescore):
    n = 777
    yk, yv = cache(n)
    s = build_summaries(yk, 64, rank=4)
    q = query()
    keep = select(q, yk, n, s, variant=variant, budget=n, sink=8, window=64, rescore=rescore)
    assert keep.all()
    dense, _ = attend(q, yk, yv, torch.ones(HK, n, dtype=torch.bool))
    out, _ = attend(q, yk, yv, keep)
    torch.testing.assert_close(out, dense)


def test_gqa_aggregation_serves_every_head():
    """Each query head of a group attends to a different planted key; with lse aggregation the shared selection
    must contain all of them, and the selection is identical for all heads of a KV head."""
    n, C = 4096, 64
    yk, _ = cache(n)
    yk = yk * 0.1
    q = torch.zeros(HK, G, D)
    targets = [700, 1500, 2300, 3100]
    for h in range(HK):
        for j, t in enumerate(targets):
            v = torch.randn(D, generator=torch.Generator().manual_seed(10 * h + j))
            v = v / v.norm()
            q[h, j] = v * 8
            yk[h, t] = v * 8
    s = build_summaries(yk, C)
    for variant in ("mean", "bound"):
        keep = select(q, yk, n, s, variant=variant, budget=4 * C, sink=16, window=128)
        assert keep.shape == (HK, n)
        for t in targets:
            assert keep[:, t].all(), (variant, t)


def test_top_p_stops_early_and_respects_budget():
    n = 4096
    yk, _ = cache(n)
    s = build_summaries(yk, 64)
    q = query()
    full = select(q, yk, n, s, budget=2048, sink=16, window=128)
    p = select(q, yk, n, s, budget=2048, sink=16, window=128, top_p=0.5)
    assert (p.sum(-1) <= full.sum(-1)).all() and (p | full).equal(full)


def test_two_level_groups_subset_of_one_level():
    n, C = 8192, 64
    yk, _ = cache(n)
    s = build_summaries(yk, C)
    grp = build_summaries(yk, C * 8)
    q = query()
    keep = select(q, yk, n, s, budget=512, sink=16, window=128, groups=grp, group_keep=4)
    sel = keep[:, 16:n - 128]
    assert (sel.sum(-1) <= 512).all()
    # every chosen token lies in one of at most 4 groups
    chunks = sel.view(HK, -1)[:, :((n - 144) // (C * 8)) * C * 8].reshape(HK, -1, C * 8).any(-1)
    assert (chunks.sum(-1) <= 4).all()


def test_bytes_model():
    d = 128
    assert summary_bytes(d) == 258 and summary_bytes(d, store="fp8") == 130
    assert summary_bytes(d, tail=True) == 514
    b = step_bytes(2 ** 20, d, 64, budget=2048)
    assert b["dense"] == 2 ** 20 * 2 * 66
    assert b["reduction"] > 10
    g = step_bytes(2 ** 20, d, 64, budget=2048, group=16, group_keep=64)
    assert g["total"] < b["total"]


def test_tail_correction_exact_limits():
    """Tail term: equals dense when everything is kept, and with one-token chunks (landmark = the token itself)
    it reproduces dense attention from any selection."""
    n = 300
    yk, yv = cache(n)
    q = query()
    dense, _ = attend(q, yk, yv, torch.ones(HK, n, dtype=torch.bool))
    s = build_summaries(yk, 16)
    allk = torch.ones(HK, n, dtype=torch.bool)
    torch.testing.assert_close(attend_tail(q, yk, yv, allk, s, value_means(yv, 16)), dense)
    s1 = build_summaries(yk, 1, store="fp32")
    keep = select(q, yk, n, s1, budget=10, sink=4, window=8)
    torch.testing.assert_close(attend_tail(q, yk, yv, keep, s1, value_means(yv, 1, store="fp32")), dense,
                               rtol=1e-4, atol=1e-5)


def test_tail_correction_reduces_error_on_diffuse_attention():
    n = 4096
    yk, yv = cache(n)
    q = query() * 0.2                                     # flat attention: selection alone misses most mass
    dense, _ = attend(q, yk, yv, torch.ones(HK, n, dtype=torch.bool))
    s = build_summaries(yk, 64)
    keep = select(q, yk, n, s, budget=256, sink=16, window=128)
    plain, _ = attend(q, yk, yv, keep)
    tail = attend_tail(q, yk, yv, keep, s, value_means(yv, 64))
    assert (tail - dense).norm() < 0.5 * (plain - dense).norm()


def test_tokens_appended_after_summaries_stay_in_window():
    """Decode appends keys after the summaries were built: allowed while they lie in the window, rejected after."""
    n0, n = 2000, 2100
    yk, yv = cache(n + 200)
    s = build_summaries(yk[:, :n0], 64)
    q = query()
    keep = select(q, yk, n, s, budget=256, sink=16, window=128)
    assert keep[:, n - 128:].all() and (keep[:, 16:n - 128].sum(-1) <= 256).all()
    out = attend_tail(q, yk, yv, keep, s, value_means(yv[:, :n0], 64))
    assert torch.isfinite(out).all()
    with pytest.raises(ValueError):
        select(q, yk, n0 + 200, s, budget=256, sink=16, window=128)
