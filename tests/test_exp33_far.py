"""Exp 33 far-context oracle (far.py): far keys at slot positions are exactly a wider window when the 'far' tokens are
the rows just below the window; zero pages = the plain sim; page selection; harvest aggregation; and (CUDA) the
harvest leaves the target's tokens unchanged and the prefill collector reproduces the drafter's K / V."""
import math

import pytest
import torch

from experiments.exp_33_long_drafter.drafter import accept_from_tree, draft_tree_ref
from experiments.exp_33_long_drafter.far import (FarScorer, far_accept, far_kv, page_tokens, select_pages,
                                                 stable_far)
from experiments.exp_33_long_drafter.sim import drafter_accept
from tests.test_exp33_drafter import V, _tiny, _traj


def _unrot(m, taps, ids_next):
    state = m.project(taps)
    _, k, v = m.qkv(state, m.embed(ids_next), torch.zeros(ids_next.shape[0], dtype=torch.long, device=state.device))  # RoPE at 0 = id
    return k, v


@torch.no_grad()
def test_far_slots_equal_wider_window():
    """Far tokens = the Fn rows just below the W-window, at slot positions -> exactly the (W + Fn)-window drafter:
    step-0 hidden states and tree acceptance."""
    m = _tiny()
    S, W, Fn, k, depth, total = 64, 8, 6, 3, 4, 9
    taps, ids = _traj(S, seed=5)
    ids_next = ids[1:]
    ku, vu = _unrot(m, taps, ids_next)
    h_ref, K0, V0 = m.stable(taps, ids_next, W + Fn)
    ar = torch.arange(Fn)
    rows = torch.arange(W + Fn - 1, S - 1)
    h_rows, _ = stable_far(m, taps, ids_next, W, rows,
                           lambda r: far_kv(m, ku, vu, r[:, None] - W - Fn + 1 + ar, r, W), chunk=7)
    assert torch.allclose(h_rows, h_ref[rows], atol=1e-4, rtol=1e-4)
    h0 = h_ref.clone()
    h0[rows] = h_rows
    roots, truths = [], []
    for p in range(W + Fn, S - 1, 3):
        toks, pars, lvls, sel = draft_tree_ref(m, taps, ids, p, W + Fn, k, depth, total)
        i = (p * 7) % len(sel)
        path, nid = [], sel[i]
        while nid != -1:
            j = sel.index(nid)
            path.append(toks[j])
            nid = pars[j]
        roots.append(p)
        truths.append(path[::-1] + [V - 1] * (depth - len(path)))
    roots, truths = torch.tensor(roots), torch.tensor(truths)
    want = m.tree_accept(h_ref, K0, V0, roots, truths, window=W + Fn, top_k=k, depth=depth, total=total, chunk=4)
    got = m.tree_accept(h0, K0, V0, roots, truths, window=W, top_k=k, depth=depth, total=total, chunk=4,
                        far_fn=lambda p: far_kv(m, ku, vu, p[:, None] - W - Fn + ar, p - 1, W))
    assert got.tolist() == want.tolist()
    assert max(want.tolist()) >= 2
    # and the plain-window run differs somewhere (the far keys matter in this test)
    plain = m.tree_accept(*m.stable(taps, ids_next, W), roots, truths, window=W, top_k=k, depth=depth, total=total)
    assert plain.tolist() != want.tolist() or not torch.allclose(m.stable(taps, ids_next, W)[0], h_ref)


@torch.no_grad()
def test_zero_pages_equals_plain_sim():
    m = _tiny()
    S, W = 50, 12
    taps, ids = _traj(S, seed=7)
    h0, _, _ = m.stable(taps, ids[1:], W)
    pred = m.to_target(m.logits(h0).argmax(-1))           # the drafter's own depth-1 guesses: non-trivial acceptance
    traj = {"fed": ids[:S], "pred": pred, "taps": taps}
    seg = (20, S - 1)
    want, _ = drafter_accept(m, traj, seg, window=W, top_k=3, depth=4, total=8, chunk=6)
    scores = torch.rand(S, 3)
    kf = torch.zeros(3 * 128, m.nkv, m.hd)
    got = far_accept(m, traj, seg, scores, kf, kf, window=W, top_k=3, depth=4, total=8, n_pages=0, mode="prev",
                     chunk=6)
    assert got == want
    assert sum(want) > 0


def test_select_pages_modes():
    scores = torch.zeros(10, 5)
    scores[2, 4] = 1.0          # row 2 likes page 4
    scores[3, 1] = 1.0
    scores[7, 0] = 1.0
    scores[8, 3] = 2.0
    roots = torch.tensor([4, 8])
    prev = select_pages(scores, roots, 1, "prev", back=2)          # rows 2..3 / 6..7
    assert prev[:, 0].tolist() in ([4, 0], [1, 0])
    fut = select_pages(scores, roots, 1, "fut", depth=5)           # rows 4..8 / 8..9
    assert fut[:, 0].tolist() == [3, 3]
    froz = select_pages(scores, roots, 2, "frozen", i0=4, frozen_rows=2)
    assert froz.tolist() == [[1, 4], [1, 4]]                        # ascending page order
    r1, r2 = select_pages(scores, roots, 3, "rand", seed=1), select_pages(scores, roots, 3, "rand", seed=1)
    assert torch.equal(r1, r2) and (r1.diff(dim=-1) > 0).all()
    assert page_tokens(torch.tensor([[0, 2]])).tolist() == [list(range(128)) + list(range(256, 384))]


def test_far_scorer_aggregation():
    sc = FarScorer(n_layers=2, n_kv=2, capacity=4 * 128, n_far=3, max_rows=6, device="cpu")
    torch.manual_seed(0)
    want = torch.zeros(2, 3)
    for _ in range(2):                                   # two harvested layers
        b = torch.randn(2, 2, 4) * 3
        sc.blk(2).copy_(b)
        sc.add(2)
        want += torch.softmax(b * math.log(2.0), -1).mean(1)[:, :3]
    sc.commit(torch.tensor([3, 4]), 2)
    assert torch.allclose(sc.rows(6)[3:5], want / 2, atol=1e-6)
    assert sc.rows(6)[:3].abs().sum() == 0 and float(sc.acc.abs().sum()) == 0


# ------------------------------------------------------------------------------------------------ CUDA
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
def test_harvest_keeps_tokens_and_collector_matches_hidden_states():
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.far import FarCollector
    from experiments.exp_33_long_drafter.taps import TapSession, tap_layers_for
    from tests.test_exp33_spec import _drafter, _target
    m = _target()
    d = _drafter(m.model.embed_tokens)
    g = torch.Generator(device="cuda").manual_seed(2)
    ids = torch.randint(0, 512, (1, 900), device="cuda", generator=g)
    pre, ext = ids[:, :800], ids[0, 800:].tolist()
    outs = []
    for use in (False, True):
        coll = FarCollector(m, d, tap_layers_for(8), torch.cat([pre[0, 1:], ids[0, 800:801]]).cpu(), chunk=300)
        try:
            dec, _ = FastSpecDecoder.from_prefill(m, pre, 200, gammas=(1,), k_ws=2, sink=128, window=128,
                                                  read_kernel="triton", backend="triton")
        finally:
            coll.remove()
        sc = FarScorer(dec.L, dec.hk, dec.capacity, 800 // 128, 300, "cuda") if use else None
        sess = TapSession(dec, 300, scorer=sc)
        sess.extend(ext)
        outs.append(sess.decode(40, eos=()))
        if use:
            s = sc.rows(sess.n)
            assert s.shape == (sess.n, 6) and (s >= 0).all() and (s.sum(1) <= 1 + 1e-4).all()
            assert float(s.sum(1).min()) > 0.0
            # collector K / V vs the drafter applied to HF hidden states of the prompt
            with torch.no_grad():
                hs = m(pre, output_hidden_states=True).hidden_states
                taps = torch.stack([hs[li][0] for li in tap_layers_for(8)], 1)
                ku, vu = _unrot(d, taps, torch.cat([pre[0, 1:], ids[0, 800:801]]))
            for a, b in ((coll.k, ku), (coll.v, vu)):
                cs = torch.nn.functional.cosine_similarity(a.float().cuda().flatten(1), b.float().flatten(1), dim=-1)
                assert a.shape == b.shape and float(cs.min()) > 0.98, float(cs.min())
        del sess, dec
    assert outs[0] == outs[1]


@torch.no_grad()
def test_fold_memory_equals_explicit_far_keys_at_virtual_position():
    """FoldMemory (prompt keys streamed in chunks, merged by log-sum-exp, q rotated by -pv) == the same keys passed as
    explicit far keys RoPE'd at pv = base - W (concatenated softmax): step 0 and tree acceptance."""
    from experiments.exp_33_long_drafter.drafter import _rot, rope_cos_sin
    from experiments.exp_33_long_drafter.far import FoldMemory
    m = _tiny()
    S, W, k, depth, total, n_far = 60, 10, 3, 4, 9, 37
    taps, ids = _traj(S, seed=11)
    ids_next = ids[1:]
    g = torch.Generator().manual_seed(12)
    kf = torch.randn(n_far, m.nkv, m.hd, generator=g)
    vf = torch.randn(n_far, m.nkv, m.hd, generator=g)
    mem = FoldMemory(m, kf, vf, None, None, W, use_own=False, chunk=8)

    def at_pv(base):
        cos, sin = rope_cos_sin(base - W, m.hd, m.cfg.rope_theta, torch.float32)
        Kf = _rot(kf[None], cos[:, None, None], sin[:, None, None])                    # [R, n_far, nkv, hd]
        return Kf, vf[None].expand(base.numel(), -1, -1, -1)

    rows = torch.arange(15, S - 1)
    h_mem, (K0, V0) = stable_far(m, taps, ids_next, W, rows, None, chunk=7, mem=mem)
    h_exp, _ = stable_far(m, taps, ids_next, W, rows, lambda r: at_pv(r), chunk=7)
    assert torch.allclose(h_mem, h_exp, atol=1e-4, rtol=1e-4)
    h0 = m.stable(taps, ids_next, W)[0].clone()
    h0[rows] = h_mem
    roots = rows[rows < S - depth] + 1
    truth = torch.stack([ids[1 + p:1 + p + depth] for p in roots.tolist()])
    truth[:, 0] = m.to_target(m.logits(h0[roots - 1]).argmax(-1))     # depth 1 = the drafter's own guess
    a = m.tree_accept(h0, K0, V0, roots, truth, window=W, top_k=k, depth=depth, total=total, chunk=5, mem=mem)
    b = m.tree_accept(h0, K0, V0, roots, truth, window=W, top_k=k, depth=depth, total=total, chunk=5,
                      far_fn=lambda p: at_pv(p - 1))
    assert a.tolist() == b.tolist() and min(a.tolist()) >= 1


@torch.no_grad()
def test_fold_own_rows_and_empty_memory():
    """Own rows that left the window enter at pv (only rows <= base - W); an empty memory is the plain sim."""
    from experiments.exp_33_long_drafter.drafter import _rot, rope_cos_sin
    from experiments.exp_33_long_drafter.far import FoldMemory, fold_accept
    m = _tiny()
    S, W = 50, 8
    taps, ids = _traj(S, seed=13)
    ids_next = ids[1:]
    _, ku, vu = m.qkv(m.project(taps), m.embed(ids_next), torch.zeros(S, dtype=torch.long))
    mem = FoldMemory(m, None, None, ku, vu, W)
    rows = torch.arange(20, 40)
    h_mem, _ = stable_far(m, taps, ids_next, W, rows, None, chunk=6, mem=mem)

    def own_at_pv(r):                                   # rows j <= r - W, padded with copies of the newest
        outK, outV = [], []
        for x in r.tolist():
            js = torch.arange(0, x - W + 1)
            cos, sin = rope_cos_sin(torch.tensor(x - W), m.hd, m.cfg.rope_theta, torch.float32)
            outK.append(_rot(ku[js], cos, sin))
            outV.append(vu[js])
        return outK, outV
    for i, r in enumerate(rows.tolist()):              # one row at a time: own-old sets differ in length
        Ks, Vs = own_at_pv(torch.tensor([r]))
        h_exp, _ = stable_far(m, taps, ids_next, W, torch.tensor([r]), lambda _: (Ks[0][None], Vs[0][None]))
        assert torch.allclose(h_mem[i], h_exp[0], atol=1e-4, rtol=1e-4)
    # empty memory == plain drafter
    h0, _, _ = m.stable(taps, ids_next, W)
    pred = m.to_target(m.logits(h0).argmax(-1))
    traj = {"fed": ids[:S], "pred": pred, "taps": taps}
    want, _ = drafter_accept(m, traj, (20, S - 1), window=W, top_k=3, depth=4, total=8, chunk=6)
    got = fold_accept(m, traj, (20, S - 1), torch.zeros(0, m.nkv, m.hd), torch.zeros(0, m.nkv, m.hd), window=W,
                      top_k=3, depth=4, total=8, use_own=False, chunk=6)
    assert got == want and sum(want) > 0
