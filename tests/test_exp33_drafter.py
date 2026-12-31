"""Exp 33 drafter: batched tree-acceptance simulator vs a plain per-node EAGLE-3 draft, training-time-test unroll vs
an explicit chain, window cap, checkpoint round trip (CPU, tiny random drafter)."""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.exp_33_long_drafter.drafter import (
    DraftConfig, LongDrafter, accept_from_tree, draft_tree_ref, rope_cos_sin, _attend)

V, DV, H = 300, 200, 64


def _tiny(seed=0):
    torch.manual_seed(seed)
    cfg = DraftConfig(hidden_size=H, target_hidden_size=H, intermediate_size=128, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=V, draft_vocab_size=DV, rope_theta=10000.0)
    emb = nn.Embedding(V, H)
    m = LongDrafter(cfg, emb).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.35)
        m.lm_head.weight.mul_(6.0)                       # peaky but not degenerate drafts
        ids = torch.randperm(V)[:DV].sort().values      # draft id -> target id, additive d2t
        m.d2t.copy_(ids - torch.arange(DV))
        m.t2d.zero_()
        m.t2d[ids] = True
    return m


def _traj(S, seed=1):
    g = torch.Generator().manual_seed(seed)
    taps = torch.randn(S, 3, H, generator=g)
    ids = torch.randint(0, V, (S + 1,), generator=g)
    return taps, ids


def test_tree_accept_matches_per_node_reference():
    m = _tiny()
    S, W, k, depth, total = 40, 16, 3, 4, 9
    taps, ids = _traj(S)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    rng = random.Random(0)
    roots, truths, want = [], [], []
    for p in (5, 17, 30, 39):
        toks, pars, lvls, sel = draft_tree_ref(m, taps, ids, p, W, k, depth, total)
        assert len(toks) == total
        for trial in range(4):
            # truth = the path to a random selected node, then random tokens (or fully random)
            if trial == 3:
                path = []
            else:
                i = rng.randrange(len(sel))
                path, nid = [], sel[i]
                while nid != -1:
                    j = sel.index(nid)
                    path.append(toks[j])
                    nid = pars[j]
                path = path[::-1]
            truth = path + [rng.randrange(V) for _ in range(depth - len(path))]
            roots.append(p)
            truths.append(truth)
            want.append(accept_from_tree(toks, pars, lvls, sel, truth))
    got = m.tree_accept(h0, K0, V0, torch.tensor(roots), torch.tensor(truths), window=W, top_k=k, depth=depth,
                        total=total, chunk=5)
    assert got.tolist() == want
    assert max(want) >= 3                                # the test really exercises deep paths


def test_tree_accept_unknown_truth_stops():
    m = _tiny()
    S, W = 30, 8
    taps, ids = _traj(S, seed=3)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    toks, pars, lvls, sel = draft_tree_ref(m, taps, ids, 20, W, 2, 3, 6)
    first = toks[[l == 1 for l in lvls].index(True)]
    got = m.tree_accept(h0, K0, V0, torch.tensor([20]), torch.tensor([[first, -1, -1]]), window=W, top_k=2, depth=3,
                        total=6)
    assert got.tolist() == [1]


def test_window_caps_stable_attention():
    """Positions further back than the window must not influence the stable pass."""
    m = _tiny()
    S, W = 24, 6
    taps, ids = _traj(S, seed=4)
    h_a, _, _ = m.stable(taps, ids[1:], W)
    taps2, ids2 = taps.clone(), ids.clone()
    taps2[:5] = torch.randn(5, 3, H)
    ids2[1:6] = torch.randint(0, V, (5,))
    h_b, _, _ = m.stable(taps2, ids2[1:], W)
    assert torch.allclose(h_a[5 + W:], h_b[5 + W:], atol=1e-5)
    assert not torch.allclose(h_a[5:5 + W], h_b[5:5 + W], atol=1e-3)


def test_ttt_unroll_matches_explicit_chain():
    """Step k of the training unroll at index t == drafting a teacher-forced chain from root t + 1."""
    m = _tiny()
    S, W, K = 20, 7, 4
    taps, ids = _traj(S, seed=5)
    labels = torch.randint(0, DV, (1, S))
    idp = torch.cat([ids, torch.zeros(K, dtype=torch.long)])[None]
    _, _, lgs = m.ttt_loss(taps[None], idp, labels, k_steps=K, window=W, return_logits=True)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    for t in (3, 11, 14):
        assert torch.allclose(lgs[0][0, t], m.logits(h0[t]).float(), atol=1e-4)
        hid, ks, vs = h0[t], [], []
        lo = max(0, t - W + 1)
        for k in range(1, K):
            if t + 1 + k > S:
                break
            q, kk, vv = m.qkv(hid, m.embed(ids[t + 1 + k]), torch.tensor(t + k))
            ks.append(kk)
            vs.append(vv)
            o = _attend(m, q, torch.cat([K0[lo:t + 1], torch.stack(ks)]), torch.cat([V0[lo:t + 1], torch.stack(vs)]))
            hid = m.post(hid, o)
            assert torch.allclose(lgs[k][0, t], m.logits(hid).float(), atol=1e-4), (t, k)


def test_ttt_loss_backward_and_labels():
    m = _tiny()
    m.train()
    S, K = 16, 3
    taps, ids = _traj(S, seed=6)
    labels = torch.full((1, S), -100)
    labels[0, 1:] = torch.randint(0, DV, (S - 1,))
    idp = torch.cat([ids, torch.zeros(K, dtype=torch.long)])[None]
    loss, stats = m.ttt_loss(taps[None], idp, labels, k_steps=K, window=8)
    loss.backward()
    assert m.fc.weight.grad is not None and torch.isfinite(m.fc.weight.grad).all()
    assert [n for _, n in stats] == [S - 1, S - 2, S - 3]     # step k predicts P[t + 1 + k]


def test_rope_float64_relative_phase_at_1m():
    a_cos, a_sin = rope_cos_sin(torch.tensor([5, 9]), 128, 10000.0, torch.float32)
    b_cos, b_sin = rope_cos_sin(torch.tensor([1_000_005, 1_000_009]), 128, 10000.0, torch.float32)
    q = torch.randn(128)
    k = torch.randn(128)

    def rot(x, c, s):
        h = 64
        return x * c + torch.cat((-x[h:], x[:h])) * s
    d_a = rot(q, a_cos[1], a_sin[1]) @ rot(k, a_cos[0], a_sin[0])
    d_b = rot(q, b_cos[1], b_sin[1]) @ rot(k, b_cos[0], b_sin[0])
    assert abs(float(d_a - d_b)) < 1e-3


def test_save_load_roundtrip(tmp_path):
    m = _tiny()
    m.save(tmp_path / "d")
    m2 = LongDrafter.from_eagle(tmp_path / "d", embed=m._embed, dtype=torch.float32)
    for (n1, p1), (n2, p2) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert n1 == n2
        assert torch.allclose(p1.float(), p2.float(), atol=1e-2 * (p1.float().abs().max() + 1e-3))
    assert torch.equal(m.d2t, m2.d2t)


def test_t2d_index_inverts_d2t():
    m = _tiny()
    idx = m.t2d_index()
    ar = torch.arange(DV)
    assert torch.equal(idx[m.to_target(ar)], ar)
    assert int((idx >= 0).sum()) == DV


def test_soft_target_loss_reduces_to_hard_for_one_hot():
    m = _tiny()
    S, B, K = 12, 2, 4
    g = torch.Generator().manual_seed(9)
    taps = torch.randn(B, S, 3, H, generator=g)
    ids = torch.randint(0, V, (B, S + 4), generator=g)
    lab = torch.randint(0, DV, (B, S), generator=g)
    lab[0, 3] = -100
    hard, _ = m.ttt_loss(taps, ids, lab, k_steps=3, window=8)
    idx = torch.cat([lab.clamp(min=0)[..., None], torch.randint(0, DV, (B, S, K - 1), generator=g)], -1)
    prob = torch.zeros(B, S, K)
    prob[..., 0] = 1.0
    soft1, _ = m.ttt_loss(taps, ids, lab, k_steps=3, window=8, soft=(idx, prob), soft_weight=1.0)
    soft0, _ = m.ttt_loss(taps, ids, lab, k_steps=3, window=8, soft=(idx, prob), soft_weight=0.0)
    assert torch.allclose(hard, soft1, atol=1e-5) and torch.allclose(hard, soft0)
    prob2 = torch.full((B, S, K), 1.0 / K)                                 # a spread target changes the loss
    soft2, _ = m.ttt_loss(taps, ids, lab, k_steps=3, window=8, soft=(idx, prob2), soft_weight=1.0)
    assert not torch.allclose(hard, soft2)


def _greedy_truth(m, h0, K0, V0, roots, W, depth):
    """Truth rows = the drafter's own top-1 chain for the first few tokens, then a deviation: acceptance varies."""
    from experiments.exp_33_long_drafter.sim import truth_matrix
    g = torch.Generator().manual_seed(4)
    tr = torch.randint(0, V, (roots.numel(), depth), generator=g)
    for i, p in enumerate(roots.tolist()):
        n_ok = i % (depth + 1)
        for d in range(1, n_ok + 1):
            tr_d = tr[i:i + 1, :d].clone()
            tr_d[0, d - 1] = -1
            best = None
            for c in range(V):                                   # brute force: the token that makes depth d accept
                tr_d[0, d - 1] = c
                if int(m.tree_accept(h0, K0, V0, roots[i:i + 1], tr_d, window=W, top_k=1, depth=d, total=d)) == d:
                    best = c
                    break
            if best is None:
                break
            tr[i, d - 1] = best
    return tr


def test_adaptive_stop_limits_and_dyn_tree_parity():
    """tree_accept(stop=): tau = 0 (branch and bound only) == the fixed d_max tree for every root; tau > 1 stops at
    d_min == the fixed d_min tree; tau = 0.2 equals dyn_tree.py's beam trace + maxp stop rule (same roots)."""
    from experiments.exp_33_long_drafter.cost import Cost
    from experiments.exp_33_long_drafter.dyn_tree import _choose_stop_step, beam_trace
    m = _tiny(seed=21)
    S, W, Dm, k, T = 40, 16, 7, 4, 15
    taps, ids = _traj(S, seed=22)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    roots = torch.arange(8, 32)
    truth = _greedy_truth(m, h0, K0, V0, roots, W, Dm)
    full = m.tree_accept(h0, K0, V0, roots, truth, window=W, top_k=k, depth=Dm, total=T, chunk=5)
    assert full.max() >= 2
    a0, d0 = m.tree_accept(h0, K0, V0, roots, truth, window=W, top_k=k, depth=Dm, total=T, chunk=5, stop=(0.0, 2))
    assert torch.equal(a0, full) and int(d0.max()) <= Dm
    a2, d2 = m.tree_accept(h0, K0, V0, roots, truth, window=W, top_k=k, depth=Dm, total=T, chunk=5, stop=(2.0, 3))
    assert torch.equal(a2, m.tree_accept(h0, K0, V0, roots, truth[:, :3], window=W, top_k=k, depth=3, total=T))
    assert bool((d2 == 3).all())
    a1, d1 = m.tree_accept(h0, K0, V0, roots, truth, window=W, top_k=k, depth=Dm, total=T, chunk=5, stop=(0.2, 2))
    tr = beam_trace(m, h0, K0, V0, roots, truth, window=W, top_k=k, max_depth=Dm, t_budgets=(T,), chunk=7)
    c = Cost({"draft": [{"fp8": True, "window": 1024, "k": k, "D": 6, "T": 15, "round_ms": 2.5, "advance_ms": 0.3}],
              "verify": [{"L": 131072, "read_kernel": "wg", "T": 16, "ms": 8.0}]}, kernel="wg", fp8=True, window=1024)
    acc, _, steps, _, _ = _choose_stop_step(tr, T, "maxp", c, 131072, d_min=2, d_max=Dm, tau=0.2)
    assert a1.tolist() == acc and d1.tolist() == [s + 1 for s in steps]
    assert len(set(d1.tolist())) >= 2
