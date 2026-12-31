"""Exp 33 fused drafter round (CUDA): FusedDraftRuntime keeps DraftRuntime's state exactly (ring K / V, slot_pos, n),
its hidden states and draft trees agree with the reference runtime, it is graph-safe, and its trees accept the
simulator's paths."""
import pytest
import torch
import torch.nn as nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _pair(fp8, seed=2, W=64, sharp=8.0):
    from experiments.exp_33_long_drafter.fused_round import FusedDraftRuntime
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    from tests.test_exp33_spec import _drafter
    torch.manual_seed(seed)
    emb = nn.Embedding(512, 1024).to("cuda", torch.bfloat16)
    d = _drafter(emb, seed=seed, sharp=sharp)
    return d, DraftRuntime(d, W, fp8=fp8), FusedDraftRuntime(d, W, fp8=fp8)


def _feed(rts, taps, ids, chunks):
    s = 0
    for c in chunks:
        for rt in rts:
            rt.advance(taps[s:s + c], ids[1 + s:1 + s + c], torch.tensor([c], device="cuda"))
        s += c


@pytest.mark.parametrize("fp8", [False, True])
def test_advance_state_matches_reference(fp8):
    d, ref, fu = _pair(fp8)
    S = 150                                                  # > W: the ring wraps
    g = torch.Generator(device="cuda").manual_seed(3)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=g)
    with torch.inference_mode():
        _feed((ref, fu), taps, ids, [16, 7, 16, 1, 16, 16, 9, 16, 16, 16, 16, 5])
        # padded advance: 6 rows computed, 3 kept
        for rt in (ref, fu):
            rt.advance(taps[:6], ids[1:7], torch.tensor([3], device="cuda"))
    assert torch.equal(ref.slot_pos, fu.slot_pos) and torch.equal(ref.n, fu.n)
    assert torch.equal(ref.Kc, fu.Kc) and torch.equal(ref.Vc, fu.Vc)      # K / V depend only on x: bit-exact
    err = (ref.last.float() - fu.last.float()).abs().max() / ref.last.float().abs().max()
    assert err < 2e-2, float(err)


def _ref_tree_from_logits(lgs, k, depth, total, d2t):
    """runtime.DraftRuntime.tree's bookkeeping with given logits (lgs[0] [1, V] root, lgs[s + 1] [k, V] expansion s).
    Returns (tokens, parents, depth) and, per expansion s, the ancestor node ids of the next level's rows."""
    from experiments.exp_33_long_drafter.fused_round import KMAX, RMAX
    to_t = lambda i: i + d2t[i]
    lp = torch.log_softmax(lgs[0].float(), -1)[0]
    sc, ix = lp.topk(k)
    sc = sc.clamp(max=0.0)
    tok = to_t(ix)
    ar = torch.arange(k, device=sc.device)
    all_s, all_t, all_p, all_l = [sc], [tok], [torch.full_like(ix, -1)], [torch.ones_like(sc)]
    base, beam_id, anc, ancs = 0, ar, [[] for _ in range(k)], []
    for s in range(depth - 1):
        cv, ci = torch.log_softmax(lgs[s + 1].float(), -1).topk(k, -1)
        cs = (sc[:, None] + cv.clamp(max=0.0)).reshape(-1)
        ct = to_t(ci).reshape(-1)
        all_s.append(cs)
        all_t.append(ct)
        all_p.append(beam_id[:, None].expand(k, k).reshape(-1))
        all_l.append(torch.full_like(cs, float(s + 2)))
        base += k if s == 0 else k * k
        if s < depth - 2:
            sc, si = cs.topk(k)
            par = si // k
            anc = [anc[p] + [RMAX + s * KMAX + p] for p in par.tolist()]
            ancs.append(anc)
            tok, beam_id = ct[si], base + si
    S, L = torch.cat(all_s), torch.cat(all_l)
    sel = (S - 1e-6 * L).topk(total).indices.sort().values
    pc = torch.cat(all_p)[sel]
    inv = torch.zeros(S.shape[0] + 1, dtype=torch.long, device=S.device)
    inv[sel + 1] = torch.arange(total, device=S.device) + 1
    return (torch.cat(all_t)[sel].tolist(), inv[pc + 1].tolist(), L[sel].long().tolist()), ancs


@pytest.mark.parametrize("k,depth,total", [(8, 6, 15), (4, 8, 15), (2, 12, 15), (1, 5, 5), (8, 2, 8), (3, 1, 3)])
def test_tree_bookkeeping_exact(k, depth, total):
    """Top-k / beam / candidate / selection kernels == runtime.tree's torch bookkeeping, on tie-free logits."""
    _, _, fu = _pair(False)
    V = fu.V
    g = torch.Generator(device="cuda").manual_seed(10 + k + depth)
    for trial in range(5):
        lgs = [torch.randn(1, V, device="cuda", generator=g) * 3] + \
              [torch.randn(k, V, device="cuda", generator=g) * 3 for _ in range(depth - 1)]
        want, ancs = _ref_tree_from_logits(lgs, k, depth, total, fu.d2t)
        with torch.inference_mode():
            fu.root_step(lgs[0], k)
            for s in range(depth - 1):
                fu.level_step(lgs[s + 1], k, s, depth)
                if s < depth - 2:
                    assert fu.anc[:k, :s + 1].tolist() == ancs[s]
            got = [x.tolist() for x in fu.select(k, depth, total)]
        assert got == list(want), (trial, got, want)


@pytest.mark.parametrize("fp8", [False, True])
def test_tree_layer_attention_matches_reference(fp8):
    """One tree level with ancestors: the fused layer (ring split + merge + ancestors + self) == runtime.layer."""
    from experiments.exp_33_long_drafter.fused_round import RMAX, KMAX
    d, ref, fu = _pair(fp8, W=256)
    S, k, s_lvl = 300, 4, 3
    g = torch.Generator(device="cuda").manual_seed(8)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=g)
    with torch.inference_mode():
        _feed((ref, fu), taps, ids, [16] * 18 + [12])
        hid = torch.randn(k, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
        tok = torch.randint(0, 512, (k,), device="cuda", generator=g)
        ancK = torch.randn(k, s_lvl, d.nkv, d.hd, device="cuda", dtype=torch.bfloat16, generator=g)
        ancV = torch.randn(k, s_lvl, d.nkv, d.hd, device="cuda", dtype=torch.bfloat16, generator=g)
        for b in range(k):                                     # node ids of the ancestors, as _beam lays them out
            for t in range(s_lvl):
                nid = RMAX + t * KMAX + (b + t) % k
                fu.NK[nid], fu.NV[nid] = ancK[b, t], ancV[b, t]
                fu.anc[b, t] = nid
        want, _, _ = ref.layer(hid, d.embed(tok), (ref.n + s_lvl).expand(k), ancK, ancV)
        x = fu._x(tok, hid, torch.arange(k, device="cuda"), k)
        got = fu._layer(x, fu.hid[:k], k, False, s_lvl=s_lvl, base_node=RMAX + s_lvl * KMAX, n_anc=s_lvl)
    err = (want.float() - got.float()).abs().max() / want.float().abs().max()
    assert err < 2e-2, float(err)


@pytest.mark.parametrize("fp8", [False, True])
def test_tree_agrees_with_reference(fp8):
    """End to end over many states: chains agree with the reference runtime except at bf16 logit ties; trees are
    always valid ancestor-closed trees and mostly identical (exact-tie order is implementation-defined in
    torch.topk, and the tie-free bookkeeping is checked exactly above)."""
    d, ref, fu = _pair(fp8, sharp=8.0)
    S = 400
    g = torch.Generator(device="cuda").manual_seed(4)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=g)
    same_chain = same_set = tot = 0
    with torch.inference_mode():
        s = 0
        while s + 5 <= S:
            _feed((ref, fu), taps[s:], ids[s:], [5])
            s += 5
            a = [x.tolist() for x in ref.tree(8, 6, 15)]
            b = [x.tolist() for x in fu.tree(8, 6, 15)]
            tok, par, dep = b
            for i, (p_, d_) in enumerate(zip(par, dep)):
                assert 0 <= p_ <= i and d_ == (1 if p_ == 0 else dep[p_ - 1] + 1)
            same_set += set(zip(a[0], a[2])) == set(zip(b[0], b[2]))
            same_chain += ref.chain(5).tolist() == fu.chain(5).tolist()
            tot += 1
    assert same_chain / tot >= 0.9 and same_set / tot >= 0.6, (same_chain, same_set, tot)


def test_fused_round_is_graph_safe():
    d, _, fu = _pair(True)
    S = 80
    g = torch.Generator(device="cuda").manual_seed(5)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=g)
    with torch.inference_mode():
        _feed((fu,), taps, ids, [16, 16, 16])
        st = [t.clone() for t in (fu.Kc, fu.Vc, fu.slot_pos, fu.n, fu.last)]
        a_t, a_i, a_v = taps[48:55].clone(), ids[49:56].clone(), torch.tensor([5], device="cuda")
        out = torch.zeros(3, 15, dtype=torch.long, device="cuda")

        def step():
            fu.advance(a_t, a_i, a_v)
            for i, x in enumerate(fu.tree(8, 6, 15)):
                out[i].copy_(x)
        step()
        want = out.clone()
        for t, s0 in zip((fu.Kc, fu.Vc, fu.slot_pos, fu.n, fu.last), st):
            t.copy_(s0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            step()
        torch.cuda.current_stream().wait_stream(s)
        for t, s0 in zip((fu.Kc, fu.Vc, fu.slot_pos, fu.n, fu.last), st):
            t.copy_(s0)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            step()
        for t, s0 in zip((fu.Kc, fu.Vc, fu.slot_pos, fu.n, fu.last), st):
            t.copy_(s0)
        out.zero_()
        gr.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, want)
    assert int(fu.n) == int(st[3]) + 5


def test_fused_tree_accepts_simulator_path():
    """As test_exp33_spec's runtime test: the simulator rooted after the same rows accepts the fused tree's deepest
    path in full."""
    from tests.test_exp33_spec import _drafter
    from experiments.exp_33_long_drafter.fused_round import FusedDraftRuntime
    emb = nn.Embedding(512, 1024).to("cuda", torch.bfloat16)
    d = _drafter(emb, seed=2, sharp=8.0)
    S, W, k, D, T = 70, 64, 4, 6, 15
    gen = torch.Generator(device="cuda").manual_seed(6)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=gen)
    rt = FusedDraftRuntime(d, W)
    with torch.inference_mode():
        _feed((rt,), taps, ids, [16, 16, 16, 16, 6])
        tok, par, dep = (x.tolist() for x in rt.tree(k, D, T))
        leaf = max(range(T), key=lambda i: dep[i])
        path, j = [], leaf + 1
        while j > 0:
            path.append(tok[j - 1])
            j = par[j - 1]
        path = path[::-1]
        assert len(path) >= 2
        h0, K0, V0 = d.stable(taps, ids[1:], W)
        h0 = torch.cat([h0, h0[-1:]])
        truth = torch.full((1, D), -1, dtype=torch.long, device="cuda")
        truth[0, :len(path)] = torch.tensor(path, device="cuda")
        acc = d.tree_accept(h0, K0, V0, torch.tensor([S], device="cuda"), truth, window=W, top_k=k, depth=D, total=T)
        assert int(acc[0]) == len(path)


def _stop_ref(fu, k, d, total, log_tau):
    """Adaptive stop rule after candidate level d from the candidate buffers and the next beams (sc)."""
    nc = k + (d - 1) * k * k
    key = fu.cs[:nc] - 1e-6 * fu.cl[:nc]
    s_t = key.topk(total).values[-1] if nc >= total else torch.tensor(float("-inf"), device=key.device)
    f = fu.sc[:k]
    return bool(((f > s_t).sum() == 0) | (f.max() < log_tau))


@pytest.mark.parametrize("k,total", [(8, 15), (4, 12), (4, 15)])
def test_select_stop_flag_exact(k, total):
    """_select(CHECK) writes the same tree as plain _select and the torch stop flag, at every level of random
    tie-free trees and for several tau (including always / never)."""
    import math
    _, _, fu = _pair(False)
    V, depth = fu.V, 9
    g = torch.Generator(device="cuda").manual_seed(40 + k)
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    seen = set()
    for trial in range(6):
        sharp = (0.5, 3.0, 12.0)[trial % 3]
        lgs = [torch.randn(1, V, device="cuda", generator=g) * sharp] + \
              [torch.randn(k, V, device="cuda", generator=g) * sharp for _ in range(depth - 1)]
        with torch.inference_mode():
            fu.root_step(lgs[0], k)
            for s in range(depth - 2):
                fu.level_step(lgs[s + 1], k, s, depth)
                d = s + 2
                plain = [x.clone() for x in fu.select(k, d, total)]
                for tau in (0.0, 0.05, 0.2, 0.5, 2.0):
                    lt = math.log(tau) if tau > 0 else float("-inf")
                    flag.fill_(7)
                    got = fu.select(k, d, total, flag=flag, log_tau=lt)
                    assert all(torch.equal(x, y) for x, y in zip(got, plain))
                    want = _stop_ref(fu, k, d, total, lt)
                    assert int(flag) == int(want), (trial, d, tau)
                    seen.add((tau, want))
    assert (0.2, True) in seen and (0.2, False) in seen            # the rule is exercised both ways


@pytest.mark.parametrize("fp8", [False, True])
def test_adaptive_tree_equals_fixed_tree_at_its_depth(fp8):
    """AdaptiveTree (graphs and eager) drafts exactly fused tree(k, d, total) at the depth d it stops at, and d is
    the first depth >= d_min where the stop rule holds (checked on fixed trees); force_depth overrides the flag."""
    import math
    from experiments.exp_33_long_drafter.fused_round import AdaptiveTree
    d, _, fu = _pair(fp8, sharp=4.0)
    S = 120
    g = torch.Generator(device="cuda").manual_seed(5)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=g)
    k, total, d_max = 4, 15, 9
    with torch.inference_mode():
        _feed((fu,), taps, ids, [16, 16, 16, 16])
        depths = set()
        for step in range(4):
            for tau, dmin in ((0.0, 2), (0.2, 2), (0.6, 3), (2.0, 2)):
                lt = math.log(tau) if tau > 0 else float("-inf")
                want_d = d_max
                for dd in range(dmin, d_max):
                    fu.tree(k, dd + 1, total)                          # leaves level dd's candidates + next beams
                    if _stop_ref(fu, k, dd, total, lt):
                        want_d = dd
                        break
                want = [x.clone() for x in fu.tree(k, want_d, total)]
                for graph in (False, True):
                    ad = AdaptiveTree(fu, k, d_max, total, tau, d_min=dmin, graph=graph)
                    got = [x.clone() for x in ad.draft()]
                    assert ad.depths == [want_d], (step, tau, graph, ad.depths, want_d)
                    assert all(torch.equal(x, y) for x, y in zip(got, want)), (step, tau, graph)
                    depths.add(want_d)
                    if tau == 2.0:
                        assert want_d == dmin
                fd = AdaptiveTree(fu, k, d_max, total, 0.2, graph=True, force_depth=6)
                got = [x.clone() for x in fd.draft()]
                assert fd.depths == [6] and all(torch.equal(x, y) for x, y in zip(got, fu.tree(k, 6, total)))
            fu.advance(taps[64 + 16 * step:80 + 16 * step], ids[65 + 16 * step:81 + 16 * step],
                       torch.tensor([5 + step], device="cuda"))
        assert len(depths) >= 3, depths


H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.skipif(not H100, reason="Hopper sm_90 required (exp 31 wg PATHS tree verify)")
def test_adaptive_rounds_are_lossless_e2e_cuda():
    """spec_decode.run_e2e with fused fixed-tree, lookup-branch and adaptive-depth arms through exp 31's external
    drafter hook: every arm emits the plain decode."""
    from types import SimpleNamespace
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.spec_decode import run_e2e
    from experiments.exp_33_long_drafter.taps import TapSession
    from tests.test_exp33_spec import _drafter, _target
    m = _target()
    ids = torch.randint(0, 512, (1, 700), device="cuda", generator=torch.Generator(device="cuda").manual_seed(9))
    pre, tail = ids[:, :660], ids[0, 660:].tolist()
    dec, _ = FastSpecDecoder.from_prefill(m, pre, 300, gammas=(15,), k_ws=16, read_kernel="wg", backend="triton")
    sess = TapSession(dec, 200)
    sess.extend(tail)
    gen = sess.decode(48, eos=())
    fed, pred, taps = sess.rows()
    traj = {"fed": fed, "pred": pred, "taps": taps, "segs": list(sess.segs), "meta": {"source": "t", "L": 700},
            "prompt_ids": ids[0].int().cpu()}
    del sess, dec
    d = _drafter(m.model.embed_tokens, seed=1, sharp=8.0)
    rows = run_e2e(m, None, [traj], d, SimpleNamespace(
        gammas=[], fp8=[True], fused=[1], window=64, read_kernel="wg", tree_list=[(4, 6, 15), (4, 8, 12, 3)],
        adaptive_list=[(4, 12, 15, 0.2, 2, 0), (4, 12, 12, 0.2, 2, 3), (8, 15, 15, 0.0, 2, 0)]))
    r = rows[0]
    assert r["ref_equals_recorded"] and r["gen"] == len(gen)
    assert len(r["arms"]) == 5
    for name, arm in r["arms"].items():
        assert arm["match"], name
        assert arm["tpv"] >= 1.0, name
