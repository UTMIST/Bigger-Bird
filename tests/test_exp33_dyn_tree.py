"""Unit tests for Exp 33 offline dynamic draft tree evaluation (CPU, tiny random drafter)."""
import copy
import random

import numpy as np
import torch

from experiments.exp_33_long_drafter.cost import Cost
from experiments.exp_33_long_drafter.drafter import accept_from_tree
from experiments.exp_33_long_drafter.dyn_tree import (
    STATIC_TOPOLOGIES,
    _choose_stop_step,
    _draft_step_ms,
    beam_trace,
    best_first_ref,
    best_first_trace,
    evaluate_split,
    lookup_accept_and_hits,
    simulate_rounds,
    split_trajs,
    static_tree_accept,
)
from experiments.exp_33_long_drafter.sim import lookup_accept, rounds_tpv, truth_matrix
from tests.test_exp33_drafter import V, _tiny, _traj


def test_beam_trace_matches_drafter_tree_accept():
    m = _tiny(seed=11)
    S, W, max_d = 36, 16, 8
    taps, ids = _traj(S, seed=12)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    roots = torch.tensor([6, 14, 22, 30, 35])
    truth = truth_matrix(ids[1:], roots, S - 1, max_d)
    for k in (1, 2, 4):
        tr = beam_trace(m, h0, K0, V0, roots, truth, window=W, top_k=k, max_depth=max_d,
                        t_budgets=(10, 12, 15), chunk=2)
        for D in (2, 4, 6, 8):
            for T in (10, 12, 15):
                want = m.tree_accept(h0, K0, V0, roots, truth[:, :D], window=W, top_k=k, depth=D, total=T, chunk=2)
                got = tr["acc"][T][:, D - 1].long()
                assert got.tolist() == want.tolist(), (k, D, T, got.tolist(), want.tolist())


def test_best_first_matches_per_node_reference_and_is_ancestor_closed():
    m = _tiny(seed=13)
    S, W, max_d = 32, 12, 8
    taps, ids = _traj(S, seed=14)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    rng = random.Random(7)
    for batch_b, steps, total in ((1, 6, 10), (2, 5, 12), (4, 4, 15)):
        roots, truths, want = [], [], []
        for p in (6, 18, 28):
            toks, pars, lvls, sel = best_first_ref(m, taps, ids, p, W, batch_b, steps, max_d, total,
                                                   init_k=15, child_k=6)
            assert len(toks) == total
            # Verify strict ancestor-closure
            sel_set = set(sel)
            for nid, par in zip(sel, pars):
                assert par == -1 or (par in sel_set and par < nid)
            for trial in range(3):
                if trial == 2:
                    path = []
                else:
                    i = rng.randrange(len(sel))
                    path, nid = [], sel[i]
                    while nid != -1:
                        j = sel.index(nid)
                        path.append(toks[j])
                        nid = pars[j]
                    path = path[::-1]
                truth = path + [rng.randrange(V) for _ in range(max_d - len(path))]
                roots.append(p)
                truths.append(truth)
                want.append(accept_from_tree(toks, pars, lvls, sel, truth))
        tr = best_first_trace(m, h0, K0, V0, torch.tensor(roots), torch.tensor(truths), window=W,
                              batch_b=batch_b, max_steps=steps, max_depth=max_d, init_k=15, child_k=6,
                              t_budgets=(total,), chunk=4)
        got = tr["acc"][total][:, steps].long().tolist()
        assert got == want, (batch_b, steps, total, got, want)
        assert max(want) >= 2


def test_bnb_early_stopping_is_exact():
    """Exact branch-and-bound stopping (active <= 0) must yield identical accepted lengths as full d_max."""
    m = _tiny(seed=19)
    S, W, max_d = 32, 12, 10
    taps, ids = _traj(S, seed=20)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    roots = torch.arange(5, 25)
    # Build a mix of matching and non-matching truths
    truth = truth_matrix(ids[1:], roots, S - 1, max_d)
    bench = {
        "draft": [{"fp8": True, "window": 1024, "k": 4, "D": 6, "T": 15, "round_ms": 2.5, "advance_ms": 0.35}],
        "verify": [{"L": 131072, "read_kernel": "wg", "T": 16, "ms": 8.15}],
    }
    c = Cost(bench, kernel="wg", fp8=True, window=1024)

    for tr in (
        beam_trace(m, h0, K0, V0, roots, truth, window=W, top_k=4, max_depth=max_d, t_budgets=(15,), chunk=8),
        best_first_trace(m, h0, K0, V0, roots, truth, window=W, batch_b=4, max_steps=max_d - 1, max_depth=max_d,
                         init_k=15, child_k=6, t_budgets=(15,), chunk=8),
    ):
        acc_full, _, steps_full, _, _ = _choose_stop_step(tr, 15, "fixed", c, 131072, d_max=max_d)
        acc_bnb, _, steps_bnb, _, _ = _choose_stop_step(tr, 15, "bnb", c, 131072, d_min=2, d_max=max_d)
        assert acc_bnb == acc_full
        assert all(sb <= sf for sb, sf in zip(steps_bnb, steps_full))


def test_static_topologies_have_15_nodes_and_run():
    m = _tiny(seed=21)
    S, W = 28, 12
    taps, ids = _traj(S, seed=22)
    h0, K0, V0 = m.stable(taps, ids[1:], W)
    roots = torch.tensor([6, 12, 20])
    # Plant depth-1 argmax truth so static trees accept >= 1
    top1 = m.to_target(m.logits(h0[roots - 1]).argmax(-1))
    truth = torch.full((3, 10), -1, dtype=torch.long)
    truth[:, 0] = top1
    for name, spec in STATIC_TOPOLOGIES.items():
        acc, (w, d, total) = static_tree_accept(m, h0, K0, V0, roots, truth, window=W, spec=spec, chunk=2)
        assert total == 15, (name, total)
        assert acc.tolist() == [1, 1, 1], (name, acc.tolist())
        assert 1 <= w <= 8 and d == len(spec)


def test_lookup_accept_and_hits_matches_sim():
    rng = np.random.default_rng(42)
    passage = rng.integers(10, 50000, 100).tolist()
    prompt = rng.integers(10, 50000, 150).tolist() + passage + [7, 8]
    gen = passage[:40]
    fed = torch.tensor([7, 8] + gen[:-1])
    pred = torch.tensor([8, gen[0]] + gen[1:])
    seg = (2, len(fed) - 1)
    want = lookup_accept(prompt, fed, pred, seg, 4)
    got, hits = lookup_accept_and_hits(prompt, fed, pred, seg, 4)
    assert got == want
    assert max(hits) == 3 and all(0 <= h <= 3 for h in hits)


def test_cost_parity_and_visited_round_accounting():
    bench = {
        "draft": [
            {"fp8": True, "window": 1024, "k": 8, "D": 6, "T": 15, "round_ms": 2.60, "advance_ms": 0.35},
            {"fp8": True, "window": 1024, "k": 8, "D": 8, "T": 15, "round_ms": 3.45, "advance_ms": 0.35},
        ],
        "verify": [{"L": 1048576, "read_kernel": "wg", "T": 16, "ms": 29.27}],
    }
    c = Cost(bench, kernel="wg", fp8=True, window=1024, overhead_ms=0.15)
    # Fixed arm parity with cost.py
    acc = [2, 0, 0, 3, 0, 0, 0, 1, 0, 0]   # 10 generated tokens; visited roots: 0 (a=2 -> +3), 3 (a=3 -> +4), 7 (a=1 -> +2), 9 (a=0 -> +1) => 4 rounds
    gen, rds = rounds_tpv(acc, 0, 9)
    assert (gen, rds) == (10, 4)
    d_ms = [_draft_step_ms(c, 8, 5)] * 10
    v_ms = [c.verify_ms(1048576, 16)] * 10
    res = simulate_rounds(acc, d_ms, v_ms, c.overhead, 0, 9)
    ms_want, td_want, tv_want = c.ms_per_token("ft_W1024_k8_D6_T15", 1048576, gen / rds)
    assert abs(res["tot_ms"] / res["gen"] - ms_want) < 1e-9
    assert abs(res["tot_draft_ms"] / res["rounds"] - td_want) < 1e-9
    assert abs(res["tot_verify_ms"] / res["rounds"] - tv_want) < 1e-9

    # Non-visited roots must NOT affect dynamic cost
    d_dyn = [1.0, 999.0, 999.0, 2.0, 999.0, 999.0, 999.0, 3.0, 999.0, 4.0]
    res_dyn = simulate_rounds(acc, d_dyn, v_ms, c.overhead, 0, 9)
    assert abs(res_dyn["tot_draft_ms"] - (1.0 + 2.0 + 3.0 + 4.0)) < 1e-9


def test_split_and_no_test_leakage():
    """Dev hyperparameter selection must be completely invariant to held-out test trajectories."""
    def fake_rec(L, src, seed):
        g = torch.Generator().manual_seed(seed)
        R, D = 40, 15
        def mk_tr(k):
            acc = {T: torch.randint(0, 6, (R, D), generator=g, dtype=torch.int8) for T in (10, 11, 12, 15)}
            exp = {T: torch.rand((R, D), generator=g).to(torch.float16) * 4.0 for T in (10, 11, 12, 15)}
            st = {T: (-torch.rand((R, D), generator=g) * 5.0).to(torch.float16) for T in (10, 11, 12, 15)}
            gub = {T: (torch.rand((R, D), generator=g) * 0.5).to(torch.float16) for T in (10, 11, 12, 15)}
            act = {T: torch.randint(0, k + 1, (R, D), generator=g, dtype=torch.int8) for T in (10, 11, 12, 15)}
            md = {T: torch.randint(1, D + 1, (R, D), generator=g, dtype=torch.int8) for T in (10, 11, 12, 15)}
            return {
                "kind": "beam", "k": k, "max_steps": D - 1,
                "acc": acc, "exp_acc": exp, "s_t": st, "gain_ub": gub, "active": act, "max_d": md,
                "max_f": (-torch.rand((R, D), generator=g) * 4.0).to(torch.float16),
                "mass_f": (torch.rand((R, D), generator=g) * 1.5).to(torch.float16),
                "root_p1": torch.rand(R, generator=g).to(torch.float16),
                "root_p12": torch.rand(R, generator=g).to(torch.float16),
                "root_ent": torch.rand(R, generator=g).to(torch.float16),
            }
        rec = {
            "L": L, "source": src, "group": ("doc", L), "seg": (10, 10 + R - 1), "gen": R,
            "lookup": {n: {"acc": [1] * R, "hits": [2] * R} for n in (3, 4, 5)},
            "static": {nm: {"acc": torch.ones(R, dtype=torch.int8), "shape": (4, len(sp), 15)}
                       for nm, sp in STATIC_TOPOLOGIES.items()},
        }
        for k in (1, 2, 4, 8):
            rec[f"beam_k{k}"] = mk_tr(k)
            rec[f"bf_B{k}"] = mk_tr(k)
        return rec

    recs = []
    seed = 0
    for L in (131072, 524288, 1048576):
        for src in ("pg19", "arxiv", "govreport", "wiki", "code", "pg19"):
            recs.append(fake_rec(L, src, seed))
            seed += 1
    dev_idx, test_idx = split_trajs(recs, mode="even_dev")
    assert len(dev_idx) == 9 and len(test_idx) == 9
    assert set(dev_idx).isdisjoint(test_idx)

    bench = {
        "draft": [
            {"fp8": True, "window": 1024, "k": 8, "D": 6, "T": 15, "round_ms": 2.60, "advance_ms": 0.35},
            {"fp8": True, "window": 1024, "k": 4, "D": 8, "T": 15, "round_ms": 3.36, "advance_ms": 0.35},
            {"fp8": True, "window": 1024, "k": 2, "D": 12, "T": 15, "round_ms": 4.95, "advance_ms": 0.35},
            {"fp8": True, "window": 1024, "k": 0, "D": 7, "T": 7, "round_ms": 2.28, "advance_ms": 0.35},
        ],
        "verify": [
            {"L": 131072, "read_kernel": "wg", "T": 16, "ms": 8.16},
            {"L": 524288, "read_kernel": "wg", "T": 16, "ms": 16.98},
            {"L": 1048576, "read_kernel": "wg", "T": 16, "ms": 29.27},
        ],
    }
    res1 = evaluate_split(recs, bench, split_mode="even_dev")

    # Corrupt ALL held-out test records dramatically -> `selected` and `selected_per_L` must remain identical!
    recs2 = copy.deepcopy(recs)
    for ti in test_idx:
        for k in (1, 2, 4, 8):
            for T in (10, 11, 12, 15):
                recs2[ti][f"beam_k{k}"]["acc"][T].fill_(14)
                recs2[ti][f"bf_B{k}"]["acc"][T].fill_(0)
    res2 = evaluate_split(recs2, bench, split_mode="even_dev")
    assert res1["selected"] == res2["selected"]
    assert res1["selected_per_L"] == res2["selected_per_L"]
    assert res1["dev"] == res2["dev"]
    assert res1["test"] != res2["test"]
