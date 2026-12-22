"""Exp 33 offline acceptance simulation (CPU): lookup tables equal exp 31's, chain / round bookkeeping."""
import numpy as np
import torch

from experiments.exp_33_long_drafter.sim import Lookup, h2, h3, lookup_accept, matched, rounds_tpv, truth_matrix


def test_hashes_match_exp31():
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder as F
    a = torch.randint(0, 129024, (1000,))
    b = torch.randint(0, 129024, (1000,))
    c = torch.randint(0, 129024, (1000,))
    assert np.array_equal(h2(a.numpy(), b.numpy()), F._h2(a, b).numpy())
    assert np.array_equal(h3(a.numpy(), b.numpy(), c.numpy()), F._h3(a, b, c).numpy())


def test_index_matches_exp31_index_prompt():
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    ids = torch.randperm(5000)[:3000]                    # distinct tokens: no duplicate-key write order issues
    dec = FastSpecDecoder.__new__(FastSpecDecoder)
    dec.dev = torch.device("cpu")
    dec.tr_next = torch.full((1 << 17,), -1, dtype=torch.long)
    dec.bi_next = torch.full((1 << 18,), -1, dtype=torch.long)
    dec.tri_next = torch.full((1 << 18,), -1, dtype=torch.long)
    dec.index_prompt(ids[None])
    lk = Lookup()
    lk.index(ids.numpy())
    assert np.array_equal(lk.tr, dec.tr_next.numpy())
    assert np.array_equal(lk.bi, dec.bi_next.numpy())
    assert np.array_equal(lk.tri, dec.tri_next.numpy())


def test_lookup_copies_a_repeated_passage():
    rng = np.random.default_rng(0)
    passage = rng.integers(10, 50000, 200).tolist()
    prompt = rng.integers(10, 50000, 300).tolist() + passage + [7, 8]
    # generated continuation = the passage again; fed rows = [8] + passage..., pred = next tokens
    gen = passage[:60]
    fed = torch.tensor([7, 8] + gen[:-1])
    pred = torch.tensor([8, gen[0]] + gen[1:])
    A = lookup_accept(prompt, fed, pred, (2, len(fed) - 1), 6)
    assert sum(A) / len(A) > 4.5


def test_rounds_and_truth():
    assert rounds_tpv([0, 0, 0, 0], 0, 3) == (4, 4)
    assert rounds_tpv([3, 9, 9, 9, 0], 0, 4) == (5, 2)            # 1 + 3, then the last row
    assert rounds_tpv([9, 9, 9], 0, 2) == (3, 1)                   # capped at the segment end
    pred = torch.arange(100, 110)
    t = truth_matrix(pred, torch.tensor([3, 8]), 9, 3)
    assert t.tolist() == [[103, 104, 105], [108, 109, -1]]
    assert matched([1, 2, 3], [1, 2, -1]) == 2 and matched([1, 5], [1, 2]) == 1


def test_spec_decode_pick_docs_slots():
    from experiments.exp_33_long_drafter.spec_decode import pick_docs
    tr = [{"meta": {"L": L, "source": f"{L}_{i}"}} for L in (8, 16) for i in range(6)]
    src = lambda ps: [t["meta"]["source"] for t in ps]
    assert src(pick_docs(tr, [8, 16], "1,3,5", 2)) == ["8_1", "8_3", "8_5", "16_1", "16_3", "16_5"]
    assert src(pick_docs(tr, [8, 16], "8:0,1,2,3,4,5;16:0,2,4", 2)) == [f"8_{i}" for i in range(6)] + \
        ["16_0", "16_2", "16_4"]
    assert src(pick_docs(tr, [16], "", 2)) == ["16_0", "16_1"]
