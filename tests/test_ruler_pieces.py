import numpy as np

from bigger_bird.eval import ruler_pieces as rp


def test_cut_covers_and_prefers_newlines():
    br = np.zeros(2000, dtype=np.int8)
    br[[200, 250, 900]] = 2
    br[500:520] = 1
    ps = rp.cut(br, 17, 1990)
    assert ps[0, 0] == 17 and ps[-1, 1] == 1990 and (ps[1:, 0] == ps[:-1, 1]).all()
    assert (ps[:, 1] - ps[:, 0]).max() <= 256
    assert ps[0, 1] == 251 and ps[1, 1] == 507      # the last newline in reach; then the last sentence end


def test_pick_budget_and_frame():
    ps = rp.cut(np.zeros(1000, dtype=np.int8), 10, 990, 100)
    sel, taken = rp.pick(1000, 10, 990, ps, [3, 0, 5], 200)
    assert taken == [3, 0] and len(sel) == 20 + 200 and sel[0] == 0 and sel[-1] == 999


def test_score_matches_ruler():
    assert rp.score("niah_multivalue", " 111, 222 and 333", ["111", "222", "333", "444"]) == 0.75
    assert rp.score("qa_1", "in France.", ["Spain", "france"]) == 1.0
    assert rp.score("vt", "abcde", ["ABCDE", "FGHIJ"]) == 0.5


def test_break_table():
    assert rp.break_table(["Ċ", ".Ċ", "dog", ".", '."', "Ġa"]).tolist() == [2, 2, 0, 1, 1, 0]


def test_split_text_uses_last_example():
    t = ("<|begin_of_text|>user\n\nMemorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
         "VAR A = 12345\nQuestion: Find all variables that are assigned the value 12345 in the text above. Answer: A\n\n"
         "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\nVAR B = 7\n"
         "Question: Find all variables that are assigned the value 7 in the text above.<|eot_id|>x")
    a, b, q = rp.split_text("vt", t)
    assert t[a:b] == "VAR B = 7" and q.startswith("Find all variables that are assigned the value 7")


def test_compact_maps_pieces_into_the_kept_sequence():
    ps = np.array([[2, 5], [5, 9], [9, 12], [12, 20]])
    sel, taken = rp.pick(24, 2, 20, ps, [3, 1], 12)
    kept = np.sort(taken)
    sub = rp.compact(sel, ps, kept)
    ids = np.arange(24) * 10
    for (a, b), k in zip(sub, kept):
        assert (ids[sel][a:b] == ids[ps[k, 0]:ps[k, 1]]).all()
    with np.testing.assert_raises(ValueError):
        rp.compact(sel, ps, np.array([0]))


def test_pick_halo_keeps_neighbours_within_budget():
    ps = np.array([(a, a + 10) for a in range(5, 105, 10)])
    sel, taken = rp.pick_halo(110, 5, 105, ps, [4, 5, 0, 9], 60)
    assert taken == [4, 5, 0]                              # 3-6 (40 tokens), then 0-1 (20): full
    assert sel.tolist() == list(range(0, 25)) + list(range(35, 75)) + list(range(105, 110))
