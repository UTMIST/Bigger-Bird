import numpy as np

from bigger_bird.eval import hop_pieces as hp


def test_words_drop_stop_words():
    assert hp.words("Where is the football? Mary took it.") == ["football", "mary", "took"]


def test_attended_blocks_skip_question_words_and_used():
    att = np.zeros(100)
    att[12] = 5.0          # block 10-20: only question words
    att[33] = 4.0          # block 30-40: new words
    att[55] = 3.0          # block 50-60: new words, but skipped as used
    att[71] = 2.0          # block 70-80: new words
    texts = {10: "where is the football", 30: "Mary picked up the football there", 50: "John went to the garden",
             70: "Mary went to the kitchen"}
    out = hp.attended_blocks(att, 10, 90, 10, 2, lambda s, e: texts.get(s, "the of"), "Where is the football?",
                             skip=lambda s, e: s == 50)
    assert [(s, e) for s, e, _ in out] == [(30, 40), (70, 80)]


def test_random_blocks_inside_range():
    out = hp.random_blocks(5, 65, 16, 3, np.random.default_rng(0))
    assert len(out) == 3 and all(5 <= s < e <= 65 for s, e, _ in out)


def test_top_tokens_order_and_filter():
    att = np.array([0, 9, 8, 7, 6, 5, 0.0])
    toks = ["<s>", "football", "Mary", ",", "kitchen", "went", "?"]
    assert hp.top_tokens(att, 1, 6, 2, lambda i: toks[i], "Where is the football?") == [2, 4]


def test_extend_adds_new_pieces_within_budget():
    ps = np.array([[10, 20], [20, 30], [30, 40], [40, 50]])
    sel, taken = hp.extend(60, 10, 50, ps, [1], [1, 3, 0, 2], 15)
    assert taken == [1, 3] and sel.tolist() == list(range(10)) + list(range(20, 30)) + list(range(40, 60))


def test_pieces_of_and_recall():
    ps = np.array([[10, 20], [20, 30], [30, 40]])
    assert hp.pieces_of([5, 12, 29, 45], ps) == {0, 1}
    assert hp.recall([0, 2], {0, 1}) == 0.5 and hp.recall([1], set()) is None


def test_attended_blocks_mean():
    att = np.zeros(40)
    att[5] = 9.0                       # one spike in block 0-10
    att[20:30] = 2.0                   # broad attention on block 20-30
    out = hp.attended_blocks(att, 0, 40, 10, 1, lambda s, e: "Mary kitchen", "q?", agg="mean")
    assert [(s, e) for s, e, _ in out] == [(20, 30)]
