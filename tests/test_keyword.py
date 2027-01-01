import numpy as np

from experiments.search import keyword as kw

DOCS = ["The sky was grey.", "John got the football there.", "He sat down and wrote a long letter to his sister about it.",
        "John moved to the bathroom.", "Mary moved to the garden.", "A long walk by the sea."]


def test_sentences_cover_and_respect_the_limit():
    br = np.zeros(40, dtype=np.int8)
    br[[9, 12, 35]] = 1
    ps = kw.sentences(br, 3, 38, most=16)
    assert ps.tolist() == [[3, 10], [10, 13], [13, 29], [29, 36], [36, 38]]


def test_second_search_reaches_the_bridge_fact():
    ix = kw.Index(DOCS)
    q = {w: 1.0 for w in kw.words("Where is the football?")}
    first, s = ix.search(q)
    assert first.tolist() == [1]
    more = ix.next_words(first, s / s[0], q)
    assert set(more) == {"john", "got"}
    assert ix.search(more)[0].tolist() == [3, 1] or ix.search(more)[0].tolist() == [1, 3]


def test_bm25_matches_the_formula():
    import math
    ix = kw.Index(["x x y", "x z z z", "w"])
    o, s = ix.search({"x": 1.0})
    idf = math.log(1 + (3 - 2 + .5) / 2.5)
    want = [idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * n / (8 / 3))) for tf, n in ((2, 3), (1, 4))]
    assert o.tolist() == [0, 1] and np.allclose(s, want)


def test_in_turn_fills_the_budget_without_repeats():
    a, b = [(10, 20), (30, 40)], [(10, 20), (50, 60), (70, 90)]
    got = kw.in_turn(100, 2, 98, [a, b], 30)
    assert got.tolist() == [0, 1, *range(10, 20), *range(30, 40), *range(50, 60), 98, 99]
