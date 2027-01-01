import numpy as np
import pytest

from experiments.atlas.atlas import mentions, prompt, routes
from experiments.atlas.atlas_blocks import boundaries, layout, reference_mask
from experiments.atlas.atlas_index import Archive
from experiments.atlas.atlas_t import direct, lexical_eight, select, shared_first, shortlist
from experiments.atlas.atlas_t_run import grade
from experiments.atlas.atlas_t_search import ImpactArchive


@pytest.mark.parametrize("n,bounds", [
    (9, [0, 8]), (64, [2, 63]), (180, [0, 1, 52, 96, 170]),
    (231, [19, 82, 121, 218]), (701, [33, 258, 260, 581, 630]),
])
def test_tiles_match_oracle(n, bounds):
    tiles, count = layout(n, bounds)
    mask = np.zeros((n, n), dtype=bool)
    ownership = np.zeros(n, dtype=int)
    for start, stop, prefix, local in tiles:
        assert 0 < stop - start <= 64 and 0 <= prefix <= local <= start < stop <= n
        for i in range(start, stop):
            ownership[i] += 1
            mask[i, :prefix] = True
            mask[i, local:i + 1] = True
    assert np.all(ownership == 1)
    np.testing.assert_array_equal(mask, reference_mask(n, bounds, "cpu").numpy())
    assert count == mask.sum()


@pytest.mark.parametrize("bad", [[], [1], [0, 2, 2], [-1, 3], [1, 3, 2], [1, 5]])
def test_reject_bad_layout(bad):
    with pytest.raises(ValueError):
        layout(5, bad)


def test_anchor_opens_only_the_first_article():
    b = [2, 5, 8, 12]
    isolated = reference_mask(14, b, "cpu").numpy()
    shared = reference_mask(14, shared_first(b), "cpu").numpy()
    expected = isolated.copy()
    expected[5:12, 2:5] = True
    np.testing.assert_array_equal(shared, expected)
    assert not shared[9, 6] and shared[-1].all()
    assert layout(14, shared_first(b))[1] == expected.sum()
    assert shared_first([2, 5]) == [2, 5]


class CharTokenizer:
    def __call__(self, s, **kwargs):
        return dict(input_ids=list(map(ord, s)), offset_mapping=[(i, i + 1) for i in range(len(s))])


def test_boundaries_and_lexical_equivalence(monkeypatch):
    monkeypatch.setattr("bigger_bird.runtime.model_config.PROMPT_FORMAT", "raw")
    docs = {i: [f"Title {i}", "Paris Lima."] for i in range(10)}
    docs.update({10: ["Paris", "France."], 11: ["Lima", "Peru."]})
    links = {i: [(0, 5, 10), (6, 10, 11)] for i in range(10)}
    first = list(links)
    q = "Capital of Peru?"
    seq, starts, off = prompt(CharTokenizer(), q, docs, first, 4096)
    b = boundaries(docs, starts, off)
    text = "".join(map(chr, seq))
    assert b == [text.index(f"Title {i}") for i in first] + [text.index("Question:")]
    flat = np.ones(len(seq))
    ref = routes(q, docs, links, starts, off, flat, flat)[0]["lexical"]
    assert lexical_eight(q, docs, first, mentions(links, starts, off)) == ref == [0, 1, 2, 3, 4, 11, 10, 5]


def test_direct_requires_both_top_hits_and_bypasses_probe():
    docs = {1: ["Rook", ""], 2: ["Bishop", ""], 3: ["Pawn", ""]}
    assert not direct([1, 3, 2], [1, 2])
    ids, info = select(None, None, "Rook or Bishop?", docs, {}, [1, 2, 3], "sparse6")
    assert ids == [1, 2] and info["direct"] and info["probe_tokens"] == info["edges"] == 0


def test_residual_path_and_attention_ablation():
    docs = {0: ["Orion", "Paris Lima. Population."], 1: ["Next", ""],
            2: ["Paris", "Population."], 3: ["Lima", "Capital."]}
    spans = [(0, 2, 0, 0, 5, 0, 1), (0, 3, 0, 6, 10, 1, 2)]
    args = ("Orion capital population?", docs, [0, 1], [0], spans)
    ids, trace = shortlist(*args, None, 4)
    assert ids == [0, 3, 2, 1] and [e["extra"] for e in trace] == [1, 0]
    ids, trace = shortlist(*args, np.array([0.8, 0.1]), 4)
    assert ids == [0, 2, 3, 1] and trace[0]["mention"] == "Paris"
    assert shortlist("?", {}, [], [], [], None, 4) == ([], [])


def test_grade_uses_actual_reader_ids_not_search_hits():
    item = dict(id="q", question="?", support=["A", "B"], answer="yes", kind="bridge",
                first=[1, 2], docs={1: ["A", ""], 2: ["B", ""]}, bm25_s=1, expand_s=0)
    row = grade(0, item, {"sparse4": {"ids": [1], "response": "Yes."}, "neutral4": {"ids": [1, 2]}})
    assert row["arms"]["sparse4"]["both"] == 0 and row["arms"]["sparse4"]["em"] == 1
    assert row["arms"]["neutral4"]["both"] == 1 and "em" not in row["arms"]["neutral4"]


def test_neutral_only_changes_probe_question(monkeypatch):
    import experiments.atlas.atlas_t as t

    monkeypatch.setattr("bigger_bird.runtime.model_config.PROMPT_FORMAT", "raw")
    monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
    probes = []

    def fake(model, ids, bounds, mode):
        text = "".join(map(chr, ids))
        probes.append((text[bounds[-1]:], mode))
        score = np.ones((24, len(ids)))
        score[:, text.index("Lima")] = 10
        return score

    monkeypatch.setattr(t, "attention_scores", fake)
    args = (None, CharTokenizer(), "Capital of Peru?", {0: ["Atlas", "Paris Lima."],
            1: ["Paris", "France."], 2: ["Lima", "Peru."]}, {0: [(0, 5, 1), (6, 10, 2)]}, [0])
    real, a = select(*args, "sparse6")
    control, b = select(*args, "neutral6")
    assert real == control == [0, 2, 1] and a["trace"] == b["trace"]
    assert probes == [("Question: Capital of Peru?", "sparse"), ("Question: " + t.NEUTRAL, "sparse")]
    assert a["trace"][0]["extra"] == 1


@pytest.mark.parametrize("min_postings", [1, 128, 1000])
def test_warm_search_matches_archive_with_ties_and_repeated_queries(min_postings):
    src = Archive()
    for i in range(300):
        text = "Mars Moon " + ("Ridge " if i % 2 else "Valley ")
        if i % 19 == 0:
            text += "Lake " * i
        src.add(f"Crater {i}", text, i + 1)
    src.finish()
    hot = ImpactArchive(src, min_postings)
    queries = ["Moon", "Ridge Valley", "Lake", "Lake Moon", "Crater 18", "Unknown",
               "valley RIDGE Ridge Mars", " ".join(map(str, range(42))), "Moon"]
    for query in queries:
        for k in (0, 1, 32, 300, 500):
            assert hot.search(query, k) == src.search(query, k)
            assert not np.any(hot.scores)
    a, b = src.retrieve("Lake Crater 18"), hot.retrieve("Lake Crater 18")
    assert all(a[k] == b[k] for k in ("first", "docs", "links"))


def test_saved_probe_and_frozen_choice():
    from experiments.atlas.atlas_t_report import ROOT, check_round, choose, load_run

    dev, fresh, live = [load_run(ROOT / f"{tag}.json.gz") for tag in ("tdev1", "tfresh1", "tlive1")]
    check_round(dev, fresh, live=live)
    assert choose(dev) == 6
    assert fresh["args"]["split"] == "fresh"


def test_saved_anchor_run_and_chart():
    from experiments.atlas.atlas_t_figure import OUT, matrix, render

    # Rebuilding the figure also audits T2 IDs, mask budgets, labels and live rankings.
    assert OUT.read_text(encoding="utf-8") == render()
    assert [matrix(mode).count('opacity="1"') for mode in ("sparse6", "anchor6", "full6")] == [8, 15, 36]
