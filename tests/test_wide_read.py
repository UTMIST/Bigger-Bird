"""CPU checks for the BABILong retrieval pilot."""
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.dual_memory import dual_memory as dm
from experiments.search import wide_read as wide


def test_shared_ranking_and_kept_frame(monkeypatch):
    # Stage R takes turns over these lists. Duplicate positions must only count once.
    n = 150000
    item = SimpleNamespace(ids=np.arange(n), head=12, tail=n - 25,
                           gold_pos=[100, 20000, 70000, 149900])
    spans = [(a, a + 64) for a in range(item.head, item.tail - 64, 64)]
    lists = [spans, spans, spans]
    monkeypatch.setattr(dm, "ranked_lists", lambda *_: (None, None, lists, None, None))
    cuts, info = wide.retrieve(None, item)
    assert [info[str(w)]["hits"] for w in wide.WIDTHS] == [1, 2, 3]
    np.testing.assert_array_equal(cuts[16], dm.retrieve(None, item)[2])
    for width, cut in cuts.items():
        assert len(cut) == width * 1024 + 37
        assert np.all(np.diff(cut) > 0)
        np.testing.assert_array_equal(cut[:12], item.ids[:12])
        np.testing.assert_array_equal(cut[-25:], item.ids[-25:])


def row(*hits):
    return dict(facts=100, retrieved={str(w): {"hits": k} for w, k in zip(wide.WIDTHS, hits)})


@pytest.mark.parametrize("hits, expected", [
    ((30, 31, 34), []),
    ((30, 35, 36), [("dense", 16), ("v3", 64), ("dense", 64)]),
    ((30, 31, 36), [("dense", 16), ("v3", 128), ("dense", 128)]),
    ((30, 36, 43), [("dense", 16), ("v3", 64), ("dense", 64), ("v3", 128)]),
])
def test_recall_gate(hits, expected):
    assert wide.choose([row(*hits)] * 40) == expected


def test_complete_story_gate():
    rows = [row(99, 99, 99)] * 38
    assert not wide.choose(rows + [row(99, 99, 99), row(99, 100, 100)])
    assert ("v3", 64) in wide.choose(rows + [row(99, 100, 100)] * 2)


def test_stored_pilot_is_complete_and_paired():
    import json
    from experiments.search.wide_report import ARCHIVE, validate
    run = json.loads(ARCHIVE.read_text())
    rows = validate(run)
    assert len(rows) == 40
    assert run["arms"] == [["dense", 16], ["v3", 64], ["dense", 64]]
    rows[-1]["arms"].pop("v364")
    with pytest.raises(AssertionError):
        validate(run)
