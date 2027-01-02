"""Stage Y's first reads (experiments.search.sparse_read) with a fake model and GPU; CPU."""
import numpy as np
import torch

from tests.test_reason_loop import Reader, book, item, no_gpu, probe                # noqa: F401 (stubs the GPU)

from experiments.atlas.atlas_blocks import layout, reference_mask
from experiments.dual_memory import dual_memory as dm
from experiments.search import reason_loop as rl, sparse_read as sr


def test_one_shared_passage_is_stage_u():
    sel = np.sort(np.random.default_rng(0).choice(90000, 9000, replace=False))
    for anchor in (sel[40], sel[700], sel[5000], sel[8900], 90001):
        order, bounds = sr.pack(sel, 100, 30, [anchor], 1)
        packed, want = dm.pack(sel, 100, 30, anchor)
        np.testing.assert_array_equal(sel[order], packed)
        assert bounds == want


def test_what_each_passage_sees():
    sel = np.arange(100 + 512 * 10 + 64)
    order, bounds = sr.pack(sel, 100, 30, [100 + 512 * 7, 100 + 512 * 7 + 5, 100 + 512 * 2, 3, 100 + 512 * 9], 3)
    assert sorted(order) == list(range(len(sel)))
    place = np.argsort(order)
    sees = reference_mask(len(sel), bounds, "cpu").numpy()
    passage = lambda k: place[100 + 512 * k + 200]
    for k in (0, 5, 8):
        seen = {j for j in range(10) if sees[passage(k), place[100 + 512 * j + 100]]}
        assert seen == {k, 2, 7, 9} and sees[passage(k), 50]                        # itself, the shared ones, the header
    assert sees[-1].all() and sees[-64].sum() == len(sel) - 63                      # the question sees everything
    assert layout(len(sel), bounds)[1] == sees.sum()                                # and the pair count is right


def test_same_pick_and_answer_when_the_signal_is_the_same(monkeypatch):
    monkeypatch.setattr(rl, "POOL", 1500)
    monkeypatch.setattr(rl, "READ", 300)
    monkeypatch.setattr(sr, "BLOCK", 128)
    reader, modes = Reader(), []
    it = item(reader.tok, book())

    def packed(ids, bounds, mode):
        modes.append((mode, len(ids)))
        return np.stack(probe(reader, ids, mode))

    reader.probe = packed
    x = sr.Kept(reader, it, 20, probe, notes_arms=False)
    x.start()
    for mode, share in sr.ARMS.values():
        pair, pairs = sr.first_read(x, mode, share)
        assert pairs == 1 if mode == "full" else 0 < pairs < 1
        np.testing.assert_allclose(pair, np.stack(x.pair))                          # back in the order of the text
        np.testing.assert_array_equal(rl.keep(it, x.log[0]["pool"], pair, 300), x.arms["main"]["sel"])
    assert [m for m, _ in modes] == ["full", "sparse", "sparse"] and {n for _, n in modes} == {len(x.log[0]["pool"])}


def test_questions_are_ones_already_used():
    from experiments.search.final_report import CHOSEN
    assert len(sr.JOBS) == 240 == len(set(sr.JOBS)) and {j[3] for j in sr.JOBS} == set(CHOSEN)


def test_saved_result():
    from pathlib import Path
    out = sr.report(Path(sr.__file__).parent / "results/sparse_read.jsonl")
    assert {a: out["both", a] for a in ("main", *sr.ARMS)} == dict(main=(148, 190), full=(152, 190), sparse1=(143, 191), sparse4=(148, 201))


def test_fresh_run_repeats_the_pilot(monkeypatch):
    """The same answer and pick as `evaluate` gives for `sparse4`, without running `main`."""
    from experiments.search import final_run as fr
    monkeypatch.setattr(rl, "POOL", 1500)
    monkeypatch.setattr(rl, "READ", 300)
    monkeypatch.setattr(sr, "BLOCK", 128)
    reader = Reader()
    it = item(reader.tok, book())
    reader.probe = lambda ids, bounds, mode: np.stack(probe(reader, ids, mode))
    monkeypatch.setattr(fr, "load", lambda tok, table, job: (rl.Loop, it, 20, lambda text: text == "kitchen", dict(question=it.question)))
    monkeypatch.setattr(fr, "holds", lambda it, job, rec, sel: [int(k) for k in sel])
    from experiments.search import wide_read
    monkeypatch.setattr(wide_read, "probe", probe)
    job = ("official", "1M", "qa1", 3)
    a, b = sr.evaluate(reader, None, job), sr.evaluate_fresh(reader, None, job)
    for k in ("response", "score", "n_read", "final", "pairs"):
        assert a["arms"]["sparse4"][k] == b["arms"]["sparse4"][k]
    assert a["first"] == b["first"] and list(b["arms"]) == ["sparse4"]


def test_chats_keep_their_own_steps(monkeypatch):
    """On LongMemEval the text, its order and the pick are Stage W's; with the same signal the answer is the same."""
    from bigger_bird.eval import longmemeval as lme
    from experiments.search import final_run as fr, wide_read
    from experiments.search.longmem_hybrid import chat_item
    from tests import test_final_run as tf
    tf.chat_format(monkeypatch)
    monkeypatch.setattr(sr, "BLOCK", 128)
    tok, e = tf.ChatTok(), tf.entry(fillers=25)
    lme.make_item(tok, e, "direct")                                             # fills the vocabulary
    it, reader, seen = chat_item(tok, tf.table(tok), e, "direct"), tf.Reader(tok), []

    def packed(ids, bounds, mode):
        seen.append((mode, sorted(ids)))
        return np.stack(probe(reader, ids, mode))

    reader.probe = packed
    monkeypatch.setattr(fr, "load", lambda tok, table, job: (fr.ChatLoop, it, it.max_new, None, {}))
    monkeypatch.setattr(wide_read, "probe", probe)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    job = ("longmem", "s", "longmem", 0)
    new, old = sr.evaluate_fresh(reader, None, job), fr.evaluate(reader, None, job)
    arm = new["arms"]["sparse4"]
    assert [m for m, _ in seen] == ["sparse"] and 0 < arm["pairs"] < 1 and arm["score"] is None
    pool = np.concatenate([np.arange(a, b) for a, b in old["pool"]])
    assert seen[0][1] == sorted(it.ids[pool])
    assert reader.prompts[0] == reader.prompts[1] and arm["n_read"] == old["n_read"]
    assert (new["first"], arm["final"], new["more"]) == (old["first"], old["final"], old["more"]) and arm["final"] == 1.0


def test_other_questions():
    assert len(sr.OTHER) == 1003 == len(set(sr.OTHER)) and {j[0] for j in sr.OTHER} == {"longmem", "lbv2"}


def test_fresh_questions_are_the_other_stories():
    assert len(sr.FRESH) == 760 == len(set(sr.FRESH)) and not set(sr.FRESH) & set(sr.JOBS)
    assert len(set(sr.FRESH) | set(sr.JOBS)) == 1000


def test_saved_fresh_result():
    from pathlib import Path
    out = sr.report_fresh(Path(sr.__file__).parent / "results/sparse_fresh.jsonl")
    assert out["new", "both", "right"] == (444, 424) and out["new", "both", "kept"] == (618, 602)
    assert out["all", "128k", "right"] == (308, 284) and out["all", "1M", "right"] == (284, 288)


def test_saved_result_on_other_benchmarks():
    from experiments.search import final_report as fp, sparse_other as so
    pairs, index = so.load()
    assert so.longbench(pairs["lbv2"], index) == (148, 148)
    assert so.longmem(pairs["longmem"], fp.read(so.MARKS), fp.read(fp.MARKS)) == (268, 284)
    assert set(so.batch(pairs["longmem"])) == set(fp.read(so.MARKS))
