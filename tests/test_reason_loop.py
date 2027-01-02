"""Stage V's loop (experiments.search.reason_loop) with a fake model, embedder and GPU, and its question sets; CPU."""
import re

import numpy as np
import pytest
import torch

from tests.test_longmemeval import Tok              # also stubs the GPU kernels on a machine without triton

from bigger_bird.eval import ruler_pieces as rp     # noqa: E402
from experiments.dual_memory import dual_memory as dm       # noqa: E402
from experiments.search import hybrid, keyword as kw, lbv2_build, reason_loop as rl, reason_run      # noqa: E402

NOTE = " Mary took the football.\nMissing: where Mary went.\nSearch: Mary went to the"


class WordTok(Tok):
    """One token per word or other character; template tokens stay whole."""

    def __call__(self, text, **kw):
        ids = []
        for w in re.findall(r"<\|\w+\|>|\w+|\W", text):
            if w not in self.vocab:
                self.vocab.append(w)
            ids.append(self.vocab.index(w))
        return {"input_ids": ids}

    def batch_decode(self, rows, **kw):
        return [self.decode(x) for x in rows]

    def convert_tokens_to_ids(self, token):
        return self.vocab.index(token)


class Emb:
    """Near = the same rare words."""

    def vectors(self, texts):
        v = torch.tensor([[1.0, "football" in t, "Mary" in t] for t in texts], dtype=torch.float32)
        return v / v.norm(dim=1, keepdim=True)


class Reader:
    """Attends to the words of the question and notes, and answers with the place only if it can read Mary's move."""

    def __init__(self, note=NOTE):
        self.tok, self.emb, self.note, self.prompts = WordTok(), Emb(), note, []

    def read(self, ids, cap):
        text = self.tok.decode(ids)
        self.prompts.append(text)
        asked = "Do not answer yet" in text
        reply = self.note if asked else "kitchen" if "Mary went to the kitchen" in text else "?"
        return dict(response=reply, new_tokens=3, margin=[1.0]), None


def probe(reader, ids, mode):
    """Attention to the words of the notes and question, the rarer in the read the more."""
    text = reader.tok.decode(ids)
    start = text.find("Your notes") if "Your notes" in text else text.find("Question:")
    after = set(re.findall(r"\w+", text[start:])) - {"the", "to", "is"}
    hit = np.array([reader.tok.vocab[i] in after for i in ids]) / np.bincount(ids)[ids]
    return [hit.astype(np.float32)] * 2


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, _f=torch.arange, **k: _f(*a, **k))


def item(tok, sentences):
    """A chat prompt around `sentences`."""
    head = "<|begin_of_text|>Read this.\n"
    tail = "\nQuestion: Where is the football?" + rl.ASSISTANT
    ids = np.array(tok(head + "".join(sentences) + tail)["input_ids"], dtype=np.int64)
    a, b = len(tok(head)["input_ids"]), len(ids) - len(tok(tail)["input_ids"])
    breaks = np.array([2 if "\n" in tok.vocab[i] else int(tok.vocab[i] == ".") for i in ids], dtype=np.int8)
    ps = rp.cut(breaks, a, b, 64)
    return dm.Prompt(ids, a, b, "Where is the football?", breaks, ps, tok.batch_decode([ids[x:y].tolist() for x, y in ps]))


def book():
    """20,000 words in which the two facts are far apart and many other lines name Mary."""
    text = [f"Mary saw line {i} of the old grey book. " for i in range(1100)]
    text[300] = "Mary took the football. "
    text[900] = "Mary went to the kitchen. "
    return text


def test_note_lines():
    want = dict(facts="Mary took it. Then a b", missing="where", search="Mary went to")
    assert rl.parse("Facts: Mary took it.\nThen a b\nMissing: where\nSearch: Mary went to") == want
    assert rl.parse("**Facts:** Mary took it. Then a b **Missing:** where **Search:** Mary went to ") == want
    assert rl.parse("Facts: a\nSearch: b\nSearch: c") == dict(facts="a", missing="", search="b")
    assert rl.parse("the facts are unclear") == dict(facts="", missing="", search="")


def test_query_falls_back_to_a_line_that_says_something():
    note = lambda *x: dict(zip(("facts", "missing", "search"), x))
    assert rl.query_of(note("a fact", "a gap", "a query"), "q") == "a query"
    assert rl.query_of(note("a fact", "Nothing.", "None"), "q") == "a fact"
    assert rl.query_of(note("", "", "N/A"), "q") == "q"


def test_later_rounds_see_all_facts_and_the_last_gap():
    notes = [dict(facts="one", missing="old gap"), dict(facts="two", missing="new gap")]
    text = rl.shown(notes)
    assert text.endswith("Facts: one\nFacts: two\nMissing: new gap\n") and "old gap" not in text
    assert rl.shown([]) == rl.shown([dict(facts="", missing="")]) == ""


def test_keep_is_stage_r_plus_fixed_sentences():
    tok = WordTok()
    it = item(tok, book())
    rng = np.random.default_rng(0)
    sel = np.r_[0:it.head, np.sort(rng.choice(np.arange(it.head, it.tail), 9000, replace=False)), it.tail:len(it.ids)]
    pair = [rng.random(len(sel)).astype(np.float32) for _ in range(2)]
    old, _, _ = hybrid.HyRunner.narrow(None, it, sel, *pair, 2048)
    np.testing.assert_array_equal(rl.keep(it, sel, pair, 2048), old)
    fixed = sel[500:900]
    new = rl.keep(it, sel, pair, 2048, fixed)
    assert np.isin(fixed, new).all() and np.isin(new, sel).all()
    body = new[(new >= it.head) & (new < it.tail)]
    assert 2048 - 64 < len(body) <= 2048 and len(new) - len(body) == it.head + len(it.ids) - it.tail


def test_a_fill_that_starts_from_held_text():
    lists = [[(40, 50), (10, 20)], [(70, 80)]]
    sel = kw.in_turn(100, 5, 95, lists, 30, np.arange(15, 25))
    assert sel.tolist() == [*range(5), *range(15, 25), *range(40, 50), *range(70, 80), *range(95, 100)]
    assert kw.in_turn(100, 5, 95, lists, 30).tolist() == [*range(5), *range(10, 20), *range(40, 50), *range(70, 80), *range(95, 100)]


def test_main_is_stage_r_and_the_loop_finds_the_missing_fact():
    reader = Reader()
    it = item(reader.tok, book())
    x = rl.Loop(reader, it, 16, probe, guided=True)         # this toy attention needs the notes to know who to follow
    x.start()
    _, _, lists, asked, more = dm.ranked_lists(_Ranked(reader), it)
    pool = kw.in_turn(len(it.ids), it.head, it.tail, lists, 16384)
    kept, _, _ = hybrid.HyRunner.narrow(None, it, pool, *probe(reader, it.ids[pool], "dense"), 2048)
    np.testing.assert_array_equal(x.log[0]["pool"], pool)
    np.testing.assert_array_equal(x.arms["main"]["sel"], kept)
    assert reader.prompts == [reader.tok.decode(it.ids[kept])] and x.log[0]["asked"] == list(asked) and x.log[0]["more"] == list(more)

    for k in (1, 2):
        x.round(k)
    arms = x.arms
    assert set(arms) == {"main", "main_notes", "loop1", "loop1_notes", "loop2", "loop2_notes"}
    assert arms["main"]["response"] == arms["main_notes"]["response"] == "?"
    assert all(arms[a]["response"] == "kitchen" for a in ("loop1", "loop1_notes", "loop2", "loop2_notes"))
    frame = it.head + len(it.ids) - it.tail
    assert all(a["n_read"] <= 2048 + frame for a in arms.values())
    assert arms["main"]["seconds"] < arms["loop1"]["seconds"] < arms["loop2"]["seconds"]
    step = x.log[1]
    assert step["query"] == "Mary went to the" and "Mary took the football" in reader.tok.decode(it.ids[step["fixed"]])
    assert np.isin(x.log[0]["sel"], step["pool"]).all() and np.isin(step["fixed"], step["sel"]).all()
    # main, note, main_notes, loop1, loop1_notes, then the second round
    notes = ["Your notes" in p for p in reader.prompts]
    asks = ["Do not answer yet" in p for p in reader.prompts]
    assert notes == [False, False, True, False, True, True, False, True]
    assert asks == [False, True, False, False, False, True, False, False]
    assert all(p.count("Question: Where is the football?") == 1 for p in reader.prompts)


def test_skipping_the_notes_arms_changes_nothing_else():
    def run(**kw):
        reader = Reader()
        x = rl.Loop(reader, item(reader.tok, book()), 16, probe, guided=True, **kw).fork(rl.NOTE, True)
        x.start()
        x.round(1)
        x.round(2)
        return x
    full, short = run(), run(notes_arms=False)
    assert list(short.arms) == ["main", "loop1", "loop2"] and len(short.reader.prompts) == len(full.reader.prompts) - 3
    for a, arm in short.arms.items():
        assert arm["response"] == full.arms[a]["response"]
        np.testing.assert_array_equal(arm["sel"], full.arms[a]["sel"])
    assert [s.get("note") for s in short.log] == [s.get("note") for s in full.log]


def test_forks_share_the_first_round_only():
    reader, seen = Reader(), []
    watch = lambda r, ids, mode: (seen.append(r.tok.decode(ids)), probe(r, ids, mode))[1]
    base = rl.Loop(reader, item(reader.tok, book()), 16, watch)
    assert not base.guided
    base.start()
    a, b = base.fork(rl.NOTE, True), base.fork(reason_run.WORDINGS["query"], False)
    a.round(1)
    b.round(1)
    assert ["Your notes" in p for p in seen] == [False, True, False]        # only a guided pick sees the notes
    assert set(base.arms) == {"main"} and len(base.log) == 1 and not base.notes
    assert a.arms["main"] is b.arms["main"] and a.log[0] is b.log[0] and a.log[1] is not b.log[1]
    assert "a short search query" in reader.prompts[-4] and "one sentence you would expect" not in reader.prompts[-4]


def test_ceiling_reads_only_the_story():
    reader = Reader()
    it = item(reader.tok, book())
    x = rl.Loop(reader, it, 16, probe)
    text = reader.tok.decode(it.ids)
    spots = [i for i in range(it.head, it.tail) if reader.tok.decode(it.ids[i:i + 9]) == "Mary went to the kitchen"]
    assert text.count("Mary went to the kitchen") == len(spots) == 1
    x.ceiling(np.arange(spots[0], spots[0] + 9))
    assert x.arms["story"]["response"] == "kitchen" and x.arms["story"]["n_read"] == 9 + it.head + len(it.ids) - it.tail
    assert x.arms["story_notes"]["note"]["search"] == "Mary went to the"


def test_question_sets():
    sets = dict(reason_run.SETS)
    final = sets.pop("longbench")
    assert [i for *_, i in final] == [4, 9, 14, 15, 18, *range(30, 503)] and {j[:3] for j in final} == {("lbv2", "", "lbv2")}
    assert not set(final[5:]) & set(sets["pilot"]) and set(final[:5]) < set(sets["pilot"])
    assert {k: len(v) for k, v in sets.items()} == {"dev": 59, "pilot": 136, "confirm": 120}
    jobs = [j for v in sets.values() for j in v]
    assert len(jobs) == len(set(jobs)) and len({reason_run.name_of(j) for j in jobs}) == len(jobs)
    used = {(task, i) for kind, _, task, i in jobs if kind == "babilong"}
    assert max(i for _, i in used) < 72                                     # the rest is kept for the final runs
    early, late = ({(t, i) for kind, _, t, i in sets[k] if kind == "babilong"} for k in ("dev", "pilot"))
    assert not early & late
    assert sorted(j for p in range(3) for j in sets["pilot"][p::3]) == sorted(sets["pilot"])


def test_records():
    assert reason_run.runs([1, 2, 3, 7, 9, 10]) == [[1, 4], [7, 8], [9, 11]] and reason_run.runs([]) == []
    tok = WordTok()
    ids = np.array(tok("x Mary ran. y z John sat. Mary ran.")["input_ids"])
    at = [i for i, t in enumerate(ids) if tok.vocab[t] not in "xyz"]
    spots = reason_run.fact_tokens(tok, ids, at, ["Mary ran.", "John sat.", "Mary ran."])
    assert ["".join(tok.vocab[ids[i]] for i in s).strip() for s in spots] == ["Mary ran.", "John sat.", "Mary ran."]


def test_longbench_query_and_answer():
    suffix = ("\n</text>\n\nWhat is the correct answer to this question: Who left?\nChoices:\n(A) Ann\n(B) Bo\n(C) Cy\n(D) Di\n\n"
              'Format your response as follows: "The correct answer is (insert answer here)".')
    assert lbv2_build.query(suffix) == "Who left?\n(A) Ann\n(B) Bo\n(C) Cy\n(D) Di"
    assert lbv2_build.letter("**The correct answer is (B)** Bo") == lbv2_build.letter("The correct answer is B") == "B"
    assert lbv2_build.letter("B") is None


def test_control_tokens_in_a_document_become_plain_text():
    class Chat(WordTok):
        added_tokens_decoder = {0: "<|eot_id|>"}

        def __init__(self):
            super().__init__()
            self.vocab = ["<|eot_id|>"]

        def convert_ids_to_tokens(self, i):
            return self.vocab[i]
    tok = Chat()
    ids = np.array(tok("Read: a<|eot_id|>b<|eot_id|> End?<|eot_id|>")["input_ids"])
    at = np.flatnonzero(ids == 0)
    new, tail, n = lbv2_build.spell_out(tok, ids, 2, int(at[-1]) - 3)
    assert n == 2 and tok.decode(new) == tok.decode(ids) and new.dtype == ids.dtype
    assert list(np.flatnonzero(new == 0)) == [len(new) - 1] and tok.decode(new[tail:]) == tok.decode(ids[int(at[-1]) - 3:])
    same, t, n = lbv2_build.spell_out(tok, new, 2, tail)
    assert n == 0 and t == tail and (same == new).all()


class _Ranked:
    """What `dm.ranked_lists` needs from Stage R's reader."""

    def __init__(self, reader):
        self.tok, self.emb = reader.tok, reader.emb

    def embedding_order(self, it):
        v = self.emb.vectors(it.texts) @ self.emb.vectors([it.question])[0]
        return torch.argsort(v, descending=True, stable=True).numpy()
