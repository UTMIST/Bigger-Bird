"""Stage W (experiments.search.final_build, final_run): prompt layout, the chat steps and the question list; CPU."""
import re

import numpy as np
import torch

from tests.test_reason_loop import WordTok, no_gpu, probe                       # noqa: F401 (stubs the GPU)
from tests.test_longmemeval import entry

from bigger_bird.eval import babilong_official as bo, ruler_pieces as rp
from experiments.search import final_build, final_run as fr, keyword as kw, reason_loop as rl
from experiments.search.ezoom import QUERY
from experiments.search.longmem_hybrid import ChatRunner, chat_item


class Encoding(dict):
    def char_to_token(self, c):
        return next(i for i, (a, b) in enumerate(self["offset_mapping"]) if a <= c < b)


class ChatTok(WordTok):
    added_tokens_decoder = {}

    def apply_chat_template(self, messages, **kw):
        return "<|begin_of_text|>" + messages[0]["content"] + rl.ASSISTANT

    def __call__(self, text, **kw):
        return Encoding(super().__call__(text), offset_mapping=[m.span() for m in re.finditer(r"<\|\w+\|>|\w+|\W", text)])


def table(tok):
    return np.array([2 if "\n" in t else int(t in ".!?") for t in tok.vocab], dtype=np.int8)


def chat_format(monkeypatch):
    import bigger_bird.runtime.model_config as mc
    monkeypatch.setattr(mc, "PROMPT_FORMAT", "chat")


def test_an_official_prompt(monkeypatch):
    chat_format(monkeypatch)
    tok, facts = ChatTok(), ["Mary went to the office.", "John went to the garden.", "Mary moved to the kitchen."]
    row = dict(input=" The old man sat. " * 40 + facts[0] + " He slept.\nAll day. " * 30 + facts[1] + " So it was. " * 30 + facts[2],
               question="Where is Mary? ", target="kitchen")
    tok(bo.prompt("qa1", row["input"], row["question"]) + rl.ASSISTANT + "<|begin_of_text|>")        # fills the vocabulary
    ids, ps, rest = final_build.babilong(tok, table(tok), "qa1", row)
    context = row["input"].strip()
    assert tok.decode(ids) == "<|begin_of_text|>" + bo.prompt("qa1", row["input"], row["question"]) + rl.ASSISTANT
    assert tok.decode(ids[rest["head"]:rest["tail"]]) == context
    assert [tok.decode(ids[a:b]) for a, b in rest["story"]] == facts and rest["key"] == [2]
    assert rest["question"] == "Where is Mary?" and rest["answer"] == rest["replay"] == "kitchen"
    assert ps[0, 0] == rest["head"] and ps[-1, 1] == rest["tail"] and (ps[1:, 0] == ps[:-1, 1]).all() and "".join(rest["texts"]) == context


class Emb:
    def vectors(self, texts):
        v = torch.tensor([[1.0, "zebra" in t, "weighs" in t] for t in texts], dtype=torch.float32)
        return v / v.norm(dim=1, keepdim=True)


class Reader:
    def __init__(self, tok):
        self.tok, self.emb, self.prompts = tok, Emb(), []

    def read(self, ids, cap):
        self.prompts.append(self.tok.decode(ids))
        return dict(response="410 pounds", new_tokens=2, margin=[1.0]), None


def test_chats_go_through_the_earlier_steps(monkeypatch):
    chat_format(monkeypatch)
    tok, e = ChatTok(), entry(fillers=25)
    from bigger_bird.eval import longmemeval as lme
    lme.make_item(tok, e, "direct")                                             # fills the vocabulary
    it, reader = chat_item(tok, table(tok), e, "direct"), Reader(tok)
    x = fr.ChatLoop(reader, it, it.max_new, probe, notes_arms=False)
    x.start()

    # longmem_hybrid.py's `prf16k_u2k`, written out
    ss = ChatRunner.units(None, it)
    ix = kw.Index(tok.batch_decode([it.ids[a:b].tolist() for a, b in ss]))
    asked = {w: 1.0 for w in kw.words(it.question)}
    o, s = ix.search(asked)
    near = torch.argsort(reader.emb.vectors(it.texts) @ reader.emb.vectors([QUERY + it.question])[0], descending=True, stable=True)
    more = ix.next_words(o[:5], s[:5] / s[0], asked, 5, stable=True)
    lists = [ss[o].tolist(), it.ps[near.numpy()].tolist(), ss[ix.search(more)[0]].tolist()]
    pool = ChatRunner.fill(None, it, lists, 16384)
    kept = ChatRunner.narrow(None, it, pool, *probe(reader, it.ids[pool], "dense"), 2048)[0]
    np.testing.assert_array_equal(x.log[0]["pool"], pool)
    np.testing.assert_array_equal(x.arms["main"]["sel"], kept)
    frame = it.head + len(it.ids) - it.tail
    assert len(pool) > len(kept) and frame < len(kept) <= 2048 + frame
    assert reader.prompts == [tok.decode(it.ids[kept])] and "My zebra Marvin weighs 410 pounds." in reader.prompts[0]
    assert reader.prompts[0].count("Session Date") >= 1 and reader.prompts[0].count("How heavy is my zebra Marvin?") == 1
    assert fr.holds(it, ("longmem",), {}, kept) == 1.0


def test_questions():
    q = fr.questions()
    new = q[len(fr.REPEATED):]
    assert q[:len(fr.REPEATED)] == fr.REPEATED and len(new) == 2020 == len(set(new)) and not set(new) & set(fr.REPEATED)
    assert len({fr.rr.name_of(j) for j in q}) == len(q)
    count = lambda kind: sum(j[0] == kind for j in new)
    assert (count("official"), count("ruler"), count("longmem")) == (1000, 520, 500)
    assert sorted(j for p in range(4) for j in q[p::4]) == sorted(q) and q == fr.questions()
    assert {len([j for j in q[p::4] if j in fr.REPEATED]) for p in range(4)} == {2}


def test_held_evidence():
    rec = dict(story=[[3, 6], [10, 12], [20, 22]], key=[0, 2])
    assert fr.holds(None, ("official",), rec, np.array([3, 4, 5, 20])) == [True, False]
