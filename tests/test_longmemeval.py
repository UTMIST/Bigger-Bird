"""LongMemEval prompts, selections and the reads built on them (bigger_bird.eval.longmemeval, experiments.search.longmem_run); CPU.

The official prompt text is checked on the real data elsewhere (BUDGET_RD.md stage H); here a small made-up history
checks that token spans point at the right text and that every read keeps exactly what its name says.
"""
import re
import sys
import types

import numpy as np
import pytest
import torch

for name in ("bigger_bird.kernels.bigger_bird_decode", "bigger_bird.kernels.bigger_bird_route", "bigger_bird.kernels.turbo_decode"):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            setattr(stub, name.split(".")[-1], None)
            sys.modules[name] = stub

from experiments.search import longmem_run as run              # noqa: E402
from bigger_bird.eval import longmemeval as lme              # noqa: E402


class Tok:
    """One token per word or other character, with a chat template like Llama's."""

    def __init__(self):
        self.vocab = []

    def apply_chat_template(self, messages, **kw):
        return f"<BOS> <user> {messages[0]['content']} <eot> <assistant> "

    def __call__(self, text, **kw):
        ids, off = [], []
        for m in re.finditer(r"\w+|\W", text):
            if m[0] not in self.vocab:
                self.vocab.append(m[0])
            ids.append(self.vocab.index(m[0]))
            off.append(m.span())
        return {"input_ids": ids, "offset_mapping": off}

    def decode(self, ids, **kw):
        return "".join(self.vocab[i] for i in ids)


def entry(qid="q1", fillers=12):
    chat = lambda i: [{"role": "user", "content": f"talk about filler topic {i} " + "blah " * 60},
                      {"role": "assistant", "content": f"sure, topic {i} " + "bleh " * 60}]
    sessions = [chat(i) for i in range(fillers)]
    sessions[5][0] = {"role": "user", "content": "My zebra Marvin weighs 410 pounds.", "has_answer": True}
    return {"question_id": qid, "question_type": "multi-session", "question": "How heavy is my zebra Marvin?",
            "answer": 410, "question_date": "2023/06/01 (Thu) 10:00",
            "haystack_dates": [f"2023/05/{28 - i:02d} (Mon) 09:00" for i in range(fillers)],     # stored newest first
            "haystack_session_ids": [f"s{i}" for i in range(fillers)], "haystack_sessions": sessions,
            "answer_session_ids": ["s5"]}


@pytest.fixture
def item(monkeypatch):
    import bigger_bird.runtime.model_config as mc
    monkeypatch.setattr(mc, "PROMPT_FORMAT", "chat")
    tok = Tok()
    it = lme.make_item(tok, entry(), "direct")
    it["tok"] = tok
    return it


def text(it, sel):
    return it["tok"].decode(it["ids"][sel].tolist())


def test_prompt_and_spans(item):
    whole, sp = text(item, slice(None)), item["spans"]
    assert "has_answer" not in whole and whole.index("2023/05/17") < whole.index("2023/05/28")     # sorted by date
    assert text(item, slice(*sp["question"])) == "How heavy is my zebra Marvin?"
    ev = [s for s in sp["sessions"] if s["evidence"]]
    assert len(ev) == 1 and ev[0]["id"] == "s5" and ev[0]["date"].startswith("2023/05/23")
    turn = next(t for t in ev[0]["turns"] if t["has_answer"])
    assert "410 pounds" in text(item, slice(*turn["span"])) and "topic" not in text(item, slice(*turn["span"]))
    assert "Session Date: 2023/05/23" in text(item, slice(*ev[0]["header"]))
    assert len(item["rounds"]) == 12 and "zebra" in item["rounds"][6]["text"]


def test_selections(item):
    t = text(item, lme.sel_oracle(item, False))
    assert "410 pounds" in t and "2023/05/23" in t and "topic" not in t and "How heavy" in t
    assert "topic 5" in text(item, lme.sel_oracle(item, True)) and "topic 4" not in text(item, lme.sel_oracle(item, True))
    none = text(item, lme.sel_none(item))
    assert "How heavy" in none and "Session Date" not in none
    rag = lme.sel_rag(item, 300)
    assert "410 pounds" in text(item, rag) and "2023/05/23" in text(item, rag)
    assert len(rag) - len(lme.sel_none(item)) <= 300
    turn = next(t for s in item["spans"]["sessions"] for t in s["turns"] if t["has_answer"])
    dated = text(item, lme.with_headers(item, np.arange(*turn["span"])))
    assert "Session Date: 2023/05/23" in dated and "2023/05/24" not in dated
    c = lme.coverage(item, lme.sel_oracle(item, False), t)
    assert c["evidence_recall"] == 1 and c["sessions"] == c["evidence_sessions_touched"] == c["evidence_date_lines"] == 1
    assert c["gold_in_text"] and lme.coverage(item, lme.sel_none(item), none)["evidence_recall"] == 0
    score = lme.block_scores(item["tok"], item)
    assert lme.evidence_ranks(item, score) == [0]
    assert lme.evidence_ranks(item, -score)[0] > 10


def test_pieces_and_checks(item):
    ms = lme.messages(item)
    assert len(ms) == 24 and [m for m, x in enumerate(ms) if x[3]] == [12]           # sorted by date, stored reversed
    ps = lme.pieces(item, size=50, least=20)
    assert [p[0] for p in ps] == sorted(p[0] for p in ps) and {p[0] for p in ps} == set(range(24))
    ps = [p for p in ps if p[0] == 12] + [p for p in ps if p[0] == 0]
    assert ps[0][1] == ms[12][1] and [p for p in ps if p[0] == 12][-1][2] == ms[12][2]
    long = [(a, b) for m, a, b in ps if m == 0]
    assert long[0][0] == ms[0][1] and long[-1][1] == ms[0][2] and all(x[1] == y[0] for x, y in zip(long, long[1:]))
    assert all(20 <= b - a < 70 for a, b in long) and len(long) > 1
    seqs = lme.check_prompts(item["tok"], item, ps)
    s = item["tok"].decode(seqs[0])
    assert s.startswith("<BOS> <user> Here is one message") and s.endswith("Yes or No. <eot> <assistant> ")
    assert "2023/05/23" in s and "410 pounds" in s and "How heavy is my zebra" in s and "2023/06/01" in s and lme.MARK not in s
    assert "410 pounds" not in item["tok"].decode(seqs[-1])
    got = text(item, lme.sel_pieces(item, ps, 10 ** 6))
    assert "410 pounds" in got and "topic 11" in got and "topic 5" not in got and got.count("Session Date") == 2
    n0 = len(lme.sel_none(item))
    small = lme.sel_pieces(item, ps, 120)                  # only the first message and its date line fit
    assert n0 < len(small) <= n0 + 120 and "410 pounds" in text(item, small) and "topic 11" not in text(item, small)
    assert len(lme.sel_pieces(item, ps, 0)) == n0
    score = np.zeros(item["n"])
    score[ms[12][1] + 2] = 1
    assert lme.pieces(item)[lme.piece_scores(lme.pieces(item), score).argmax()][0] == 12


def test_order_is_a_stratified_prefix():
    kinds = {"a": 60, "b": 30, "single-session-preference": 10}
    es = [{"question_id": f"{t}{i}", "question_type": t} for t, k in kinds.items() for i in range(k)]
    o = lme.order(es)
    assert len(o) == 90 == len(set(o)) and o == lme.order(es)
    got = [es[i]["question_type"] for i in o[:9]]
    assert got.count("a") == 6 and got.count("b") == 3


@pytest.mark.parametrize("answer,response,ok", [
    ("25 minutes and 50 seconds (or 25:50)", "Your best time was 25:50.", True),
    ("12,000", "About 12000 people in total", True), ("7 days. 8 days (including the last day) is also acceptable.", "8 days", True),
    ("two", "You have 2 of them.", True), ("Samsung", "It was an Apple phone", False), ("410", "It weighs 4100 pounds", False)])
def test_auto_score(answer, response, ok):
    assert lme.auto_score({"abs": False, "answer": answer}, response) is ok


def test_auto_score_unanswerable():
    it = {"abs": True, "answer": ""}
    assert lme.auto_score(it, "You did not mention a hamster.") and not lme.auto_score(it, "It is 5 years old.")


def test_plan_adds_parents():
    p = run.plan(["z16k_2k_512", "gem1k", "z16k_x2", "z16k_2k_h"])
    assert p[:2] == ["dense", "fixed"] and p.index("z16k") < p.index("z16k_2k") < p.index("z16k_2k_512")
    assert set(p) == {"dense", "fixed", "z16k", "z16k_2k", "z16k_2k_512", "gem1k", "z16k_x2", "z16k_2k_h"}
    for names in run.READS.values():
        assert len(run.plan(names.split(","))) == len(set(run.plan(names.split(","))))


def test_every_read_runs(item, monkeypatch):
    """All reads on a stubbed model that answers "410" and always attends to the evidence."""
    tok, n = item["tok"], item["n"]
    ev = next(t["span"] for s in item["spans"]["sessions"] for t in s["turns"] if t["has_answer"])
    seen = {}

    def fake_read(model, ids, dense, max_new, eos, record=None, timed=False):
        m = len(ids)
        zoom = None
        if record is not None:
            want = torch.from_numpy(item["ids"][slice(*ev)])
            score = torch.isin(ids, want[want > 60]).float() if m < n else torch.zeros(m)
            if m == n:
                score[ev[0]:ev[1]] = 1
            zoom = {"scores": score[None].expand(32, -1), "mean": score[None].expand(32, -1), "last": score[None].expand(32, -1)}
        log = {"ids": tok("410")["input_ids"], "n_read": m, "prefill_s": 1.0, "record_s": 0.0, "gen_s": 1.0}
        return log, torch.zeros(8).log_softmax(-1), zoom

    attn = types.SimpleNamespace(scaling=0.1, last_routes=torch.arange(4)[None], kept=torch.arange(n)[None])
    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=attn)]))
    def fake_check(model, seqs, tokens):                   # "Yes" to the pieces that name the zebra's weight
        assert len(tokens) == 4
        return torch.tensor([[5.0, 5, 1, 1, 9] if "410 pounds" in tok.decode(s) else [0.0, 0, 4, 4, 9] for s in seqs])

    monkeypatch.setattr(run, "read", fake_read)
    monkeypatch.setattr(run, "last_logits", fake_check)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(run, "CHECK_TOP", 20)
    embedder = types.SimpleNamespace(scores=lambda texts, q: np.array(["zebra" in x for x in texts], dtype=float))
    monkeypatch.setattr(run.s1, "set_arm", lambda *a: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    names = (set(run.STEPS) | set(run.DATES) | set(run.REPEATS) | set(run.RAG) | set(run.ORACLE) | set(run.GEM) | {"none"}
             | set(run.CHECKED) | set(run.RANKED))
    monkeypatch.setattr(run, "CHECKED", {k: (r, b // 8) for k, (r, b) in run.CHECKED.items()})
    monkeypatch.setattr(run, "STEPS", {k: (p, min(b, 120), bl) for k, (p, b, bl) in run.STEPS.items()})
    monkeypatch.setattr(run, "RAG", {"r2k": 200, "r16k": 400})
    pr = run.Prompt(model, tok, item, 8, set(), sorted(names), embedder)
    for x in pr.names:
        seen[x] = pr.run(x)
    rec = __import__("json").loads(__import__("json").dumps(pr.record()))
    assert set(rec["reads"]) == names | {"dense", "fixed"} and all(r["auto"] for r in rec["reads"].values())
    assert rec["evidence_ranks"]["dense"] == rec["evidence_ranks"]["fixed"] == rec["evidence_ranks"]["bm25"] == [0]
    assert rec["evidence_in_sparse"] == [[0.0, 0.0, 1.0]]
    for x in ("z16k", "z16k_2k", "z16k_2k_512", "d16k_2k", "b16k", "b2k", "r2k", "z16k_h", "oracle_turn", "gem1k", "c1k",
              "c2k", "c4k", "dc2k", "kc2k", "ec2k", "m2k", "e2k", "z16k_4k_h", "z16k_8k_h"):
        assert rec["reads"][x]["coverage"]["evidence_recall"] > 0.9, x
    assert len(pr.sel["z16k_2k"]) <= len(pr.sel["z16k"]) < n
    assert rec["reads"]["z16k_x2"]["n_read"] > rec["reads"]["z16k"]["n_read"]
    assert rec["reads"]["z16k_2k_h"]["coverage"]["evidence_date_lines"] == 1
    assert rec["evidence_messages"] == [12] and rec["message_ranks"] == dict.fromkeys(("bm25", "dense", "embed", "fixed"), [0])
    assert all(len(v["top"]) == 20 and "check_s" in v for v in rec["check"].values())
    assert [x[0] for x in rec["checked"] if x[3] > x[5]] == [12] and rec["reads"]["c2k"]["coverage"]["evidence_date_lines"] == 1
    assert len(pr.sel["c1k"]) <= 128 + len(lme.sel_none(item)) < len(pr.sel["c2k"])
    assert pr.arrays["sel_z16k"].dtype == np.uint32 and pr.arrays["dense_scores"].dtype == np.float16
