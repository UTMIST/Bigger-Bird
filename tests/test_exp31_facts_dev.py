"""The facts-dev set (facts_dev.py) shares no object word, sentence frame or depth with the eval_facts test set."""
import re

from experiments.exp_31_fast_spec import facts_dev as F


def _eval_templates():
    src = open("experiments/exp_21_kascade/eval_facts.py").read()      # no import: it pulls GPU-only modules
    ns = {}
    block = src[src.index("COLORS = "):src.index("DEPTHS = ")]
    exec(block, ns)
    return ns["TEMPLATES"], src


def test_dev_templates_are_disjoint_from_eval_facts():
    ev, src = _eval_templates()
    ev_words = {w.lower() for words, _, _ in ev for w in words}
    dev_words = {w.lower() for words, _, _ in F.DEV_TEMPLATES for w in words}
    assert not ev_words & dev_words
    frame = lambda s: re.sub(r"\{\}", "", s).lower().split()
    ev_nouns = {re.search(r"\{\} (\w+)", f).group(1).lower() for _, f, _ in ev}   # locker / printer / ferry / account
    assert ev_nouns == {"locker", "printer", "ferry", "account"}
    for _, f, q in F.DEV_TEMPLATES:
        assert not set(frame(f)) & ev_nouns and not set(frame(q)) & ev_nouns
        assert f not in [x for _, x, _ in ev] and q not in [x for _, _, x in ev]
    assert "DEPTHS = (0.15, 0.35, 0.55, 0.80)" in src and not set(F.DEV_DEPTHS) & {0.15, 0.35, 0.55, 0.80}


class _Tok:
    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in s]}


def test_plant_inserts_every_fact_at_its_depth():
    doc = list(range(1000, 3000))
    ids, facts = F.plant(_Tok(), doc, 0)
    text = "".join(chr(x) if x < 1000 else "." for x in ids)
    assert len(facts) == 4
    for (q, num), (_, fact, _), d in zip(facts, F.DEV_TEMPLATES, F.DEV_DEPTHS):
        assert num in text and q.endswith("?")
    assert [x for x in ids if x >= 1000] == doc                         # the document itself is untouched
