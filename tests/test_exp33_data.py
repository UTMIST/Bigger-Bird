"""Exp 33 data builder (CPU): eval-set exclusion, train / eval disjointness, document assembly and task text."""
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.exp_33_long_drafter import data as D


class CharTok:
    """1 token per character (ids = code points); enough for the builder's logic."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def _write(path, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), str(path))


@pytest.fixture
def fake_data(tmp_path):
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()
    rng = random.Random(0)
    txt = lambda n: " ".join(rng.choice(words) for _ in range(n)) + "."
    books = [txt(400) for _ in range(6)] + ["The grass is green. The sky is blue. " + txt(300)]
    _write(tmp_path / "pg19/data/train-00000-of-00023-x.parquet", {"text": books[:4] + [books[6]]})
    _write(tmp_path / "pg19/data/test-00000-of-00001-y.parquet", {"text": books[4:6]})
    _write(tmp_path / "arxiv/document/train-00000-of-00015.parquet", {"article": [txt(300) for _ in range(3)]})
    _write(tmp_path / "arxiv/document/test-00000-of-00001.parquet", {"article": [txt(300)]})
    wiki = [txt(100) for _ in range(40)]
    _write(tmp_path / "wikipedia/20231101.en/train-00000-of-00041.parquet", {"text": wiki})
    return tmp_path, books, wiki


def test_forbidden_haystack_text_is_dropped(fake_data):
    root, books, _ = fake_data
    pool = D.load_pool("pg19", "train", data=str(root))
    assert len(pool) == 4
    assert all(D.clean(t) for _, t in pool)
    assert not D.clean("x The special magic number is 123. y")
    assert not D.clean("The access code for the blue locker is 4.")


def test_ruler_fillers_are_in_forbidden_list():
    """Every RULER noise / essay haystack filler (bigger_bird/eval/ruler/ruler_dataset.py) is caught by clean()."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(__file__).parents[1].joinpath("bigger_bird/eval/ruler/ruler_dataset.py").read_text())
    fillers = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("_NOISE_FILLER", "_ESSAY_FILLER"):
            fillers += ast.literal_eval(node.value)
    assert len(fillers) == 14
    for s in fillers:
        assert not D.clean(s), s


def test_train_eval_pools_disjoint(fake_data):
    root, _, wiki = fake_data
    for src in ("pg19", "arxiv", "wiki"):
        tr = {t for _, t in D.load_pool(src, "train", data=str(root))}
        ev = {t for _, t in D.load_pool(src, "eval", data=str(root))}
        assert tr and ev and not (tr & ev), src
    ev_w = D.load_pool("wiki", "eval", data=str(root))
    assert len(ev_w) == 2                         # rows 0 and 20
    assert not set(D.CODE_TRAIN) & set(D.CODE_EVAL)


def test_build_doc_lengths_and_questions(fake_data):
    root, _, _ = fake_data
    tok = CharTok()
    rng = random.Random(1)
    pool = D.load_pool("pg19", "train", data=str(root))
    ids, names = D.build_doc(tok, pool, rng, 3000, "pg19")
    assert len(ids) == 3000 and len(names) >= 2
    one = D.load_pool("pg19", "train", data=str(root))
    ids2, names2 = D.build_doc(tok, one, rng, 500, "pg19")
    assert len(ids2) == 500 and len(names2) == 1
    convs = D.doc_convs(tok, rng, "book", ids, 5, follow_p=1.0)
    for c in convs:
        assert len(c.turns) == 2
        for q, mx in c.turns:
            assert "{" not in q and "}" not in q and mx > 0
    q, _ = D.make_question(tok, rng, "book", ids, "", D.GENERIC[4])
    snip = q.split('"')[1]
    assert snip and snip in tok.decode(ids).replace("\n", " ")


def test_code_question_uses_a_real_name():
    tok = CharTok()
    rng = random.Random(0)
    src = "def compute_things(x):\n    return x\n\nclass Foo:\n    pass\n" * 3
    ids = tok(src)["input_ids"]
    q, _ = D.make_question(tok, rng, "code", ids, src, ("Explain what `{name}` in the code above does.", 10))
    assert "`compute_things`" in q


def test_eval_plan_v2_heldout_diverse_long(fake_data, monkeypatch):
    root, _, _ = fake_data
    tok = CharTok()
    monkeypatch.setattr(D, "DATA", str(root))
    monkeypatch.setattr(D, "EVAL2_LENGTHS", (1200, 1400))
    monkeypatch.setattr(D, "EVAL2_SOURCES", ("pg19", "arxiv", "wiki"))
    orig = D.load_pool
    monkeypatch.setattr(D, "load_pool", lambda src, split, data=None: orig(src, split, data=str(root)))
    plan = D.eval_plan_v2(tok, max_new=1024)
    ev = {src: {t for _, t in orig(src, "eval", data=str(root))} for src in ("pg19", "arxiv", "wiki")}
    assert len(plan) >= 4
    qs = set()
    for t in plan:
        assert t.split == "eval" and len(t.convs) == 1 and len(t.convs[0].turns) == 1
        q, mx = t.convs[0].turns[0]
        assert mx == 1024 and "{" not in q
        qs.add(q.split("\n")[0][:30])
        assert all(n.startswith(f"{t.source}:eval:") for n in t.doc_names)
    assert len(qs) >= 3                            # task types rotate
