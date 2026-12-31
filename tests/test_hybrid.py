"""Stage R's whole run (experiments.search.hybrid, experiments.search.longmem_hybrid) with a fake model, embedder and GPU; CPU."""
import numpy as np
import pytest
import torch

from tests.test_longmemeval import Tok, entry        # also stubs the GPU kernels on a machine without triton

from experiments.search import hybrid, longmem_hybrid          # noqa: E402
from bigger_bird.eval import ruler_pieces as rp              # noqa: E402


class ListTok(Tok):
    def batch_decode(self, rows, **kw):
        return [self.decode(x) for x in rows]


class Emb:
    def vectors(self, texts):
        v = torch.tensor([[1.0, "zebra" in t, "topic" in t] for t in texts], dtype=torch.float32)
        return v / v.norm(dim=1, keepdim=True)


def fake(cls, tok, target):
    """`cls` without a model: every read attends to the tokens of the word `target` and answers with what it holds."""
    r, reads = cls.__new__(cls), []
    r.tok, r.emb = tok, Emb()

    def read(ids, max_new, rows=0):
        text = tok.decode(ids.tolist())
        reads.append(text)
        att = np.tile((ids == tok.vocab.index(target)).astype(np.float32), (32, 1)) if rows else None
        return {"response": "410" if "410" in text else "?", "n_read": len(ids), "prefill_s": 1.0, "gen_s": 0.5}, att

    r.read = read
    return r, reads


def test_chat_run(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, _f=torch.arange, **k: _f(*a, **k))
    tok = ListTok()
    it = longmem_hybrid.chat_item(tok, _Table(), entry(), "direct")
    r, reads = fake(longmem_hybrid.ChatRunner, tok, "Marvin")
    out = r.run(it)
    a = out["arms"]
    assert set(a) == {"ke2k", "ke16k_u2k", "prf16k_u2k", "att16k_u2k"}
    assert all(x["score"] == 1.0 and x["fact_tokens"] == 1.0 for x in a.values())
    assert a["ke2k"]["n_read"] <= 2048 + it.head + len(it.ids) - it.tail
    assert abs(a["att16k_u2k"]["seconds"] - a["ke2k"]["seconds"] - 2.0) < 0.5      # two more reads' prefill: 4K and 16K
    assert out["diag"]["att_found_fact"] == 0.2                                    # the zebra sentence, 1 of 5
    assert all("Session Date: 2023/05/23" in t for t in reads)                     # the fact brings its chat's date line


@pytest.mark.parametrize("cls, more", [(hybrid.Round2, {"ke4k", "prf2k", "att2k", "mix16k_2k", "loop16k_u2k"}),
                                       (hybrid.Fresh, {"ec2k", "dense"})])
def test_book_run(monkeypatch, cls, more):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, _f=torch.arange, **k: _f(*a, **k))
    tok = ListTok()
    e = entry()
    it = longmem_hybrid.chat_item(tok, _Table(), e, "direct")
    it.ps = rp.cut(it.breaks, it.head, it.tail, 64)
    it.texts = tok.batch_decode([it.ids[a:b].tolist() for a, b in it.ps])
    r, _ = fake(cls, tok, "Marvin")
    r.check = lambda it, top, q: (top, 0.0)
    out = r.run(it, dense=True)
    assert set(out["arms"]) == {"ke2k", "att16k_u2k", "ke16k_u2k", "prf16k_u2k"} | more
    assert all(x["score"] == 1.0 and x["fact_tokens"] == 1.0 for x in out["arms"].values())
    if cls is hybrid.Round2:
        assert not set(out["diag"]["loop_words"]) & set(out["diag"]["att_words"])


class _Table:
    """Break table of the growing toy vocabulary: a full stop or a line break ends a sentence."""

    def __getitem__(self, ids):
        text = np.array(TOK_VOCAB(ids))
        return np.isin(text, [".", "\n"]).astype(np.int8) * 2


def TOK_VOCAB(ids):
    return [_last.vocab[i] for i in ids]


_last = None
_init = ListTok.__init__


def _remember(self):
    global _last
    _init(self)
    _last = self


ListTok.__init__ = _remember
