"""TurboSelfSpec.extend (appending a user turn to the 4-bit cache) and multi-turn chats on it, as
experiments/exp_21_kascade/eval_facts.py's --decoder selfspec / plain-new arms run them.

Equivalences checked:
  * extend == teacher-forced generation: appending ids leaves exactly the cache, counters and pending token that a
    plain run which generated those ids committed (bit-equal codes);
  * extend == HF's eager TurboKVCache append of the same ids as ONE multi-token chunk (TurboLayer.update: the
    block's own k / v quantized, causal mask), i.e. the "prefill the concatenated prompt" path for every chunk after
    the first, on CPU float32 (equal tokens). (A single prefill of prompt + question would differ by design: the
    first chunk attends over exact k / v, later chunks and decode steps over the 4-bit cache, in every decoder);
  * multi-turn chats: self-speculation == the plain step token for token, landmark summaries exact after appends
    that cross chunk boundaries (deterministic stub and tiny model), through eval_facts.SpecChat too.
"""
import pytest
import torch

from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE, TurboSelfSpec
from bigger_bird.attention.turbo_kv import TurboKVCache
from tests.test_exp25_turbo_self_spec import (BACKENDS, LM, CUDA, assert_same_cache, fresh_summaries, prompt,
                                              stub_pair, tiny)

cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
QUESTIONS = [[17, 5, 99, 3, 250, 41, 7], [8, 8, 120, 33, 2, 64, 90, 11, 13, 200, 1, 47, 66, 3, 5, 9, 81, 12, 19]]


def _fresh_ok(dec):
    for (mk, mv), (mk2, mv2) in zip(dec.landmark_state(), fresh_summaries(dec)):
        assert torch.equal(mk.cpu(), mk2.cpu()) and torch.equal(mv.cpu(), mv2.cpu())


# ------------------------------------------------------------------------------------------------ deterministic stub
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n0", [100, 111, 112])
def test_extend_equals_plain_steps_stub(backend, n0):
    """extend(ids) == plain steps over the same ids (codes, counters, pending token); after more speculative rounds
    the landmark summaries equal fresh ones although the appended tokens crossed chunk boundaries."""
    spec, ref = stub_pair(backend, n0, lambda r, g: r % (g + 1))
    ids = list(range(3, 40))                                    # 37 tokens: crosses >= 2 chunks of C = 16
    nxt = spec.extend(ids, graph=False)
    for x in ids:                                               # reference: feed + one plain step per token
        ref.token.fill_(x)
        ref.run(1, PLAIN_TREE, graph=False)
    assert nxt == int(ref.token) == int(spec.token)
    ref._summarize(ref.stale_from, int(ref.length))
    spec_state = [x.clone() for x in (spec.length, spec.position, spec.step_i)]
    assert [int(x) for x in spec_state] == [n0 + 37, n0 + 37, 37]
    spec.run(6, 3, graph=False)                                 # speculative rounds right after the append
    ref.run(int(spec.step_i) - int(ref.step_i), PLAIN_TREE, graph=False)
    ref._summarize(n0, int(ref.length))
    assert_same_cache(spec, ref)


@pytest.mark.parametrize("backend", BACKENDS)
def test_multiturn_stub_landmarks_exact(backend):
    """answer / append / answer ... with speculation: summaries cover exactly the committed tokens after each."""
    spec, _ = stub_pair(backend, 105, lambda r, g: (r * 7) % (g + 1), gamma=(2, 3))
    for q in QUESTIONS * 2:
        spec.generate(13, gamma=2, graph=False)
        _fresh_ok(spec)
        spec.extend(q, graph=False)
        spec.generate(9, gamma=3, graph=False)
        _fresh_ok(spec)


# ------------------------------------------------------------------------------------------------ tiny model
def _chat(dec, first, gamma, answer=20, questions=QUESTIONS):
    """eval_facts-style chat: answer, then per question drop the pending token, append the turn, answer."""
    g = gamma or PLAIN_TREE
    dec.feed(first)
    toks, _ = dec.generate(answer - 1, gamma=g)
    out = [[first] + toks]
    for q in questions:
        nxt = dec.extend(q)
        toks, _ = dec.generate(answer - 1, gamma=g)
        out.append([nxt] + toks)
    return out


def test_extend_equals_generated_tokens_cpu():
    """Appending the tokens plain decoding generated reproduces its cache bit for bit and its next token."""
    model = tiny()
    dec, _ = TurboSelfSpec.from_prefill(model, prompt(203), 64, landmark=LM, gamma=(2,), backend="torch")
    first = int(dec.token)
    plain, _ = dec.generate(24, gamma=PLAIN_TREE)
    want = dec.committed_codes()
    preds = dec.out[:24].tolist()
    dec.rewind_to(0, first)
    nxt = dec.extend([first] + plain[:-1])
    assert nxt == plain[-1] and dec.out[:24].tolist() == preds
    for x, y in zip(dec.committed_codes(), want):
        for u, w in zip(x, y):
            assert torch.equal(u, w)


def hf_chat(model, ids, first, answer=20, questions=QUESTIONS):
    """Reference: HF eager over a TurboKVCache; each user turn appended as one multi-token forward."""
    cache = TurboKVCache(model, ids.shape[1] + 400, 4, fused=False)
    step = lambda x: int(model(input_ids=torch.tensor([x]), past_key_values=cache, use_cache=True).logits[0, -1].argmax())
    with torch.inference_mode():
        assert int(model(input_ids=ids, past_key_values=cache, use_cache=True).logits[0, -1].argmax()) == first
        cur = [first]
        out = []
        for q in [None] + questions:
            if q is not None:
                cur = [step(q)]                                 # the pending last answer token is dropped
            while len(cur) < answer:
                cur.append(step([cur[-1]]))
            out.append(cur)
    return out


@pytest.mark.parametrize("gamma", [0, 2, 3])
def test_chat_matches_hf_chunked_append_cpu(gamma):
    """Plain-new and self-spec chats == HF's eager chunked append on the same 4-bit cache (CPU float32)."""
    model = tiny()
    ids = prompt(203)
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 200, landmark=LM, gamma=(2, 3), backend="torch")
    first = int(dec.token)
    got = _chat(dec, first, gamma)
    assert got == hf_chat(model, ids, first)
    if gamma:
        _fresh_ok(dec)


def test_selfspec_chat_equals_plain_and_drafts_cpu():
    """Speculation really accepts drafts across the turns and gives the plain step's tokens."""
    model = tiny()
    ids = prompt(203)
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 200, landmark=LM, gamma=(2,), backend="torch")
    first = int(dec.token)
    plain = _chat(dec, first, 0)
    r0 = int(dec.rounds)
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 200, landmark=LM, gamma=(2,), backend="torch")
    spec = _chat(dec, first, 2)
    acc = dec.acc_log[:int(dec.rounds)].tolist()
    assert spec == plain and r0 == 0
    assert sum(acc) > 0 and len(acc) < sum(len(x) - 1 for x in spec)


def test_eval_facts_specchat_cpu():
    """eval_facts.SpecChat (the eval's driver) on the tiny model: same tokens for gamma 2 and the plain step, and
    per-answer timing / tokens-per-verify records."""
    pytest.importorskip("omegaconf")                 # eval_facts -> bigger_bird.eval.niah -> bigger_bird.eval.lra_llama
    from experiments.exp_21_kascade.eval_facts import SpecChat, decode_summary
    model = tiny()
    ids = prompt(203)
    runs = {}
    for gamma in (0, 2):
        dec, _ = TurboSelfSpec.from_prefill(model, ids, 200, landmark=LM, gamma=[gamma] if gamma else [],
                                            backend="torch")
        chat = SpecChat(dec, None, set(), gamma)
        first = int(dec.token)
        out = [chat.answer(first, 20)]
        for q in QUESTIONS:
            chat.append(q)
            out.append(chat.answer(int(dec.token), 20))
        runs[gamma] = (out, chat.stats, decode_summary(chat.stats))
    assert runs[0][0] == runs[2][0] == hf_chat(model, ids, int(runs[0][0][0][0]))
    stats, summ = runs[2][1], runs[2][2]
    assert len(stats) == 3 and [s["append_tokens"] for s in stats] == [0] + [len(q) for q in QUESTIONS]
    assert all(s["tokens_per_verify"] >= 1 for s in stats) and summ["tokens_per_verify"] > 1
    assert summ["gen_tokens_total"] == 3 * 19 and runs[0][2]["tokens_per_verify"] is None


@cuda
@pytest.mark.parametrize("gamma", [2, 4])
def test_chat_spec_equals_plain_cuda(gamma):
    """CUDA graphs + causal kernel + row-invariant linears: multi-turn self-spec chat == plain-new chat exactly,
    and the cache after it equals the plain chat's."""
    model = tiny(torch.bfloat16, "cuda", layers=3)
    ids = prompt(700).cuda()
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    runs = []
    for g in (0, gamma):
        dec, _ = TurboSelfSpec.from_prefill(model, ids, 300, landmark=lm, gamma=(gamma,))
        runs.append((_chat(dec, int(dec.token), g, answer=40), dec.committed_codes(), dec))
    assert runs[0][0] == runs[1][0]
    for x, y in zip(runs[0][1], runs[1][1]):
        for u, w in zip(x, y):
            assert torch.equal(u, w)
    _fresh_ok(runs[1][2])
    assert sum(runs[1][2].acc_log[:int(runs[1][2].rounds)].tolist()) > 0
