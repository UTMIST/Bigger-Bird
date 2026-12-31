"""Exp 25 bytes / latency model: internal consistency (CPU, no data needed)."""
import pytest

from experiments.exp_25_self_spec.cost_model import CTX, Model


@pytest.mark.parametrize("ctx", list(CTX))
def test_round_reduces_to_plain_step(ctx):
    m = Model()
    c = CTX[ctx]
    ms, td, tv = m.t_round(c, 1.0, 0, 1, 1)
    assert td == 0 and ms == pytest.approx(m.t_verify(c, 1))


def test_draft_cheaper_than_verify_and_budget_monotone():
    m = Model()
    c = CTX["1M full 4-bit"]
    full = m.t_attn_dense(c)
    prev = 0
    for b in (256, 1024, 4096):
        scan, every = m.draft_bytes(c, b, tail=False)
        assert every > prev
        prev = every
        _, td, _ = m.t_round(c, 1.0, 1, 1, 1, budget=b)
        assert td < m.t_verify(c, 1)                                   # sparse draft attention << dense at 1M
    # tail reads every chunk's summaries each forward: more bytes per forward than without
    assert m.draft_bytes(c, 1024, True)[1] > m.draft_bytes(c, 1024, False)[1]
    assert full > 25                                                   # measured 0.98 ms/layer x 32


def test_self_spec_wins_only_when_attention_dominates():
    """Same acceptance (6 tokens per verify with gamma 6): a clear win at 1M full cache, ~none on the 128K eviction
    cache, where each draft forward still reads all the weights."""
    m = Model()
    gain = {}
    for name in ("1M full 4-bit", "128K eviction (32.8K kept, BF16)"):
        c = CTX[name]
        ms, _, _ = m.t_round(c, 6.0, 6, 1, 7)
        gain[name] = m.t_verify(c, 1) / ms
    assert gain["1M full 4-bit"] > 2.5
    assert gain["128K eviction (32.8K kept, BF16)"] < 1.3
    half = Model(draft_weight_frac=0.5)
    c = CTX["128K eviction (32.8K kept, BF16)"]
    assert half.t_round(c, 6.0, 6, 1, 7)[0] < m.t_round(c, 6.0, 6, 1, 7)[0]
