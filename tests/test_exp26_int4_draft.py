"""Exp 26: INT4 self-drafter. Lossless draft + verify on a tiny Llama (chain, tree, sliding-window drafter, a bad
drafter), and the offline acceptance simulator (sim.py) reproduces the real decoder's step count exactly from
teacher-forced drafter ranks, which is what accept.py relies on for the 8B measurement."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_26_int4_draft import sim
from experiments.exp_26_int4_draft.spec import (Int4Linear, greedy_reference, make_int4_drafter,
                                                speculative_generate)


def tiny(seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=384, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():                         # peakier logits than the default init: a usable, not random, drafter
        m.lm_head.weight.mul_(8)
    return m


PROMPT = [1, 17, 42, 99, 5, 260, 31, 7, 7, 123, 64, 300]


@pytest.fixture(scope="module")
def models():
    t = tiny()
    return t, make_int4_drafter(t), greedy_reference(t, PROMPT, 40)


def test_int4_linear_matches_dequant():
    lin = torch.nn.Linear(256, 96, bias=False).double()
    q = Int4Linear(lin)
    x = torch.randn(3, 256, dtype=torch.float64)
    from experiments.exp_26_int4_draft.quant import dequantize
    assert torch.allclose(q(x), x @ dequantize(q.q, torch.float64).t())
    assert (q(x) - lin(x)).abs().max() < 0.1 * lin(x).abs().max()


@pytest.mark.parametrize("template", [sim.chain_template(1), sim.chain_template(4),
                                      sim.best_first_template([0.6, 0.2, 0.1, 0.05], 10),
                                      [(-1, 0), (-1, 1), (0, 0), (0, 1), (1, 0), (2, 0), (5, 0)]])
def test_lossless_int4_drafter(models, template):
    t, d, ref = models
    out, st = speculative_generate(t, d, PROMPT, 40, template)
    assert out == ref
    assert st["tokens_per_step"] >= 1


def test_lossless_window_drafter(models):
    t, d, ref = models
    out, _ = speculative_generate(t, d, PROMPT, 40, sim.chain_template(3), window=6, sink=2)
    assert out == ref


def test_lossless_with_unrelated_drafter(models):
    t, _, ref = models
    bad = tiny(seed=5)
    out, st = speculative_generate(t, bad, PROMPT, 40, sim.chain_template(4))
    assert out == ref
    assert st["accepted"] < 20                     # a different random model rarely agrees


def test_int4_drafter_accepts(models):
    t, d, _ = models
    _, st = speculative_generate(t, d, PROMPT, 40, sim.chain_template(4))
    assert st["tokens_per_step"] > 1.5             # INT4 copy of the same model mostly agrees


@torch.inference_mode()
def teacher_ranks(drafter, ids, n_prompt):
    lg = drafter(input_ids=torch.tensor([ids])).logits[0].float()
    out = []
    for j in range(n_prompt - 1, len(ids) - 1):
        out.append(int((lg[j] > lg[j, ids[j + 1]]).sum()))
    return out


@pytest.mark.parametrize("template", [sim.chain_template(4), sim.best_first_template([0.6, 0.2, 0.1], 8)])
def test_sim_reproduces_real_steps(models, template):
    t, d, ref = models
    _, st = speculative_generate(t, d, PROMPT, 40, template)
    ranks = teacher_ranks(d, PROMPT + ref, len(PROMPT))
    tps, steps, tokens, _ = sim.simulate([ranks], template)
    assert tokens == 40 and steps == st["steps"]


def test_sim_chain_and_tree():
    r = [0, 0, 1, 0, 3, 0, 0, 0, 0, 0]
    _, steps, tokens, _ = sim.simulate([r], sim.chain_template(2))
    # steps: accept 0,0 -> emit 3 (pos 0..2); pos 3: accept r3=0, r4=3 stop -> emit 2 (3..4); pos 5: 0,0 -> 3; pos 8: 2
    assert (steps, tokens) == (4, 10)
    tmpl = [(-1, 0), (-1, 1), (0, 0), (0, 1), (1, 0)]
    assert sim.paths(tmpl) == {(0,), (1,), (0, 0), (0, 1), (1, 0)}
    assert sim.widths(tmpl) == [2, 3]
    _, steps, _, _ = sim.simulate([[0, 1, 5, 1, 0, 9]], tmpl)
    # pos 0: (0,1) accepted, emit 3 -> pos 3: (1,0) accepted, emit 3 -> done
    assert steps == 2
