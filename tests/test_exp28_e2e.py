"""Exp 28 end-to-end harness on a tiny random Llama (CPU, head_dim 64): the bit-plane attention function and the
draft-verify loop. Speculation with the 2-bit draft view reproduces the sequential 4-bit target's greedy tokens."""
import copy

import pytest
import torch
from transformers import AttentionInterface, DynamicCache, LlamaConfig, LlamaForCausalLM
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from experiments.exp_28_kv_bitplane.eval_e2e import PlaneAttention, sequential_turn, spec_turn


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    attn = PlaneAttention()
    AttentionInterface.register("exp28_test", attn)
    AttentionMaskInterface.register("exp28_test", sdpa_mask)
    cfg = LlamaConfig(vocab_size=97, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=4096)
    cfg._attn_implementation = "exp28_test"
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():                       # sharper logits than the default init: fewer near-ties
        p.data *= 3
    rcfg = copy.deepcopy(cfg)                          # a separate config: the attention choice lives on it
    rcfg._attn_implementation = "sdpa"
    ref = LlamaForCausalLM(rcfg).eval()
    ref.load_state_dict(model.state_dict())
    assert model.config._attn_implementation == "exp28_test"
    return attn, model, ref


def prefill(attn, model, n=300, seed=1):
    ids = torch.randint(0, 97, (1, n), generator=torch.Generator().manual_seed(seed))
    cache = DynamicCache()
    attn.cfg, attn.layers, attn.cap = None, {}, n + 256
    with torch.inference_mode():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return ids, cache, int(out.logits[0, -1].argmax())


def fwd_of(model):
    def fwd(cache, toks):
        with torch.inference_mode():
            return model(input_ids=torch.tensor([toks]), past_key_values=cache, use_cache=True).logits[0].argmax(-1).tolist()
    return fwd


def logits(model, cache, toks):
    with torch.inference_mode():
        return model(input_ids=torch.tensor([toks]), past_key_values=cache, use_cache=True).logits[0]


@pytest.mark.parametrize("window", [0, 1000])
def test_exact_view_and_full_window_match_sdpa(setup, window):
    attn, model, ref = setup
    ids, cache, _ = prefill(attn, model)
    rcache = DynamicCache()
    with torch.inference_mode():
        ref(input_ids=ids, past_key_values=rcache, use_cache=True)
    attn.cfg = {"view": "exact"} if not window else {"view": "2bit", "window": window}
    toks = [5, 17, 3]
    got = logits(model, cache, toks)                      # a 3-token block, causal inside
    want = logits(ref, rcache, toks)
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)
    got1 = logits(model, cache, [9])                      # then one token
    want1 = logits(ref, rcache, [9])
    torch.testing.assert_close(got1, want1, atol=2e-4, rtol=2e-4)
    attn.cfg = {"view": "2bit"}                           # the attention function is really in the loop
    assert (logits(model, cache, [11]) - logits(ref, rcache, [11])).abs().max() > 1e-2


def test_block_equals_one_by_one(setup):
    attn, model, _ = setup
    _, cache, _ = prefill(attn, model)
    attn.cfg = {"view": "4bit"}
    block = logits(model, cache, [5, 17, 3, 40])
    cache.crop(300)
    single = torch.cat([logits(model, cache, [t]) for t in [5, 17, 3, 40]])
    torch.testing.assert_close(block, single, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("gamma,draft", [(4, {"view": "2bit"}), (3, {"view": "2bit-ku", "window": 64}),
                                         (2, {"view": "4bit"})])
def test_spec_reproduces_sequential_target(setup, gamma, draft):
    attn, model, _ = setup
    fwd = fwd_of(model)
    _, cache, first = prefill(attn, model)
    attn.cfg = {"view": "4bit"}
    want, want_next, _ = sequential_turn(fwd, cache, first, 40, eos={96})
    n_want = cache.get_seq_length()
    _, cache, first = prefill(attn, model)
    cfg = {"view": "4bit", "spec": draft, "gamma": gamma}
    got, got_next, st = spec_turn(fwd, attn, cache, first, 40, cfg, eos={96})
    assert got == want and got_next == want_next
    assert cache.get_seq_length() == n_want                 # cache holds exactly the emitted tokens
    assert sum(st["accepted"]) + st["verify"] >= len(got)
    if draft["view"] == "4bit":                              # draft == target: every draft accepted
        assert all(k == gamma for k in st["accepted"][:-1])
    if draft["view"] == "2bit":
        assert len(got) > 10 and min(st["accepted"]) < gamma       # rejections happened and were repaired
