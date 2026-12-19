"""Exp 25: sparse-KV self-speculative decoding. CPU tests on a tiny random Llama (fp32).

Losslessness: every generator configuration emits exactly the plain greedy tokens of the full model.
Selection invariants: sink + window always kept, at most budget / C chunks selected, nothing past the committed cache,
incremental summaries equal a full rebuild, the landmark tail is exact at C = 1, the offline acceptance profile
predicts the chain generator's verify steps exactly.
"""
import math

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_24_landmark_sparse.landmark import build_summaries, value_means
from experiments.exp_25_self_spec.draft_attn import SelfSpecAttention, extend_summary, extend_vmean, install
from experiments.exp_25_self_spec.self_spec import (accept_profile, plain_greedy, pld_lookup, self_spec_generate,
                                                    simulate_chain)
from experiments.exp_22_decode_speed.spec_sim import Index, draft_pld


def tiny_llama(seed=0, layers=4, sharp=1.0):
    """`sharp` scales q / k projections: 1 gives diffuse attention and looping output (the draft is almost always
    right), 10 gives peaked attention and varied output (the sparse draft is often wrong)."""
    cfg = LlamaConfig(vocab_size=96, hidden_size=128, intermediate_size=256, num_hidden_layers=layers,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096,
                      rms_norm_eps=1e-5)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(sharp)
            layer.self_attn.k_proj.weight.mul_(sharp)
    return model


def prompt(n=400, seed=1, vocab=96):
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, vocab, (n // 4,), generator=g)
    return torch.cat([base, torch.randint(0, vocab, (n - n // 4,), generator=g), base[:40]])   # some repetition


@pytest.fixture(scope="module", params=[1.0, 10.0], ids=["diffuse", "peaked"])
def setup(request):
    model = tiny_llama(sharp=request.param)
    attn = install(model, SelfSpecAttention(C=8, budget=32, sink=8, window=32, store="fp16", tail=True))
    ids = prompt()
    ref = plain_greedy(model, ids, 48)
    return model, attn, ids, ref


def test_full_mode_matches_stock_sdpa(setup):
    model, attn, ids, ref = setup
    stock = tiny_llama(sharp=10.0 if len(set(ref)) > 5 else 1.0)
    stock.config._attn_implementation = "sdpa"
    stock.generation_config.eos_token_id = None
    out = stock.generate(ids[None], attention_mask=torch.ones(1, ids.numel(), dtype=torch.long), max_new_tokens=48,
                         do_sample=False, pad_token_id=0)[0, ids.numel():]
    assert out.tolist() == ref


@pytest.mark.parametrize("kw", [
    dict(gamma=2, tr_size=0, pld_len=0),
    dict(gamma=4, tr_size=0, pld_len=0),
    dict(gamma=8, tr_size=0, pld_len=0),
    dict(gamma=4, tr_size=15, pld_len=8, max_nodes=40),
    dict(gamma=6, siblings=2, tr_size=15, pld_len=8, max_nodes=40),
    dict(gamma=8, draft_tree=8, draft_tr_size=7, draft_pld_len=4, tr_size=15, pld_len=8, max_nodes=40),
    dict(gamma=0, tr_size=15, pld_len=8, max_nodes=24),
])
def test_lossless(setup, kw):
    model, attn, ids, ref = setup
    res = self_spec_generate(model, attn, ids, 48, **kw)
    assert res["tokens"] == ref
    assert attn.mode == "full"
    if kw["gamma"]:
        assert res["draft_forwards"] > 0 and res["draft_proposed"] > 0
        if not kw.get("draft_tree"):
            assert res["draft_forwards"] == res["draft_proposed"]          # one forward per chain token
    assert res["tokens_per_step"] >= 1.0


def test_peaked_model_rejects_drafts():
    """The losslessness tests must exercise rejections: on the peaked model the sparse draft is often wrong."""
    model = tiny_llama(sharp=10.0)
    attn = install(model, SelfSpecAttention(C=8, budget=32, sink=8, window=32, store="fp16", tail=True))
    res = self_spec_generate(model, attn, prompt(), 48, gamma=4, tr_size=0, pld_len=0)
    assert res["draft_accepted"] < 0.5 * res["draft_proposed"]


class GarbageDraft(SelfSpecAttention):
    def _draft(self, module, query, key, value, attention_mask, scaling):
        g = torch.Generator().manual_seed(module.layer_idx)
        return torch.randn(query.shape[0], query.shape[2], query.shape[1], query.shape[3], generator=g) * 5, None


def test_adversarial_draft_still_lossless():
    model = tiny_llama(seed=8, sharp=10.0)
    attn = install(model, GarbageDraft(C=8, budget=32, sink=8, window=32))
    ids = prompt(seed=8)
    ref = plain_greedy(model, ids, 40)
    for kw in (dict(gamma=6, tr_size=0, pld_len=0), dict(gamma=8, draft_tree=8, siblings=2)):
        assert self_spec_generate(model, attn, ids, 40, **kw)["tokens"] == ref


@pytest.mark.parametrize("cfg", [dict(refresh="step"), dict(tail=False), dict(budget=0, tail=False),
                                 dict(variant="bound", rescore=2)])
def test_lossless_other_views(cfg):
    model = tiny_llama(seed=3, sharp=10.0)
    base = dict(C=8, budget=32, sink=8, window=32, store="fp8", tail=True)
    attn = install(model, SelfSpecAttention(**{**base, **cfg}))
    ids = prompt(seed=5)
    ref = plain_greedy(model, ids, 32)
    assert self_spec_generate(model, attn, ids, 32, gamma=5, tr_size=7, pld_len=4)["tokens"] == ref


def test_eos_stops_like_greedy(setup):
    model, attn, ids, ref = setup
    eos = ref[10]
    exp = plain_greedy(model, ids, 48, eos=[eos])
    res = self_spec_generate(model, attn, ids, 48, gamma=4, eos=[eos])
    assert res["tokens"] == exp and res["tokens"][-1] == eos


def test_full_view_draft_is_accepted():
    """Window covering the whole cache: the draft is full attention, so (almost) every draft token is accepted."""
    model = tiny_llama(seed=2)
    attn = install(model, SelfSpecAttention(C=8, budget=0, sink=8, window=4096, tail=False))
    ids = prompt(200, seed=2)
    res = self_spec_generate(model, attn, ids, 40, gamma=4, tr_size=0, pld_len=0)
    assert res["tokens"] == plain_greedy(model, ids, 40)
    assert res["draft_accepted"] >= 0.95 * res["draft_proposed"]


def test_tail_exact_at_chunk_size_one():
    """C = 1 with fp32 summaries: every unselected token is its own landmark, so the draft is exact attention."""
    model = tiny_llama(seed=4)
    attn = install(model, SelfSpecAttention(C=1, budget=4, sink=2, window=4, store="fp32", tail=True))
    ids = prompt(120, seed=4)
    trace, cache = plain_greedy(model, ids, 12, keep_cache=True)
    n = ids.numel()
    with torch.inference_mode():
        nt = cache.get_seq_length()
        dev_inp = torch.tensor([trace[3:7]])
        attn.begin_draft(n + 3, hide=(n + 3, nt))
        sparse = model(input_ids=dev_inp, position_ids=torch.arange(n + 3, n + 7)[None], past_key_values=cache,
                       use_cache=True).logits
        cache.crop(nt)
        attn.end_draft()
        full = model(input_ids=torch.cat([ids, torch.tensor(trace[:7])])[None]).logits[:, n + 3:n + 7]
    assert torch.allclose(sparse, full, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sharp", [1.0, 10.0])
def test_profile_predicts_chain_generator(sharp):
    model = tiny_llama(seed=6, sharp=sharp)
    attn = install(model, SelfSpecAttention(C=8, budget=24, sink=8, window=24, store="fp8", tail=True))
    ids = prompt(300, seed=6)
    trace, cache = plain_greedy(model, ids, 40, keep_cache=True)
    prof = accept_profile(model, attn, ids.numel(), trace, cache, gmax=8)
    assert len(prof["L"]) == len(trace) - 1 and all(0 <= x <= 8 for x in prof["L"])
    if sharp > 1:
        assert min(prof["L"]) < 8                                       # some rejections to predict
    for gamma in (2, 4, 8):
        res = self_spec_generate(model, attn, ids, 40, gamma=gamma, tr_size=0, pld_len=0)
        assert res["tokens"] == trace
        t = steps = 0
        while t < len(prof["L"]):
            t += min(prof["L"][t], gamma) + 1
            steps += 1
        assert res["steps"] == steps
        tps, fwd = simulate_chain(prof["L"], gamma)
        assert fwd == gamma and tps >= 1


# ------------------------------------------------------------------------------------------------ selection
def _attn_select(attn, nc, hk=2, g=4, d=16, seed=0):
    torch.manual_seed(seed)
    q0 = torch.randn(hk, g, d)
    K = torch.randn(hk, nc + 10, d)
    V = torch.randn(hk, nc + 10, d)
    st = {}
    return st, attn._select(st, q0, K, V, nc, d ** -0.5), K, V


@pytest.mark.parametrize("nc", [37, 64, 200, 513])
def test_selection_invariants(nc):
    attn = SelfSpecAttention(C=8, budget=40, sink=4, window=16, store="fp16", tail=True)
    st, (idx, valid, tk, tv, tb), K, V = _attn_select(attn, nc)
    hk = idx.shape[0]
    keep = torch.zeros(hk, nc, dtype=torch.bool)
    for h in range(hk):
        sel = idx[h][valid[h]]
        assert sel.unique().numel() == sel.numel()                      # no duplicates
        assert int(sel.max()) < nc                                      # nothing past the committed cache
        keep[h, sel] = True
    pos = torch.arange(nc)
    always = (pos < 4) | (pos >= nc - 16)
    assert keep[:, always].all()
    other = keep & ~always
    if nc > 20:
        assert (other.sum(1) <= 40).all()                                # 5 chunks of 8 at most
        ns = nc // 8
        kept_chunk = keep[:, :ns * 8].view(hk, ns, 8).any(-1)
        assert torch.isinf(tb[kept_chunk]).all() and (tb[kept_chunk] < 0).all()
        assert torch.allclose(tb[~kept_chunk], torch.full_like(tb[~kept_chunk], math.log(8)))
        # chunks are whole: an unselected chunk has no kept token, a selected one outside sink / window is full
        sel_chunks = (other[:, :ns * 8].view(hk, ns, 8).any(-1))
        assert (other[:, :ns * 8].view(hk, ns, 8).sum(-1)[sel_chunks] == 8).all() or nc - 16 < ns * 8
    else:
        assert keep.all()


def test_budget_zero_is_sink_window():
    attn = SelfSpecAttention(C=8, budget=0, sink=4, window=16, tail=False)
    _, (idx, valid, tk, tv, tb), _, _ = _attn_select(attn, 300)
    assert tk is None and (valid.sum(1) == 20).all()
    assert sorted(idx[0][valid[0]].tolist()) == list(range(4)) + list(range(284, 300))


def test_incremental_summaries_equal_rebuild():
    torch.manual_seed(0)
    K = torch.randn(2, 160, 16)
    V = torch.randn(2, 160, 16)
    s = v = None
    for n in (32, 64, 96, 160):
        s = extend_summary(s, K[:, :n], 16, "fp8")
        v = extend_vmean(v, V[:, :n], 16, "fp8")
    full = build_summaries(K, 16, store="fp8")
    assert s.n == 160 and s.chunks == full.chunks
    for f in ("mean", "radius", "maxnorm", "lens"):
        assert torch.equal(getattr(s, f), getattr(full, f))
    assert torch.equal(v, value_means(V, 16, "fp8"))


def test_round_selection_reused_step_recomputed():
    model = tiny_llama(seed=7, layers=2)
    for refresh, expect in (("round", 2), ("step", 2 * 3)):
        attn = install(model, SelfSpecAttention(C=8, budget=16, sink=4, window=16, refresh=refresh))
        ids = prompt(200, seed=7)
        trace, cache = plain_greedy(model, ids, 6, keep_cache=True)
        n, nt = ids.numel(), cache.get_seq_length()
        attn.begin_draft(n, hide=(n, nt))
        with torch.inference_mode():
            for j in range(3):                                          # three chained draft forwards in one round
                model(input_ids=torch.tensor([[trace[j]]]), position_ids=torch.tensor([[n + j]]),
                      past_key_values=cache, use_cache=True)
        assert len(attn.kept) == expect                                 # one selection per layer (per forward)
        attn.end_draft()


def test_pld_lookup_extends_draft_pld():
    ix = Index(4)
    for t in [1, 2, 3, 4, 5, 9, 1, 2]:
        ix.append(t)
    assert pld_lookup(ix, [], 3) == draft_pld(ix, 3) == [3, 4, 5]
    assert pld_lookup(ix, [3], 3) == [4, 5, 9]                          # suffix (1, 2, 3) continues with 4 5 9
    assert pld_lookup(ix, [7, 7], 3) == []
