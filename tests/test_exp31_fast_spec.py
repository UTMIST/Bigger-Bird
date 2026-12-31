"""End-to-end unit tests for FastSpecDecoder (CPU tiny Llama + CUDA bit-exactness)."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder


def _tiny_llama(device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
    )
    m = LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    return m


def test_fast_spec_exact_match_cpu():
    m = _tiny_llama("cpu", torch.float32)
    ids = torch.randint(0, 256, (1, 300), dtype=torch.long)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=32, gammas=(3, 5), k_ws=2, sink=128, window=128,
                                          backend="torch")
    first = int(dec.token)
    ref_toks, _ = dec.generate(20, gamma=0, graph=False)
    for g in (3, 5):
        dec.rewind_to(0, first)
        spec_toks, info = dec.generate(20, gamma=g, graph=False)
        assert spec_toks == ref_toks, f"CPU spec mismatch at gamma={g}: {spec_toks} != {ref_toks}"
        assert info["rounds"] >= 1
    # Test hierarchical lookahead exactness too
    dec.rewind_to(0, first)
    hier_toks, hinfo = dec.generate(20, gamma=5, n_dfwd=2, hier_k=4, graph=False)
    assert hier_toks == ref_toks, f"CPU hier spec mismatch: {hier_toks} != {ref_toks}"
    assert hinfo["rounds"] >= 1


def test_rewind_reset_lookup_makes_arms_independent_cpu():
    """The lookup / Token Recycling tables learn from verified tokens; rewind_to(reset_lookup=True) must restore the
    post-prompt tables so a repeated arm drafts exactly as on its first run (no learning from earlier arms)."""
    m = _tiny_llama("cpu", torch.float32)
    ids = torch.randint(0, 256, (1, 300), dtype=torch.long)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=40, gammas=(5,), k_ws=2, sink=128, window=128,
                                          backend="torch")
    first = int(dec.token)
    p2, p1 = int(ids[0, -2]), int(ids[0, -1])
    t0 = [t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next)]
    toks1, info1 = dec.generate(24, gamma=5, n_dfwd=2, hier_k=4, graph=False)
    assert any(not torch.equal(a, b) for a, b in zip(t0, (dec.tr_next, dec.bi_next, dec.tri_next)))
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    assert all(torch.equal(a, b) for a, b in zip(t0, (dec.tr_next, dec.bi_next, dec.tri_next)))
    toks2, info2 = dec.generate(24, gamma=5, n_dfwd=2, hier_k=4, graph=False)
    assert toks2 == toks1 and info2["accepted"] == info1["accepted"]

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_spec_bit_identical_cuda():
    from bigger_bird.runtime.fp8 import install_fp8
    m = _tiny_llama("cuda", torch.bfloat16)
    install_fp8(m)
    ids = torch.randint(0, 256, (1, 512), dtype=torch.long, device="cuda")
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=48, gammas=(4, 8, 12), k_ws=2, sink=128, window=128,
                                          rb=64, skip_mlp=(1,), backend="triton")
    first = int(dec.token)
    ref_toks, _ = dec.generate(24, gamma=0, graph=True)
    for g in (4, 8, 12):
        dec.rewind_to(0, first)
        spec_toks, info = dec.generate(24, gamma=g, graph=True)
        assert spec_toks == ref_toks, f"CUDA bit-exact mismatch at gamma={g}!"
        assert info["rounds"] >= 1
    dec.rewind_to(0, first)
    hier_toks, hinfo = dec.generate(24, gamma=12, n_dfwd=4, hier_k=4, graph=True)
    assert hier_toks == ref_toks, "CUDA hier bit-exact mismatch!"
    assert hinfo["rounds"] >= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("read_kernel", ["cuda", "wg", "wg2"])
def test_fast_spec_bit_identical_cuda_read_kernels(read_kernel):
    """Spec output == the decoder's own one-token plain step with the CUDA read kernels (head_dim 128, G = 4),
    up to gamma 15 (T = 16 verify rows) and hierarchical drafting."""
    if read_kernel in ("wg", "wg2") and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("wg_read needs sm_90a")
    from bigger_bird.runtime.fp8 import install_fp8
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    ids = torch.randint(0, 256, (1, 1500), dtype=torch.long, device="cuda")
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=64, gammas=(4, 8, 15), k_ws=2, sink=128, window=128,
                                          rb=64, backend="triton", read_kernel=read_kernel, tile_mode="v8")
    first = int(dec.token)
    ref_toks, _ = dec.generate(40, gamma=0, graph=True)
    for g in (4, 8, 15):
        dec.rewind_to(0, first)
        spec_toks, info = dec.generate(40, gamma=g, graph=True)
        assert spec_toks == ref_toks, f"{read_kernel}: bit-exact mismatch at gamma={g}"
        assert info["rounds"] >= 1
    dec.rewind_to(0, first)
    hier_toks, _ = dec.generate(40, gamma=15, n_dfwd=5, hier_k=4, graph=True)
    assert hier_toks == ref_toks, f"{read_kernel}: hier bit-exact mismatch"


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
                    reason="Hopper sm_90 required")
def test_wg2_exact_build_matches_wg_tokens_cuda():
    """read_kernel "wg2" (wg_read_v2's exact build, the default) emits wg's tokens: plain steps and tree rounds, on
    the default evicted view. WG_V2_FAST=1 changes the arithmetic and is not expected to match."""
    import os
    from bigger_bird.runtime.fp8 import install_fp8
    from experiments.exp_31_fast_spec.fast_spec import DEFAULT_ARM, DEFAULT_READ_KERNEL, DEFAULT_VIEW
    if int(os.environ.get("WG_V2_FAST", 0)):
        pytest.skip("FAST build: not bit-identical to wg_read by design")
    assert DEFAULT_READ_KERNEL == "wg2"
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=8192, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    ids = torch.randint(0, 256, (1, 3000), dtype=torch.long, device="cuda")
    out = {}
    for rk in ("wg", "wg2"):
        dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=80, gammas=(12,), sink=128, window=128, rb=64,
                                              backend="triton", read_kernel=rk, **dict(DEFAULT_VIEW, ev_keep=1024))
        first = int(dec.token)
        plain, _ = dec.generate(48, gamma=0, graph=True)
        dec.rewind_to(0, first, reset_lookup=True)
        tree, _ = dec.generate(48, graph=True, **DEFAULT_ARM)
        assert tree == plain, rk
        out[rk] = (first, plain)
        del dec
    assert out["wg2"] == out["wg"]


def test_index_evict_matches_attention_probs_cpu():
    """Evict draft view: block scores = max over the last r prompt queries (and the GQA group) of the exact
    softmax weight over the 4-bit cache; compare with HF eager attention probabilities of the same prompt."""
    m = _tiny_llama("cpu", torch.float32)
    m.config._attn_implementation = "eager"
    for layer in m.model.layers:                # peaky attention: real structure, not 4-bit noise, sets the ranks
        layer.self_attn.q_proj.weight.data *= 4.0
    n, r, bs = 1000, 16, 32
    ids = torch.randint(0, 256, (1, n), dtype=torch.long)
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=8, gammas=(5,), sink=128, window=128, backend="torch",
                                          draft_view="evict", ev_keep=256, ev_obs=r)
    caps = {}                                   # capture the same rows again and re-score, keeping the scores
    hooks = [layer.self_attn.q_proj.register_forward_hook(
        lambda mod, a, out, i=i: caps.__setitem__(i, out.reshape(-1, out.shape[-1])[-r:].clone()))
        for i, layer in enumerate(m.model.layers)]
    with torch.no_grad():
        att = m(input_ids=ids, output_attentions=True).attentions
    for hh in hooks:
        hh.remove()
    blocks0 = dec.ev_blocks.clone()
    dec.index_evict([caps[i] for i in range(dec.L)], n, keep_scores=True)
    assert torch.equal(blocks0, dec.ev_blocks)                         # from_prefill's hook captured the same rows
    g, nsb, nblk = dec.h // dec.hk, 128 // bs, -(-n // bs)
    for i in range(dec.L):
        p = att[i][0, :, n - r:, :]                                     # [H, r, n]
        for h in range(dec.hk):
            ref = p[h * g:(h + 1) * g].amax((0, 1))
            ref = torch.nn.functional.pad(ref, (0, nblk * bs - n)).view(nblk, bs).amax(1)
            ref[:nsb] = -1.0
            got = dec.ev_scores[i][h]
            # 4-bit K (d = 64 here: ~10 % relative K error) is the only difference: exact K gives corr 1.0000,
            # a wrong head group / RoPE / mask gives corr far below 0.9
            c = torch.corrcoef(torch.stack([got[nsb:], ref[nsb:]]))[0, 1].item()
            assert c > 0.9, (i, h, c)
            top_ref = set(ref.topk(8).indices.tolist())
            assert len(top_ref & set(dec.ev_blocks[i, h, :8].tolist())) >= 5
            assert dec.ev_blocks[i, h, :8].tolist() == sorted(dec.ev_blocks[i, h, :8].tolist())
            assert int(dec.ev_blocks[i, h].min()) >= nsb


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
                    reason="Hopper sm_90 required")
@pytest.mark.parametrize("tail,view_kw", [(True, {}), (False, {}), (False, dict(ev_gen=False)),
                                          (False, dict(ev_dyn=4, ev_refresh=3)),
                                          (False, dict(ev_dyn=4, ev_refresh=1, linears="splitk")),
                                          (False, dict(ev_keep=32, ev_dyn=8, ev_refresh=1))])
def test_fast_spec_evict_view_lossless_cuda(tail, view_kw):
    """Draft over the Bigger Bird evicted view (with / without the residual tail, generated-token blocks, harvested
    blocks refreshed every ev_refresh rounds, exp 32 split-K linears) still emits exactly the plain step's tokens
    (chain, hier and tree rounds); only the draft's view changes."""
    from transformers import LlamaConfig as C
    from bigger_bird.runtime.fp8 import install_fp8
    torch.manual_seed(0)
    cfg = C(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2, num_attention_heads=8,
            num_key_value_heads=2, max_position_embeddings=8192, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    ids = torch.randint(0, 256, (1, 4000), dtype=torch.long, device="cuda")
    view_kw = dict(view_kw)
    nkeep = view_kw.pop("ev_keep", 1024) // 32                         # 32: HiDraft-style, ~all of it re-selected
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=80, gammas=(7, 11), sink=128, window=128, rb=64,
                                          backend="triton", read_kernel="wg", draft_view="evict",
                                          ev_keep=32 * nkeep, residual_tail=tail, **view_kw)
    assert int((dec.ev_blocks[:, :, :dec.ev_ns] >= 0).sum()) == dec.L * dec.hk * nkeep
    gen_cap = min(dec.gen_capacity, dec.capacity)       # the tight budget, not the canonical capacity (capacity_for)
    assert gen_cap == 4000 + 80 + FastSpecDecoder.round_slack_max(11) < dec.capacity
    assert dec.ev_ngen == ((-(-gen_cap // 32) - 4000 // 32) if view_kw.get("ev_gen", True) else 0)
    assert dec.ev_blocks.shape[-1] == nkeep + dec.ev_ngen + 4 * view_kw.get("ev_dyn", 0)
    first = int(dec.token)
    p2, p1 = int(ids[0, -2]), int(ids[0, -1])
    ref, _ = dec.generate(48, gamma=0, graph=True)
    for kw in (dict(gamma=7), dict(gamma=11, n_dfwd=3, hier_k=4), dict(gamma=11, n_dfwd=3, hier_k=4, tree_sib=4)):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        toks, info = dec.generate(48, graph=True, **kw)
        assert toks == ref, kw


def test_ev_dyn_update_dedupes_against_static_and_generated_blocks():
    """Harvested 128-token blocks expand to 32-token sub-blocks in ev_blocks' dynamic tail; sub-blocks already in the
    static set or in the generated-token range (>= ev_g0) and empty harvest slots (-1) become -1."""
    dec = FastSpecDecoder.__new__(FastSpecDecoder)
    dec.L, dec.hk, dec.ev_blk, dec.dev = 1, 2, 32, torch.device("cpu")
    dec.ev_ns, dec.ev_ngen, dec.ev_g0, dec.ev_gen = 3, 2, 100, True
    static = torch.tensor([[[4, 9, 20], [1, 2, 3]]], dtype=torch.int32)
    dec.ev_blocks = torch.full((1, 2, 3 + 2 + 8), -7, dtype=torch.int32)
    dec.ev_blocks[:, :, :3] = static
    dec._ev_sorted = static.reshape(2, 3).long()
    idx = torch.tensor([[[2, 25], [0, -1]]], dtype=torch.int32)        # [L, Hkv, ev_dyn = 2] 128-token blocks
    dec._ev_dyn_update(idx)
    tail = dec.ev_blocks[0, :, 5:].tolist()
    assert tail[0] == [8, -1, 10, 11, -1, -1, -1, -1]                  # 9 static; 100..103 generated
    assert tail[1] == [0, -1, -1, -1, -1, -1, -1, -1]                  # 1, 2, 3 static; empty slot
    assert dec.ev_blocks[0, :, :5].tolist() == [[4, 9, 20, -7, -7], [1, 2, 3, -7, -7]]


def test_kernel_split_plan_is_independent_of_max_new_and_gamma_cpu():
    """The wg / wg2 reads plan their splits from the allocated capacity (kc.shape[1]). It used to be n + max_new +
    round_slack_max(gmax): long gate idx 14 (n = 979,504, max_new 400) got split_len 14,848 for plain / drafter
    decoders and 14,976 for self-draft g12, a different reduction order (151 vs 172 tokens). capacity_for depends
    on the prompt length only (for max_new + slack <= CAP_PAD)."""
    from experiments.exp_31_fast_spec import wg_read
    dev = torch.device("cuda", 0)                        # plan() reads only device.index and the SM count
    old = dict(wg_read._SMS)
    wg_read._SMS[0] = 132                                # H100 SXM
    try:
        n = 979504
        old_caps = {g: n + 400 + FastSpecDecoder.round_slack_max(g) for g in (0, 12)}
        assert wg_read.plan(old_caps[0], 8, dev) != wg_read.plan(old_caps[12], 8, dev)     # the bug
        for n in (979504, 131072 - 1024, 524288 + 17, 1048096, 4000):
            caps = {FastSpecDecoder.capacity_for(n, m) for m in (0, 16, 400, 672, 1088, 8000)}
            assert len(caps) == 1 and min(caps) >= n + 8000 + FastSpecDecoder.round_slack_max(16)
            assert len({wg_read.plan(c, 8, dev) for c in caps}) == 1
    finally:
        wg_read._SMS.clear()
        wg_read._SMS.update(old)


def test_plain_output_and_capacity_independent_of_max_new_and_gammas_cpu():
    """from_prefill's capacity (hence the target's kernel plan) and its plain decode do not depend on max_new or
    the draft config; gen_capacity (the evicted view's generated-token blocks) keeps the tight budget."""
    m = _tiny_llama()
    ids = torch.randint(0, 256, (1, 400), generator=torch.Generator().manual_seed(1))
    outs, caps = [], set()
    with torch.inference_mode():
        for max_new, gammas in ((48, (0,)), (48, (12,)), (300, (7, 12)), (1000, (15,))):
            dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new, gammas=gammas, k_ws=2, sink=128, window=128,
                                                  backend="torch")
            caps.add(dec.capacity)
            assert dec.gen_capacity == 400 + max_new + FastSpecDecoder.round_slack_max(max(gammas))
            outs.append(dec.generate(40, gamma=0, graph=False)[0])
    assert len(caps) == 1 and all(o == outs[0] for o in outs)


def test_lookup_tables_keep_the_last_write_for_repeated_keys_cpu():
    """index_prompt / _lww_copy: duplicate keys get the value of their LAST occurrence (exp 33 sim.Lookup's rule),
    deterministically; _last_only keeps one (the last) ok row per key."""
    g = torch.Generator().manual_seed(0)
    keys = torch.randint(0, 50, (5000,), generator=g)
    vals = torch.randint(0, 1000, (5000,), generator=g)
    tab = torch.full((51,), -1, dtype=torch.long)
    FastSpecDecoder._lww_copy(tab, keys, vals)
    want = {}
    for k, v in zip(keys.tolist(), vals.tolist()):
        want[k] = v
    assert all(int(tab[k]) == v for k, v in want.items()) and int((tab >= 0).sum()) == len(want)
    k = torch.tensor([3, 5, 3, 9, 5, 3])
    ok = torch.tensor([True, True, True, True, True, False])
    assert FastSpecDecoder._last_only(k, ok).tolist() == [False, False, True, True, True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("block", [1, 3])
def test_fast_host_check_matches_the_blocking_reads_cuda(block):
    """generate()'s host check (one pinned async read + one event wait per block) gives the same tokens, round log
    and decoder state as the old blocking reads, for plain / chain / hierarchical rounds, with a stop on max_tokens
    and on an EOS that lands inside a round."""
    from bigger_bird.runtime.fp8 import install_fp8
    m = _tiny_llama("cuda", torch.bfloat16)
    install_fp8(m)
    g = torch.Generator().manual_seed(3)
    unit = torch.randint(0, 256, (29,), generator=g)
    ids = torch.cat([torch.randint(0, 256, (1, 400), generator=g), unit.repeat(6)[None]], 1).cuda()
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=96, gammas=(4, 8), k_ws=2, sink=128, window=128,
                                          rb=64, backend="triton")
    first, p2, p1 = int(dec.token), int(ids[0, -2]), int(ids[0, -1])
    plain, _ = dec.generate(60, gamma=0)
    eos = plain[37]
    try:
        for kw in (dict(gamma=0), dict(gamma=8), dict(gamma=8, n_dfwd=2, hier_k=4)):
            for stop in (dict(max_tokens=53), dict(max_tokens=60, eos=(eos,))):
                got = []
                for fast in (False, True):
                    FastSpecDecoder.FAST_HOST_CHECK = fast
                    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    with torch.inference_mode():                 # run counters: rewind_to keeps them
                        for c in (dec.rounds, dec.acc_log, dec.sib_hits):
                            c.zero_()
                    toks, info = dec.generate(block=block, **stop, **kw)
                    info.pop("seconds")
                    got.append((toks, info, [x.clone() for x in dec._state()]))
                (t0, i0, s0), (t1, i1, s1) = got
                assert t0 == t1 and i0 == i1, (kw, stop)
                assert t1 == plain[:len(t1)]
                bad = [i for i, (a, b) in enumerate(zip(s0, s1)) if not torch.equal(a, b)]
                assert not bad, (kw, stop, bad)
    finally:
        FastSpecDecoder.FAST_HOST_CHECK = True
