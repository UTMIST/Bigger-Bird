"""Exp 32 head-sorted prefix attention: dense heads via exp 25 fast_read, streaming heads via the exp 32 stream kernel."""
import math

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_32_trained_sparse.prefix_attend import (
    floor_mask,
    kv_head_order,
    prefix_attend,
    prefix_counts,
    prefix_mask,
    sort_kv_heads,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _tiny_model(seed=0, dev="cpu", dtype=torch.float32):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=1024)
    return LlamaForCausalLM(cfg).to(device=dev, dtype=dtype).eval()


def test_sort_kv_heads_same_function_and_prefix_masks():
    model = _tiny_model()
    ids = torch.randint(0, 256, (1, 50))
    with torch.no_grad():
        ref = model(ids).logits
    alpha = torch.tensor([[0.1, 0.9, 0.5, 0.95], [1.0, 0.0, 0.2, 0.3], [0.4, 0.6, 0.99, 0.05]])
    sorted_alpha, order = sort_kv_heads(model, alpha)
    assert order.tolist() == kv_head_order(alpha).tolist() == [[3, 1, 2, 0], [0, 3, 2, 1], [2, 1, 0, 3]]
    assert torch.equal(sorted_alpha, torch.sort(alpha, 1, descending=True).values)
    with torch.no_grad():
        got = model(ids).logits
    assert (got - ref).abs().max().item() < 1e-4
    # Global top-5 of alpha = {1.0, 0.99, 0.95, 0.9, 0.6} -> per-layer prefix counts [2, 1, 2]
    m = prefix_mask(sorted_alpha, 5 / 12)
    assert m.tolist() == [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]]
    assert prefix_counts(m) == [2, 1, 2]
    with pytest.raises(ValueError):
        prefix_counts(torch.tensor([[0, 1, 0, 0]]))


def _cache(hk, cap, d, dev, seed):
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    torch.manual_seed(seed)
    quant = TurboQuantizer(d, 4, dev, seed=0, uniform=True)
    kc, kn = quant.encode(torch.randn(hk, cap, d, device=dev, dtype=torch.bfloat16) * 0.5)
    vc, vn = quant.encode(torch.randn(hk, cap, d, device=dev, dtype=torch.bfloat16) * 0.5)
    return quant, kc, kn, vc, vn


@cuda
@pytest.mark.parametrize("nd", [0, 1, 3, 8])
@pytest.mark.parametrize("T", [1, 5, 16])
def test_prefix_attend_matches_reference(nd, T):
    from experiments.exp_32_trained_sparse.cuda_head_selective import head_selective_ref
    dev = torch.device("cuda")
    hk, h, d, L0, cap = 8, 32, 128, 1660, 2048
    quant, kc, kn, vc, vn = _cache(hk, cap, d, dev, seed=nd)
    q = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    hd = (torch.arange(hk, device=dev) < nd).to(torch.int32)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    scale = 1.0 / math.sqrt(d)
    out = prefix_attend(q, kc, kn, vc, vn, nd, quant.c_list, quant.rot, scale=scale, length=length)
    ref = head_selective_ref(quant, q, kc, kn, vc, vn, hd, L0, scale, sink=128, window=512)
    assert (out.float() - ref.float()).abs().max().item() < 2e-2


@cuda
@pytest.mark.parametrize("nd", [2, 8])
def test_prefix_attend_row_invariant_across_T_and_chain_tree(nd):
    dev = torch.device("cuda")
    hk, h, d, L0, cap = 8, 32, 128, 1660, 2048
    quant, kc, kn, vc, vn = _cache(hk, cap, d, dev, seed=7)
    q = torch.randn(16, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    kw = dict(scale=1.0 / math.sqrt(d), length=length)
    o1 = prefix_attend(q[:1], kc, kn, vc, vn, nd, quant.c_list, quant.rot, **kw)
    o5 = prefix_attend(q[:5], kc, kn, vc, vn, nd, quant.c_list, quant.rot, **kw)
    o16 = prefix_attend(q, kc, kn, vc, vn, nd, quant.c_list, quant.rot, **kw)
    assert torch.equal(o1[0], o16[0]) and torch.equal(o5, o16[:5])
    chain = torch.tensor([(1 << (t + 1)) - 1 for t in range(16)], dtype=torch.long, device=dev)
    assert torch.equal(prefix_attend(q, kc, kn, vc, vn, nd, quant.c_list, quant.rot, anc=chain, **kw), o16)


def _tree_anc(parents, dev):
    anc = []
    for i, p in enumerate(parents):
        anc.append((anc[p] if p >= 0 else 0) | (1 << i))
    return torch.tensor(anc, dtype=torch.long, device=dev)


@cuda
@pytest.mark.parametrize("L0", [60, 200, 700, 1660])
@pytest.mark.parametrize("T", [1, 4, 16])
def test_fast_stream_attend_matches_reference_and_coop(L0, T):
    """Split stream kernel (all heads sink + window) vs the FP32 reference and the original one-CTA path, causal
    and on a branching tree, including contexts shorter than sink + window (L0 = 60, 200)."""
    from experiments.exp_32_trained_sparse.cuda_head_selective import (
        fast_head_selective_attend, fast_stream_attend, head_selective_ref)
    dev = torch.device("cuda")
    hk, h, d, cap = 8, 32, 128, 2048
    quant, kc, kn, vc, vn = _cache(hk, cap, d, dev, seed=L0 + T)
    q = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    scale = 1.0 / math.sqrt(d)
    ids = torch.arange(hk, device=dev, dtype=torch.int32)
    zeros = torch.zeros(hk, dtype=torch.int32, device=dev)
    parents = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11][:T]
    for anc in (None, _tree_anc(parents, dev)):
        out = fast_stream_attend(q, kc, kn, vc, vn, quant.c_list, quant.rot, scale=scale, length=length, anc=anc)
        ref = head_selective_ref(quant, q, kc, kn, vc, vn, zeros, L0, scale, sink=128, window=512, anc=anc)
        coop = fast_head_selective_attend(q, kc, kn, vc, vn, None, quant.c_list, quant.rot, scale=scale,
                                          length=length, anc=anc, dense_ids=ids[:0], sparse_ids=ids)
        assert out.dtype == q.dtype and out.shape == q.shape
        assert (out.float() - ref.float()).abs().max().item() < 2e-2
        assert (out.float() - coop.float()).abs().max().item() < 1e-2


@cuda
def test_fast_stream_attend_tree_rows_equal_chain_rows():
    """A tree verify row equals the causal row at the same depth when its ancestors are the same keys."""
    from experiments.exp_32_trained_sparse.cuda_head_selective import fast_stream_attend
    dev = torch.device("cuda")
    hk, h, d, L0, cap = 8, 32, 128, 1660, 2048
    quant, kc, kn, vc, vn = _cache(hk, cap, d, dev, seed=3)
    q = torch.randn(16, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    kw = dict(scale=1.0 / math.sqrt(d), length=torch.tensor([L0], dtype=torch.long, device=dev))
    o16 = fast_stream_attend(q, kc, kn, vc, vn, quant.c_list, quant.rot, **kw)
    # node 0 -> 1 -> 3 is a chain of depth 2 sitting in slots 0, 1, 3; put the same keys in a causal layout
    anc = _tree_anc([-1, 0, 0, 1], dev)
    ot = fast_stream_attend(q[:4], kc, kn, vc, vn, quant.c_list, quant.rot, anc=anc, **kw)
    assert torch.equal(ot[0], o16[0]) and torch.equal(ot[1], o16[1])


@cuda
@pytest.mark.parametrize("impl", ["prefix", "prefix_coop", "indexed"])
def test_verify_row_equals_one_token_step_at_its_position(impl):
    """Row j of a 16-row verify at L0 == the one-token call at length L0 + j, with the streaming windows
    (p - 512 = 1148..1163) crossing the 128-token block boundary at 1152."""
    from experiments.exp_32_trained_sparse.cuda_head_selective import fast_head_selective_attend, split_head_ids
    dev = torch.device("cuda")
    hk, h, d, L0, cap, nd = 8, 32, 128, 1660, 2048, 3
    quant, kc, kn, vc, vn = _cache(hk, cap, d, dev, seed=11)
    q = torch.randn(16, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    hd = (torch.arange(hk, device=dev) < nd).to(torch.int32)
    d_ids, s_ids = split_head_ids(hd)

    def attend(qq, n):
        kw = dict(scale=1.0 / math.sqrt(d), length=torch.tensor([n], dtype=torch.long, device=dev))
        if impl.startswith("prefix"):
            return prefix_attend(qq, kc, kn, vc, vn, nd, quant.c_list, quant.rot,
                                 stream_kernel="coop" if impl == "prefix_coop" else "split", **kw)
        return fast_head_selective_attend(qq, kc, kn, vc, vn, hd, quant.c_list, quant.rot, dense_ids=d_ids,
                                          sparse_ids=s_ids, **kw)

    o16 = attend(q, L0)
    for j in range(16):
        assert torch.equal(attend(q[j:j + 1], L0 + j)[0], o16[j]), f"row {j}"


@cuda
def test_decoder_prefix_attn_spec_matches_direct():
    """Sorted model + attn='prefix': duo_chain / lossless_chain reproduce duo_direct / dense_direct token for token.

    Tree arms are not checked for equality: an accepted branch node sits in another cache slot during the verify
    than after compaction, so its key is summed in a different order and the tokens can drift (measured on the
    H100 bench as match=False for duo_tree16 and lossless_tree16)."""
    from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
    from experiments.exp_32_trained_sparse.drafter import CompactEagleDrafter
    dev = torch.device("cuda")
    torch.manual_seed(3)
    cfg = LlamaConfig(vocab_size=256, hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=2048)
    model = LlamaForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16).eval()   # head_dim 64
    alpha = torch.rand(4, 2)
    sorted_alpha, _ = sort_kv_heads(model, alpha)
    hd = prefix_mask(sorted_alpha, 0.5)
    drafter = CompactEagleDrafter(hidden_size=512, d_draft=128, n_q=4, n_kv=2, head_dim=32, mlp_dim=256,
                                  tap_layers=(0, 2, 3), max_local_pos=128).to(device=dev, dtype=torch.bfloat16).eval()
    ids = torch.randint(3, 250, (1, 740), device=dev)    # windows p - 128 cross block boundaries 640 and 768
    runs = {}
    for name, attn, mode in [("direct", "prefix", "duo_direct"), ("chain", "prefix", ("duo_chain", 4)),
                             ("tree", "prefix", "duo_tree16"), ("dense_p", "prefix", "dense_direct"),
                             ("ltree", "prefix", "lossless_tree16"), ("lchain", "prefix", ("lossless_chain", 3)),
                             ("dense_i", "indexed", "dense_direct"), ("direct_i", "indexed", "duo_direct"),
                             ("chain_i", "indexed", ("duo_chain", 3))]:
        dec, _ = Exp32Decoder.from_prefill(model, ids, 96, head_dense=hd, sink=128, window=128, drafter=drafter,
                                           backend="cuda", attn=attn)
        runs[name] = dec.generate(48, mode=mode, graph=True)[0]
    assert runs["chain"] == runs["direct"]
    assert runs["lchain"] == runs["dense_p"]
    assert len(runs["tree"]) == len(runs["ltree"]) == 48
    assert runs["chain_i"] == runs["direct_i"]
    # Different kernels (fast_read vs cuda_head_selective) on a random model: only check both ran the full length;
    # numerical agreement of the two attention paths is covered by test_prefix_attend_matches_reference.
    assert len(runs["dense_p"]) == len(runs["dense_i"]) == 48


def test_facts_multi_parse_arm():
    pytest.importorskip("omegaconf")      # facts_multi imports the exp 21 eval stack
    from experiments.exp_32_trained_sparse.facts_multi import parse_arm
    alpha = torch.tensor([[0.9, 0.1], [0.8, 0.7]])
    assert parse_arm("dense", alpha) == ("dense_direct", True, None)
    assert parse_arm("lossless_tree16", alpha) == ("lossless_tree16", True, None)
    assert parse_arm("lossless_chain5", alpha) == (("lossless_chain", 5), True, None)
    mode, full, mask = parse_arm("duo:0.5", alpha)
    assert (mode, full, mask.tolist()) == ("duo_direct", False, [[1, 0], [1, 0]])
    mode, full, mask = parse_arm("duo_tree16:0.25", alpha, sorted_heads=True)
    assert (mode, full, mask.tolist()) == ("duo_tree16", False, [[1, 0], [0, 0]])
    mode, full, mask = parse_arm("lossless_hier:0.5", alpha)
    assert (mode, full) == ("lossless_hier", True) and mask.sum() == 2
    with pytest.raises(ValueError):
        parse_arm("duo_tree16", alpha)


def test_floor_mask_keeps_budget_floor_and_prefix():
    alpha = torch.tensor([[0.9, 0.8, 0.1], [0.2, 0.1, 0.05], [0.95, 0.7, 0.6]])
    m = floor_mask(alpha, 4 / 9, 1)                  # 4 heads, >= 1 per layer: 0.9, 0.2, 0.95 then 0.8
    assert m.tolist() == [[1, 1, 0], [1, 0, 0], [1, 0, 0]] and int(m.sum()) == 4
    assert torch.equal(floor_mask(alpha, 4 / 9, 0), make_mask_ref(alpha, 4))
    assert prefix_counts(floor_mask(alpha, 6 / 9, 2)) == [2, 2, 2]   # sorted rows -> prefixes
    with pytest.raises(ValueError):
        floor_mask(alpha, 2 / 9, 1)


def make_mask_ref(alpha, k):
    from experiments.exp_32_trained_sparse.train_gates import make_head_dense_mask
    return make_head_dense_mask(alpha, k / alpha.numel())


def test_facts_multi_arm_options():
    pytest.importorskip("omegaconf")
    from experiments.exp_32_trained_sparse.facts_multi import arm_options, dense_mode_of, parse_arm
    assert arm_options("duo:0.25") == ("duo:0.25", None, 0, False)
    assert arm_options("duo_chain3:0.25/w2048/f1/ans") == ("duo_chain3:0.25", 2048, 1, True)
    assert arm_options("dense") == ("dense", None, 0, False)
    with pytest.raises(ValueError):
        arm_options("duo:0.25/x")
    alpha = torch.tensor([[0.9, 0.8], [0.2, 0.1]])
    mode, full, mask = parse_arm("duo:0.5/f1/w1024", alpha)
    assert (mode, full, mask.tolist()) == ("duo_direct", False, [[1, 0], [1, 0]])
    assert dense_mode_of(("duo_chain", 3)) == ("lossless_chain", 3) and dense_mode_of("duo_direct") == "dense_direct"


def test_bench_prefix_summarize_prompts_weights_by_tokens_and_rounds():
    pytest.importorskip("omegaconf")
    from experiments.exp_32_trained_sparse.bench_prefix import summarize_prompts
    mk = lambda ms, tok, rounds, ok: {"ms_per_token": ms, "tokens": tok, "rounds": rounds, "match_ref": ok}
    recs = [{"attn": {"prefix": {"lossless": {"dense_direct": mk(10.0, 100, 100, True)},
                                 "lossy": {"duo_chain3@0.25": mk(4.0, 100, 50, True), "bad": {"error": "x"}}}}},
            {"attn": {"prefix": {"lossless": {"dense_direct": mk(20.0, 300, 300, True)},
                                 "lossy": {"duo_chain3@0.25": mk(6.0, 300, 200, False)}}}}]
    s = summarize_prompts(recs)
    assert s["prefix lossless dense_direct"] == {"n": 2, "ms_per_token": 17.5, "tokens_per_verify": 1.0,
                                                 "tokens": 400, "match": "2/2"}
    assert s["prefix lossy duo_chain3@0.25"]["ms_per_token"] == 5.5
    assert s["prefix lossy duo_chain3@0.25"]["tokens_per_verify"] == 1.6
    assert s["prefix lossy duo_chain3@0.25"]["match"] == "1/2"
    assert "prefix lossy bad" not in s


def test_facts_multi_switch_options():
    pytest.importorskip("omegaconf")
    from experiments.exp_32_trained_sparse.facts_multi import arm_options, switch_options
    assert switch_options("duo:0.25") == (None, 1)
    assert switch_options("duo_chain3:0.25/c0.5/k4") == (0.5, 4)
    assert arm_options("duo_chain3:0.25/c0.5/k4") == ("duo_chain3:0.25", None, 0, False)
    with pytest.raises(ValueError):
        switch_options("duo:0.25/c1.5")


def test_doc_data_plant_and_last_number():
    import random
    from experiments.exp_32_trained_sparse.doc_data import TEMPLATES, last_number, plant
    text = " ".join(f"Sentence number {i} of the report." for i in range(400))
    out, facts = plant(text, random.Random(0))
    assert len(facts) == len(TEMPLATES) and len({q for _, q, _ in facts}) == len(TEMPLATES)
    for _, q, code in facts:
        assert code in out
    assert last_number("Final value: 1,234,567.") == "1234567"
    assert last_number("in 2019 it rose; Final value: 48213") == "48213"
    assert last_number("no number here, 2019") is None
