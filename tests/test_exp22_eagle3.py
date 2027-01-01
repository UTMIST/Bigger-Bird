"""CPU unit tests for EAGLE-3 drafter, hidden-state tapping, d2t mapping, hybrid trees, and lossless greedy decode.

Uses a tiny randomly initialized Llama model (8 layers, 4:1 GQA ratio like Llama-3-8B) and runs purely on CPU.
"""
import copy
import json

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_22_decode_speed.eagle3 import (
    Eagle3Config,
    Eagle3Drafter,
    HiddenStateTap,
    build_hybrid_tree,
    default_tr_template,
    hybrid_tree_generate,
    tap_layer_indices,
    tree_metadata,
    verify_accept_greedy,
)


def make_tiny_llama(num_layers: int = 8, vocab_size: int = 256, hidden_size: int = 128, seed: int = 0):
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=8,
        num_key_value_heads=2,  # 4:1 GQA ratio like Llama-3-8B
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
    )
    torch.manual_seed(seed)
    return LlamaForCausalLM(cfg).eval()


def make_tiny_eagle(target_model, draft_vocab_size: int = 64, seed: int = 1, max_kv_len=None):
    cfg = Eagle3Config.from_target_config(target_model.config, draft_vocab_size=draft_vocab_size)
    cfg.max_position_embeddings = 64  # small on purpose to exercise dynamic RoPE past config limit
    torch.manual_seed(seed)
    drafter = Eagle3Drafter(cfg, embed_tokens=target_model.model.embed_tokens, max_kv_len=max_kv_len).eval()
    if draft_vocab_size < cfg.vocab_size:
        # Build a realistic sorted subset t2d mask and corresponding additive offset d2t[i] = target_id - i
        g = torch.Generator().manual_seed(seed + 100)
        chosen = torch.sort(torch.randperm(cfg.vocab_size, generator=g)[:draft_vocab_size]).values
        t2d = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        t2d[chosen] = True
        d2t = chosen - torch.arange(draft_vocab_size, dtype=torch.long)
        drafter.t2d.copy_(t2d)
        drafter.d2t.copy_(d2t)
    return drafter


# --------------------------------------------------------------------------------------------- hidden-state tapping
def test_tap_layer_indices():
    # Exact SafeAILab/EAGLE modeling_llama_kv.py convention: (2, L // 2, L - 3)
    assert tap_layer_indices(32) == (2, 16, 29)
    assert tap_layer_indices(8) == (2, 4, 5)
    assert tap_layer_indices(7) == (2, 3, 4)
    # Small toy models clamp safely into [0, L - 1]
    assert tap_layer_indices(2) == (1, 1, 0)
    assert tap_layer_indices(4) == (2, 2, 1)


def test_hidden_state_tap_matches_hf_output_hidden_states():
    model = make_tiny_llama(num_layers=8)
    torch.manual_seed(11)
    ids = torch.randint(0, model.config.vocab_size, (1, 23))

    with torch.inference_mode():
        ref = model(ids, output_hidden_states=True, use_cache=True)
        want = torch.cat([ref.hidden_states[2], ref.hidden_states[4], ref.hidden_states[5]], dim=-1)

        with HiddenStateTap(model) as tap:
            out = model(ids, use_cache=True)
            got = tap.get(clear=True)

    assert got.shape == (1, 23, 3 * model.config.hidden_size)
    assert torch.equal(got, want)

    # Also verify tapping on a multi-token decode step with past_key_values
    step_ids = torch.randint(0, model.config.vocab_size, (1, 5))
    with torch.inference_mode():
        ref_step = model(step_ids, past_key_values=ref.past_key_values, output_hidden_states=True, use_cache=True)
        want_step = torch.cat([ref_step.hidden_states[2], ref_step.hidden_states[4], ref_step.hidden_states[5]], dim=-1)

        with HiddenStateTap(model) as tap:
            model(step_ids, past_key_values=out.past_key_values, use_cache=True)
            got_step = tap.get(clear=True)

    assert torch.equal(got_step, want_step)


def test_hidden_state_tap_streaming_fc_and_inplace_residual():
    from bigger_bird.runtime.inplace_residual import install_inplace_residual

    model = make_tiny_llama(num_layers=8)
    drafter = make_tiny_eagle(model, draft_vocab_size=64)
    torch.manual_seed(12)
    ids = torch.randint(0, model.config.vocab_size, (1, 20))

    with torch.inference_mode():
        with HiddenStateTap(model) as raw_tap:
            model(ids, use_cache=False)
            raw_h = raw_tap.get()
        want_proj = drafter.fc(raw_h)

        # Streaming fc projection in small chunks must match fc(cat(tapped))
        with HiddenStateTap(model, fc=drafter.fc, chunk=7) as proj_tap:
            model(ids, use_cache=False)
            got_proj = proj_tap.get()
        torch.testing.assert_close(got_proj, want_proj, atol=1e-5, rtol=1e-5)

        # In-place residual adds mutate layer inputs; HiddenStateTap must clone/project before mutation
        model_ip = copy.deepcopy(model)
        install_inplace_residual(model_ip)
        with HiddenStateTap(model_ip) as raw_ip:
            model_ip(ids, use_cache=False)
            got_raw_ip = raw_ip.get()
        torch.testing.assert_close(got_raw_ip, raw_h, atol=1e-5, rtol=1e-5)

        with HiddenStateTap(model_ip, fc=drafter.fc, chunk=7) as proj_ip:
            model_ip(ids, use_cache=False)
            got_proj_ip = proj_ip.get()
        torch.testing.assert_close(got_proj_ip, want_proj, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------------- d2t mapping & loading
def test_d2t_token_mapping_and_checkpoint_loading(tmp_path):
    model = make_tiny_llama(num_layers=8, vocab_size=256)
    drafter = make_tiny_eagle(model, draft_vocab_size=64, seed=7)

    # 1) Additive offset mapping: draft_id + d2t[draft_id] == sorted target ids where t2d is True
    all_draft = torch.arange(64, dtype=torch.long)
    mapped = drafter.map_draft_to_target(all_draft)
    expected = torch.nonzero(drafter.t2d, as_tuple=False).squeeze(-1)
    assert torch.equal(mapped, expected)
    assert mapped.min().item() >= 0 and mapped.max().item() < 256

    # 2) Multi-dimensional tensors (e.g. [beam, top_k]) map element-wise
    grid = torch.tensor([[0, 5, 63], [12, 31, 40]], dtype=torch.long)
    assert torch.equal(drafter.map_draft_to_target(grid), expected[grid])

    # 3) Identity mapping when draft_vocab_size == vocab_size
    drafter_full = make_tiny_eagle(model, draft_vocab_size=256, seed=8)
    assert torch.equal(drafter_full.map_draft_to_target(grid), grid)

    # 4) Round-trip from_pretrained via pytorch_model.bin (matches yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B)
    cfg_dict = {
        "hidden_size": drafter.config.hidden_size,
        "intermediate_size": drafter.config.intermediate_size,
        "num_attention_heads": drafter.config.num_attention_heads,
        "num_key_value_heads": drafter.config.num_key_value_heads,
        "vocab_size": drafter.config.vocab_size,
        "draft_vocab_size": drafter.config.draft_vocab_size,
        "rms_norm_eps": drafter.config.rms_norm_eps,
        "max_position_embeddings": drafter.config.max_position_embeddings,
        "hidden_act": "silu",
    }
    # The real checkpoint has no embedding table: the target's is shared, never registered as a drafter weight.
    assert not any("embed" in k for k in drafter.state_dict()), list(drafter.state_dict())
    bin_dir = tmp_path / "eagle_bin"
    bin_dir.mkdir()
    (bin_dir / "config.json").write_text(json.dumps(cfg_dict))
    torch.save(drafter.state_dict(), bin_dir / "pytorch_model.bin")
    loaded_bin = Eagle3Drafter.from_pretrained(str(bin_dir), embed_tokens=model.model.embed_tokens)
    assert torch.equal(loaded_bin.d2t, drafter.d2t)
    assert torch.equal(loaded_bin.fc.weight, drafter.fc.weight)

    # 5) Round-trip from_pretrained via model.safetensors
    from safetensors.torch import save_file
    st_dir = tmp_path / "eagle_st"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(json.dumps(cfg_dict))
    save_file(drafter.state_dict(), str(st_dir / "model.safetensors"))
    loaded_st = Eagle3Drafter.from_pretrained(str(st_dir), embed_tokens=model.model.embed_tokens)
    assert torch.equal(loaded_st.d2t, drafter.d2t)
    assert torch.equal(loaded_st.lm_head.weight, drafter.lm_head.weight)


# --------------------------------------------------------------------------------------------- EAGLE tree & masks
def _check_tree_invariants(toks, parents, max_depth=None):
    T = len(toks)
    assert T >= 1 and T <= 64
    assert len(parents) == T
    assert parents[0] == -1
    depths, anc_bits, anc_mask = tree_metadata(parents)
    assert depths[0] == 0
    for i in range(1, T):
        p = parents[i]
        assert 0 <= p < i, f"node {i} has non-topological parent {p}"
        assert depths[i] == depths[p] + 1
        if max_depth is not None:
            assert depths[i] <= max_depth
        # Reconstruct exact ancestor set by walking parent pointers
        chain = set()
        cur = i
        while cur >= 0:
            chain.add(cur)
            cur = parents[cur]
        row_mask_set = {j for j in range(T) if bool(anc_mask[i, j])}
        assert row_mask_set == chain
        # Verify signed 64-bit bitmask agrees bit-for-bit with anc_mask
        u64 = anc_bits[i] & ((1 << 64) - 1)
        bit_set = {j for j in range(T) if (u64 >> j) & 1}
        assert bit_set == chain
        assert int(anc_mask[i].sum()) - 1 == depths[i]


def test_eagle3_draft_tree_construction_masks_and_ties():
    model = make_tiny_llama(num_layers=8, vocab_size=256)
    drafter = make_tiny_eagle(model, draft_vocab_size=64, seed=3)
    torch.manual_seed(21)
    ids = torch.randint(0, 256, (1, 18))

    with torch.inference_mode():
        with HiddenStateTap(model) as tap:
            out = model(ids, use_cache=True)
            tapped = tap.get()
        first = int(out.logits[0, -1].argmax())
        shifted = torch.cat((ids[:, 1:], torch.tensor([[first]])), dim=1)
        drafter.prefill(tapped, shifted)
        assert drafter.pos_len == 18 and drafter.stable_kv[0].shape[2] == 18

        toks, parents = drafter.draft_tree(first, total_tokens=16, depth=5, top_k=4)
        assert toks[0] == first
        assert len(toks) == 17
        # Every drafted token must lie in the d2t-mapped target vocab subset
        for t in toks[1:]:
            assert bool(drafter.t2d[t]), f"drafted token {t} is outside t2d subset"
        _check_tree_invariants(toks, parents, max_depth=5)

        # Advance and rewind KV cache consistency
        acc_h = torch.randn(1, 3, 3 * model.config.hidden_size)
        acc_next = torch.tensor([[10, 20, 30]])
        drafter.advance(acc_h, acc_next)
        assert drafter.pos_len == 21 and drafter.stable_kv[0].shape[2] == 21
        drafter.rewind(2)
        assert drafter.pos_len == 19 and drafter.stable_kv[0].shape[2] == 19

        # Dynamic RoPE far beyond config.max_position_embeddings (64) must not overflow
        drafter.pos_len = 4096
        drafter.advance(torch.randn(1, 1, 3 * model.config.hidden_size), torch.tensor([[42]]))
        toks_long, pars_long = drafter.draft_tree(42, total_tokens=12, depth=4, top_k=4)
        _check_tree_invariants(toks_long, pars_long, max_depth=4)

        # Peaked / tied logits (zero lm_head -> uniform exact ties) must still form a valid ancestor-closed tree
        drafter.lm_head.weight.zero_()
        toks_tie, pars_tie = drafter.draft_tree(42, total_tokens=15, depth=4, top_k=4)
        assert len(toks_tie) == 16
        _check_tree_invariants(toks_tie, pars_tie, max_depth=4)


def test_hybrid_tree_merging_dedup_and_fallback():
    root = 5
    # EAGLE proposes root -> 10 -> 11 and root -> 20
    eagle_tree = ([root, 10, 20, 11], [-1, 0, 0, 1])
    # PLD overlaps on root -> 10 -> 11 and extends -> 12 -> 13
    pld_chain = [10, 11, 12, 13]
    # TR proposes root -> 20 (overlap) and root -> 30 -> 31
    tr_table = {root: [20, 30], 30: [31]}
    tr_tmpl = [(-1, 0), (-1, 1), (1, 0)]

    toks, parents, sources = build_hybrid_tree(
        root, eagle_tree=eagle_tree, tr_table=tr_table, tr_tmpl=tr_tmpl,
        pld_chain=pld_chain, max_nodes=32, eagle_budget=8,
    )
    _check_tree_invariants(toks, parents)

    # No duplicate (parent, token) siblings anywhere in the merged trie
    edges = [(parents[i], toks[i]) for i in range(1, len(toks))]
    assert len(edges) == len(set(edges))
    # Shared nodes (10, 11, 20) reused: total unique nodes = root + {10, 20, 11, 12, 13, 30, 31} = 8
    assert len(toks) == 8
    assert sources[0] == "root"
    assert "eagle" in sources and "pld" in sources and "tr" in sources

    # Verify greedy acceptance follows the PLD continuation even though EAGLE stopped at depth 2
    pred = [0] * len(toks)
    # root -> 10 -> 11 -> 12 -> 13 -> bonus 99
    tok_to_node = {toks[i]: i for i in range(len(toks))}
    pred[0] = 10
    pred[tok_to_node[10]] = 11
    pred[tok_to_node[11]] = 12
    pred[tok_to_node[12]] = 13
    pred[tok_to_node[13]] = 99
    path = verify_accept_greedy(toks, parents, pred)
    emitted = [toks[c] for c in path[1:]] + [pred[path[-1]]]
    assert emitted == [10, 11, 12, 13, 99]


# --------------------------------------------------------------------------------------------- losslessness checks
@pytest.mark.parametrize("mode,draft_vocab", [
    ("tr_pld", 64),
    ("eagle", 64),
    ("hybrid", 64),
    ("hybrid", 256),
])
def test_hybrid_tree_decode_equals_plain_greedy(mode, draft_vocab):
    model = make_tiny_llama(num_layers=8, vocab_size=256, seed=42)
    torch.manual_seed(99)
    ids = torch.randint(0, 256, (1, 32))
    max_new = 28

    with torch.inference_mode():
        want = model.generate(
            ids, max_new_tokens=max_new, min_new_tokens=max_new, do_sample=False,
        )[0, ids.shape[1]:].tolist()

    drafter = make_tiny_eagle(model, draft_vocab_size=draft_vocab, seed=5) if mode != "tr_pld" else None
    kw = dict(max_nodes=32, eos=())
    if mode == "tr_pld":
        kw.update(eagle=None, tr_size=15, pld_len=8)
    elif mode == "eagle":
        kw.update(eagle=drafter, eagle_tokens=12, eagle_depth=4, eagle_top_k=4, tr_size=0, pld_len=0)
    else:
        kw.update(eagle=drafter, eagle_tokens=12, eagle_depth=4, eagle_top_k=4, tr_size=11, pld_len=8)

    got = hybrid_tree_generate(model, ids, max_new, **kw)
    assert got["tokens"] == want
    assert got["steps"] >= 1


def test_hybrid_stays_lossless_with_weak_eagle_and_sliding_kv():
    """Even a deliberately wrong EAGLE drafter must produce exact greedy output and preserve TR/PLD branches."""
    model = make_tiny_llama(num_layers=8, vocab_size=256, seed=7)
    torch.manual_seed(13)
    ids = torch.randint(0, 256, (1, 30))
    max_new = 24

    with torch.inference_mode():
        want = model.generate(
            ids, max_new_tokens=max_new, min_new_tokens=max_new, do_sample=False,
        )[0, ids.shape[1]:].tolist()

    # Deliberately weak drafter (huge bias on token 0 only) + sliding KV cap (max_kv_len=16)
    weak_eagle = make_tiny_eagle(model, draft_vocab_size=64, seed=19, max_kv_len=16)
    with torch.no_grad():
        weak_eagle.lm_head.weight.zero_()
        weak_eagle.lm_head.weight[0].fill_(100.0)

    # Pre-seed prompt history with the exact greedy continuation so PLD can match even when EAGLE fails
    seeded_ids = torch.cat((ids, torch.tensor([want[:12]]), ids[:, -6:]), dim=1)
    with torch.inference_mode():
        want_seeded = model.generate(
            seeded_ids, max_new_tokens=max_new, min_new_tokens=max_new, do_sample=False,
        )[0, seeded_ids.shape[1]:].tolist()

    got = hybrid_tree_generate(
        model, seeded_ids, max_new,
        eagle=weak_eagle, eagle_tokens=10, eagle_depth=4, eagle_top_k=4,
        tr_size=12, pld_len=8, max_nodes=32,
    )
    assert got["tokens"] == want_seeded
    # Sliding KV cap respected
    assert weak_eagle.stable_kv[0].shape[2] <= 16

    # Also verify hybrid with a weak EAGLE drafter matches plain greedy on the original prompt
    got_orig = hybrid_tree_generate(
        model, ids, max_new,
        eagle=weak_eagle, eagle_tokens=10, eagle_depth=4, eagle_top_k=4,
        tr_size=12, pld_len=8, max_nodes=32,
    )
    assert got_orig["tokens"] == want
