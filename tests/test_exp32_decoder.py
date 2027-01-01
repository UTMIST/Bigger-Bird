"""Integration tests for Exp32Decoder: verifies bit-identical equivalence of all speculative & lossless arms."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from bigger_bird.attention.turbo_kv import TurboQuantizer
from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
from experiments.exp_32_trained_sparse.drafter import CompactEagleDrafter


def _tiny_setup(device="cpu"):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).to(device).eval()
    drafter = CompactEagleDrafter(
        hidden_size=64, d_draft=32, n_q=4, n_kv=2, head_dim=8, mlp_dim=64,
        tap_layers=(0, 2, 3), max_local_pos=128,
    ).to(device).eval()
    head_dense = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 0]], dtype=torch.int32, device=device)
    input_ids = torch.randint(3, 120, (1, 40), dtype=torch.long, device=device)
    return model, drafter, head_dense, input_ids


def test_duo_arms_exact_token_match_cpu():
    """duo_chain and duo_tree16 must be 100% token-identical to duo_direct (even with untrained random drafter!)."""
    model, drafter, head_dense, input_ids = _tiny_setup("cpu")

    dec_ref, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                           drafter=drafter, backend="torch")
    toks_ref, _ = dec_ref.generate(24, mode="duo_direct", graph=False)

    dec_chain, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                             drafter=drafter, backend="torch")
    toks_chain, _ = dec_chain.generate(24, mode=("duo_chain", 4), graph=False)
    assert toks_chain == toks_ref, f"duo_chain mismatch:\n{toks_chain}\nvs\n{toks_ref}"

    dec_tree, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                            drafter=drafter, backend="torch")
    toks_tree, _ = dec_tree.generate(24, mode="duo_tree16", graph=False)
    assert toks_tree == toks_ref, f"duo_tree16 mismatch:\n{toks_tree}\nvs\n{toks_ref}"


def test_lossless_arms_exact_token_match_cpu():
    """lossless_tree16 and lossless_hier must be 100% token-identical to dense_direct!"""
    model, drafter, head_dense, input_ids = _tiny_setup("cpu")

    dec_dense, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                             drafter=drafter, backend="torch")
    toks_dense, _ = dec_dense.generate(24, mode="dense_direct", graph=False)

    dec_ltree, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                             drafter=drafter, backend="torch")
    toks_ltree, _ = dec_ltree.generate(24, mode="lossless_tree16", graph=False)
    assert toks_ltree == toks_dense, f"lossless_tree16 mismatch:\n{toks_ltree}\nvs\n{toks_dense}"

    dec_lhier, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                             drafter=drafter, backend="torch")
    toks_lhier, _ = dec_lhier.generate(24, mode="lossless_hier", graph=False)
    assert toks_lhier == toks_dense, f"lossless_hier mismatch:\n{toks_lhier}\nvs\n{toks_dense}"


def test_extend_followup_turn_exact_match_cpu():
    """Multi-turn extend + generate produces identical tokens for duo_tree16 vs duo_direct."""
    model, drafter, head_dense, input_ids = _tiny_setup("cpu")
    q_ids = [10, 20, 30, 40, 50, 60]

    dec_ref, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                           drafter=drafter, backend="torch")
    dec_ref.generate(8, mode="duo_direct", graph=False)
    nxt_ref = dec_ref.extend(q_ids, full_dense=False)
    t_ref, _ = dec_ref.generate(12, mode="duo_direct", graph=False)

    dec_tree, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                            drafter=drafter, backend="torch")
    dec_tree.generate(8, mode="duo_tree16", graph=False)
    nxt_tree = dec_tree.extend(q_ids, full_dense=False)
    t_tree, _ = dec_tree.generate(12, mode="duo_tree16", graph=False)

    assert nxt_tree == nxt_ref
    assert t_tree == t_ref


def test_cuda_graph_decoder_exact_match():
    """Verify full CUDA-graph path (fused FP8/BF16 linears + CUDA head_selective + FP8 drafter + KV compact)."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(7)
    dev = torch.device("cuda")
    # head_dim=64 supported by cuda_head_selective (64 or 128)
    cfg = LlamaConfig(
        vocab_size=256, hidden_size=256, intermediate_size=512,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16).eval()
    drafter = CompactEagleDrafter(
        hidden_size=256, d_draft=128, n_q=4, n_kv=2, head_dim=32, mlp_dim=256,
        tap_layers=(0, 2, 3), max_local_pos=128,
    ).to(device=dev, dtype=torch.bfloat16).eval()
    head_dense = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 0]], dtype=torch.int32, device=dev)
    input_ids = torch.randint(3, 240, (1, 160), dtype=torch.long, device=dev)

    dec_ref, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=128, window=128,
                                           drafter=drafter, backend="cuda")
    t_ref, _ = dec_ref.generate(24, mode="duo_direct", graph=True)

    dec_ch, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=128, window=128,
                                          drafter=drafter, backend="cuda")
    t_ch, _ = dec_ch.generate(24, mode=("duo_chain", 5), graph=True)
    assert t_ch == t_ref, f"CUDA duo_chain mismatch:\n{t_ch}\nvs\n{t_ref}"

    dec_tr, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=128, window=128,
                                          drafter=drafter, backend="cuda")
    t_tr, _ = dec_tr.generate(24, mode="duo_tree16", graph=True)
    assert t_tr == t_ref, f"CUDA duo_tree16 mismatch:\n{t_tr}\nvs\n{t_ref}"

    dec_dn, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=128, window=128,
                                          drafter=drafter, backend="cuda")
    t_dn, _ = dec_dn.generate(24, mode="dense_direct", graph=True)

    dec_lt, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=128, window=128,
                                          drafter=drafter, backend="cuda")
    t_lt, _ = dec_lt.generate(24, mode="lossless_tree16", graph=True)
    assert t_lt == t_dn, f"CUDA lossless_tree16 mismatch:\n{t_lt}\nvs\n{t_dn}"

    dec_lh, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=128, window=128,
                                          drafter=drafter, backend="cuda")
    t_lh, _ = dec_lh.generate(24, mode="lossless_hier", graph=True)
    assert t_lh == t_dn, f"CUDA lossless_hier mismatch:\n{t_lh}\nvs\n{t_dn}"



def test_set_head_dense_restart_matches_fresh_decoder_cpu():
    """facts_multi reuses one prefill for several arms: switching the mask and restarting must equal a fresh decoder."""
    model, drafter, head_dense, input_ids = _tiny_setup("cpu")
    other = torch.tensor([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=torch.int32)
    n = input_ids.shape[1]

    fresh, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=other, sink=4, window=8, backend="torch")
    want, _ = fresh.generate(16, mode="duo_direct", graph=False)
    want_dense, _ = Exp32Decoder.from_prefill(model, input_ids, 64, sink=4, window=8,
                                              backend="torch")[0].generate(16, mode="dense_direct", graph=False)

    dec, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8, backend="torch")
    start = (n, n, int(dec.token), int(input_ids[0, -2]), int(input_ids[0, -1]))
    dec.generate(16, mode="duo_direct", graph=False)          # first arm dirties the slots past n
    dec.set_head_dense(other)
    dec.start(*start)
    got, _ = dec.generate(16, mode="duo_direct", graph=False)
    assert got == want
    dec.set_head_dense(None)
    dec.start(*start)
    got_dense, _ = dec.generate(16, mode="dense_direct", graph=False)
    assert got_dense == want_dense


def test_chain_round_all_drafts_accepted_cpu():
    """A round where every draft is accepted (a == gamma) must work: zero lm_head -> target and drafter both
    always pick token 0, so each chain round accepts all gamma drafts."""
    model, drafter, head_dense, input_ids = _tiny_setup("cpu")
    with torch.no_grad():
        model.lm_head.weight.zero_()
    for mode in [("duo_chain", 4), ("lossless_chain", 3), "duo_tree16"]:
        dec, _ = Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                           drafter=drafter, backend="torch")
        toks, info = dec.generate(12, mode=mode, graph=False)
        assert toks == [0] * 12, (mode, toks)
        if mode != "duo_tree16":    # tree children come from topk over all-zero logits: tie order is platform-specific
            assert max(info["accepted"]) == mode[1], (mode, info["accepted"])


def test_conf_out_matches_softmax_and_chain_rows_cpu():
    """conf_out[i] is the top-1 probability of the row that emitted out[i]; chain verify rows give the same values
    as one-token steps (the confidence switch then decides identically on chain and direct arms)."""
    model, drafter, head_dense, input_ids = _tiny_setup("cpu")
    mk = lambda: Exp32Decoder.from_prefill(model, input_ids, 64, head_dense=head_dense, sink=4, window=8,
                                           drafter=drafter, backend="torch")[0]
    d1 = mk()
    s0 = int(d1.step_i)
    toks, _ = d1.generate(12, mode="duo_direct", graph=False)
    c1 = d1.conf_out[s0:s0 + len(toks)].clone()
    assert ((c1 > 0) & (c1 <= 1)).all()
    d2 = mk()
    toks2, _ = d2.generate(12, mode=("duo_chain", 4), graph=False)
    assert toks2 == toks
    torch.testing.assert_close(d2.conf_out[s0:s0 + len(toks)], c1, rtol=1e-5, atol=1e-6)


def test_conf_switch_all_or_nothing_equals_dense_or_duo_cpu():
    """ConfChat (trigger-free switch): tau ~ 1 re-decodes every token dense -> exactly dense_direct's text; tau ~ 0
    never switches -> exactly duo_direct's text. Both for the direct and the chain base mode."""
    import pytest
    pytest.importorskip("omegaconf")
    from experiments.exp_32_trained_sparse.facts_multi import ConfChat
    model, drafter, head_dense, _ = _tiny_setup("cpu")
    torch.manual_seed(1)                     # weights / prompt for which the streaming heads change the text
    for name, p in model.named_parameters():
        if p.dim() == 2:
            torch.nn.init.normal_(p, std=0.05 if "embed" in name else 0.3)
    input_ids = torch.randint(3, 120, (1, 200), dtype=torch.long)
    mk = lambda: Exp32Decoder.from_prefill(model, input_ids, 96, head_dense=torch.zeros_like(head_dense), sink=2,
                                           window=4, drafter=drafter, backend="torch")[0]
    ref = {}
    for mode in ("dense_direct", "duo_direct"):
        d = mk()
        first = int(d.token)
        ref[mode] = [first] + d.generate(19, mode=mode, graph=False)[0]
    assert ref["dense_direct"] != ref["duo_direct"]          # the mask matters on this model
    for base in ("duo_direct", ("duo_chain", 3)):
        for tau, want in ((0.999999, "dense_direct"), (1e-9, "duo_direct")):
            d = mk()
            chat = ConfChat(d, None, set(), mode=base, tau=tau, k=1)
            got = chat.answer(int(d.token), 20, chunk=6)
            assert got == ref[want], (base, tau)
            assert (chat.events == 19) if want == "dense_direct" else (chat.events == 0)
