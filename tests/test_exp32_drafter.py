"""Unit tests for Exp 32 CompactEagleDrafter: exact train-vs-infer equivalence, local KV, FP8 pack, training."""
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_32_trained_sparse.drafter import (
    CompactEagleDrafter,
    build_frspec_shortlist,
    load_drafter_from_packed,
    quantize_drafter_fp8,
)
from experiments.exp_32_trained_sparse.train_drafter import train_drafter


def test_drafter_train_unroll_matches_step_infer():
    """Verify exact equivalence between parallel K-step training unroll and sequential step_infer."""
    torch.manual_seed(0)
    H, D_d, n_q, n_kv, hd, mlp = 64, 32, 4, 2, 8, 64
    drafter = CompactEagleDrafter(hidden_size=H, d_draft=D_d, n_q=n_q, n_kv=n_kv, head_dim=hd, mlp_dim=mlp,
                                  tap_layers=(0, 1), max_local_pos=64).eval()
    S = 10
    h_taps = [torch.randn(1, S, H), torch.randn(1, S, H)]
    tok_embs = torch.randn(1, S, H)

    with torch.no_grad():
        outs_par = drafter.forward_train_unroll(h_taps, tok_embs, k_steps=3)

    # Sequential step_infer up to position t = 5, then 3 autoregressive draft steps (k=0, 1, 2)
    t_test = 5
    W = 64
    k_cache = torch.zeros(n_kv, W, hd)
    v_cache = torch.zeros(n_kv, W, hd)
    states_0 = drafter.project_target_features([h[:, :-1] for h in h_taps])[0]  # [S-1, D_d]

    # Populate verified prefix KV for positions 0..t_test (step k=0)
    last_state = None
    out_k0 = None
    for j in range(t_test + 1):
        pos = torch.tensor([j], dtype=torch.long)
        last_state, out_k0 = drafter.step_infer(states_0[j:j + 1], tok_embs[0, j + 1:j + 2], k_cache, v_cache, pos, j)
    assert (out_k0[0] - outs_par[0][0, t_test]).abs().max().item() < 1e-4

    # Step k=1 starting from t_test
    pos1 = torch.tensor([t_test + 1], dtype=torch.long)
    s1, out_k1 = drafter.step_infer(last_state, tok_embs[0, t_test + 2:t_test + 3], k_cache, v_cache, pos1, t_test + 1)
    assert (out_k1[0] - outs_par[1][0, t_test]).abs().max().item() < 1e-4

    # Step k=2 starting from t_test
    pos2 = torch.tensor([t_test + 2], dtype=torch.long)
    _, out_k2 = drafter.step_infer(s1, tok_embs[0, t_test + 3:t_test + 4], k_cache, v_cache, pos2, t_test + 2)
    assert (out_k2[0] - outs_par[2][0, t_test]).abs().max().item() < 1e-4


def test_drafter_fp8_roundtrip_and_param_budget():
    """Verify full-scale Nemotron CompactEagleDrafter fits under 50 MB in FP8 and round-trips accurately."""
    drafter = CompactEagleDrafter(hidden_size=4096, d_draft=1024, n_q=8, n_kv=2, head_dim=128, mlp_dim=4096)
    n_params = sum(p.numel() for p in drafter.parameters())
    assert 30e6 < n_params < 45e6, f"expected ~38.3M params, got {n_params}"

    # Small roundtrip check (fast on CPU)
    small = CompactEagleDrafter(hidden_size=128, d_draft=64, n_q=4, n_kv=2, head_dim=16, mlp_dim=128, tap_layers=(0, 1))
    packed = quantize_drafter_fp8(small)
    loaded = load_drafter_from_packed(packed, device="cpu", dtype=torch.float32)
    h = [torch.randn(1, 6, 128), torch.randn(1, 6, 128)]
    e = torch.randn(1, 6, 128)
    with torch.no_grad():
        o1 = small.forward_train_unroll(h, e, k_steps=2)[0]
        o2 = loaded.forward_train_unroll(h, e, k_steps=2)[0]
    cos = F.cosine_similarity(o1.flatten(), o2.flatten(), dim=0).item()
    assert cos > 0.99


def test_drafter_training_loop_reduces_kl():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg).eval()
    recs = []
    for i in range(6):
        ids = torch.randint(1, 120, (24,), dtype=torch.int32)
        with torch.no_grad():
            out = model(input_ids=ids.long()[None], output_hidden_states=True)
            h_stack = torch.stack([out.hidden_states[1][0], out.hidden_states[2][0], out.hidden_states[3][0]], dim=0)
            tv, ti = out.logits[0].topk(16, dim=-1)
        recs.append({"kind": "fact", "ids": ids, "h_taps": h_stack, "t_top_v": tv.half(), "t_top_i": ti.int(),
                     "gen_offset": 4})

    drafter, hist = train_drafter(
        model, recs[:4], recs[4:], d_draft=32, n_q=4, n_kv=2, head_dim=8, mlp_dim=64,
        tap_layers=(0, 1, 2), k_steps=3, epochs=4, batch_size=2, lr=3e-3, seq_len=24)
    assert hist[-1]["train_kl"] < hist[0]["train_kl"]
    assert hist[-1]["chain_tpv"]["3"] >= 1.0
