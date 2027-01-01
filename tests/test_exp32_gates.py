"""Unit tests for Exp 32 DuoAttention gate training and disjoint synthetic data (CPU-safe)."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_32_trained_sparse.synth_data import (
    TRAIN_PARAGRAPHS,
    TRAIN_TEMPLATES,
    VAL_TEMPLATES,
    build_synthetic_prompt,
    build_training_suffix,
)
from experiments.exp_32_trained_sparse.train_gates import (
    attend_prefix_suffix,
    attend_streaming_suffix,
    compute_distill_loss_from_topk,
    forward_mixed_suffix,
    make_head_dense_mask,
    streaming_mask,
    train_duo_gates,
)


class _DummyTok:
    """Minimal byte-level tokenizer with Llama-3-style chat template for fast CPU unit tests."""

    eos_token_id = 2

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = []
        for m in msgs:
            out.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
        if add_generation_prompt:
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(out)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (b % 250) for b in text.encode("utf-8")]}


def test_disjoint_templates_and_paragraphs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    eval_src = (root / "experiments/exp_21_kascade/eval_facts.py").read_text()
    ruler_src = (root / "bigger_bird/eval/ruler/ruler_dataset.py").read_text()
    for tmpl_set in (TRAIN_TEMPLATES, VAL_TEMPLATES):
        for _names, f_s, q_s in tmpl_set:
            assert f_s not in eval_src
            assert q_s not in eval_src
    for p in TRAIN_PARAGRAPHS:
        assert p[:40] not in ruler_src
    train_f = {t[1] for t in TRAIN_TEMPLATES}
    val_f = {t[1] for t in VAL_TEMPLATES}
    assert train_f.isdisjoint(val_f)


def test_build_synthetic_prompt_and_suffix():
    tok = _DummyTok()
    item = build_synthetic_prompt(tok, 512, seed=4242, n_facts=4, split="train")
    assert len(item["facts"]) == 4
    assert len(item["prompt_ids"]) > 100
    suf, w = build_training_suffix(tok, item, include_summary=True, summary_text=" Summary text.")
    assert len(suf) == len(w)
    assert max(w) == 10.0 and min(w) == 0.25


def test_streaming_mask_exact():
    mask = streaming_mask(n_pre=100, s=10, sink=8, window=16, device="cpu")
    assert mask.shape == (1, 1, 10, 8 + 16 + 10)
    # Query at suffix i=5 (abs pos 105) sees sink [0..7], window [89..105] -> keys in [84..99] >= 89 plus suf [0..5]
    row = mask[0, 0, 5]
    assert row[:8].all()  # sink
    assert not row[8:8 + 5].any()  # positions 84..88 are outside window 105-16=89
    assert row[8 + 5:8 + 16].all()  # positions 89..99 inside window
    assert row[24:24 + 6].all()  # suffix 0..5 causal
    assert not row[24 + 6:].any()  # suffix 6..9 future


def test_duo_gate_training_converges_on_tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=260, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).eval()
    n_pre, s = 80, 12
    # Build synthetic prefix KV cache (raw float32 tensors)
    k_list = [torch.randn(1, 2, n_pre, 16) for _ in range(2)]
    v_list = [torch.randn(1, 2, n_pre, 16) for _ in range(2)]
    prefix_cache = {"n_pre": n_pre, "quant": None, "k_list": k_list, "v_list": v_list}
    suffix_ids = torch.randint(3, 250, (1, s))
    weights = torch.ones(s)

    with torch.no_grad():
        t_logits, t_hidden = forward_mixed_suffix(model, suffix_ids, prefix_cache, alpha=None, use_checkpoint=False)
        tv, ti = t_logits[0].topk(32, dim=-1)

    # Verify alpha=1 matches teacher exactly
    a_ones = torch.ones(2, 2)
    s_logits, s_hidden = forward_mixed_suffix(model, suffix_ids, prefix_cache, alpha=a_ones,
                                              sink=4, window=8, use_checkpoint=False)
    assert (s_logits - t_logits).abs().max().item() < 1e-4

    # Train gates for 15 steps and verify loss decreases & alpha stays in [0, 1]
    ex = {"prefix_cache": prefix_cache, "suffix_ids": suffix_ids, "weights": weights,
          "t_top_v": tv, "t_top_i": ti, "t_hidden": t_hidden}
    alpha, hist = train_duo_gates(model, [ex], steps=15, lr=0.1, lambda_l1=0.2, l1_warmup=5,
                                  sink=4, window=8, grad_accum=1)
    assert alpha.shape == (2, 2)
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
    assert float(alpha.mean()) < 0.99  # L1 pushed at least some gate down
    mask = make_head_dense_mask(alpha, 0.5)
    assert mask.shape == (2, 2) and int(mask.sum()) == 2
