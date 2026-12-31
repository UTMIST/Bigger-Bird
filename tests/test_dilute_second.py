"""Stage P (bigger_bird.attention.dilute_second) on a tiny Qwen2, CPU FP32: lean dense = HF, and each arm dilutes exactly its rows."""
import math

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bigger_bird.attention import dilute_second as ds
from bigger_bird.attention.lean_prefill import diluted_attention, lean_prefill


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8,
                      num_key_value_heads=2, max_position_embeddings=4096, use_sliding_window=False)
    return ds.ready(Qwen2ForCausalLM(cfg).float().eval())


def test_lean_dense_matches_hf_qwen2():
    m = tiny()
    ids = torch.randint(0, 256, (1, 300))
    want = m(input_ids=ids).logits[0, -5:]
    got = lean_prefill(m, ids, dense=True, last=5, chunk=77)[1]
    assert torch.allclose(got, want, atol=1e-4)


def brute(q, k, v, scale, dil, on):
    n, g = q.shape[2], q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    i, j = torch.arange(n)[:, None], torch.arange(n)[None]
    far = (i - j > dil["window"]) & ~dil["protect"][None] & on[:, None]
    s = q @ k.transpose(-1, -2) * scale + far.float() * math.log(dil["factor"])
    return s.masked_fill(j > i, -math.inf).softmax(-1) @ v


def test_arms_dilute_their_rows(monkeypatch):
    monkeypatch.setattr(ds, "SINK", 4)
    monkeypatch.setattr(ds, "WINDOW", 32)
    monkeypatch.setattr(ds, "TAIL", 20)
    n, length = 200, 206
    needles = [{"tokens": list(range(a, a + 6))} for a in (10, 70, 120, 160)]
    in_needle = torch.zeros(length, dtype=torch.bool)
    for x in needles:
        in_needle[x["tokens"]] = True
    ctx = torch.arange(length) < n - 20
    want = {"ctx": ctx, "q": ~ctx, "needle": in_needle, "filler": ctx & ~in_needle}
    q, k, v = torch.randn(1, 4, length, 16), torch.randn(1, 2, length, 16), torch.randn(1, 2, length, 16)
    outs = {}
    for arm, on in want.items():
        dil = ds.dilution(arm, n, length, needles, 8)
        outs[arm] = diluted_attention(q, k, v, 0.25, dil)
        assert torch.allclose(outs[arm], brute(q, k, v, 0.25, dil, on), atol=1e-5), arm
    assert not torch.allclose(outs["ctx"], outs["filler"], atol=1e-3)
    assert ds.dilution("base", n, length, needles, 8) is None
