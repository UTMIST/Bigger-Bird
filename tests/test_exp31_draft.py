"""Exp 31 step 3 (cheaper draft): INT4 multi-row draft linears (w4_rows.py), fused draft-attention glue
(ws_attend_fused), and end-to-end losslessness of FastSpecDecoder with INT4 / fused drafts."""
import math

import pytest
import torch

from experiments.exp_26_int4_draft.quant import rtn_quantize, unpack
from experiments.exp_31_fast_spec.w4_rows import quantize_fp8

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_quantize_fp8_matches_rtn_of_dequant_cpu():
    torch.manual_seed(0)
    w = torch.randn(96, 256) * 0.05
    w8 = w.to(torch.float8_e4m3fn)
    s = torch.rand(96) + 0.5
    q = quantize_fp8(w8.view(torch.uint8), s, chunk=40)
    ref = rtn_quantize(w8.float() * s[:, None])
    assert torch.equal(q.codes, ref.codes) and torch.equal(q.scale, ref.scale) and torch.equal(q.zero, ref.zero)
    assert unpack(q.codes).max() <= 15


@cuda
@pytest.mark.parametrize("n,k", [(384, 1024), (1024, 2048)])
@pytest.mark.parametrize("mat", [False, True])
def test_w4_linear_modes_and_row_invariance(n, k, mat):
    from experiments.exp_31_fast_spec.w4_rows import W4Mat, w4_gate_up_silu, w4_linear, w4_reference
    torch.manual_seed(1)
    dev = "cuda"
    w = rtn_quantize(torch.randn(n, k, device=dev) * 0.03)
    w2 = rtn_quantize(torch.randn(n, k, device=dev) * 0.03)
    if mat:
        w, w2 = W4Mat(w), W4Mat(w2)
    x = torch.randn(16, k, device=dev, dtype=torch.bfloat16)
    res = torch.randn(16, n, device=dev, dtype=torch.bfloat16)
    for t in (1, 4, 16):
        y = w4_linear(x[:t], w)
        ref = w4_reference(x[:t], w)
        assert (y.float() - ref.float()).abs().max().item() < 2e-2 * ref.float().abs().max().item() + 1e-2
        yr = w4_linear(x[:t], w, res=res[:t])
        rref = res[:t].float() + y.float()
        assert (yr.float() - rref).abs().max().item() < 1e-2 * rref.abs().max().item() + 1e-2
        gu = w4_gate_up_silu(x[:t], w, w2)
        g, u = w4_reference(x[:t], w).float(), w4_reference(x[:t], w2).float()
        gref = torch.nn.functional.silu(g) * u        # kernel rounds g, u and the product to BF16 (~1% rel)
        assert (gu.float() - gref).abs().max().item() < 2e-2 * gref.abs().max().item() + 1e-2
    # rows are independent of T (fixed TP = 16 tile)
    y16, y1 = w4_linear(x, w), w4_linear(x[:1], w)
    assert torch.equal(y16[:1], y1)


@cuda
def test_ws_attend_fused_matches_unfused():
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    from experiments.exp_31_fast_spec.verify_kernel import combine_residual_tail, ws_attend, ws_attend_fused
    dev = "cuda"
    L0, hk, h, d = 3000, 4, 16, 128
    quant = TurboQuantizer(d, 4, dev, seed=0)
    g = torch.Generator(device="cpu").manual_seed(3)
    kc, kn = quant.encode(torch.randn(hk, L0 + 32, d, generator=g, dtype=torch.bfloat16).to(dev))
    vc, vn = quant.encode(torch.randn(hk, L0 + 32, d, generator=g, dtype=torch.bfloat16).to(dev))
    rot = quant.rot.float().contiguous().to(dev)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    ws = torch.tensor([[2, 5, 9, 11], [1, 4, 7, 10], [3, 6, 8, 12], [2, 3, 4, 5]], dtype=torch.int32, device=dev)
    lt = torch.randn(h, device=dev) + 3.0
    vt = torch.randn(h, d, device=dev)
    def rel(a, b):                                   # per (row, head) error relative to that output's scale
        a, b = a.float(), b.float()
        return ((a - b).abs().amax(-1) / b.abs().amax(-1).clamp_min(1e-6)).max().item()

    for scale in (1.0 / math.sqrt(d), 0.6):          # 0.6: peaky softmax, a wrong key / row / mask shows up
        for t in (1, 4, 6):
            q = torch.randn(t, h, d, device=dev, dtype=torch.bfloat16)
            o, lse = ws_attend(q, kc, kn, vc, vn, ws, quant.c_list, rot, scale=scale, length=length, return_lse=True)
            ref = combine_residual_tail(o, lse, lt, vt)
            got = ws_attend_fused(q, kc, kn, vc, vn, ws, quant.c_list, rot, scale=scale, length=length,
                                  lse_tail=lt, v_tail=vt)
            assert got.dtype == q.dtype
            assert rel(got, ref) < 2e-2, (scale, t, rel(got, ref))
            got0 = ws_attend_fused(q, kc, kn, vc, vn, ws, quant.c_list, rot, scale=scale, length=length)
            assert rel(got0, o) < 2e-2, (scale, t, rel(got0, o))


@cuda
@pytest.mark.parametrize("blk", [128, 32])
def test_ws_tail_refresh_fused_matches_unfused(blk):
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    from experiments.exp_31_fast_spec.verify_kernel import compute_residual_tail, ws_attend, ws_tail_refresh_fused
    dev = "cuda"
    L0, hk, h, d = 5000, 4, 16, 128
    quant = TurboQuantizer(d, 4, dev, seed=0)
    g = torch.Generator(device="cpu").manual_seed(5)
    kc, kn = quant.encode(torch.randn(hk, L0 + 32, d, generator=g, dtype=torch.bfloat16).to(dev))
    vc, vn = quant.encode(torch.randn(hk, L0 + 32, d, generator=g, dtype=torch.bfloat16).to(dev))
    rot = quant.rot.float().contiguous().to(dev)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    nb = (L0 // blk) - 4
    ws = torch.stack([torch.randperm(nb, generator=g)[:8].sort().values + 2 for _ in range(hk)]).int().to(dev)
    q = torch.randn(1, h, d, device=dev, dtype=torch.bfloat16)
    o_full = torch.randn(h, d, device=dev, dtype=torch.bfloat16) * 0.1
    for shift in (2.0, 0.5, 0.0):               # tail large, moderate, and empty (ws holds all the mass)
        o_ws, lse_ws = ws_attend(q, kc, kn, vc, vn, ws, quant.c_list, rot, scale=0.6, length=length,
                                 blk_size=blk, return_lse=True)
        lse_full = lse_ws[0].float() + shift
        lt_ref, vt_ref = compute_residual_tail(o_full, lse_full, o_ws[0], lse_ws[0])
        lt = torch.empty(h, device=dev)
        vt = torch.empty(h, d, device=dev)
        ws_tail_refresh_fused(q, kc, kn, vc, vn, ws, quant.c_list, rot, scale=0.6, length=length, out_full=o_full,
                              lse_full=lse_full, lse_tail=lt, v_tail=vt, blk_size=blk, splits=4)
        ok = lt_ref > -1e19
        assert torch.equal(ok, lt > -1e19), shift
        assert bool(ok.any()) == (shift > 0)
        if shift > 0:
            assert (lt[ok] - lt_ref[ok]).abs().max().item() < 1e-3
            err = (vt - vt_ref).abs().amax(-1) / vt_ref.abs().amax(-1).clamp_min(1e-3)
            assert err.max().item() < 2e-2, (shift, err.max().item())
        else:
            assert vt.abs().max().item() == 0.0


@cuda
@pytest.mark.parametrize("draft_int4", [None, "mlp", "all"])
def test_fast_spec_lossless_with_cheap_drafts(draft_int4):
    """Spec == the decoder's own plain step with INT4 / fused-glue drafts (draft changes only acceptance)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from bigger_bird.runtime.fp8 import install_fp8
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=1024, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    ids = torch.randint(0, 256, (1, 1500), dtype=torch.long, device="cuda")
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=64, gammas=(4, 11), k_ws=2, sink=128, window=128,
                                          rb=64, backend="triton", read_kernel="cuda", tile_mode="v8",
                                          draft_int4=draft_int4, fused_draft_glue=True)
    first = int(dec.token)
    ref, _ = dec.generate(40, gamma=0, graph=True)
    for g in (4, 11):
        dec.rewind_to(0, first, reset_lookup=True)
        toks, info = dec.generate(40, gamma=g, graph=True)
        assert toks == ref, f"draft_int4={draft_int4} gamma={g} mismatch"
    dec.rewind_to(0, first, reset_lookup=True)
    toks, _ = dec.generate(40, gamma=11, n_dfwd=3, hier_k=4, graph=True)
    assert toks == ref, f"draft_int4={draft_int4} hier mismatch"
