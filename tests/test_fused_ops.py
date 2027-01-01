"""Fused Triton kernels (bigger_bird/kernels/fused_ops.py, bigger_bird/runtime/fused.py) against HF's PyTorch ops, and the W8A8 FP8 path
of bigger_bird/runtime/fp8.py. CUDA only."""
import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb

from bigger_bird.kernels.fused_ops import quant_rows_fp8, rmsnorm, rope_, silu_mul_

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
BF16 = torch.bfloat16


def _ulps(a, b):
    """Max distance in BF16 ulps (same-sign values; the int16 bit patterns are ordered)."""
    return (a.view(torch.int16).int() - b.view(torch.int16).int()).abs().max().item()


def _acts(*shape, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(*shape, device="cuda") * 2
    x[..., ::97] *= 40                                          # a few massive-activation channels, as in Llama
    return x.to(BF16)


@pytest.mark.parametrize("rows,n", [(4096, 4096), (37, 4096), (5, 1000)])
def test_rmsnorm_matches_hf(rows, n):
    norm = LlamaRMSNorm(n, eps=1e-5).cuda().to(BF16)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(n, device="cuda") * 2)
    x = _acts(1, rows, n)
    ref, y = norm(x), rmsnorm(x, norm.weight, norm.variance_epsilon)
    diff = (ref != y)
    # Only RMSNorm's sum order differs from torch: at most one BF16 ulp, in rare elements.
    assert diff.float().mean().item() < 1e-3
    if diff.any():
        assert _ulps(ref[diff], y[diff]) <= 1


@pytest.mark.parametrize("heads,t", [(32, 1000), (8, 1000), (32, 1)])
def test_rope_matches_hf(heads, t):
    cfg = LlamaConfig(hidden_size=heads * 128, num_attention_heads=heads, max_position_embeddings=131072,
                      rope_theta=500000.0,
                      rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
    rot = LlamaRotaryEmbedding(cfg).cuda()
    x = _acts(1, t, heads, 128).transpose(1, 2)                 # [1, H, t, d] view of [1, t, H, d]: RDAttention's layout
    pos = torch.arange(100000, 100000 + t, device="cuda")[None]
    cos, sin = rot(x, pos)
    ref, _ = apply_rotary_pos_emb(x, x, cos, sin)
    y = rope_(x.transpose(1, 2).clone().transpose(1, 2), cos, sin)     # same strided layout, own buffer
    assert torch.equal(ref, y)


def test_silu_mul_matches_hf():
    g, u = _acts(3, 1000, 1433, seed=1), _acts(3, 1000, 1433, seed=2)
    ref = torch.nn.functional.silu(g) * u
    assert torch.equal(silu_mul_(g.clone(), u), ref)


@pytest.mark.parametrize("m,k", [(1000, 4096), (77, 14336), (3, 100)])
def test_quant_rows_fp8(m, k):
    x = _acts(m, k, seed=3)
    q, s = quant_rows_fp8(x)
    assert q.dtype == torch.float8_e4m3fn and s.shape == (m, 1)
    torch.testing.assert_close(s[:, 0], x.float().abs().amax(1) / 448, rtol=1e-6, atol=0)
    back = q.float() * s
    rel = (back - x.float()).norm(dim=1) / x.float().norm(dim=1)
    assert rel.max() < 0.05                                     # E4M3: ~2-3% per element at worst


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
                    reason="FP8 GEMMs need Hopper")
@pytest.mark.parametrize("fast", [False, True])
def test_w8a8_linear(fast):
    from bigger_bird.runtime.fp8 import FP8Linear, quantize_rows
    torch.manual_seed(0)
    lin = torch.nn.Linear(4096, 1024, bias=False).cuda().to(BF16)
    f = FP8Linear(lin)
    f.prefill, f.fast_accum = "w8a8", fast
    x = _acts(1, 3000, 4096, seed=4)
    y, ref = f(x), lin(x).float()
    assert y.shape == ref.shape and y.dtype == BF16
    assert ((y.float() - ref).norm() / ref.norm()) < 0.06
    # Same quantized operands in FP32: the FP8 GEMM itself adds only accumulation / output rounding.
    xq, sx = quant_rows_fp8(x[0])
    exact = (xq.float() * sx) @ (f.weight_fp8.float() * f.weight_scale[:, None]).T
    assert ((y[0].float() - exact).norm() / exact.norm()) < (2e-2 if fast else 5e-3)


def _tiny():
    torch.manual_seed(1)
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    cfg._attn_implementation = "sdpa"
    return LlamaForCausalLM(cfg).to(device="cuda", dtype=BF16).eval()


@torch.inference_mode()
@pytest.mark.parametrize("chunk", [0, 256])
def test_install_fused_matches_unfused(chunk):
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fused import _rope_ref, install_fused
    from bigger_bird.runtime.mlp_chunk import install_chunked_mlp
    ids = torch.randint(0, 512, (1, 700), device="cuda")
    attn = dict(sink=4, window=64, vertical=32, exact_tail=16)

    def logits(fused):
        model = _tiny()
        rd.install(model, "vs", **attn)
        if fused:
            install_fused(model)
        if chunk:
            install_chunked_mlp(model, chunk)
        out = model(input_ids=ids, past_key_values=DynamicCache(config=model.config), use_cache=True).logits
        return out.float()

    try:
        ref, y = logits(False), logits(True)
    finally:
        rd.rope_inplace = _rope_ref
    # A random 2-layer model has near-tied logits, so rare 1-ulp RMSNorm differences can flip an argmax; the real
    # check is the token match on the 8B model at ~127K (experiments/prefill/fused_fp8_trillium.sbatch).
    assert (y - ref).abs().max().item() < 0.1 * ref.abs().max().item()
    assert (y.argmax(-1) == ref.argmax(-1)).float().mean().item() > 0.95


def test_install_order_is_enforced():
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fused import _rope_ref, install_fused
    from bigger_bird.runtime.mlp_chunk import install_chunked_mlp
    model = _tiny()
    install_chunked_mlp(model, 128)
    try:
        with pytest.raises(RuntimeError):
            install_fused(model)
    finally:
        rd.rope_inplace = _rope_ref
