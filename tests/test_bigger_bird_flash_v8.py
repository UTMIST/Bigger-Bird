"""bigger_bird/kernels/bigger_bird_flash_v8.py (FA3 window band + Triton sink/routed keys, merged) == v7 to BF16 rounding.

CUDA + Hopper + FA3 only (flash_attn_interface or the cached kernels-hub build, see bigger_bird/kernels/bigger_bird_flash_v8.py).
"""
import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("Triton kernels need CUDA", allow_module_level=True)

from bigger_bird.kernels.bigger_bird_flash_ref import bigger_bird_flash_ref  # noqa: E402
from bigger_bird.kernels.bigger_bird_flash_v7 import bigger_bird_flash_v7  # noqa: E402
from bigger_bird.kernels.bigger_bird_flash_v8 import bigger_bird_flash_v8, fa3_available  # noqa: E402
from bigger_bird.attention import attention as rd  # noqa: E402

if not fa3_available():
    pytest.skip("FA3 not available (needs Hopper and flash_attn_interface or the kernels hub)", allow_module_level=True)

H, HK, D = 8, 2, 64


def routes(n, front, window, r, empty=0, into_sink=0):
    g = torch.Generator(device="cuda").manual_seed(3)
    far = max(n - window - front, 1)
    idx = torch.stack([torch.randperm(far, device="cuda", generator=g)[:min(r, far)] + front
                       for _ in range(H)]).sort(-1).values.to(torch.int32)
    if empty:
        idx[::2, :empty] = -1
    if into_sink:                                    # routed keys inside the sink: must not be counted twice
        idx[:, :into_sink] = torch.arange(into_sink, device="cuda", dtype=torch.int32)
    return idx[:, None, :]


@pytest.mark.parametrize("n,t,window,r,empty,into_sink,bm", [
    (3001, None, 512, 128, 0, 0, 64), (3001, None, 512, 128, 20, 0, 64), (3001, 700, 512, 100, 0, 0, 64),
    (2000, None, 50, 77, 0, 0, 64), (2000, None, 256, 300, 0, 0, 128), (2048, None, 256, 64, 0, 5, 32),
    (3001, None, 5000, 64, 0, 0, 64), (3001, 256, 3001, 1, 0, 0, 64)])
def test_v8_matches_v7(n, t, window, r, empty, into_sink, bm):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn((t or n), H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    idx = routes(n, 16, window, r, empty, into_sink)
    kw = dict(front=16, window=window, num_heads=H, kv_groups=H // HK, scale=D ** -0.5, block_m=bm, block_n=64)
    a, b = bigger_bird_flash_v7(q, k, v, idx, **kw), bigger_bird_flash_v8(q, k, v, idx, **kw)
    exact = bigger_bird_flash_ref(q.float(), k.float(), v.float(), idx, token_mask=None, **kw)
    err7, err8 = (a.float() - exact).abs().max(), (b.float() - exact).abs().max()
    # v8 rounds FA3's band output to BF16 before the merge: at most one extra BF16 rounding of the result.
    assert err8 <= 2 * err7 + 4e-3, (err7, err8)
    torch.testing.assert_close(a.float(), b.float(), atol=1e-2, rtol=0)


def test_v8_out_in_q():
    n = 3001
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(n, H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    idx = routes(n, 16, 512, 128)
    kw = dict(front=16, window=512, num_heads=H, kv_groups=H // HK, scale=D ** -0.5)
    want = bigger_bird_flash_v8(q, k, v, idx, **kw)
    got = bigger_bird_flash_v8(q, k, v, idx, out=q, **kw)
    assert got.data_ptr() == q.data_ptr() and torch.equal(got, want)


def test_rd_attention_v8_matches_v7():
    """Whole model (head_dim 64, FA3-supported), exact tail and eviction: close logits; layer 0 keeps the same keys
    (its eviction scores read the same Q / K; later layers' inputs differ by BF16 rounding)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=512, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=8192)
    ids = torch.randint(0, 512, (1, 600), generator=torch.Generator().manual_seed(4)).cuda()
    runs = []
    for impl in ("v7", "v8"):
        torch.manual_seed(0)
        model = LlamaForCausalLM(cfg).cuda().to(torch.bfloat16).eval()
        rd.install(model, "vs", sink=4, window=128, vertical=32, n_route=8, exact_tail=16, block_m=64, block_n=64,
                   kv_evict=True, evict_pool=4, evict_keep=96, kernel_impl=impl)
        with torch.inference_mode():
            logits = model(ids).logits.float()
        runs.append((logits, [layer.self_attn.kept for layer in model.model.layers]))
    (l7, k7), (l8, k8) = runs
    torch.testing.assert_close(l8, l7, atol=5e-2, rtol=0)
    assert torch.equal(k7[0], k8[0])


@pytest.mark.parametrize("t", [None, 1500])
def test_v8_query_chunks(t):
    """FA3 over query chunks (key slice per chunk) == one call, to BF16 rounding (key tiles start elsewhere)."""
    n = 3001
    g = torch.Generator(device="cuda").manual_seed(2)
    q = torch.randn((t or n), H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    idx = routes(n, 16, 512, 128)
    kw = dict(front=16, window=512, num_heads=H, kv_groups=H // HK, scale=D ** -0.5)
    whole = bigger_bird_flash_v8(q, k, v, idx, **kw)
    parts = bigger_bird_flash_v8(q, k, v, idx, chunk=256, **kw)
    torch.testing.assert_close(parts.float(), whole.float(), atol=8e-3, rtol=0)
