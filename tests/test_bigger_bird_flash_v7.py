"""bigger_bird/kernels/bigger_bird_flash_v7.py == v6 bit for bit (CUDA only), and RDAttention with kernel_impl="v7" == "v6"."""
import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("Triton kernels need CUDA", allow_module_level=True)

from bigger_bird.kernels.bigger_bird_flash_v6 import bigger_bird_flash_v6  # noqa: E402
from bigger_bird.kernels.bigger_bird_flash_v7 import bigger_bird_flash_v7  # noqa: E402
from bigger_bird.attention import attention as rd  # noqa: E402
from tests.test_exact_memory_savers import tiny  # noqa: E402

H, HK, D = 8, 2, 64


def routes(n, front, window, r, empty=0):
    g = torch.Generator(device="cuda").manual_seed(3)
    far = max(n - window - front, 1)
    idx = torch.stack([torch.randperm(far, device="cuda", generator=g)[:min(r, far)] + front
                       for _ in range(H)]).sort(-1).values.to(torch.int32)
    if empty:
        idx[::2, :empty] = -1
    return idx[:, None, :]


@pytest.mark.parametrize("n,t,window,r,empty,bm,bn", [
    (3001, None, 512, 128, 0, 64, 64), (3001, None, 512, 128, 20, 64, 64), (3001, 700, 512, 100, 0, 64, 64),
    (2000, None, 50, 77, 0, 64, 64), (2000, None, 256, 300, 0, 128, 64), (2048, None, 256, 64, 0, 32, 32)])
def test_v7_equals_v6(n, t, window, r, empty, bm, bn):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn((t or n), H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    idx = routes(n, 16, window, r, empty)
    kw = dict(front=16, window=window, num_heads=H, kv_groups=H // HK, scale=D ** -0.5, block_m=bm, block_n=bn)
    a, b = bigger_bird_flash_v6(q, k, v, idx, **kw), bigger_bird_flash_v7(q, k, v, idx, **kw)
    if empty:
        # -1 slots sit first in v6's slot order but are sorted to the end by v7, so routed tiles group the keys
        # differently: same softmax, different summation order (BF16 rounding). RDAttention routes have no -1.
        torch.testing.assert_close(a, b, atol=2e-3, rtol=0)
    else:
        assert torch.equal(a, b)


def test_rd_attention_v7_equals_v6():
    """Whole model, sparse arm with exact tail and eviction: same logits, tokens and kept keys."""
    ids = torch.randint(0, 512, (1, 400), generator=torch.Generator().manual_seed(4)).cuda()
    runs = []
    for impl in ("v6", "v7"):
        model = tiny()
        rd.install(model, "vs", sink=4, window=64, vertical=32, n_route=8, exact_tail=16, block_m=16, block_n=16,
                   kv_evict=True, evict_pool=4, evict_keep=48, kernel_impl=impl)
        with torch.inference_mode():
            logits = model(ids).logits
            gen = model.generate(ids, max_new_tokens=8, do_sample=False, use_cache=True)
        runs.append((logits, gen, [layer.self_attn.kept for layer in model.model.layers]))
    (l0, g0, k0), (l1, g1, k1) = runs
    assert torch.equal(l0, l1) and torch.equal(g0, g1) and all(torch.equal(a, b) for a, b in zip(k0, k1))
