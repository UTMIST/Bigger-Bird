"""bigger_bird.runtime.batch_forward and lean_prefill.head_mass against the single-prompt dense prefill / brute force (CPU FP32)."""
import sys
import types

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

for name in ("bigger_bird.kernels.bigger_bird_decode", "bigger_bird.kernels.bigger_bird_route", "bigger_bird.kernels.turbo_decode"):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            setattr(stub, name.split(".")[-1], None)
            sys.modules[name] = stub

from bigger_bird.attention import attention as rd                                                              # noqa: E402
from bigger_bird.runtime.batch_forward import answer_logp, batches, last_logits                              # noqa: E402
from bigger_bird.attention.lean_prefill import head_mass, lean_prefill                                         # noqa: E402


def model6():
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=6,
                                     num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096))
    return rd.install(m.float().eval(), "vs", sink=8, window=96, vertical=24, n_route=16, exact_tail=24, block_m=16,
                      block_n=16, kv_evict=True, evict_pool=4, evict_keep=32)


def seqs():
    torch.manual_seed(5)
    return [torch.randint(0, 512, (n,)).tolist() for n in (40, 7, 23, 40, 64, 3)]


def test_last_logits_match_single_prompts():
    model, toks = model6(), [3, 400]
    got = last_logits(model, seqs(), toks, max_tokens=100)
    for s, row in zip(seqs(), got):
        _, want, _ = lean_prefill(model, torch.tensor([s]), chunk=16, dense=True)
        assert torch.allclose(row[:2], want[toks], atol=1e-4) and int(row[2]) == int(want.argmax())


def test_answer_logp_matches_single_prompts():
    model = model6()
    ss = [s for s in seqs() if len(s) > 5]
    got = answer_logp(model, ss, 4, max_tokens=100)
    for s, x in zip(ss, got):
        _, lg, _ = lean_prefill(model, torch.tensor([s[:-1]]), chunk=16, dense=True, last=4)
        want = lg.log_softmax(-1).gather(1, torch.tensor(s[-4:])[:, None]).sum()
        assert torch.allclose(x, want, atol=1e-4)


def test_batches_cover_everything_within_the_limit():
    lens = [5, 100, 30, 30, 30, 7, 250]
    b = batches(lens, 100)
    assert sorted(i for x in b for i in x) == list(range(7))
    assert all(max(lens[i] for i in x) * len(x) <= 100 or len(x) == 1 for x in b)
    assert batches([], 100) == []


@pytest.mark.parametrize("n", [800, 777])
def test_head_mass(n):
    torch.manual_seed(1)
    H, Hk, d = 8, 2, 16
    q, k = torch.randn(1, H, n, d), torch.randn(1, Hk, n, d)
    groups = [[n - 5, n - 4, n - 1], list(range(n - 60, n - 20))]
    got = head_mass(q, k, 0.3, groups, block=32, head=256, tail=256)
    kk = k.repeat_interleave(H // Hk, 1)[0]
    nb = -(-(n - 512) // 32)
    assert got.shape == (H, 2, nb)
    for gi, rows in enumerate(groups):
        s = torch.einsum("hqd,hkd->hqk", q[0, :, rows], kk) * 0.3
        s = s.masked_fill(torch.arange(n)[None, None] > torch.tensor(rows)[None, :, None], -float("inf"))
        p = s.softmax(-1).mean(1)
        for b in range(nb):
            a, c = 256 + 32 * b, min(256 + 32 * (b + 1), n - 256)
            assert torch.allclose(got[:, gi, b], p[:, a:c].amax(-1), atol=1e-6)


def test_head_mass_agrees_with_query_mass():
    """Max over heads of the last-r group = the block maxima of `query_mass`, recorded in the same prefill."""
    model = model6()
    n, r = 800, 16
    torch.manual_seed(2)
    ids = torch.randint(0, 512, (1, n))
    zoom = {"r": r, "groups": [list(range(n - r, n)), list(range(n - 100, n - 60))]}
    c0, ref, _ = lean_prefill(model, ids, chunk=128, dense=True)
    _, got, _ = lean_prefill(model, ids, chunk=128, dense=True, zoom=zoom)
    assert torch.equal(ref, got) and len(zoom["heads"]) == 6
    for layer, h in enumerate(zoom["heads"]):
        assert h.dtype == torch.float16 and h.shape == (8, 2, 9)
        want = zoom["scores"][layer][256:-256].view(9, 32).amax(-1)
        assert torch.allclose(h[:, 0].float().exp().amax(0), want, rtol=0.02, atol=1e-4)
