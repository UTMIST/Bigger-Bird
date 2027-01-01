"""Exp 23 wired into exp 22's TreeDecoder: tree speculation over a TurboKV 4-bit cache (tiny random Llama, CUDA).

The tree verifier attends over the prefix codes plus the *quantized* tree block, so greedy tree decoding must equal
greedy one-token decoding over the same turbo cache (T = 1 decoder: tree=[], pld=0), and the codes appended for the
accepted tokens must equal the one-token decoder's (rejected nodes never reach the cache)."""
import pytest
import torch

from tests.test_rd_attention_gqa import DEV, tiny_llama

pytestmark = pytest.mark.skipif(DEV != "cuda", reason="Triton kernels need CUDA")
N = 600


def turbo_filled(model, **kw):
    """TreeDecoder over a turbo cache holding N encoded random k/v per layer, next input token 7."""
    from experiments.exp_22_decode_speed.tree_decode import TreeDecoder
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    cfg = model.config
    d = cfg.hidden_size // cfg.num_attention_heads
    tq = TurboQuantizer(d, 4, DEV)
    dec = TreeDecoder(model, N + 256, turbo=tq, **kw)
    g = torch.Generator(device=DEV).manual_seed(3)
    with torch.inference_mode():
        for i in range(len(dec.layers)):
            for which in (0, 1):
                x = torch.randn(dec.hk, N, d, device=DEV, generator=g)
                c, nrm = tq.encode(x)
                dec.codes[i, which, :, :N] = c
                dec.norms[i, which, :, :N] = nrm
        dec.length.fill_(N)
        dec.position.fill_(N)
        dec.step_i.zero_()
        dec.set_history(torch.randint(0, cfg.vocab_size, (50,), generator=g, device=DEV))
        dec.feed(7)
    return dec


def test_quant_tree_matches_turbo_quantizer():
    from experiments.exp_23_turbo_tree.kernel import quant_tree
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    hk, t, d = 8, 24, 128
    tq = TurboQuantizer(d, 4, DEV)
    k = torch.randn(hk, t, d, device=DEV, dtype=torch.bfloat16) * 3
    v = torch.randn(hk, t, d, device=DEV, dtype=torch.bfloat16)
    codes = torch.empty(2, hk, t, d // 2, dtype=torch.uint8, device=DEV)
    norms = torch.empty(2, hk, t, dtype=torch.float16, device=DEV)
    yr = torch.empty(2, hk, t, d, dtype=torch.float32, device=DEV)
    quant_tree(k, v, tq.rot.contiguous(), tq.edges.float().contiguous(), tq.c.float().contiguous(), codes, norms, yr)
    for j, x in enumerate((k, v)):
        c_ref, n_ref = tq.encode(x)
        # FP32 rotation sums in another order: a value within an ulp of a bucket edge may land next door
        assert (codes[j] != c_ref).float().mean() < 1e-3
        torch.testing.assert_close(norms[j], n_ref, atol=0, rtol=1e-3)
        lo, hi = (codes[j] & 15).long(), (codes[j] >> 4).long()
        want = torch.cat([tq.c[lo], tq.c[hi]], -1) * (norms[j].float()[..., None] / d ** 0.5)
        torch.testing.assert_close(yr[j], want, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(yr[j] @ tq.rot.T, tq.decode(codes[j], norms[j], torch.float32), atol=1e-5,
                                   rtol=1e-5)


@pytest.mark.parametrize("graph", [True, False])
def test_turbo_tree_equals_turbo_one_token(graph):
    from experiments.exp_22_decode_speed.tree_decode import default_template
    model = tiny_llama()
    one = turbo_filled(model, tree=[], pld=0)
    assert one.T == 1
    tree = turbo_filled(model, tree=default_template(7), pld=4)
    with torch.inference_mode():
        want, steps1 = one.generate(40, block=4, graph=graph)
        got, steps = tree.generate(40, block=2, graph=graph)
    assert steps1 == 40 and steps < 40, (steps1, steps)        # the tree emitted > 1 token per step somewhere
    assert got == want, (got, want)
    n = int(one.length)
    assert int(tree.length) == n == N + 40
    assert_same_cache(tree, one, n)


def assert_same_cache(a, b, n):
    """Accepted tree nodes were appended in order and rejected ones never reached [0, n). Layer 0's k/v depend only on
    the token and position: bit-identical. Deeper layers see attention outputs that differ by BF16 rounding (a node's
    quantized ancestors are read from the FP32 tree block during verification, from the codes afterwards), which can
    move a value across a bucket edge: a few codes per position may differ (a wrong token would change ~90%)."""
    assert torch.equal(a.codes[0, :, :, :n], b.codes[0, :, :, :n])
    assert torch.equal(a.norms[0, :, :, :n], b.norms[0, :, :, :n])
    diff = (a.codes[:, :, :, :n] != b.codes[:, :, :, :n]).float().mean((0, 1, 2, 4))      # per position
    assert diff.max() < 0.05, diff.max()
    torch.testing.assert_close(a.norms[:, :, :, :n], b.norms[:, :, :, :n], atol=0, rtol=1e-2)


def test_turbo_tree_graph_replay_matches_eager():
    from experiments.exp_22_decode_speed.tree_decode import default_template
    model = tiny_llama()
    a = turbo_filled(model, tree=default_template(7), pld=4)
    b = turbo_filled(model, tree=default_template(7), pld=4)
    with torch.inference_mode():
        a.capture()
        a.run(12, graph=True)
        b.run(12, graph=False)
    n = int(a.length)
    assert n == int(b.length) >= N + 12
    assert a.generated() == b.generated()
    assert torch.equal(a.codes[:, :, :, :n], b.codes[:, :, :, :n])        # same kernels, same order: bit-identical
    assert torch.equal(a.norms[:, :, :, :n], b.norms[:, :, :, :n])


def hf_turbo_greedy(model, ids, steps):
    """Reference: eager HF over a bigger_bird.attention.turbo_kv.TurboKVCache with fused=False (exact prefill, then every new
    token is quantized and attention runs over the dequantized cache: quantize-then-attend)."""
    from bigger_bird.attention.turbo_kv import TurboKVCache
    n = ids.shape[1]
    with torch.inference_mode():
        cache = TurboKVCache(model, n + steps + 8, 4, fused=False)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        tok = int(out.logits[0, -1].argmax())
        toks = [tok]
        for i in range(steps - 1):
            o = model(input_ids=torch.tensor([[tok]], device=DEV), position_ids=torch.tensor([[n + i]], device=DEV),
                      past_key_values=cache, use_cache=True)
            tok = int(o.logits[0, -1].argmax())
            toks.append(tok)
    return toks


@pytest.mark.parametrize("tree_kw", [dict(tree=[], pld=0), dict(pld=4)])
def test_turbo_tree_generate_matches_hf_turbo_cache(tree_kw):
    """HF prefill into a TurboKVCache + (tree) decode over the codes = eager HF greedy decode over the same cache.
    (bigger_bird.attention.graph_decode's stock StaticDecoder turbo path does NOT match this reference on the tiny model as of
    this change: it diverges at the first decode token; see the exp 23 notes.)"""
    from experiments.exp_22_decode_speed.tree_decode import default_template, turbo_tree_generate
    model = tiny_llama()
    torch.manual_seed(5)
    ids = torch.randint(0, 512, (1, 300), device=DEV)
    want = hf_turbo_greedy(model, ids, 24)
    kw = dict(tree_kw)
    if "tree" not in kw:
        kw["tree"] = default_template(7)
    got, steps = turbo_tree_generate(model, ids, 24, **kw)
    assert got[:24] == want, (got[:24], want)
