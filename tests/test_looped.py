"""Stage E training-free looping (bigger_bird.attention.lean_prefill loop + experiments.prefill.looped_decode), CPU FP32 on a tiny Llama.

* K = 1 reproduces the unlooped lean prefill exactly (dense and sparse + eviction).
* The looped lean prefill equals a plain reference built from the HF decoder layers (damped Euler steps over the block,
  optional beta mix), dense and sparse, with the block input on the GPU or offloaded to the host; sparse re-routes on
  every pass in both.
* Looped decode from the per-pass caches equals a looped prefill over prompt + decoded tokens (dense).
"""
import sys
import types

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

# graph_decode imports Triton kernels at module load; stub them (decode attention gets a torch reference below).
for name in ("bigger_bird.kernels.bigger_bird_decode", "bigger_bird.kernels.bigger_bird_route", "bigger_bird.kernels.turbo_decode"):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            setattr(stub, name.split(".")[-1], None)
            sys.modules[name] = stub

from bigger_bird.attention import attention as rd                      # noqa: E402
from bigger_bird.attention import graph_decode as gd                   # noqa: E402
from bigger_bird.attention.lean_prefill import lean_prefill            # noqa: E402
from experiments.prefill.looped_decode import LoopDecoder            # noqa: E402

KW = dict(sink=8, window=96, vertical=24, n_route=16, exact_tail=24, block_m=16, block_n=16)
N = 400
LOOP_LAYERS = (2, 3)


def ref_decode(q, K, V, idx, front=0, window=0, scale=1.0, n=None):
    """Exact one-token attention over the first n cached keys (q [H, d], K/V [Hk, cap, d])."""
    m = int(n)
    g = q.shape[0] // K.shape[0]
    k, v = K[:, :m].repeat_interleave(g, 0), V[:, :m].repeat_interleave(g, 0)
    p = (torch.einsum("hd,hnd->hn", q.float(), k.float()) * scale).softmax(-1)
    return torch.einsum("hn,hnd->hd", p, v.float()).to(q.dtype)


@pytest.fixture(autouse=True)
def cpu_decode(monkeypatch):
    monkeypatch.setattr(gd, "bigger_bird_decode", ref_decode)


def model6(**kw):
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=6,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).float().eval()
    rd.install(m, "vs", **KW, **kw)
    return m


def prompt(n=N, seed=3):
    torch.manual_seed(seed)
    return torch.randint(0, 512, (1, n))


@torch.inference_mode()
def ref_looped_logits(model, ids, loop):
    """Plain looped forward through the HF decoder layers (RDAttention without a cache)."""
    a, b, K, beta = loop
    m = model.model
    h = m.embed_tokens(ids)
    pos = torch.arange(ids.shape[1])[None]
    pe = m.rotary_emb(h, pos)

    def run(x, lo, hi):
        for layer in m.layers[lo:hi]:
            out = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos)
            x = out[0] if isinstance(out, tuple) else out
        return x

    h = run(h, 0, a)
    x, y0 = h, None
    for rep in range(K):
        y = run(x, a, b + 1)
        if rep == 0:
            y0 = y
        x = x + (y - x) / K
    h = beta * y0 + (1 - beta) * x
    h = run(h, b + 1, len(m.layers))
    return model.lm_head(m.norm(h))[0, -1].float()


@pytest.mark.parametrize("dense", [True, False])
def test_one_pass_loop_is_identity(dense):
    model = model6(kv_evict=True, evict_pool=4, evict_keep=32)
    ids = prompt()
    c0, ref, _ = lean_prefill(model, ids, chunk=128, dense=dense, keep_dense=dense)
    kept = None if dense else [l.self_attn.kept.clone() for l in model.model.layers]
    c1, got, _ = lean_prefill(model, ids, chunk=128, dense=dense, keep_dense=dense, loop=(*LOOP_LAYERS, 1, 0.0))
    assert torch.equal(ref, got)
    assert len(c1.layers) == len(c0.layers) == 6
    for x, y in zip(c0.layers, c1.layers):
        assert torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
    if not dense:
        assert all(torch.equal(k, l.self_attn.kept) for k, l in zip(kept, model.model.layers))


@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("K,beta,offload", [(2, 0.0, False), (3, 0.0, False), (2, 0.5, False), (2, 0.0, True),
                                            (3, 0.0, True)])
def test_looped_prefill_matches_reference(dense, K, beta, offload):
    model = model6(kv_evict=True, evict_pool=4, evict_keep=32)
    ids = prompt()
    loop = (*LOOP_LAYERS, K, beta)
    cache, got, _ = lean_prefill(model, ids, chunk=128, dense=dense, keep_dense=dense, loop=loop, loop_offload=offload)
    for layer in model.model.layers:                       # the reference runs without eviction
        layer.self_attn.kv_evict = False
        layer.self_attn.dense = dense                      # exact attention in the HF forward for the dense arm
    want = ref_looped_logits(model, ids, loop)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())
    _, plain, _ = lean_prefill(model, ids, chunk=128, dense=True)
    assert (got - plain).abs().max() > 1e-2, "looping must change the output"
    assert len(cache.layers) == 6 + (K - 1) * 2
    # every extra pass wrote its own K/V (different from pass 0's)
    for j in range(2):
        assert not torch.equal(cache.layers[LOOP_LAYERS[0] + j].keys, cache.layers[6 + j].keys)


@pytest.mark.parametrize("K", [2, 3])
def test_looped_decode_matches_forced_prefill(K):
    model = model6()
    ids = prompt(200)
    loop = (*LOOP_LAYERS, K, 0.0)
    cache, logits, _ = lean_prefill(model, ids, chunk=64, dense=True, keep_dense=True, loop=loop)
    dec = LoopDecoder(model, cache.layers[0].keys.shape[-2] + 16, loop)
    dec.k = [x.float() for x in dec.k]                     # FP32 buffers for an exact CPU comparison
    dec.v = [x.float() for x in dec.v]
    toks, dec_lp = [int(logits.argmax())], []
    dec.load(cache, ids.shape[1], toks[0])
    for _ in range(5):
        dec.run(1, graph=False)
        dec_lp.append(dec.last_logits.float())
        toks.append(int(dec.token))
    full = torch.cat([ids, torch.tensor([toks[:-1]])], 1)
    _, lg, _ = lean_prefill(model, full, chunk=64, dense=True, loop=loop, last=len(toks))
    for r, d in zip(lg[1:], dec_lp):
        assert torch.allclose(r, d, atol=1e-4, rtol=1e-4), float((r - d).abs().max())


def test_unlooped_decoder_is_static_decoder():
    model = model6()
    ids = prompt(150)
    cache, logits, _ = lean_prefill(model, ids, chunk=64, dense=True, keep_dense=True)
    outs = []
    for cls in (gd.StaticDecoder, lambda m, c: LoopDecoder(m, c, None)):
        dec = cls(model, 170)
        dec.k = [x.float() for x in dec.k]
        dec.v = [x.float() for x in dec.v]
        dec.load(cache, ids.shape[1], int(logits.argmax()))
        dec.run(4, graph=False)
        outs.append(dec.generated())
    assert outs[0] == outs[1]
