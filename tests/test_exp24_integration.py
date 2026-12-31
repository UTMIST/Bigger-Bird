"""Exp 24 landmark sparse decode wired into the TurboKV cache (bigger_bird/attention/turbo_kv.py, bigger_bird/kernels/turbo_decode.py).

CPU tests check the PyTorch reference (`landmark_decode_ref`) and the TurboLayer wiring; CUDA tests check the Triton
kernels against it, CUDA-graph replay, and the graph decoder used by eval_facts.py --landmark."""
import math

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from experiments.exp_24_landmark_sparse.landmark import attend_tail, build_summaries, select, value_means
from bigger_bird.attention.turbo_kv import (LANDMARK, TurboKVCache, TurboQuantizer, fp8_bits, fp8_values, landmark_config,
                               landmark_decode_ref, landmark_summarize_ref, register_attention, rotated)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def make_cache(n, hk=2, d=64, cap=None, seed=0, device="cpu", uniform=True, bits=4, spikes=True):
    """Quantized keys / values with uneven norms and a few strongly attended chunks."""
    g = torch.Generator().manual_seed(seed)
    quant = TurboQuantizer(d, bits, device, uniform=uniform)
    k = torch.randn(hk, n, d, generator=g) * (0.5 + torch.rand(hk, n, 1, generator=g) * 2)
    v = torch.randn(hk, n, d, generator=g)
    if spikes:                                     # a few "needles" the query will align with
        for j in torch.randint(0, n, (6,), generator=g).tolist():
            k[:, j] += 4 * torch.ones(d) / math.sqrt(d) * 3
    cap = cap or n
    (kc, kn), (vc, vn) = quant.encode(k.to(device)), quant.encode(v.to(device))
    pad = lambda x: torch.cat([x, torch.zeros(hk, cap - n, *x.shape[2:], dtype=x.dtype, device=device)], 1)
    kc, kn, vc, vn = map(pad, (kc, kn, vc, vn))
    return quant, kc, kn, vc, vn


def summaries(quant, kc, kn, vc, vn, n, C):
    nc = -(-kc.shape[1] // C)
    mk = torch.zeros(kc.shape[0], nc, quant.d, dtype=torch.uint8, device=kc.device)
    mv = torch.zeros_like(mk)
    landmark_summarize_ref(quant, kc, kn, vc, vn, mk, mv, C, 0, n)
    return mk, mv


def query(h, d, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(h, d, generator=g) * 2
    q += 4 * torch.ones(d) / math.sqrt(d) * 3      # aligned with the spikes
    return q.to(device)


def dense(q, quant, kc, kn, vc, vn, n, scale):
    hk = kc.shape[0]
    kd, vd = quant.decode(kc[:, :n], kn[:, :n], torch.float32), quant.decode(vc[:, :n], vn[:, :n], torch.float32)
    return torch.nn.functional.scaled_dot_product_attention(q.float()[None, :, None], kd[None], vd[None], scale=scale,
                                                            enable_gqa=True)[0, :, 0]


def test_config_defaults_and_checks():
    assert landmark_config({}) == LANDMARK
    assert landmark_config({"budget": 4096})["budget"] == 4096
    for bad in ({"variant": "bound"}, {"rescore": 4}, {"store": "fp16"}, {"C": 24}, {"window": 16}, {"foo": 1}):
        with pytest.raises(ValueError):
            landmark_config(bad)


def test_fp8_bits_round_trip():
    x = torch.tensor([0.0, 1.0, -2.5, 448.0, 1000.0, -1000.0, 0.001, -0.017])
    v = fp8_values(fp8_bits(x))
    assert v[4] == 448 and v[5] == -448 and torch.isfinite(v).all()
    torch.testing.assert_close(v[:4], x[:4])


@pytest.mark.parametrize("n", [1, 31, 32, 100, 257])
def test_incremental_summaries_match_full_build(n):
    quant, kc, kn, vc, vn = make_cache(n, cap=300)
    mk, mv = summaries(quant, kc, kn, vc, vn, n, 32)
    mk2, mv2 = torch.zeros_like(mk), torch.zeros_like(mv)
    landmark_summarize_ref(quant, kc, kn, vc, vn, mk2, mv2, 32, 0, n // 2)      # prefill
    for t in range(n // 2, n):                                                   # one decode token at a time
        landmark_summarize_ref(quant, kc, kn, vc, vn, mk2, mv2, 32, t, t + 1)
    assert torch.equal(mk, mk2) and torch.equal(mv, mv2)
    yk = rotated(quant, kc[:, :n], kn[:, :n])
    torch.testing.assert_close(fp8_values(mk[:, :-(-n // 32)]), build_summaries(yk, 32, store="fp8").mean)


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("n,window", [(1000, 64), (2048, 256), (100, 64), (40, 32)])
def test_reference_equals_dense_when_budget_covers_everything(n, window, tail):
    quant, kc, kn, vc, vn = make_cache(n)
    mk, mv = summaries(quant, kc, kn, vc, vn, n, 32)
    q = query(8, 64)
    cfg = {"C": 32, "budget": n + 64, "sink": 64, "window": window, "tail": tail}
    out = landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, 0.125, n, cfg)
    torch.testing.assert_close(out, dense(q, quant, kc, kn, vc, vn, n, 0.125), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("budget,tail", [(128, True), (256, True), (128, False), (512, True)])
def test_reference_matches_exp24_select_and_tail(budget, tail):
    """Chunk-aligned sink / window: the integrated reference makes exp 24's selection (mean-fp8, lse, rescore 1)."""
    n, C, sink, window = 2048, 32, 64, 256
    quant, kc, kn, vc, vn = make_cache(n, seed=3)
    mk, mv = summaries(quant, kc, kn, vc, vn, n, C)
    q = query(8, 64, seed=4)
    scale = 0.125
    out, starts = landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, scale, n,
                                      {"C": C, "budget": budget, "sink": sink, "window": window, "tail": tail},
                                      return_selection=True)
    qr = (q @ quant.rot).view(2, 4, 64)
    yk, yv = rotated(quant, kc, kn), rotated(quant, vc, vn)
    summ = build_summaries(yk, C, store="fp8")
    keep = select(qr, yk, n, summ, variant="mean", budget=budget, sink=sink, window=window, scale=scale)
    mine = torch.zeros_like(keep)
    mine[:, :sink] = True
    mine[:, n - window:] = True
    for h in range(2):
        for s in starts[h].tolist():
            mine[h, s:s + C] = True
    assert torch.equal(keep, mine)
    if tail:
        ref = attend_tail(qr, yk, yv, keep, summ, value_means(yv, C, "fp8"), scale=scale)
    else:
        logits = scale * torch.einsum("hgd,hnd->hgn", qr, yk)
        p = torch.softmax(logits.masked_fill(~keep[:, None], -float("inf")), -1)
        ref = torch.einsum("hgn,hnd->hgd", p, yv)
    torch.testing.assert_close(out, (ref.reshape(8, 64) @ quant.rot.T), atol=1e-4, rtol=1e-4)


def test_reference_sparse_is_close_to_dense_and_tail_helps():
    """Keys and values with chunk-level structure (as in real caches, where chunk means are informative)."""
    n, hk, d = 4096, 2, 64
    g = torch.Generator().manual_seed(5)
    quant = TurboQuantizer(d, 4, "cpu")
    kc_ = torch.randn(hk, n // 32, 1, d, generator=g) * 1.5
    vc_ = torch.randn(hk, n // 32, 1, d, generator=g)
    k = (kc_ + 0.5 * torch.randn(hk, n // 32, 32, d, generator=g)).view(hk, n, d)
    v = (vc_ + 0.5 * torch.randn(hk, n // 32, 32, d, generator=g)).view(hk, n, d)
    (kc, kn), (vc, vn) = quant.encode(k), quant.encode(v)
    mk, mv = summaries(quant, kc, kn, vc, vn, n, 32)
    q = query(8, 64, seed=6)
    ref = dense(q, quant, kc, kn, vc, vn, n, 0.125)
    err = {}
    for tail in (True, False):
        out = landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, 0.125, n,
                                  {"C": 32, "budget": 512, "sink": 64, "window": 256, "tail": tail})
        err[tail] = ((out - ref).norm(dim=-1) / ref.norm(dim=-1)).mean().item()
    assert err[True] < err[False] and err[True] < 0.3, err


def tiny_llama(device, layers=2, seed=1):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=512, hidden_size=512, intermediate_size=1024, num_hidden_layers=layers,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=8192)
    cfg._attn_implementation = "sdpa"
    model = LlamaForCausalLM(cfg).to(device, torch.float32 if device == "cpu" else torch.bfloat16).eval()
    model.config._attn_implementation = register_attention()
    return model


@torch.inference_mode()
def greedy(model, cache, ids, steps, forced=None):
    """Decode `steps` tokens (greedy, or feeding `forced` tokens) -> (logits [steps, vocab], tokens fed)."""
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    if hasattr(cache, "after_prefill"):
        cache.after_prefill()
    logits, fed, tok = [], [], out.logits[0, -1].argmax().view(1, 1)
    for i in range(steps):
        if forced is not None:
            tok = forced[i].view(1, 1)
        fed.append(tok[0, 0])
        o = model(input_ids=tok, past_key_values=cache, use_cache=True)
        logits.append(o.logits[0, -1].float())
        tok = o.logits[0, -1].argmax().view(1, 1)
    return torch.stack(logits), torch.stack(fed)


def run_e2e(device, fused=True, stage=False):
    model = tiny_llama(device)
    ids = torch.randint(0, 512, (1, 700), device=device, generator=torch.Generator(device).manual_seed(2))
    steps = 40
    kw = dict(fused=fused, stage_on_cpu=stage)
    base, toks = greedy(model, TurboKVCache(model, 800, **kw), ids, steps)
    full_cfg = {"C": 32, "budget": 2048, "sink": 64, "window": 64}
    cache = TurboKVCache(model, 800, landmark=full_cfg, **kw)
    full, _ = greedy(model, cache, ids, steps, toks)                  # same input tokens (teacher-forced)
    sparse, _ = greedy(model, TurboKVCache(model, 800, landmark={**full_cfg, "budget": 128}, **kw), ids, steps, toks)
    # summaries appended during decode equal a rebuild from the final codes
    layer = cache.layers[0]
    mk, mv = summaries(layer.q, layer.kc, layer.kn, layer.vc, layer.vn, layer.n, 32)
    nc = -(-layer.n // 32)
    return base, full, sparse, (mk[:, :nc] != layer.mk[:, :nc]).float().mean().item()


def test_tiny_llama_end_to_end_cpu():
    base, full, sparse, diff = run_e2e("cpu")
    torch.testing.assert_close(full, base, atol=1e-3, rtol=1e-3)        # budget covers everything: dense
    assert torch.isfinite(sparse).all()
    cos = torch.nn.functional.cosine_similarity(sparse, base, dim=-1)
    assert cos.min() > 0.9, cos
    assert diff == 0


# ---------------------------------------------------------------- CUDA ----------------------------------------------

@cuda
def test_fp8_encoder_kernel_matches_torch():
    from bigger_bird.kernels.turbo_decode import fp8_encode
    x = torch.cat([torch.randn(200000, device="cuda") * s for s in (1e-3, 0.03, 1, 30, 300)])
    edges = torch.arange(256, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).float()
    edges = edges[torch.isfinite(edges)]
    mids = (edges[:-1] + edges[1:]) / 2                                   # ties (round half to even)
    x = torch.cat([x, edges, mids, -mids, torch.tensor([447.9, 449.0, 1e6, -1e6, 2 ** -10, 2 ** -6], device="cuda")])
    assert torch.equal(fp8_encode(x), fp8_bits(x))


def cuda_case(n, cap, uniform=True, bits=4, hk=8, d=128, C=32, seed=0):
    quant, kc, kn, vc, vn = make_cache(n, hk=hk, d=d, cap=cap, seed=seed, device="cuda", uniform=uniform, bits=bits)
    nc = -(-cap // C)
    mk = torch.zeros(hk, nc, d, dtype=torch.uint8, device="cuda")
    mv = torch.zeros_like(mk)
    return quant, kc, kn, vc, vn, mk, mv


@cuda
@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("n", [1, 77, 4096, 10001])
def test_summarize_kernel_matches_reference(n, uniform):
    from bigger_bird.kernels.turbo_decode import landmark_summarize
    quant, kc, kn, vc, vn, mk, mv = cuda_case(n, n + 64, uniform)
    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, 32, lo=0, hi=n)
    rk, rv = summaries(quant, kc, kn, vc, vn, n, 32)
    nc = -(-n // 32)
    for a, b in ((mk, rk), (mv, rv)):          # summation order may move a value across an fp8 rounding boundary
        va, vb = fp8_values(a[:, :nc]), fp8_values(b[:, :nc])
        assert (a[:, :nc] != b[:, :nc]).float().mean() < 1e-3
        torch.testing.assert_close(va, vb, atol=1e-3, rtol=0.07)
    # graph-style refresh of the chunk holding token n - 1
    mk2 = mk.clone()
    mk[:, (n - 1) // 32] = 0
    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, 32, n=torch.tensor([n], device="cuda"))
    assert torch.equal(mk, mk2)


@cuda
@pytest.mark.parametrize("variant", ["dot", "fma"])
@pytest.mark.parametrize("uniform,bits", [(True, 4), (False, 4), (False, 3)])
@pytest.mark.parametrize("n,budget,window,tail,device_n", [
    (20000, 1024, 512, True, False), (20000, 1024, 512, False, True), (9000, 4096, 256, True, True),
    (3000, 8192, 4096, True, False), (5000, 256, 1024, True, True)])
def test_triton_matches_reference(n, budget, window, tail, device_n, uniform, bits, variant):
    from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode_landmark
    cap = n + 300
    quant, kc, kn, vc, vn, mk, mv = cuda_case(n, cap, uniform, bits, seed=n)
    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, 32, lo=0, hi=n)
    q = query(32, 128, seed=n + 1, device="cuda").bfloat16()
    cfg = {"C": 32, "budget": budget, "sink": 64, "window": window, "tail": tail}
    kw = dict(scale=128 ** -0.5, C=32, budget=budget, sink=64, window=window, tail=tail, variant=variant,
              return_selection=True)
    if device_n:
        out, starts = turbo_decode_landmark(q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot,
                                            n=torch.tensor([n], device="cuda"), **kw)
    else:
        nc = -(-n // 32)
        out, starts = turbo_decode_landmark(q, kc[:, :n], kn[:, :n], vc[:, :n], vn[:, :n], mk[:, :nc], mv[:, :nc],
                                            quant.c_list, quant.rot, **kw)
    ref, rstarts = landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, 128 ** -0.5, n, cfg, return_selection=True)
    got = [set(s.tolist()) - {-1} for s in starts]
    want = [set(s.tolist()) for s in rstarts]
    wanted = sum(len(b) for b in want)
    overlap = sum(len(a & b) for a, b in zip(got, want)) / wanted if wanted else float(not any(got))
    assert overlap > 0.97, overlap                       # near-ties at the cut may flip (fp16 vs fp32 scores)
    same = landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, 128 ** -0.5, n, cfg, starts=starts)
    # same chunks: same output. "dot" rounds q and the probabilities to bf16 (as turbo_decode's "dot" variant)
    tol = 2e-2 if variant == "fma" else 8e-2
    torch.testing.assert_close(out.float(), same.float(), atol=tol, rtol=tol)
    # yardstick: the dense kernel's own rounding error, same variant, same cache
    from bigger_bird.kernels.turbo_decode import turbo_decode
    dk = turbo_decode(q, kc[:, :n], kn[:, :n], vc[:, :n], vn[:, :n], quant.c_list, quant.rot, scale=128 ** -0.5,
                      variant=variant)
    dense_err = (dk.float() - dense(q, quant, kc, kn, vc, vn, n, 128 ** -0.5)).abs().mean()
    assert (out.float() - same.float()).abs().mean() < max(2e-3, 2 * dense_err)
    if overlap == 1:
        torch.testing.assert_close(out.float(), ref.float(), atol=tol, rtol=tol)


@cuda
@pytest.mark.parametrize("tail", [True, False])
def test_triton_equals_dense_when_budget_covers_everything(tail):
    from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode, turbo_decode_landmark
    n = 6000
    quant, kc, kn, vc, vn, mk, mv = cuda_case(n, n)
    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, 32, lo=0, hi=n)
    q = query(32, 128, device="cuda").bfloat16()
    out = turbo_decode_landmark(q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=128 ** -0.5, C=32,
                                budget=8192, sink=64, window=256, tail=tail)
    ref = turbo_decode(q, kc, kn, vc, vn, quant.c_list, quant.rot, scale=128 ** -0.5, variant="dot")
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out.float(), dense(q, quant, kc, kn, vc, vn, n, 128 ** -0.5), atol=2e-2, rtol=2e-2)


@cuda
def test_cuda_graph_replay_with_growing_n():
    from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode_landmark
    n0, cap = 5000, 5600
    quant, kc, kn, vc, vn, mk, mv = cuda_case(n0 + 400, cap)
    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, 32, lo=0, hi=n0)
    q = query(32, 128, device="cuda").bfloat16()
    n = torch.tensor([n0], device="cuda")
    kw = dict(scale=128 ** -0.5, C=32, budget=1024, sink=64, window=512, n=n)

    def step():
        n.add_(1)
        landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, 32, n=n)
        return turbo_decode_landmark(q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, **kw)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step(), step()
    torch.cuda.current_stream().wait_stream(s)
    n.fill_(n0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    n.fill_(n0)
    for i in range(1, 80):
        graph.replay()
        ref = landmark_decode_ref(q, kc, kn, vc, vn, mk, mv, quant, 128 ** -0.5, n0 + i,
                                  {"C": 32, "budget": 1024, "sink": 64, "window": 512})
        torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=3e-2)
    full, _ = summaries(quant, kc, kn, vc, vn, n0 + 79, 32)
    assert (mk[:, :-(-(n0 + 79) // 32)] != full[:, :-(-(n0 + 79) // 32)]).float().mean() < 1e-3


@cuda
@pytest.mark.parametrize("stage", [False, True])
def test_tiny_llama_end_to_end_cuda(stage):
    base, full, sparse, diff = run_e2e("cuda", stage=stage)
    torch.testing.assert_close(full, base, atol=0.1, rtol=0.05)           # BF16 model: same logits up to rounding
    assert (full.argmax(-1) == base.argmax(-1)).float().mean() > 0.9
    cos = torch.nn.functional.cosine_similarity(sparse, base, dim=-1)
    assert cos.min() > 0.9, cos
    assert diff < 1e-3                       # kernel summation order: rare one-step fp8 rounding differences


@cuda
def test_graph_decoder_matches_dense_turbo_when_budget_covers_everything():
    """eval_facts.py --landmark path: LandmarkDecoder (CUDA graph) vs graph_decode's dense TurboKV decoder."""
    from experiments.exp_24_landmark_sparse.graph import landmark_prefill
    from bigger_bird.attention import graph_decode
    model = tiny_llama("cuda", layers=2)
    model.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 512, (1, 900), device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    dec, out, _ = graph_decode.graph_prefill(model, ids, 64, turbo_bits=4)
    want, _ = dec.generate(48)
    graph_decode._DECODERS.clear()
    lm = {"C": 32, "budget": 4096, "sink": 64, "window": 64}
    dec2, out2, _ = landmark_prefill(model, ids, 64, lm)
    got, _ = dec2.generate(48)
    assert got[:24] == want[:24]
    dec3, _, _ = landmark_prefill(model, ids, 64, {**lm, "budget": 128})
    sparse, _ = dec3.generate(48)
    assert len(sparse) == 48
