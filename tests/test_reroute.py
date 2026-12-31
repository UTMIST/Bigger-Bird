"""Stage E.3 routing loop and fact-route oracle (bigger_bird.attention.attention route_bridge / route_force / route_track,
experiments.prefill.scale_1m drop_tail), CPU FP32 on a tiny Llama.

* Routes with a reply appended (`route_bridge` = m) are the equal split of the prompt-query and reply-query rankings,
  against a brute-force softmax reference; m = 0 is the original router.
* Forced (oracle) positions are routed on top of the budget, outside the sink and window, without duplicates.
* The answer read at the last prompt position depends on the appended reply only through the routes: it equals a
  prompt-only prefill given the same routes (and the same exact-tail rows).
* drop_tail removes exactly the reply's keys from the evicted cache, and decoding continues from the prompt.
"""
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

from bigger_bird.attention import attention as rd                      # noqa: E402
from bigger_bird.attention import graph_decode as gd                   # noqa: E402
from bigger_bird.attention.lean_prefill import lean_prefill            # noqa: E402
from experiments.prefill.scale_1m import drop_tail                   # noqa: E402

KW = dict(sink=8, window=96, vertical=24, n_route=16, exact_tail=24, block_m=16, block_n=16,
          kv_evict=True, evict_pool=4, evict_keep=32)
N, M = 400, 5


def ref_decode(q, K, V, idx, front=0, window=0, scale=1.0, n=None):
    m = int(n)
    g = q.shape[0] // K.shape[0]
    k, v = K[:, :m].repeat_interleave(g, 0), V[:, :m].repeat_interleave(g, 0)
    p = (torch.einsum("hd,hnd->hn", q.float(), k.float()) * scale).softmax(-1)
    return torch.einsum("hn,hnd->hd", p, v.float()).to(q.dtype)


@pytest.fixture(autouse=True)
def cpu_decode(monkeypatch):
    monkeypatch.setattr(gd, "bigger_bird_decode", ref_decode)


def model6():
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=6,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).float().eval()
    rd.install(m, "vs", **KW)
    return m


def ids_of(n, seed=3):
    torch.manual_seed(seed)
    return torch.randint(0, 512, (1, n))


def ref_col(attn, q, k, qpos):
    """Brute force: mean causal softmax probability per head over the queries at qpos; sink / window = -1."""
    n, g = k.shape[-2], attn.groups
    col = torch.zeros(attn.num_heads, n)
    for h in range(attn.num_heads):
        for p in qpos.tolist():
            s = (q[0, h, p] @ k[0, h // g, :p + 1].T).float() * attn.scaling
            col[h, :p + 1] += s.softmax(-1) / len(qpos)
    col[:, :attn.sink] = -1
    col[:, n - attn.window:] = -1
    return col


def ref_interleave(a, b, budget):
    out = []
    for ra, rb in zip(a, b):
        oa, ob = ra.argsort(descending=True).tolist(), rb.argsort(descending=True).tolist()
        seq, seen = [], set()
        for x, y in zip(oa, ob):
            for z in (x, y):
                if z not in seen and len(seq) < budget:
                    seen.add(z)
                    seq.append(z)
        out.append(sorted(seq))
    return torch.tensor(out, dtype=torch.int32)


def qk(attn, n, seed=1):
    torch.manual_seed(seed)
    q = torch.randn(1, attn.num_heads, n, attn.head_dim)
    k = torch.randn(1, attn.num_kv_heads, n, attn.head_dim)
    return q, k


def test_interleave_topk_reference():
    torch.manual_seed(0)
    a, b = torch.rand(3, 60), torch.rand(3, 60)
    b[:, :30] = a[:, :30]                                  # shared favourites must be counted once
    assert torch.equal(rd.interleave_topk(a, b, 17), ref_interleave(a, b, 17))


@pytest.mark.parametrize("m", [0, M, 33])
def test_bridge_routes_match_reference(m):
    attn = model6().model.layers[0].self_attn
    attn.route_bridge = m
    n = N + m
    q, k = qk(attn, n)
    idx = attn.routes(q, k)
    budget = attn.vertical
    cq = ref_col(attn, q, k, torch.arange(n - m - attn.n_route, n - m))
    if m:
        cb = ref_col(attn, q, k, torch.arange(n - m, n))
        want = ref_interleave(cq, cb, budget)
    else:
        want = cq.topk(budget, -1).indices.sort(-1).values.to(torch.int32)
    assert torch.equal(idx, want)
    assert all(len(set(r.tolist())) == budget for r in idx)
    assert int(idx.min()) >= attn.sink and int(idx.max()) < n - attn.window


def test_force_routes_and_track():
    attn = model6().model.layers[0].self_attn
    q, k = qk(attn, N)
    base = attn.routes(q, k)
    force = torch.tensor([3, 20, 21, 150, 151, 152, N - 10])      # 3 is in the sink, N - 10 in the window
    attn.route_force = force
    attn.route_track = force
    idx = attn.routes(q, k)
    valid = {20, 21, 150, 151, 152}
    assert idx.shape[-1] == base.shape[-1] + len(valid)
    for r, r0 in zip(idx.tolist(), base.tolist()):
        assert valid <= set(r) and len(set(r)) == len(r)
        assert set(r) == valid | set(r0) or len(set(r0) - set(r)) <= len(valid & set(r0))
    assert attn.track == (1.0, 1.0, len(valid))
    attn.route_force = None
    attn.routes(q, k)
    frac, anyh, cnt = attn.track
    member = torch.zeros(base.shape[0], N, dtype=torch.bool).scatter_(1, base.long(), True)[:, sorted(valid)]
    assert cnt == len(valid) and abs(frac - float(member.float().mean())) < 1e-6
    assert abs(anyh - float(member.any(0).float().mean())) < 1e-6


def set_all(model, **kw):
    for layer in model.model.layers:
        for a, v in kw.items():
            setattr(layer.self_attn, a, v)


@torch.inference_mode()
def test_reply_changes_only_routes():
    model = model6()
    ids = ids_of(N)
    reply = ids_of(M, seed=9)
    seq = torch.cat([ids, reply], 1)
    set_all(model, route_bridge=M)
    _, logits, _ = lean_prefill(model, seq, chunk=128, last=M + 1)
    routes = [l.self_attn.last_routes.clone() for l in model.model.layers]
    set_all(model, route_bridge=0)
    _, plain, _ = lean_prefill(model, ids, chunk=128)
    assert (logits[0] - plain).abs().max() > 1e-3, "the reply's routes must change the answer"
    # Same routes, prompt only; the exact tail shortened by M so the same prompt rows attend exactly.
    for layer, idx in zip(model.model.layers, routes):
        attn = layer.self_attn

        def fixed_routes(q, k, idx=idx, attn=attn):
            attn._col = torch.zeros(attn.num_heads, k.shape[-2])
            return idx
        attn.routes = fixed_routes
        attn.exact_tail = KW["exact_tail"] - M
    _, want, _ = lean_prefill(model, ids, chunk=128)
    assert torch.allclose(logits[0], want, atol=1e-4, rtol=1e-4), float((logits[0] - want).abs().max())


@torch.inference_mode()
def test_drop_tail_then_decode():
    model = model6()
    ids = ids_of(N)
    seq = torch.cat([ids, ids_of(M, seed=9)], 1)
    set_all(model, route_bridge=M)
    cache, logits, _ = lean_prefill(model, seq, chunk=128, last=M + 1)
    set_all(model, route_bridge=0)
    size = cache.layers[0].keys.shape[-2]
    kept = [l.self_attn.kept.clone() for l in model.model.layers]
    drop_tail(cache, model, N, M)
    for layer, kp in zip(cache.layers, kept):
        assert layer.keys.shape[-2] == size - M and int(kp[:, :size - M].max()) == N - 1
    dec = gd.StaticDecoder(model, size + 8)
    dec.k = [x.float() for x in dec.k]
    dec.v = [x.float() for x in dec.v]
    dec.load(cache, N, int(logits[0].argmax()))
    assert int(dec.length) == size - M and int(dec.position) == N
    dec.run(3, graph=False)
    assert len(dec.generated()) == 3
    with pytest.raises(RuntimeError):                     # a cache without the reply at its end is refused
        drop_tail(cache, model, N, M)


def test_run_e3_orchestration(monkeypatch, tmp_path):
    """run_e3 end to end on CPU (decode_timed stubbed: eager greedy steps): the routing loop stops on a repeated reply
    or after `reroute` passes, every pass is recorded, the oracle and tracking settings are cleared afterwards, and
    the report reads the result."""
    import json

    from experiments.prefill import scale_1m as s1
    from experiments.prefill import stage_e3_report as rep

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)

    def fake_decode(dec, logp, prefill_s, max_new, eos):
        dec.run(max_new - 1, graph=False)
        return {"ids": [int(logp.argmax())] + dec.generated(), "logp": logp, "prefill_s": prefill_s, "gen_steps": 0,
                "gen_s": 0.0, "decode_ms_per_token": 0.0, "decode_cache_len": int(dec.length), "peak_gb": 0.0}
    monkeypatch.setattr(s1, "decode_timed", fake_decode)
    model = model6().to(torch.bfloat16)                    # the decoder takes BF16 caches, as on the GPU
    ids = ids_of(N)
    facts = list(range(30, 60)) + list(range(200, 230))
    cfg = {**s1.ARMS["v3_evict_reroute"], **{k: v for k, v in KW.items() if k in ("exact_tail",)}}
    r = s1.run_e3(model, ids, cfg, 4, (), 128, facts)
    assert 1 <= len(r["passes"]) <= 3 and r["passes"][0]["bridge_tokens"] == 0
    assert all(p["route_track"] is not None and len(p["route_track"]) == 6 for p in r["passes"])
    if len(r["passes"]) > 1:
        assert r["passes"][1]["bridge_tokens"] == 4
    a = model.model.layers[0].self_attn
    assert a.route_track is None and a.route_force is None and a.route_bridge == 0
    o = s1.run_e3(model, ids, s1.ARMS["v3_evict_oracle"], 4, (), 128, facts)
    assert all(t[0] == 1.0 for t in o["route_track"])               # every routable fact token is routed
    f = s1.run_e3(model, ids, s1.ARMS["v3_evict"], 4, (), 128, facts)
    assert torch.equal(f["logp"], r["passes"][0]["logp"])          # pass 1 is the fixed model
    # report on a synthetic two-prompt result
    def res(x, exact):
        x = {k: v for k, v in x.items() if k not in ("ids", "logp")}
        x["passes"] = [{k: v for k, v in p.items() if k not in ("ids", "logp")} | {"generated": " Mary.", "exact": exact,
                                                                               "kl_first": 0.5} for p in x.get("passes", [])]
        return {**x, "generated": " Mary.", "exact": exact, "kl_first": 0.4, "top1_agree": exact}
    rows = [{"idx": i, "tokens": N, "answers": ["kitchen"], "fact_tokens": 60,
             "results": {"dense": res({"prefill_s": 1.0}, True), "v3_evict": res(f, False),
                         "v3_evict_oracle": res(o, i == 0), "v3_evict_reroute": res(r, i == 1)}} for i in range(2)]
    (tmp_path / "e3_qa2_0.json").write_text(json.dumps({"task": "babilong_qa2", "rows": rows}))
    got = rep.rows_of(tmp_path, "e3_")
    assert len(got) == 2 and "| fixed | 0/2 |" in rep.table(got)
