"""Stage G re-read loop (bigger_bird.attention.lean_prefill query_mass / zoom_select / zoom recording), CPU FP32 on a tiny Llama.

* query_mass equals a brute-force causal softmax (GQA heads, mean over the last r rows, max over heads).
* Recording it during the lean prefill leaves the logits and caches unchanged, dense and sparse, and in a sparse layer
  it equals the router's own key scores wherever the router scores keys (outside the sink and the window).
* zoom_select keeps head and tail, adds the best blocks with their halos in score order, and stops at the budget.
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
from bigger_bird.attention.lean_prefill import lean_prefill, query_mass, zoom_select   # noqa: E402

KW = dict(sink=8, window=96, vertical=24, n_route=16, exact_tail=24, block_m=16, block_n=16,
          kv_evict=True, evict_pool=4, evict_keep=32)
N = 400


def model6():
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=6,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).float().eval()
    rd.install(m, "vs", **KW)
    return m


def ids_of(n=N, seed=3):
    torch.manual_seed(seed)
    return torch.randint(0, 512, (1, n))


@pytest.mark.parametrize("n,r", [(300, 16), (40, 64), (65, 64)])
def test_query_mass_reference(n, r):
    torch.manual_seed(1)
    H, Hk, d = 8, 2, 32
    q, k = torch.randn(1, H, n, d), torch.randn(1, Hk, n, d)
    got = query_mass(q, k, 0.3, r)
    kk = k.repeat_interleave(H // Hk, 1)
    rr = min(r, n)
    s = torch.einsum("hqd,hkd->hqk", q[0, :, n - rr:], kk[0]) * 0.3
    rows = torch.arange(n - rr, n)
    s = s.masked_fill(torch.arange(n)[None, None, :] > rows[None, :, None], -float("inf"))
    want = s.softmax(-1).mean(1).amax(0)
    assert torch.allclose(got, want, atol=1e-6)
    assert got.sum() >= 1 - 1e-5                             # max over heads of distributions sums to at least 1



def test_query_mass_extra_r1():
    """extra["r1"] (stage L) is the r = 1 score of the same call; "mean" / "last" can be left out."""
    torch.manual_seed(2)
    H, Hk, d, n = 8, 2, 32, 300
    q, k = torch.randn(1, H, n, d), torch.randn(1, Hk, n, d)
    extra = {"r1": torch.zeros(n)}
    got = query_mass(q, k, 0.3, 16, extra)
    assert torch.allclose(got, query_mass(q, k, 0.3, 16), atol=1e-7)
    assert torch.allclose(extra["r1"], query_mass(q, k, 0.3, 1), atol=1e-7)

@pytest.mark.parametrize("dense", [True, False])
def test_zoom_recording_is_read_only(dense):
    model = model6()
    ids = ids_of()
    c0, ref, _ = lean_prefill(model, ids, chunk=128, dense=dense, keep_dense=dense)
    zoom = {"r": 16}
    c1, got, _ = lean_prefill(model, ids, chunk=128, dense=dense, keep_dense=dense, zoom=zoom)
    assert torch.equal(ref, got)
    for x, y in zip(c0.layers, c1.layers):
        assert torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
    sc = zoom["scores"]
    assert sc.shape == (6, N) and (sc >= 0).all() and (sc.sum(1) >= 1 - 1e-5).all()


def test_zoom_scores_equal_router_scores(monkeypatch):
    model = model6()
    seen = []
    orig = rd.RDAttention._route_col

    def spy(self, q, k, qpos, **kwargs):
        col = orig(self, q, k, qpos, **kwargs)
        seen.append(col.clone())
        return col

    monkeypatch.setattr(rd.RDAttention, "_route_col", spy)
    zoom = {"r": KW["n_route"]}
    lean_prefill(model, ids_of(), chunk=128, zoom=zoom)
    assert len(seen) == 6
    for col, sc in zip(seen, zoom["scores"]):
        scored = col.amax(0) >= 0                            # the router sets sink and window to -1
        assert scored.sum() == N - KW["sink"] - KW["window"]
        assert torch.allclose(col.amax(0)[scored], sc[scored], atol=1e-6)


def test_zoom_select():
    n = 2000
    score = torch.zeros(n)
    score[1000] = 5.0                                         # block 23 of the middle (1000 - 256 = 744 -> 744 // 32)
    score[1500] = 3.0
    score[100] = 9.0                                          # inside head: never ranked
    sel = zoom_select(score, budget=150, block=32, halo=1, head=256, tail=256)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[sel] = True
    assert keep[:256].all() and keep[-256:].all()
    assert torch.equal(sel, sel.sort().values) and sel.unique().numel() == sel.numel()
    b = (1000 - 256) // 32
    lo, hi = 256 + (b - 1) * 32, 256 + (b + 2) * 32
    assert keep[lo:hi].all()                                  # best block with one block of halo each side
    assert keep[1500]                                         # 96 < 150: the second block is added too
    middle = int(keep[256:-256].sum())
    assert 150 <= middle <= 150 + 3 * 32
    assert zoom_select(score, budget=0).numel() == 512        # head + tail only
    assert torch.equal(zoom_select(torch.zeros(300), budget=64), torch.arange(300))   # head + tail cover it all


def test_run_zoom_chains(monkeypatch):
    """run_zoom's bookkeeping with the model passes faked: shared prefixes run once, each step re-reads a subset of the
    previous read, original positions are the selected positions, and the main answer is ZOOM_MAIN's."""
    from experiments.prefill import scale_1m as sm
    n = 40000
    calls = []

    def fake(model, ids, max_new, eos, chunk, dense, positions=None, zoom=None):
        m = ids.shape[1]
        calls.append({"dense": dense, "m": m, "positions": None if positions is None else positions.clone(),
                      "ids": ids[0].clone()})
        if zoom is not None:
            torch.manual_seed(m)
            zoom["scores"] = torch.rand(2, m)
        return {"ids": [len(calls)], "logp": torch.zeros(3), "prefill_s": 1.0, "gen_s": 0.0,
                "decode_ms_per_token": 1.0, "decode_cache_len": m, "peak_gb": 0.0, "gen_steps": 0}

    monkeypatch.setattr(sm, "_prefill_decode", fake)
    monkeypatch.setattr(sm, "set_arm", lambda model, cfg: None)
    ids = torch.arange(n)[None] + 7                           # token id = position + 7: shows which tokens were read
    out = sm.run_zoom(None, ids, sm.ARMS["zoom2"], 8, (), 1024, facts=list(range(5000, 5010)))
    names = [p["name"] for p in out["passes"]]
    assert names == ["fixed"] + [v[0] for v in sm.ZOOM_SETS["g2"]] + ["oracle"]
    # pass 1 + distinct step prefixes: (16K), (16K,2K), (16K,2K,512) for compact and original positions = 6, + oracle
    assert len(calls) == 1 + 6 + 1
    assert not calls[0]["dense"] and calls[0]["m"] == n and all(c["dense"] for c in calls[1:])
    by = {p["name"]: p for p in out["passes"]}
    assert by["z16k"]["coverage"]["tokens"] >= 16384 + 512 and by["z16k_2k"]["coverage"]["tokens"] < 2048 + 512 + 97
    assert 512 + 512 <= by["z16k_2k_512"]["coverage"]["tokens"] <= 512 + 512 + 48
    for c in calls[1:-1]:
        read = c["ids"] - 7
        assert torch.equal(read, read.sort().values) and read[0] == 0 and read[-1] == n - 1
        if c["positions"] is not None:
            assert torch.equal(c["positions"], read)          # original positions = the positions of what is read
    assert out["ids"] == by["z16k_2k"]["ids"] and by["z16k_pos_2k_512"]["chain_prefill_s"] == 3.0
    assert by["oracle"]["coverage"]["fact_recall"] == 1.0 and calls[-1]["m"] == 512 + 10


def test_run_zoom_controls(monkeypatch):
    """G.4: each control ranks the first selection with its own skim (sparse, dense, keyword); later steps use the
    previous read's attention, and the sparse chain is not shared with the controls'."""
    from experiments.prefill import scale_1m as sm
    n = 60000
    peak = {("sparse"): 20000, ("dense"): 40000}
    calls = []

    def fake(model, ids, max_new, eos, chunk, dense, positions=None, zoom=None):
        m = ids.shape[1]
        calls.append((dense, m, ids[0] - 7))
        if zoom is not None:
            zoom["scores"] = torch.zeros(2, m)
            if m == n:
                zoom["scores"][:, peak["dense" if dense else "sparse"]] = 1.0
        return {"ids": [len(calls)], "logp": torch.zeros(3), "prefill_s": 1.0, "gen_s": 0.0,
                "decode_ms_per_token": 1.0, "decode_cache_len": m, "peak_gb": 0.0, "gen_steps": 0}

    monkeypatch.setattr(sm, "_prefill_decode", fake)
    monkeypatch.setattr(sm, "set_arm", lambda model, cfg: None)
    lexical = torch.zeros(n)
    lexical[50000] = 1.0
    out = sm.run_zoom(None, torch.arange(n)[None] + 7, sm.ARMS["zoom4"], 8, (), 1024, facts=[5000], lexical=lexical)
    assert [p["name"] for p in out["passes"]] == ["fixed"] + [v[0] for v in sm.ZOOM_SETS["g4"]] + ["oracle"]
    # skim, 3 sparse reads, dense skim + 2 reads, keyword 16K + 2K reads, keyword 2K read, oracle
    assert [c[1] == n for c in calls] == [True] + [False] * 3 + [True] + [False] * 6
    assert 20000 in calls[1][2] and 40000 in calls[5][2] and 50000 in calls[7][2] and 50000 in calls[9][2]
    assert out["ids"] == next(p for p in out["passes"] if p["name"] == "z16k_2k")["ids"]


def test_bm25_scores():
    from experiments.prefill.scale_1m import bm25_scores
    words = ["tok"] * 1000
    words[600], words[700] = "kitchen", "Mary"
    words[701] = "kitchen"

    class Tok:
        def decode(self, ids):
            return " ".join(words[i] for i in ids)

    sc = bm25_scores(Tok(), list(range(1000)), "Where is Mary the kitchen?")
    block = lambda t: 256 + (t - 256) // 32 * 32
    assert sc[:256].eq(0).all() and sc[-256:].eq(0).all()
    assert sc[block(700)] > sc[block(600)] > 0 and sc[block(700):block(700) + 32].unique().numel() == 1
    assert sc[block(500)] == 0


def test_ext_mass_reference():
    """Stage M: ext_mass = max over query heads of softmax over the given keys only (last row; mean over rows)."""
    from bigger_bird.attention.lean_prefill import ext_mass
    torch.manual_seed(4)
    H, Hk, d, r, m = 8, 2, 32, 5, 70
    q, k = torch.randn(H, r, d), torch.randn(Hk, m, d)
    r1, rm = ext_mass(q, k, 0.3)
    kk = k.repeat_interleave(H // Hk, 0)
    p = (torch.einsum("hrd,hmd->hrm", q, kk) * 0.3).softmax(-1)
    assert torch.allclose(r1, p[:, -1].amax(0), atol=1e-6)
    assert torch.allclose(rm, p.mean(1).amax(0), atol=1e-6)


def test_keep_keys_and_ext_scores():
    """Stage M: the keys kept from a prefix-only dense prefill equal the full prompt's keys of that prefix (causal), and
    a short question pass with far positions scores them through `ext` (shapes, finite, one score per kept key)."""
    m = model6()
    ids = ids_of(300)
    doc = 200
    z_doc = {"r": 0, "keep": (2, 5, 8, doc)}
    lean_prefill(m, ids[:, :doc], dense=True, zoom=z_doc)
    z_full = {"r": 0, "keep": (2, 5, 8, doc)}
    lean_prefill(m, ids, dense=True, zoom=z_full)
    assert sorted(z_doc["keys"]) == [2, 3, 4]
    for layer in (2, 3, 4):
        assert z_doc["keys"][layer].shape == (2, doc - 8, 32)
        assert torch.allclose(z_doc["keys"][layer], z_full["keys"][layer], atol=1e-5)
    q_ids = torch.cat([ids[:, :8], ids[:, doc:]], 1)
    pos = torch.cat([torch.arange(8), torch.arange(doc, 300)])
    z_q = {"r": 0, "ext": z_doc["keys"], "ext_rows": 4}
    lean_prefill(m, q_ids, dense=True, zoom=z_q, positions=pos)
    for layer in (2, 3, 4):
        assert z_q["ext_r1"][layer].shape == (doc - 8,)
        assert torch.isfinite(z_q["ext_rm"][layer]).all()
        assert z_q["ext_r1"][layer].sum() >= 1 - 1e-4      # max over heads of a distribution over the kept keys
