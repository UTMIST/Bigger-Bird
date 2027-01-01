"""Stage F (bigger_bird.attention.lean_prefill positions / probe, experiments.prefill.scale_1m stretch_positions), CPU FP32 on a tiny Llama.

* Explicit position ids 0..n-1 reproduce the default prefill exactly; stretched ids equal the HF forward given the same
  position_ids (dense), so the RoPE override is the only change.
* attention_probe matches a brute-force softmax (span masses, effective number of keys), and in a sparse layer the
  probed exact-tail row is the attention the layer actually computes.
"""
import sys
import types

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
from bigger_bird.attention.lean_prefill import attention_probe, lean_prefill   # noqa: E402
from experiments.prefill.scale_1m import stretch_positions           # noqa: E402

KW = dict(sink=8, window=96, vertical=24, n_route=16, exact_tail=24, block_m=16, block_n=16,
          kv_evict=True, evict_pool=4, evict_keep=32)
N = 400


def model6():
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=6,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=1 << 20)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).float().eval()
    rd.install(m, "vs", **KW)
    return m


def ids_of(n=N, seed=3):
    torch.manual_seed(seed)
    return torch.randint(0, 512, (1, n))


def test_stretch_positions():
    assert stretch_positions(100, 1) is None and stretch_positions(100, 0) is None
    p = stretch_positions(300, 4, extra=3, block=128)
    assert p[:128].tolist() == list(range(128)) and p[128] == 512 and p[255] == 512 + 127 and p[256] == 1024
    assert p[300:].tolist() == [int(p[299]) + 1, int(p[299]) + 2, int(p[299]) + 3]


@torch.inference_mode()
def test_positions_override_dense_and_sparse():
    model = model6()
    ids = ids_of()
    for dense in (True, False):
        _, ref, _ = lean_prefill(model, ids, chunk=128, dense=dense)
        _, got, _ = lean_prefill(model, ids, chunk=128, dense=dense, positions=torch.arange(N))
        assert torch.equal(ref, got)
    pos = stretch_positions(N, 4, block=128)
    _, got, _ = lean_prefill(model, ids, chunk=128, dense=True, positions=pos)
    for layer in model.model.layers:
        layer.self_attn.dense = True
        layer.self_attn.kv_evict = False
    want = model(input_ids=ids, position_ids=pos[None]).logits[0, -1].float()
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())
    _, plain, _ = lean_prefill(model, ids, chunk=128, dense=True)
    assert (got - plain).abs().max() > 1e-3, "stretched positions must change the output"


def test_attention_probe_reference():
    torch.manual_seed(1)
    H, Hk, n, d = 8, 2, 50, 16
    q, k = torch.randn(1, H, n, d), torch.randn(1, Hk, n, d)
    spans = [torch.tensor([0, 1, 2]), torch.tensor([10, 11, 40, 45])]
    out = attention_probe(q, k, 0.25, [30, 49], spans)
    for i, r in enumerate([30, 49]):
        kk = k[0].repeat_interleave(H // Hk, 0)[:, :r + 1]
        p = (torch.einsum("hd,hnd->hn", q[0, :, r], kk) * 0.25).softmax(-1)
        mass = torch.stack([p[:, sp[sp <= r]].sum(-1) for sp in spans], 1)
        ent = -(p * p.log()).sum(-1)
        want = torch.cat([mass.mean(0), mass.amax(0), ent.exp().mean()[None]])
        assert torch.allclose(out[i], want, atol=1e-5), (out[i], want)


@torch.inference_mode()
def test_probe_runs_in_prefill():
    model = model6()
    ids = ids_of()
    probe = {"rows": [N - 1], "spans": [torch.tensor([3, 4]), torch.tensor([200, 201, 202])], "out": []}
    _, ref, _ = lean_prefill(model, ids, chunk=128)
    _, got, _ = lean_prefill(model, ids, chunk=128, probe=probe)
    assert torch.equal(ref, got) and len(probe["out"]) == 6
    assert all(x.shape == (1, 5) and 1 <= float(x[0, -1]) <= N for x in probe["out"])


def ref_diluted(q, k, v, scale, factor, window, protect, rows):
    H, Hk, n = q.shape[1], k.shape[1], q.shape[2]
    kk, vv = k[0].repeat_interleave(H // Hk, 0), v[0].repeat_interleave(H // Hk, 0)
    s = torch.einsum("hqd,hkd->hqk", q[0], kk).float() * scale
    qi, ki = torch.arange(n)[:, None], torch.arange(n)[None]
    far = (qi - ki > window) & ~protect[None] & (qi >= rows[0]) & (qi < rows[1])
    s = s + far.float() * torch.log(torch.tensor(float(factor)))
    s = s.masked_fill(ki > qi, -float("inf"))
    return torch.einsum("hqk,hkd->hqd", s.softmax(-1), vv.float())[None]


def test_diluted_attention_reference():
    from bigger_bird.attention.lean_prefill import diluted_attention
    torch.manual_seed(2)
    H, Hk, d = 4, 2, 16
    # lengths: a multiple of the window, a padded tail chunk, no far key (W + 1), one far key (W + 2)
    for n in (256, 250, 33, 34):
        q, k, v = torch.randn(1, H, n, d), torch.randn(1, Hk, n, d), torch.randn(1, Hk, n, d)
        protect = torch.zeros(n, dtype=torch.bool)
        protect[:8] = True
        protect[n // 2:n // 2 + 5] = True
        # all rows, a diluted tail (exact rows), undiluted prefix, undiluted tail (exact rows), factor 1
        for factor, rows in ((4.0, (0, n)), (4.0, (n - 20, n)), (4.0, (10, n)), (8.0, (0, n - 7)), (1.0, (0, n))):
            dil = {"factor": factor, "window": 32, "protect": protect, "rows": rows}
            got = diluted_attention(q, k, v, 0.25, dil)
            want = ref_diluted(q, k, v, 0.25, factor, 32, protect, rows)
            assert torch.allclose(got.float(), want, atol=1e-4), (n, rows, float((got.float() - want).abs().max()))
    n = 256
    q, k = torch.randn(1, H, n, d), torch.randn(1, Hk, n, d)
    protect = torch.zeros(n, dtype=torch.bool)
    protect[:8] = True
    protect[100:110] = True
    # the probe sees the same weights
    dil = {"factor": 4.0, "window": 32, "protect": protect, "rows": (0, n)}
    pr = attention_probe(q, k, 0.25, [n - 1], [torch.arange(100, 110)], dil)
    kk = k[0].repeat_interleave(2, 0)
    s = torch.einsum("hd,hkd->hk", q[0, :, n - 1], kk) * 0.25
    far = (n - 1 - torch.arange(n) > 32) & ~protect
    p = (s + far.float() * torch.log(torch.tensor(4.0))).softmax(-1)
    assert torch.allclose(pr[0, 0], p[:, 100:110].sum(-1).mean(), atol=1e-5)


@torch.inference_mode()
def test_dilute_factor_one_is_dense():
    model = model6()
    ids = ids_of()
    _, ref, _ = lean_prefill(model, ids, chunk=128, dense=True)
    dil = {"factor": 1.0, "window": 32, "protect": torch.zeros(N, dtype=torch.bool), "rows": (0, N)}
    _, got, _ = lean_prefill(model, ids, chunk=128, dense=True, dilute=dil)
    assert torch.allclose(ref, got, atol=1e-4), float((ref - got).abs().max())
    dil["factor"] = 4.0
    _, d4, _ = lean_prefill(model, ids, chunk=128, dense=True, dilute=dil)
    assert (d4 - ref).abs().max() > 1e-3
