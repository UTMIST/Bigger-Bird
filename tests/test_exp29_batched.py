"""exp 29 batched decode: B sequences with ragged caches per step must decode exactly like B separate batch-1 decodes.

CPU tests use the PyTorch backend (FP32 tiny random Llama) against HF greedy `generate`; CUDA tests check the Triton
backend against the PyTorch backend and against itself at batch 1, plus CUDA-graph replay."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_29_batched import planner
from experiments.exp_29_batched.batched_decode import BatchedDecoder, Quantizer

CUDA = torch.cuda.is_available()
LENS = (37, 90, 151)
STEPS = 12


def tiny_llama(device="cpu", dtype=torch.float32, layers=2):
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=layers,
                      num_attention_heads=8, num_key_value_heads=2, head_dim=32, max_position_embeddings=4096)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():                       # larger weights than the default init: fewer near-tie logits
        for name, p in model.named_parameters():
            if not name.endswith("norm.weight"):
                p.normal_(0, 0.08)
    return model.to(device, dtype).eval()


def prompts(lens=LENS, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 512, (1, n), generator=g) for n in lens]


@torch.inference_mode()
def prefill(model, ids):
    out = model(ids.to(model.device), use_cache=True)
    return out.past_key_values, int(out.logits[0, -1].argmax())


def loaded(model, ids_list, capacity=256, **kw):
    dec = BatchedDecoder(model, len(ids_list), capacity, **kw)
    for b, ids in enumerate(ids_list):
        cache, first = prefill(model, ids)
        dec.load(b, cache, ids.shape[1], first)
    return dec


@torch.inference_mode()
def hf_greedy(model, ids, steps):
    """The first `steps` tokens after the first generated one (the decoder's input token)."""
    out = model.generate(ids.to(model.device), max_new_tokens=steps + 1, do_sample=False, min_new_tokens=steps + 1)
    return out[0, ids.shape[1] + 1:].tolist()


# ---------------------------------------------------------------------------------------------- CPU, torch backend
def test_torch_backend_matches_hf_generate():
    model = tiny_llama()
    ids = prompts()
    dec = loaded(model, ids, backend="torch")
    with torch.inference_mode():
        for _ in range(STEPS):
            dec.step()
    for b, x in enumerate(ids):
        assert dec.generated(b) == hf_greedy(model, x, STEPS), b


@pytest.mark.parametrize("kv", ["bf16", "turbo4"])
def test_batched_equals_batch1(kv):
    """Ragged batch of 3 == three batch-1 decoders, token for token (and cache contents)."""
    model = tiny_llama()
    ids = prompts()
    quant = Quantizer(32, 4, "cpu")
    dec = loaded(model, ids, backend="torch", kv=kv, quant=quant)
    singles = [loaded(model, [x], backend="torch", kv=kv, quant=quant) for x in ids]
    with torch.inference_mode():
        for _ in range(STEPS):
            dec.step()
            for s in singles:
                s.step()
    for b, s in enumerate(singles):
        assert dec.generated(b) == s.generated(0), b
        n = int(dec.length[b])
        assert n == LENS[b] + STEPS
        if kv == "turbo4":
            assert torch.equal(dec.kc[:, b, :, :n], s.kc[:, 0, :, :n])
        else:
            torch.testing.assert_close(dec.kall[:, b, :, :n], s.kall[:, 0, :, :n], rtol=1e-5, atol=1e-5)


def test_turbo4_cache_is_decoded_by_torch_reference():
    """turbo4 rows hold the quantized prefill: decode(encode(k)) is close to k (4-bit, relative error ~0.1)."""
    model = tiny_llama()
    ids = prompts((40,))
    cache, first = prefill(model, ids[0])
    dec = BatchedDecoder(model, 1, 64, kv="turbo4", backend="torch")
    dec.load(0, cache, 40, first)
    k = cache.layers[0].keys[0]
    kd = dec.quant.decode(dec.kc[0, 0, :, :40], dec.kn[0, 0, :, :40])
    assert float((kd - k).norm() / k.norm()) < 0.15


# ---------------------------------------------------------------------------------------------- planner
def test_planner_bytes():
    assert planner.token_bytes("bf16") == 32 * 8 * 2 * 128 * 2                      # 128 KiB per token
    assert planner.token_bytes("turbo4") == 32 * 8 * 2 * 66
    assert planner.read_bytes("turbo4", 1000) == 1000 * planner.token_bytes("turbo4")
    # landmark reads far less than dense 4-bit at 1M, never more at short context
    assert planner.read_bytes("landmark", 2 ** 20) < planner.read_bytes("turbo4", 2 ** 20) / 10
    assert planner.read_bytes("landmark", 500) <= planner.read_bytes("turbo4", 500)


def test_planner_fits_and_monotone():
    p = planner.plan("128K evicted", "turbo4")
    assert p["max_batch"] > 16
    gb = p["max_batch"] * p["kv_gb_per_seq"] + (planner.H100.weight_resident + planner.H100.workspace) / 1e9
    assert gb <= planner.H100.hbm_bytes / 1e9
    tps = [r["tok_s"] for r in p["rows"]]
    assert tps == sorted(tps) and p["x_vs_batch1"] > 1
    assert planner.plan("1M", "bf16")["max_batch"] == 0                             # 137 GB per sequence
    one = planner.step_time(1, "bf16", 32832)
    assert 4e-3 < one < 6e-3                                                         # exp 22 projection: 4.7-5.4 ms


def test_planner_cli(tmp_path):
    out = planner.main(["--out", str(tmp_path / "p.json")])
    assert (tmp_path / "p.json").exists() and len(out["plans"]) == 18


# ---------------------------------------------------------------------------------------------- CUDA, Triton
cuda = pytest.mark.skipif(not CUDA, reason="Triton kernels need CUDA")


def _teacher_forced(model, ids, kv, tokens, quant, per_sequence=False):
    """Each Triton token must be the torch reference's argmax or a BF16 near-tie, following the Triton tokens.
    per_sequence: one batch-1 reference per sequence (FP8Linear uses its exact FP8 GEMV only for a single token)."""
    groups = [[b] for b in range(len(ids))] if per_sequence else [list(range(len(ids)))]
    for rows in groups:
        ref = loaded(model, [ids[b] for b in rows], backend="torch", kv=kv, quant=quant)
        with torch.inference_mode():
            for t in range(len(tokens[0])):
                h = {}
                hook = model.lm_head.register_forward_hook(lambda m, i, o: h.setdefault("lg", o[:, 0].float()))
                ref.step()
                hook.remove()
                lg = h["lg"]
                for r, b in enumerate(rows):
                    gap = float(lg[r].max() - lg[r, tokens[b][t]])
                    assert gap <= 8 * torch.finfo(torch.bfloat16).eps * float(lg[r].abs().max()), (b, t, gap)
                    ref.feed(r, tokens[b][t])


@cuda
@pytest.mark.parametrize("kv", ["bf16", "turbo4"])
def test_triton_matches_torch_reference(kv):
    model = tiny_llama("cuda", torch.bfloat16)
    ids = prompts()
    quant = Quantizer(32, 4, "cuda")
    dec = loaded(model, ids, kv=kv, quant=quant)
    with torch.inference_mode():
        for _ in range(STEPS):
            dec.step()
    _teacher_forced(model, ids, kv, [dec.generated(b) for b in range(len(ids))], quant)


@cuda
@pytest.mark.parametrize("kv", ["bf16", "turbo4"])
def test_triton_batched_equals_batch1_and_graph(kv):
    """Batch 4 (ragged) == four batch-1 Triton decoders, bit for bit (same splits); graph replay == eager."""
    model = tiny_llama("cuda", torch.bfloat16)
    ids = prompts(LENS + (230,))
    quant = Quantizer(32, 4, "cuda")
    dec = loaded(model, ids, capacity=512, kv=kv, quant=quant, splits=4)
    eager = loaded(model, ids, capacity=512, kv=kv, quant=quant, splits=4)
    with torch.inference_mode():
        dec.capture()
        dec.run(STEPS)
        eager.run(STEPS, graph=False)
    for b, x in enumerate(ids):
        one = loaded(model, [x], capacity=512, kv=kv, quant=quant, splits=4)
        with torch.inference_mode():
            one.run(STEPS)
        assert dec.generated(b) == eager.generated(b) == one.generated(0), b
        n = int(dec.length[b])
        a, c = (dec.kall, one.kall) if kv == "bf16" else (dec.kc, one.kc)
        assert torch.equal(a[:, b, :, :n], c[:, 0, :, :n])
        assert torch.equal(dec.hbuf[b], one.hbuf[0])


@cuda
def test_triton_fp8_weights():
    from bigger_bird.runtime.fp8 import install_fp8
    model = tiny_llama("cuda", torch.bfloat16)
    install_fp8(model)
    ids = prompts()
    dec = loaded(model, ids)
    with torch.inference_mode():
        dec.run(STEPS)
    _teacher_forced(model, ids, "bf16", [dec.generated(b) for b in range(len(ids))], None, per_sequence=True)


@cuda
def test_turbo_prep_matches_quantizer():
    """Fused rotate + encode == Quantizer.encode (codes up to rare boundary flips from the FP32 summation order)."""
    from experiments.exp_29_batched import batched_kernels as bk
    torch.manual_seed(0)
    B, hk, g, d, cap = 3, 4, 4, 128, 64
    quant = Quantizer(d, 4, "cuda")
    q = torch.randn(B, hk * g * d, device="cuda", dtype=torch.bfloat16)
    kn_, vn_ = (torch.randn(B, hk, 1, d, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    slot = torch.tensor([5, 0, 63], device="cuda")
    qr = torch.zeros(B, hk, 16, d, device="cuda", dtype=torch.float16)
    kc, vc = (torch.zeros(B, hk, cap, d // 2, device="cuda", dtype=torch.uint8) for _ in range(2))
    kn, vn = (torch.zeros(B, hk, cap, device="cuda", dtype=torch.float16) for _ in range(2))
    bk.turbo_prep(q, kn_, vn_, quant.rot, quant.edges.float().contiguous(), slot, qr, kc, kn, vc, vn)
    rows = torch.arange(B, device="cuda")
    torch.testing.assert_close(qr[:, :, :g].float(), (q.view(B, hk, g, d).float() @ quant.rot).half().float(),
                               rtol=1e-3, atol=1e-3)
    for x, codes, norms in ((kn_[:, :, 0], kc, kn), (vn_[:, :, 0], vc, vn)):
        c, n = quant.encode(x)
        got = codes[rows, :, slot]
        assert (got == c).float().mean() > 0.995
        torch.testing.assert_close(norms[rows, :, slot], n, rtol=1e-3, atol=1e-3)
        assert int(codes.sum()) == int(got.sum())            # nothing written outside the slots
