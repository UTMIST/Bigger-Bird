"""Exp 25 self-speculative decoding on the 4-bit TurboKV cache (experiments/exp_25_self_spec/turbo_self_spec.py).

Rollback tests replace the model with a deterministic stub (k / v and the "greedy" next token are hash functions of
(token, position); draft steps write different, garbage k / v), so the cache after speculative rounds can be compared
exactly with a cache built by appending only the committed tokens, landmark summaries included, across chunk
boundaries. End-to-end tests run a tiny random Llama and compare against plain one-token turbo greedy decoding
(the decoder's own plain step, and HF's eager TurboKVCache path). CUDA tests use the Triton kernels and CUDA graphs."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.exp_25_self_spec.turbo_self_spec import TurboSelfSpec, dense_ref
from bigger_bird.attention.turbo_kv import TurboKVCache, TurboQuantizer, rotated

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
BACKENDS = ["torch"] + (["triton"] if CUDA else [])
LM = {"C": 16, "sink": 16, "window": 32, "budget": 32}       # small enough that a 200-token cache drafts sparsely
V = 97


def tiny(dtype=torch.float32, device="cpu", seed=0, layers=2, gain=None):
    """Tiny random Llama. gain (qk, vo): scale the attention weights so attention (and hence the sparse draft view)
    actually moves the argmax; at init a random model's output barely depends on attention."""
    cfg = LlamaConfig(vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).eval()
    if gain:
        with torch.no_grad():
            for layer in model.model.layers:
                a = layer.self_attn
                for w, s in ((a.q_proj, gain[0]), (a.k_proj, gain[0]), (a.v_proj, gain[1]), (a.o_proj, gain[1])):
                    w.weight.mul_(s)
    return model.to(device, dtype)


# ------------------------------------------------------------------------------------------------ deterministic stub
def _hash_vec(tok, pos, salt, shape):
    """Deterministic pseudo-random [n, *shape] rows from (token, position, salt), no global RNG."""
    x = (tok.double()[:, None] * 12.9898 + pos.double()[:, None] * 78.233 + salt * 37.719
         + torch.arange(int(torch.tensor(shape).prod()), dtype=torch.float64)[None] * 0.618)
    return (torch.sin(x) * 43758.5453).frac().sub(0.5).mul(4).float().view(-1, *shape)


def nxt(tok, pos):
    return (tok * 31 + pos * 7 + 3) % V


class Stub(TurboSelfSpec):
    """Model-free decoder: same cache writes, commit and rollback code; k / v / next token from hashes."""

    def __init__(self, *a, force=None, **kw):
        super().__init__(*a, **kw)
        self.force = force          # callable(round index, gamma) -> index of the first wrong draft (gamma = none)
        self.round_i = 0

    def _forward(self, toks, kind, log_margin=False):
        t = toks.shape[0]
        pos = (self.position + self.ar[:t]).cpu()
        tc = toks.cpu()
        slots = self.length + self.ar[:t]
        if kind != "verify":
            self.length.add_(1)
        for i in range(len(self.layers)):
            k = _hash_vec(tc, pos, 2 * i + (100 if kind == "draft" else 0), (self.hk, self.d)).transpose(0, 1)
            v = _hash_vec(tc, pos, 2 * i + 1 + (100 if kind == "draft" else 0), (self.hk, self.d)).transpose(0, 1)
            k, v = k.contiguous().to(self.dev), v.contiguous().to(self.dev)
            if kind == "verify":
                self._verify_block(i, k, v, slots)
            else:
                self._write_one(i, k, v, slots)
        out = nxt(tc, pos)
        if kind == "draft":                                    # drafts are wrong on purpose; _drafts fixes them up
            out = (out + 1) % V
        return out.to(self.dev)

    def _drafts(self, gamma):
        for _ in range(gamma):                                  # draft steps still write (garbage) codes
            self._step("draft")
        root, p0 = int(self.root), int(self.P0)
        chain, tok = [], root
        for j in range(gamma):
            tok = int(nxt(torch.tensor(tok), torch.tensor(p0 + j)))
            chain.append(tok)
        bad = self.force(self.round_i, gamma)
        if bad < gamma:
            chain[bad] = (chain[bad] + 5) % V
        self.round_i += 1
        return torch.tensor(chain, device=self.dev)


def stub_model(layers=2, hk=2, d=64, device="cpu"):
    class _M(torch.nn.Module):
        pass
    m = _M()
    m.config = LlamaConfig(vocab_size=V, hidden_size=hk * 2 * d, num_attention_heads=hk * 2, num_key_value_heads=hk,
                           num_hidden_layers=layers)
    m.model = _M()
    m.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(layers)])
    for layer in m.model.layers:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.head_dim = d
    m.lm_head = torch.nn.Linear(1, 1, device=device)
    return m


def stub_pair(backend, n0, force, gamma=(3, 5), cap=600):
    dev = "cuda" if backend == "triton" else "cpu"
    m = stub_model(device=dev)
    quant = TurboQuantizer(64, 4, dev)
    decs = []
    for _ in range(2):
        dec = Stub(m, cap, quant, LM, gamma, backend=backend, force=force)
        g = torch.Generator().manual_seed(5)
        for i in range(len(dec.layers)):                       # the "prompt": random committed codes
            for cc, nn in ((dec.kc[i], dec.kn[i]), (dec.vc[i], dec.vn[i])):
                c, nrm = quant.encode(torch.randn(2, n0, 64, generator=g).to(dev))
                cc[:, :n0], nn[:, :n0] = c, nrm
                cc[:, n0:] = torch.randint(0, 256, cc[:, n0:].shape, generator=g, dtype=torch.uint8).to(dev)
        dec.start(n0, n0, 11)
        decs.append(dec)
    return decs


def fresh_summaries(dec):
    """Summaries rebuilt from scratch over the committed codes (what an append-only cache would hold), with the
    decoder's own backend (Triton and PyTorch fp8 rounding may differ in the last bit)."""
    n = int(dec.length)
    saved = dec.mk, dec.mv
    dec.mk, dec.mv = [torch.zeros_like(x) for x in saved[0]], [torch.zeros_like(x) for x in saved[1]]
    try:
        dec._summarize(0, n)
        out = dec.landmark_state()
    finally:
        dec.mk, dec.mv = saved
    return out


def assert_same_cache(a, b):
    assert int(a.length) == int(b.length) and int(a.position) == int(b.position)
    assert int(a.step_i) == int(b.step_i) and int(a.token) == int(b.token)
    for x, y in zip(a.committed_codes(), b.committed_codes()):
        for u, w in zip(x, y):
            assert torch.equal(u, w)
    want = fresh_summaries(b)
    for (mk, mv), (mk2, mv2) in zip(a.landmark_state(), want):
        assert torch.equal(mk.cpu(), mk2.cpu()) and torch.equal(mv.cpu(), mv2.cpu())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n0", [100, 111, 112])                 # mid-chunk, one before and at a boundary (C = 16)
@pytest.mark.parametrize("pattern", ["random", "reject_all", "accept_all"])
def test_rollback_equals_append_only(backend, n0, pattern):
    """Speculative rounds (drafts write garbage codes, verify writes T slots, some rows rejected) leave the same
    committed codes, counters and landmark summaries as plain steps appending only the emitted tokens."""
    rng = torch.Generator().manual_seed(n0)
    force = {"random": lambda r, g: int(torch.randint(0, g + 1, (1,), generator=rng)),
             "reject_all": lambda r, g: 0, "accept_all": lambda r, g: g}[pattern]
    spec, ref = stub_pair(backend, n0, force)
    gammas = (5, 3, 5, 5, 3, 5, 5, 5, 3, 5, 5, 5) * 2
    for gamma in gammas:
        spec.run(1, gamma, graph=False)
        k = int(spec.step_i) - int(ref.step_i)
        assert 1 <= k <= gamma + 1
        ref.run(k, 0, graph=False)                              # plain steps over the same tokens
        assert spec.out[:int(spec.step_i)].tolist() == ref.out[:int(ref.step_i)].tolist()
        ref._summarize(ref.stale_from, int(ref.length))         # (plain steps defer summaries)
        ref.stale_from = None
        assert_same_cache(spec, ref)
    acc = spec.acc_log[:int(spec.rounds)].tolist()
    if pattern == "reject_all":
        assert set(acc) == {0}
    if pattern == "accept_all":
        assert acc == list(gammas)
    assert int(spec.length) // LM["C"] > n0 // LM["C"]         # crossed a chunk boundary


@pytest.mark.parametrize("backend", BACKENDS)
def test_rewind_then_speculate(backend):
    """EOS-style rewind into an earlier chunk, then more rounds: summaries stay exact."""
    rng = torch.Generator().manual_seed(1)
    force = lambda r, g: int(torch.randint(0, g + 1, (1,), generator=rng))
    spec, ref = stub_pair(backend, 120, force)
    spec.run(10, 5, graph=False)
    s = int(spec.step_i)
    toks = spec.out[:s].tolist()
    assert s > 9
    spec.rewind_to(s - 9, toks[s - 10])
    ref.run(s - 9, 0, graph=False)
    spec.run(5, 3, graph=False)
    ref.run(int(spec.step_i) - int(ref.step_i), 0, graph=False)
    ref._summarize(ref.stale_from, int(ref.length))
    assert_same_cache(spec, ref)


@pytest.mark.parametrize("backend", BACKENDS)
def test_plain_then_speculate_resummarizes(backend):
    """Plain steps skip summaries; the next speculative block rebuilds them from where plain decoding started."""
    spec, _ = stub_pair(backend, 100, lambda r, g: g)
    spec.run(40, 0, graph=False)                                # crosses two chunks without summaries
    spec.run(3, 5, graph=False)
    for (mk, mv), (mk2, mv2) in zip(spec.landmark_state(), fresh_summaries(spec)):
        assert torch.equal(mk.cpu(), mk2.cpu()) and torch.equal(mv.cpu(), mv2.cpu())


# ------------------------------------------------------------------------------------------------ tiny model, CPU
def test_dense_ref_block_equals_appending():
    """Verify-block attention (prefix + causal quantized block) == one-token attention after writing each row."""
    g = torch.Generator().manual_seed(0)
    quant = TurboQuantizer(64, 4, "cpu")
    n, t, hk, h = 50, 4, 2, 4
    k, v = torch.randn(hk, n + t, 64, generator=g), torch.randn(hk, n + t, 64, generator=g)
    (kc, kn), (vc, vn) = quant.encode(k), quant.encode(v)
    q = torch.randn(t, h, 64, generator=g)
    blk = (rotated(quant, kc[:, n:], kn[:, n:]), rotated(quant, vc[:, n:], vn[:, n:]))
    out = dense_ref(quant, q, kc, kn, vc, vn, n, 0.125, block=blk)
    for r in range(t):
        want = dense_ref(quant, q[r:r + 1], kc, kn, vc, vn, n + r + 1, 0.125)[0]
        torch.testing.assert_close(out[r], want, atol=1e-5, rtol=1e-5)


def prompt(n, seed=3):
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 256, (40,), generator=g)
    return base.repeat(n // 40 + 1)[:n].view(1, -1)            # repetitive: the draft agrees often


def eager_turbo_greedy(model, ids, max_new):
    """Reference plain greedy through HF's eager path with a TurboKVCache (dequantize-and-SDPA on CPU)."""
    cache = TurboKVCache(model, ids.shape[1] + max_new + 8, 4, fused=False)
    with torch.inference_mode():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        toks = [int(out.logits[0, -1].argmax())]
        for _ in range(max_new):
            out = model(input_ids=torch.tensor([[toks[-1]]]), past_key_values=cache, use_cache=True)
            toks.append(int(out.logits[0, -1].argmax()))
    return toks


@pytest.mark.parametrize("gamma", [1, 3, 5])
def test_tiny_model_spec_equals_plain_cpu(gamma):
    model = tiny()
    ids = prompt(203)
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 64, landmark=LM, gamma=(1, 3, 5), backend="torch")
    first = int(dec.token)
    plain, _ = dec.generate(48, gamma=0)
    dec.rewind_to(0, first)
    spec, info = dec.generate(48, gamma=gamma)
    assert spec == plain
    assert info["rounds"] < 48 and sum(info["accepted"]) > 0
    for (mk, mv), (mk2, mv2) in zip(dec.landmark_state(), fresh_summaries(dec)):
        assert torch.equal(mk, mk2) and torch.equal(mv, mv2)
    # the decoder's plain step is HF's plain turbo greedy
    assert [first] + plain == eager_turbo_greedy(model, ids, 48)


def test_tiny_model_draft_is_sparse_cpu():
    """The draft really is the landmark view: its tokens differ from dense somewhere on a long-enough cache."""
    model = tiny(seed=1, gain=(4, 8))
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(0, 256, (1, 300), generator=g)
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 64, landmark=LM, gamma=(4,), backend="torch")
    first = int(dec.token)
    plain, _ = dec.generate(40, gamma=0)
    dec.rewind_to(0, first)
    spec, info = dec.generate(40, gamma=4)
    assert spec == plain
    assert min(info["accepted"]) < 4          # some rounds rejected drafts (rollback exercised end to end)


# ------------------------------------------------------------------------------------------------ CUDA
@cuda
@pytest.mark.parametrize("graph", [False, True])
def test_tiny_model_spec_equals_plain_cuda(graph):
    """Triton kernels (landmark draft, exp 23 verify) with and without CUDA graphs vs the plain turbo step."""
    model = tiny(torch.bfloat16, "cuda", layers=3)
    ids = prompt(1500).cuda()
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 96, landmark=lm, gamma=(2, 4, 6), log_margins=True)
    first = int(dec.token)
    plain, _ = dec.generate(64, gamma=0, graph=graph)
    margins = dec.margins[:64].tolist()
    for gamma in (2, 4, 6):
        dec.rewind_to(0, first)
        spec, info = dec.generate(64, gamma=gamma, graph=graph)
        d = next((j for j, (x, y) in enumerate(zip(plain, spec)) if x != y), None)
        assert d is None or margins[d] <= 0.125, (gamma, d, margins[d] if d is not None else None)
        if d is None:
            assert spec == plain
        assert info["rounds"] < 64
        for (mk, mv), (mk2, mv2) in zip(dec.landmark_state(), fresh_summaries(dec)):
            assert torch.equal(mk, mk2) and torch.equal(mv, mv2)


@cuda
def test_graph_plain_matches_eager_hf_turbo_cuda():
    """The decoder's CUDA-graph plain step vs HF eager decoding over a TurboKVCache (fused turbo_decode)."""
    from bigger_bird.attention.turbo_kv import register_attention
    model = tiny(torch.bfloat16, "cuda", layers=3)
    ids = prompt(700).cuda()
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 80, landmark={"C": 32, "sink": 64, "window": 256,
                                                                  "budget": 256}, gamma=(4,), log_margins=True)
    first = int(dec.token)
    plain, _ = dec.generate(48, gamma=0, graph=True)
    margins = dec.margins[:48].tolist()
    old = model.config._attn_implementation
    model.config._attn_implementation = register_attention()
    try:
        cache = TurboKVCache(model, ids.shape[1] + 64, 4)
        with torch.inference_mode():
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            ref = [int(out.logits[0, -1].argmax())]
            for _ in range(48):
                out = model(input_ids=torch.tensor([[ref[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
                ref.append(int(out.logits[0, -1].argmax()))
    finally:
        model.config._attn_implementation = old
    assert ref[0] == first
    d = next((j for j, (x, y) in enumerate(zip(plain, ref[1:])) if x != y), None)
    assert d is None or margins[d] <= 0.125, (d, margins[d] if d is not None else None)


def test_dense_ref_chunked_equals_whole():
    g = torch.Generator().manual_seed(2)
    quant = TurboQuantizer(64, 4, "cpu")
    k, v = torch.randn(2, 90, 64, generator=g), torch.randn(2, 90, 64, generator=g)
    (kc, kn), (vc, vn) = quant.encode(k), quant.encode(v)
    q = torch.randn(3, 4, 64, generator=g)
    blk = (torch.randn(2, 3, 64, generator=g), torch.randn(2, 3, 64, generator=g))
    torch.testing.assert_close(dense_ref(quant, q, kc, kn, vc, vn, 87, 0.2, blk, chunk=7),
                               dense_ref(quant, q, kc, kn, vc, vn, 87, 0.2, blk), atol=1e-5, rtol=1e-5)


def test_probe_reproduces_generation_and_keeps_state():
    model = tiny(gain=(4, 8))
    dec, _ = TurboSelfSpec.from_prefill(model, prompt(150), 40, landmark=LM, gamma=(3,), backend="torch")
    first = int(dec.token)
    plain, _ = dec.generate(24, gamma=0)
    state = [int(x) for x in (dec.length, dec.position, dec.step_i, dec.token)]
    for s in (0, 7, 15):
        assert int(dec.probe(s, plain, first).argmax()) == plain[s]
        assert int(dec.probe(s, plain, first, nxt=plain[s:s + 3], kind="verify").argmax()) == plain[s]
    assert [int(x) for x in (dec.length, dec.position, dec.step_i, dec.token)] == state


def test_eos_inside_a_round_cuts_and_rewinds():
    """An EOS emitted mid-round: output stops at it and the cache ends where plain decoding would stop."""
    model = tiny(gain=(4, 8))
    dec, _ = TurboSelfSpec.from_prefill(model, prompt(150), 60, landmark=LM, gamma=(5,), backend="torch")
    first = int(dec.token)
    plain, _ = dec.generate(40, gamma=0)
    k = next(j for j in range(3, 40) if plain[j] not in plain[:j])     # first occurrence: a clean stop point
    eos = {plain[k]}
    dec.rewind_to(0, first)
    ref, _ = dec.generate(40, eos, gamma=0)
    want = [int(x) for x in (dec.length, dec.position, dec.step_i, dec.token)]
    dec.rewind_to(0, first)
    got, _ = dec.generate(40, eos, gamma=5)
    assert got == ref == plain[:k + 1]
    assert [int(x) for x in (dec.length, dec.position, dec.step_i, dec.token)] == want
    for (mk, mv), (mk2, mv2) in zip(dec.landmark_state(), fresh_summaries(dec)):
        assert torch.equal(mk, mk2) and torch.equal(mv, mv2)


@cuda
@pytest.mark.parametrize("t", [2, 3, 5, 16])
def test_fp8_rows_matches_dequantized_linear(t):
    from experiments.exp_25_self_spec.fp8_rows import fp8_rows, linear, mlp
    from bigger_bird.runtime.fp8 import FP8Linear
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 384, bias=False, device="cuda", dtype=torch.bfloat16)
    f = FP8Linear(lin)
    x = torch.randn(1, t, 512, device="cuda", dtype=torch.bfloat16)
    want = torch.nn.functional.linear(x.float(), f.dequantized().float())
    got = fp8_rows(x, f.weight_fp8.view(torch.uint8), f.weight_scale)
    assert got.shape == (1, t, 384)
    torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(linear(f, x).float(), want, atol=2e-2, rtol=2e-2)
    m = tiny(torch.bfloat16, "cuda").model.layers[0].mlp
    xm = torch.randn(1, t, 256, device="cuda", dtype=torch.bfloat16)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(m, name, FP8Linear(getattr(m, name)))
    torch.testing.assert_close(mlp(m, xm).float(), m(xm).float(), atol=3e-2, rtol=3e-2)


@cuda
def test_tiny_model_spec_fp8_weights_cuda():
    """FP8 weights: verify rows go through fp8_rows, steps through FP8Linear's GEMV."""
    from bigger_bird.runtime.fp8 import install_fp8
    model = install_fp8(tiny(torch.bfloat16, "cuda", layers=3, gain=(4, 8)))
    ids = prompt(1200).cuda()
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    dec, _ = TurboSelfSpec.from_prefill(model, ids, 80, landmark=lm, gamma=(3,), log_margins=True)
    first = int(dec.token)
    plain, _ = dec.generate(48, gamma=0)
    margins = dec.margins[:48].tolist()
    dec.rewind_to(0, first)
    spec, info = dec.generate(48, gamma=3)
    d = next((j for j, (x, y) in enumerate(zip(plain, spec)) if x != y), None)
    assert d is None or margins[d] <= 0.25, (d, margins[d] if d is not None else None)
    assert info["rounds"] < 48


@pytest.mark.parametrize("backend", BACKENDS)
def test_plain_tree_step_equals_plain(backend):
    """Plain decoding through the verify kernel with T = 1 (PLAIN_TREE) gives the plain step's tokens."""
    from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE
    dev, dt = ("cuda", torch.bfloat16) if backend == "triton" else ("cpu", torch.float32)
    model = tiny(dt, dev, gain=(4, 8))
    dec, _ = TurboSelfSpec.from_prefill(model, prompt(300).to(dev), 40, landmark=LM, gamma=(3,), backend=backend,
                                        log_margins=True)
    first = int(dec.token)
    plain, _ = dec.generate(30, gamma=0)
    margins = dec.margins[:30].tolist()
    dec.rewind_to(0, first)
    tree, _ = dec.generate(30, gamma=PLAIN_TREE)
    d = next((j for j, (x, y) in enumerate(zip(plain, tree)) if x != y), None)
    assert d is None or (backend == "triton" and margins[d] <= 0.25)


@cuda
@pytest.mark.parametrize("fp8", [False, True])
def test_rows_linear_is_row_count_invariant(fp8):
    """Row r of a T-row call is bit-identical for every T (the plain step and the verify share projections)."""
    from experiments.exp_25_self_spec.fp8_rows import linear
    from bigger_bird.runtime.fp8 import FP8Linear
    torch.manual_seed(0)
    lin = torch.nn.Linear(768, 520, bias=False, device="cuda", dtype=torch.bfloat16)
    mod = FP8Linear(lin) if fp8 else lin
    x = torch.randn(1, 16, 768, device="cuda", dtype=torch.bfloat16)
    full = linear(mod, x, invariant=True)
    for t in (1, 2, 3, 5, 9, 16):
        part = linear(mod, x[:, :t], invariant=True)
        assert torch.equal(part, full[:, :t]), t
        single = linear(mod, x[:, t - 1:t], invariant=True)
        assert torch.equal(single, full[:, t - 1:t]), t
    want = torch.nn.functional.linear(x.float(), (mod.dequantized() if fp8 else lin.weight).float())
    torch.testing.assert_close(full.float(), want, atol=3e-2, rtol=2e-2)


@cuda
def test_rms_rows_matches_hf_and_is_row_invariant():
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    norm = tiny(torch.bfloat16, "cuda").model.layers[0].input_layernorm
    with torch.no_grad():
        norm.weight.normal_()
    x = torch.randn(1, 7, 256, device="cuda", dtype=torch.bfloat16) * 3
    y = rms_rows(norm, x)
    torch.testing.assert_close(y.float(), norm(x).float(), atol=2e-2, rtol=1e-2)
    for t in range(1, 8):
        assert torch.equal(rms_rows(norm, x[:, t - 1:t]), y[:, t - 1:t])


@cuda
def test_invariant_verify_row0_matches_plain_step():
    """With the invariant kernels, verify row 0 reproduces the plain (exp 23, T = 1) step's logits up to FP32
    attention rounding: far below the BF16 GEMM noise of the stock modules."""
    from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE
    model = tiny(torch.bfloat16, "cuda", layers=3, gain=(4, 8))
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    gaps = {}
    for inv in (True, False):
        dec, _ = TurboSelfSpec.from_prefill(model, prompt(900).cuda(), 64, landmark=lm, gamma=(3,), invariant=inv)
        first = int(dec.token)
        plain, _ = dec.generate(40, gamma=PLAIN_TREE)
        gaps[inv] = max(float((dec.probe(s, plain, first, kind="verify")
                               - dec.probe(s, plain, first, nxt=plain[s:s + 3], kind="verify")).abs().max())
                        for s in (0, 9, 21, 33))
    assert gaps[True] <= gaps[False]
    assert gaps[True] < 0.05, gaps


# ------------------------------------------------------------------------------------------------ causal verify kernel
def _random_cache(hk, cap, d, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    kc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8)
    vc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8)
    kn = (torch.rand(hk, cap, generator=g) * 4 + 1).half()
    vn = (torch.rand(hk, cap, generator=g) * 4 + 1).half()
    kc[:, n:], vc[:, n:] = 255, 255                                 # garbage past the end must never be read
    kn[:, n:], vn[:, n:] = 60000, 60000
    return [x.cuda() for x in (kc, kn, vc, vn)]


@cuda
@pytest.mark.parametrize("t", [1, 4, 7, 16])
def test_causal_decode_matches_reference_and_is_row_invariant(t):
    """causal_decode row r = attention of q[r] over cache keys [0, L0 + r] (FP32 reference), and bit-identical to a
    one-row call at length L0 + r: no dependence on T or the current length."""
    from experiments.exp_25_self_spec.causal_kernel import causal_decode
    hk, h, d, cap, l0 = 2, 8, 64, 5000, 3777
    quant = TurboQuantizer(d, 4, "cuda")
    kc, kn, vc, vn = _random_cache(hk, cap, d, l0 + t)
    q = (torch.randn(t, h, d, generator=torch.Generator().manual_seed(1)) * 2).cuda().bfloat16()
    rot = quant.rot.float().contiguous()
    length = torch.tensor([l0], device="cuda")
    out = causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length)
    for r in range(t):
        ref = dense_ref(quant, q[r:r + 1], kc, kn, vc, vn, l0 + r + 1, d ** -0.5)[0]
        torch.testing.assert_close(out[r].float(), ref.float(), atol=2e-2, rtol=2e-2)
        one = causal_decode(q[r:r + 1], kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5,
                            length=torch.tensor([l0 + r], device="cuda"))
        assert torch.equal(one[0], out[r]), r


@cuda
def test_causal_verify_rows_bit_identical_to_plain_steps():
    """With the invariant linears / norms and the causal kernel, every verify row reproduces the plain one-token
    step at its position bit for bit, so speculative output equals plain greedy exactly (no near-tie exceptions)."""
    from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE
    model = tiny(torch.bfloat16, "cuda", layers=3, gain=(4, 8))
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    dec, _ = TurboSelfSpec.from_prefill(model, prompt(900).cuda(), 96, landmark=lm, gamma=(1, 3, 6))
    assert dec.causal and dec.invariant
    first = int(dec.token)
    plain, _ = dec.generate(60, gamma=PLAIN_TREE)
    for s in (0, 7, 30, 50):
        rows = dec.probe(s, plain, first, nxt=plain[s:s + 6], kind="verify", all_rows=True)
        for r in range(rows.shape[0]):
            one = dec.probe(s + r, plain, first, kind="verify")
            assert torch.equal(rows[r], one), (s, r, float((rows[r] - one).abs().max()))
    for g in (1, 3, 6):
        dec.rewind_to(0, first)
        spec, info = dec.generate(60, gamma=g)
        assert spec == plain, g
        assert sum(info["accepted"]) > 0
