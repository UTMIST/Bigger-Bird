"""Exp 32 split-K FP8 skinny GEMM: row invariance over T = 1..16, determinism, graph replay, accuracy vs exp 31."""
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _w(n, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = (torch.rand(n, generator=g) * 0.02 + 0.005).float()
    return w.view(torch.uint8).to(dev).contiguous(), s.to(dev)


def _ref(x, w, s):
    wf = w.view(torch.float8_e4m3fn).float() * s[:, None]
    return x.float() @ wf.T


CFGS = [None, (32, 128, 4, 4, 3), (64, 256, 3, 4, 4), (16, 128, 8, 4, 2)]   # None = the shape's default plan


@cuda
@pytest.mark.parametrize("cfg", CFGS)
@pytest.mark.parametrize("n,k", [(384, 1024), (200, 1000)])
def test_fp8_linear_row_invariant_deterministic_and_accurate(cfg, n, k):
    from experiments.exp_32_trained_sparse.fp8_gemv import TP, fp8_linear, plan
    dev = torch.device("cuda")
    w, s = _w(n, k, dev, seed=n + k)
    x = torch.randn(TP, k, device=dev, dtype=torch.bfloat16)
    res = torch.randn(TP, n, device=dev, dtype=torch.bfloat16)
    c = None
    if cfg is not None:
        bn, bk, split, warps, stages = cfg
        kch = -(-(-(-k // split)) // bk) * bk
        c = (bn, bk, -(-k // kch), warps, stages, kch)
    full = fp8_linear(x, w, s, cfg=c)
    for t in range(1, TP + 1):
        assert torch.equal(fp8_linear(x[:t], w, s, cfg=c), full[:t]), f"T={t}"
        assert torch.equal(fp8_linear(x[t - 1:t], w, s, cfg=c)[0], full[t - 1])
    for _ in range(5):
        assert torch.equal(fp8_linear(x, w, s, cfg=c), full)
    ref = _ref(x, w, s)
    err = (full.float() - ref).abs().max().item()
    assert err <= 2e-2 * ref.abs().max().item() + 1e-3
    yr = fp8_linear(x, w, s, res=res, cfg=c)
    assert torch.equal(yr, (res.float() + full.float()).to(torch.bfloat16))


@cuda
@pytest.mark.parametrize("cfg", [None, (32, 128, 4, 4, 3)])
def test_fp8_gate_up_matches_exp31_epilogue_and_is_row_invariant(cfg):
    from experiments.exp_32_trained_sparse.fp8_gemv import TP, fp8_gate_up_silu, fp8_linear
    dev = torch.device("cuda")
    n, k = 512, 1024
    wg, sg = _w(n, k, dev, 1)
    wu, su = _w(n, k, dev, 2)
    x = torch.randn(TP, k, device=dev, dtype=torch.bfloat16)
    c = None
    if cfg is not None:
        bn, bk, split, warps, stages = cfg
        c = (bn, bk, split, warps, stages, k // split)
    y = fp8_gate_up_silu(x, wg, sg, wu, su, cfg=c)
    g = fp8_linear(x, wg, sg, cfg=c).float()
    u = fp8_linear(x, wu, su, cfg=c).float()
    assert torch.equal(y, ((g * torch.sigmoid(g)).to(torch.bfloat16).float() * u).to(torch.bfloat16))
    for t in (1, 3, 9, 16):
        assert torch.equal(fp8_gate_up_silu(x[:t], wg, sg, wu, su, cfg=c), y[:t])


@cuda
def test_fp8_linear_cuda_graph_replay_and_error_vs_exp31():
    from experiments.exp_31_fast_spec.fused_rows import fused_linear
    from experiments.exp_32_trained_sparse.fp8_gemv import fp8_linear
    dev = torch.device("cuda")
    n, k = 1024, 4096
    w, s = _w(n, k, dev, 5)
    x = torch.randn(4, k, device=dev, dtype=torch.bfloat16)
    y0 = fp8_linear(x, w, s)                                    # eager first: allocates the tile counters
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fp8_linear(x, w, s)
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y, y0)
    ref = _ref(x, w, s)
    old = fused_linear(x, w, s)
    e_new = (y0.float() - ref).abs().mean().item()
    e_old = (old.float() - ref).abs().mean().item()
    assert e_new <= 1.05 * e_old + 1e-6, (e_new, e_old)


@cuda
def test_decoder_splitk_linear_spec_matches_direct():
    """Exp32Decoder with linear="splitk" on an FP8-installed tiny model: chain spec == direct and lossless chain ==
    dense token for token (the split-K GEMM keeps rows bit-identical across T)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
    from experiments.exp_32_trained_sparse.drafter import CompactEagleDrafter
    from experiments.exp_32_trained_sparse.prefix_attend import prefix_mask, sort_kv_heads
    from bigger_bird.runtime.fp8 import install_fp8
    dev = torch.device("cuda")
    torch.manual_seed(5)
    cfg = LlamaConfig(vocab_size=512, hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=2048)
    model = LlamaForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16).eval()
    sorted_alpha, _ = sort_kv_heads(model, torch.rand(4, 2))
    install_fp8(model)
    hd = prefix_mask(sorted_alpha, 0.5)
    drafter = CompactEagleDrafter(hidden_size=512, d_draft=128, n_q=4, n_kv=2, head_dim=32, mlp_dim=256,
                                  tap_layers=(0, 2, 3), max_local_pos=128).to(device=dev, dtype=torch.bfloat16).eval()
    ids = torch.randint(3, 500, (1, 700), device=dev)
    runs = {}
    for name, mode in [("direct", "duo_direct"), ("chain", ("duo_chain", 3)), ("dense", "dense_direct"),
                       ("lchain", ("lossless_chain", 3))]:
        dec, _ = Exp32Decoder.from_prefill(model, ids, 96, head_dense=hd, sink=128, window=128, drafter=drafter,
                                           backend="cuda", attn="prefix", linear="splitk")
        assert dec.fw[0].s_qkv is not None                     # FP8 weights -> the split-K path is in use
        runs[name] = dec.generate(40, mode=mode, graph=True)[0]
    assert runs["chain"] == runs["direct"]
    assert runs["lchain"] == runs["dense"]


@cuda
def test_fp8_counters_per_stream_concurrent_launches_and_clean():
    """Split-K tile semaphores: launches on two streams at once (default per-stream counters, and explicit
    per-caller SplitKCounters) give the serial results, and every counter is back to 0 afterwards. Eager launches
    rarely overlap, so this does not reproduce the shared-counter race (a deliberately shared instance gave 0/800
    wrong on the 3080); the per-stream / per-caller split avoids it by construction."""
    from experiments.exp_32_trained_sparse.fp8_gemv import SplitKCounters, default_counters, fp8_linear
    dev = torch.device("cuda")
    n, k = 2048, 4096
    cfg = (32, 128, 8, 4, 3, 512)                                 # 64 tiles x 8 splits: the counters are busy
    ws = [_w(n, k, dev, seed=i) for i in range(2)]
    xs = [torch.randn(4, k, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    want = [fp8_linear(xs[i], *ws[i], cfg=cfg) for i in range(2)]
    torch.cuda.synchronize()
    for own in (False, True):
        cnts = [SplitKCounters(dev) for _ in range(2)] if own else [None, None]
        streams = [torch.cuda.Stream() for _ in range(2)]
        outs = [[], []]
        for _ in range(50):
            for i in range(2):
                with torch.cuda.stream(streams[i]):
                    outs[i].append(fp8_linear(xs[i], *ws[i], cfg=cfg, counters=cnts[i]))
        torch.cuda.synchronize()
        for i in range(2):
            assert all(torch.equal(o, want[i]) for o in outs[i]), (own, i)
            c = cnts[i] if own else None
            if c is None:
                with torch.cuda.stream(streams[i]):
                    c = default_counters(dev)
            assert c.clean()
    c = SplitKCounters(dev)
    c.buf[:3] = 5                                                 # e.g. a host-side abort between launches
    assert not c.clean()
    c.reset()
    assert c.clean()
    assert torch.equal(fp8_linear(xs[0], *ws[0], cfg=cfg, counters=c), want[0])


class _Norm(torch.nn.Module):
    def __init__(self, k, dev, eps=1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter((torch.rand(k, device=dev) + 0.5).to(torch.bfloat16), requires_grad=False)
        self.variance_epsilon = eps


@cuda
@pytest.mark.parametrize("kind,cfg", [("lin", None), ("lin", (32, 128, 4, 4, 3)), ("gate_up", None),
                                      ("gate_up", (32, 128, 2, 4, 3))])
def test_fp8_fused_rmsnorm_row_invariant_and_matches_unfused(kind, cfg):
    """norm=(weight, eps) fuses LlamaRMSNorm into the GEMV: row-invariant over T = 1..16, deterministic, equal to
    rms_rows + the unfused kernel up to the sum-of-squares reduction order, and no less accurate vs an fp64 reference."""
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    from experiments.exp_32_trained_sparse.fp8_gemv import TP, fp8_gate_up_silu, fp8_linear
    dev = torch.device("cuda")
    n, k = 384, 1024
    w, s = _w(n, k, dev, 3)
    w2, s2 = _w(n, k, dev, 4)
    nm = _Norm(k, dev)
    c = None
    if cfg is not None:
        bn, bk, split, warps, stages = cfg
        kch = -(-(-(-k // split)) // bk) * bk
        c = (bn, bk, -(-k // kch), warps, stages, kch)
    x = (torch.randn(TP, k, device=dev) * 3).to(torch.bfloat16)
    if kind == "lin":
        f = lambda xx, norm=None: fp8_linear(xx, w, s, cfg=c, norm=norm)
    else:
        f = lambda xx, norm=None: fp8_gate_up_silu(xx, w, s, w2, s2, cfg=c, norm=norm)
    norm = (nm.weight, nm.variance_epsilon)
    full = f(x, norm)
    for t in range(1, TP + 1):
        assert torch.equal(f(x[:t], norm), full[:t]), f"T={t}"
    assert torch.equal(f(x, norm), full)
    unfused = f(rms_rows(nm, x))
    xd = x.double()
    xn = (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + nm.variance_epsilon)) * nm.weight.double()
    wd = w.view(torch.float8_e4m3fn).double() * s.double()[:, None]
    if kind == "lin":
        ref = xn @ wd.T
    else:
        wd2 = w2.view(torch.float8_e4m3fn).double() * s2.double()[:, None]
        ref = torch.nn.functional.silu(xn @ wd.T) * (xn @ wd2.T)
    e_f = (full.double() - ref).abs().mean().item()
    e_u = (unfused.double() - ref).abs().mean().item()
    assert e_f <= 1.05 * e_u + 1e-6, (e_f, e_u)
    assert (full.float() - unfused.float()).abs().max().item() <= 0.05 * ref.abs().max().item()
