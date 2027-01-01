"""exp 30 LaunchDecoder (PDL + fused attention merge + fused head/finish) vs the exp 22 fused step.

The PDL switch, the in-kernel split-K merge and the fused head/finish change launch structure only, so outputs must be
bit-identical to exp 22's FusedDecoder: same greedy tokens, same residual stream, same K/V cache, inside a CUDA graph.
On sm < 90 PDL must fall back to the plain exp 22 kernels (requested PDL warns). The CUDA tests run on any GPU; the
PDL-active branch only runs on sm90+."""
import warnings

import pytest
import torch

from tests.test_rd_attention_gqa import DEV, tiny_llama

cuda = pytest.mark.skipif(DEV != "cuda", reason="Triton kernels need CUDA")
N = 600


# ------------------------------------------------------------------------------------------------ CPU: launch policy
def test_resolve_pdl_fallback(monkeypatch):
    from experiments.exp_30_launch import launch_policy as lp
    monkeypatch.setattr(lp, "pdl_supported", lambda device=None: False)
    assert lp.resolve_pdl(None) is False
    assert lp.resolve_pdl(False) is False
    with pytest.warns(UserWarning, match="falling back"):
        assert lp.resolve_pdl(True) is False
    monkeypatch.setattr(lp, "pdl_supported", lambda device=None: True)
    assert lp.resolve_pdl(None) is True
    assert lp.resolve_pdl(False) is False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lp.resolve_pdl(True) is True


def test_opts_launch_kwargs():
    from experiments.exp_30_launch.launch_policy import Opts
    assert Opts().kw() == {}
    assert Opts(pdl=False, early=True).early is False          # no trigger placement without PDL
    o = Opts(pdl=True, early=True, prefetch=True)
    assert o.kw() == {"launch_pdl": True} and o.early and o.prefetch


def test_pdl_not_supported_before_sm90(monkeypatch):
    from experiments.exp_30_launch import launch_policy as lp
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 6))
    assert lp.pdl_supported() is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert lp.pdl_supported() is lp.HAVE_GDC


# ---------------------------------------------------------------------------------------------------- CUDA: exactness
def _filled(model, cls, **kw):
    torch.manual_seed(3)
    dec = cls(model, N + 256, **kw)
    with torch.inference_mode():
        for k, v in zip(dec.k, dec.v):
            k[:, :N].normal_()
            v[:, :N].normal_()
        dec.length.fill_(N)
        dec.position.fill_(N)
        dec.step_i.zero_()
        dec.feed(7)
    return dec


def _run(dec, steps=24, graph=True):
    with torch.inference_mode():
        if graph:
            dec.capture()
        dec.run(steps, graph=graph)
        torch.cuda.synchronize()
    return dec.generated()


VARIANTS = [dict(fuse_attn=False, fuse_head=False), dict(fuse_attn=True, fuse_head=False),
            dict(fuse_attn=False, fuse_head=True), dict(fuse_attn=True, fuse_head=True),
            dict(fuse_attn=True, fuse_head=True, prefetch=True), dict(fuse_attn=True, fuse_head=True, early=True)]


@cuda
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("kw", VARIANTS, ids=lambda kw: "-".join(k for k, v in kw.items() if v) or "plain")
def test_launch_decoder_bit_identical_to_fused(kw, fp8):
    from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
    from experiments.exp_30_launch.pdl_decode import LaunchDecoder
    model = tiny_llama()
    if fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    ref = _filled(model, FusedDecoder)
    want = _run(ref)
    dec = _filled(model, LaunchDecoder, **kw)
    got = _run(dec)
    assert got == want
    assert torch.equal(dec.hbuf, ref.hbuf)
    assert torch.equal(dec.kall, ref.kall) and torch.equal(dec.vall, ref.vall)
    assert torch.equal(dec.obuf, ref.obuf)
    assert int(dec.cnt_attn.abs().sum()) == 0 and int(dec.cnt_head) == 0      # tickets reset by the last program
    assert dec.kernels_per_token() == 2 * (5 if kw["fuse_attn"] else 6) + (1 if kw["fuse_head"] else 2)


@cuda
def test_launch_decoder_eager_equals_graph():
    from experiments.exp_30_launch.pdl_decode import LaunchDecoder
    model = tiny_llama()
    eager = _run(_filled(model, LaunchDecoder), graph=False)
    graph = _run(_filled(model, LaunchDecoder), graph=True)
    assert eager == graph and len(graph) == 24


@cuda
def test_launch_decoder_is_greedy():
    from tests.test_exp22_decode import assert_greedy
    from experiments.exp_30_launch.pdl_decode import LaunchDecoder
    model = tiny_llama()
    assert_greedy(model, _run(_filled(model, LaunchDecoder)))


@cuda
def test_requested_pdl_falls_back_or_runs():
    """pdl=True: on sm < 90 warns and runs the plain kernels; on sm90+ runs with PDL. Same tokens either way."""
    from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
    from experiments.exp_30_launch.launch_policy import pdl_supported
    from experiments.exp_30_launch.pdl_decode import LaunchDecoder
    model = tiny_llama()
    want = _run(_filled(model, FusedDecoder))
    if pdl_supported():
        dec = _filled(model, LaunchDecoder, pdl=True)
        assert dec.opts.pdl
    else:
        with pytest.warns(UserWarning, match="falling back"):
            dec = _filled(model, LaunchDecoder, pdl=True)
        assert not dec.opts.pdl and dec.opts.kw() == {}
    assert _run(dec) == want


@cuda
@pytest.mark.skipif(DEV != "cuda" or torch.cuda.get_device_capability() < (9, 0), reason="PDL needs sm90+")
@pytest.mark.parametrize("early", [False, True])
def test_pdl_active_bit_identical(early):
    from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
    from experiments.exp_30_launch.pdl_decode import LaunchDecoder
    model = tiny_llama()
    ref = _filled(model, FusedDecoder)
    want = _run(ref, 48)
    dec = _filled(model, LaunchDecoder, pdl=True, early=early, prefetch=True)
    assert _run(dec, 48) == want
    assert torch.equal(dec.hbuf, ref.hbuf) and torch.equal(dec.kall, ref.kall)


@cuda
@pytest.mark.parametrize("n", [1, 63, 4097])
def test_fused_attention_kernel_bit_identical(n):
    """In-kernel last-split merge == exp 22 partial + merge kernels, including partly empty splits."""
    from experiments.exp_22_decode_speed import fused_kernels as fk
    from experiments.exp_30_launch import pdl_kernels as pk
    torch.manual_seed(0)
    hk, g, d, cap = 8, 4, 128, 8192
    q = torch.randn(hk * g * d, device=DEV, dtype=torch.bfloat16)
    kc = torch.randn(hk, cap, d, device=DEV, dtype=torch.bfloat16)
    vc = torch.randn(hk, cap, d, device=DEV, dtype=torch.bfloat16)
    length = torch.tensor([n - 1], device=DEV)
    splits, split_len = fk.attn_splits(cap, hk, q.device)
    bufs = lambda: (torch.empty(hk * splits * g, device=DEV), torch.empty(hk * splits * g, device=DEV),
                    torch.empty(hk * splits * g, d, device=DEV), torch.empty_like(q))
    pm, pl, po, want = bufs()
    fk.attention(q, kc, vc, length, pm, pl, po, want, splits=splits, split_len=split_len, groups=g, scale=0.088)
    pm, pl, po, got = bufs()
    cnt = torch.zeros(hk, device=DEV, dtype=torch.int32)
    for _ in range(3):                                # counters must reset for repeated use
        pk.attention(q, kc, vc, length, pm, pl, po, got, splits=splits, split_len=split_len, groups=g, scale=0.088,
                     cnt=cnt)
        torch.cuda.synchronize()
        assert torch.equal(got, want)
    assert int(cnt.abs().sum()) == 0


@cuda
def test_graph_generate_hook_matches_hf_generate():
    from bigger_bird.attention import graph_decode as gd
    from experiments.exp_30_launch.pdl_decode import LaunchDecoder
    model = tiny_llama()
    torch.manual_seed(5)
    ids = torch.randint(0, 512, (1, 300), device=DEV)
    with torch.inference_mode():
        want = model.generate(ids, max_new_tokens=24, do_sample=False, min_new_tokens=24)[0, 300:].tolist()
    gd.set_decoder_class(LaunchDecoder)
    try:
        got, *_ = gd.graph_generate(model, ids, 24)
    finally:
        gd.set_decoder_class(None)
    assert got[:24] == want
