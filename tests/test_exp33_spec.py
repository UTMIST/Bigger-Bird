"""Exp 33 chain speculation (CUDA): lossless vs the plain step, and the graph runtime drafts what the simulator's
drafter math drafts (same window semantics)."""
import pytest
import torch
import torch.nn as nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _target():
    from transformers import LlamaConfig, LlamaForCausalLM
    from bigger_bird.runtime.fp8 import install_fp8
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=512, hidden_size=1024, intermediate_size=2048, num_hidden_layers=8,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    return m


def _drafter(embed, seed=0, sharp=4.0):
    from experiments.exp_33_long_drafter.drafter import DraftConfig, LongDrafter
    torch.manual_seed(seed)
    cfg = DraftConfig(hidden_size=1024, target_hidden_size=1024, intermediate_size=2048, num_attention_heads=8,
                      num_key_value_heads=2, vocab_size=512, draft_vocab_size=256)
    d = LongDrafter(cfg, embed)
    with torch.no_grad():
        for p in d.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.03)
        d.lm_head.weight.mul_(sharp)
        d.d2t.copy_(torch.arange(256))                  # draft id i -> target id 2 i
    return d.to("cuda", torch.bfloat16).eval()


@pytest.mark.parametrize("fp8", [False, True])
def test_chain_spec_is_lossless(fp8):
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    from experiments.exp_33_long_drafter.spec_decode import ChainSpec
    from experiments.exp_33_long_drafter.taps import TapSession
    m = _target()
    ids = torch.randint(0, 512, (1, 640), device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))
    pre, tail = ids[:, :600], ids[0, 600:].tolist()
    dec, _ = FastSpecDecoder.from_prefill(m, pre, 300, gammas=(15,), k_ws=2, sink=128, window=128,
                                          read_kernel="triton", backend="triton")
    sess = TapSession(dec, 200)
    pending = sess.extend(tail)
    ref = sess.decode(60, eos=())
    fed, _, taps = sess.rows()
    rt = DraftRuntime(_drafter(m.model.embed_tokens), 64, fp8=fp8)
    for g in (3, 7, 15):
        dec.rewind_to(len(tail), pending, prev2=tail[-2], prev1=tail[-1])
        cs = ChainSpec(dec, rt, g)
        cs.prime(taps[:len(tail)], fed[:len(tail)], pending)
        out, info = cs.generate(60)
        assert out == ref, g
        assert info["rounds"] >= 1 and info["emitted"] >= 60


def test_runtime_chain_matches_simulator_math():
    """DraftRuntime (ring KV, window W) drafts the same greedy chain as LongDrafter.stable + explicit steps."""
    from experiments.exp_33_long_drafter.drafter import _attend
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    emb = nn.Embedding(512, 1024).to("cuda", torch.bfloat16)
    d = _drafter(emb, seed=1, sharp=8.0)
    S, W, g = 90, 32, 5
    gen = torch.Generator(device="cuda").manual_seed(5)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=gen)
    rt = DraftRuntime(d, W)
    with torch.inference_mode():
        for s in range(0, S, 16):
            c = min(16, S - s)
            rt.advance(taps[s:s + c], ids[1 + s:1 + s + c], torch.tensor([c], device="cuda"))
        chain = rt.chain(g).tolist()
        h0, K0, V0 = d.stable(taps, ids[1:], W)
        assert torch.allclose(rt.last[0].float(), h0[-1].float(), atol=0.05, rtol=0.05)
        tok = int(d.to_target(d.logits(h0[-1]).argmax()))
        want, hid, ks, vs = [tok], h0[-1], [], []
        for s in range(g - 1):
            q, k, v = d.qkv(hid, d.embed(torch.tensor(tok, device="cuda")), torch.tensor(S + s, device="cuda"))
            ks.append(k)
            vs.append(v)
            o = _attend(d, q, torch.cat([K0[S - W:], torch.stack(ks)]), torch.cat([V0[S - W:], torch.stack(vs)]))
            hid = d.post(hid, o)
            tok = int(d.to_target(d.logits(hid).argmax()))
            want.append(tok)
    agree = sum(int(x == y) for x, y in zip(chain, want))
    assert agree >= g - 1, (chain, want)                   # bf16 kernels vs torch: allow one near-tie


def test_runtime_tree_is_ancestor_closed_and_matches_simulator():
    """DraftRuntime.tree: node-indexed parents (< own index, depth = parent depth + 1), the root's top-k children are
    the simulator's, and on a trajectory the runtime tree's accepted depth equals drafter.tree_accept's."""
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    emb = nn.Embedding(512, 1024).to("cuda", torch.bfloat16)
    d = _drafter(emb, seed=2, sharp=8.0)
    S, W, k, D, T = 70, 32, 4, 6, 15
    gen = torch.Generator(device="cuda").manual_seed(6)
    taps = torch.randn(S, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.randint(0, 512, (S + 1,), device="cuda", generator=gen)
    rt = DraftRuntime(d, W)
    with torch.inference_mode():
        for s in range(0, S, 16):
            c = min(16, S - s)
            rt.advance(taps[s:s + c], ids[1 + s:1 + s + c], torch.tensor([c], device="cuda"))
        tok, par, dep = (x.tolist() for x in rt.tree(k, D, T))
        assert len(tok) == T
        for i, (p_, d_) in enumerate(zip(par, dep)):
            assert 0 <= p_ <= i and d_ == (1 if p_ == 0 else dep[p_ - 1] + 1)
        assert max(dep) >= 2
        # the simulator, rooted at p = S (last hidden = row S - 1): truth = the runtime tree's deepest path
        leaf = max(range(T), key=lambda i: dep[i])
        path, j = [], leaf + 1
        while j > 0:
            path.append(tok[j - 1])
            j = par[j - 1]
        path = path[::-1]
        h0, K0, V0 = d.stable(taps, ids[1:], W)
        h0 = torch.cat([h0, h0[-1:]])                               # root p = S uses h0[S - 1]
        truth = torch.full((1, D), -1, dtype=torch.long, device="cuda")
        truth[0, :len(path)] = torch.tensor(path, device="cuda")
        acc = d.tree_accept(h0, K0, V0, torch.tensor([S], device="cuda"), truth, window=W, top_k=k, depth=D, total=T)
        assert int(acc[0]) == len(path)


def test_runtime_fp8_linears_get_dense_rows():
    """The fused FP8 linears read x and `res` as dense rows. A stride-0 `expand` (the tree's k copies of `last`) made
    them read past the tensor: on H100 that memory held NaN, NaN scores won the tree's top-k and the e2e tree accepted
    nothing (job 11715089). Every runtime path must hand them contiguous rows, and the tree must not depend on what
    lies in memory after `last`."""
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    emb = nn.Embedding(512, 1024).to("cuda", torch.bfloat16)
    d = _drafter(emb, seed=2, sharp=8.0)
    gen = torch.Generator(device="cuda").manual_seed(6)
    taps = torch.randn(40, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=gen)
    ids = torch.randint(0, 512, (41,), device="cuda", generator=gen)
    rt = DraftRuntime(d, 32, fp8=True)
    seen = []
    lin = rt.lin_fp8

    def checked(x, w, s, res=None):
        seen.append(x.is_contiguous() and (res is None or res.is_contiguous()))
        return lin(x, w, s, res=res)
    rt.lin_fp8 = checked
    with torch.inference_mode():
        for s in range(0, 40, 16):
            c = min(16, 40 - s)
            rt.advance(taps[s:s + c], ids[1 + s:1 + s + c], torch.tensor([c], device="cuda"))
        want = [x.clone() for x in rt.tree(4, 6, 15)]
        rt.chain(5)
        assert seen and all(seen), "a fused FP8 linear got non-dense rows"
        # same tree with NaN right after `last` in memory
        buf = torch.full((2, rt.last.shape[1]), float("nan"), dtype=rt.last.dtype, device="cuda")
        buf[0] = rt.last[0]
        rt.last = buf[:1]
        got = rt.tree(4, 6, 15)
        assert all(torch.equal(a, b) for a, b in zip(want, got))


def test_chain_spec_acceptance_independent_of_order_warmup_and_stale_out():
    """Exp 31 leak classes on the e2e chain decoder: the acceptance log of an arm is the same whichever arm ran before
    it, with or without graph capture (warmup rounds), and with the true continuation planted in dec.out."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    from experiments.exp_33_long_drafter.spec_decode import ChainSpec
    from experiments.exp_33_long_drafter.taps import TapSession
    m = _target()
    ids = torch.randint(0, 512, (1, 640), device="cuda", generator=torch.Generator(device="cuda").manual_seed(4))
    pre, tail = ids[:, :600], ids[0, 600:].tolist()
    dec, _ = FastSpecDecoder.from_prefill(m, pre, 300, gammas=(15,), k_ws=2, sink=128, window=128,
                                          read_kernel="triton", backend="triton")
    sess = TapSession(dec, 200)
    pending = sess.extend(tail)
    ref = sess.decode(48, eos=())
    fed, _, taps = sess.rows()
    rt = DraftRuntime(_drafter(m.model.embed_tokens, seed=3), 64)

    def run(g, graph, plant=False):
        dec.rewind_to(len(tail), pending, prev2=tail[-2], prev1=tail[-1])
        if plant:
            s = int(dec.step_i)
            with torch.inference_mode():
                dec.out[s:s + len(ref)] = torch.tensor(ref, device="cuda")
        cs = ChainSpec(dec, rt, g)
        cs.prime(taps[:len(tail)], fed[:len(tail)], pending)
        out, info = cs.generate(48, graph=graph)
        assert out == ref
        return info["accepted"]

    a = {g: run(g, True) for g in (3, 7)}
    b = {g: run(g, True) for g in (7, 3)}
    c = {g: run(g, False, plant=True) for g in (3, 7)}
    assert a == b == c


def test_run_e2e_reports_online_and_sim_tpv():
    """spec_decode.run_e2e on a recorded trajectory: online chain arms are lossless and come with the simulator's
    tokens / verify for the same drafter, window and chain (the sim-vs-online check)."""
    from types import SimpleNamespace
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.spec_decode import run_e2e
    from experiments.exp_33_long_drafter.taps import TapSession
    m = _target()
    ids = torch.randint(0, 512, (1, 700), device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
    pre, tail = ids[:, :660], ids[0, 660:].tolist()
    dec, _ = FastSpecDecoder.from_prefill(m, pre, 300, gammas=(15,), k_ws=16, read_kernel="triton", backend="triton")
    sess = TapSession(dec, 200)
    sess.extend(tail)
    gen = sess.decode(40, eos=())
    fed, pred, taps = sess.rows()
    traj = {"fed": fed, "pred": pred, "taps": taps, "segs": list(sess.segs), "meta": {"source": "t", "L": 700},
            "prompt_ids": ids[0].int().cpu()}
    del sess, dec
    d = _drafter(m.model.embed_tokens, seed=1)
    rows = run_e2e(m, None, [traj], d, SimpleNamespace(gammas=[3], fp8=[False], window=64, read_kernel="triton"))
    r = rows[0]
    assert r["ref_equals_recorded"] and r["gen"] == len(gen)
    arm = r["arms"]["chain_g3"]
    assert arm["match"] and arm["tpv_sim"] is not None and arm["tpv"] >= 1.0
