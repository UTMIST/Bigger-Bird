"""Exp 33 taps (CUDA): the tapped forward reproduces exp 31's plain step exactly (tokens and the 4-bit K / V it
writes), and its taps are the hidden states entering layers (2, L // 2, L - 3)."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=512, hidden_size=1024, intermediate_size=2048, num_hidden_layers=8,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    from bigger_bird.runtime.fp8 import install_fp8
    install_fp8(m)
    return m


@pytest.mark.parametrize("read_kernel", ["cuda", "triton"])
def test_tap_session_matches_plain_step(read_kernel):
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import TapSession, tap_layers_for
    m = _tiny()
    g = torch.Generator(device="cuda").manual_seed(1)
    ids = torch.randint(0, 512, (1, 700), device="cuda", generator=g)
    pre, ext = ids[:, :600], ids[0, 600:].tolist()
    dec, _ = FastSpecDecoder.from_prefill(m, pre, 200, gammas=(4,), k_ws=2, sink=128, window=128,
                                          read_kernel=read_kernel, backend="triton")
    first = int(dec.token)
    p2, p1 = int(pre[0, -2]), int(pre[0, -1])
    n0 = int(dec.length)
    # reference: exp 31's own extend + plain greedy steps
    tok_ref = dec.extend(ext)
    ref, _ = dec.generate(40, gamma=0, graph=True)
    span = slice(n0, n0 + len(ext) + 40)
    kv_ref = [t[:, span].clone() for t in (dec.kc[3], dec.kn[3], dec.vc[3], dec.vn[3])]
    dec.rewind_to(0, first, prev2=p2, prev1=p1)
    sess = TapSession(dec, 300)
    assert sess.extend(ext) == tok_ref
    out = sess.decode(40, eos=())
    assert out == ref
    kv = [t[:, span] for t in (dec.kc[3], dec.kn[3], dec.vc[3], dec.vn[3])]
    for a, b in zip(kv, kv_ref):
        assert torch.equal(a, b)
    fed, pred, taps = sess.rows()
    assert fed[:len(ext)].tolist() == ext and pred[len(ext):].tolist() == ref
    assert sess.segs == [(len(ext), len(ext) + 39)]
    assert fed[len(ext)].item() == tok_ref and fed[len(ext) + 1:].tolist() == ref[:-1]
    # taps vs HF hidden states (dense bf16 attention, so only close: the cache here is 4-bit)
    full = torch.cat([ids[0], torch.tensor([tok_ref] + ref[:-1], device="cuda")])[None]
    with torch.no_grad():
        hs = m(full, output_hidden_states=True).hidden_states
    for j, li in enumerate(tap_layers_for(8)):
        a = taps[:, j].float().cuda()
        b = hs[li][0, 600:600 + taps.shape[0]].float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        assert cos.min() > 0.9, (li, float(cos.min()))


def test_tap_session_eos_rewind():
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import TapSession
    m = _tiny()
    ids = torch.randint(0, 512, (1, 300), device="cuda", generator=torch.Generator(device="cuda").manual_seed(2))
    dec, _ = FastSpecDecoder.from_prefill(m, ids[:, :250], 200, gammas=(4,), k_ws=2, sink=128, window=128,
                                          read_kernel="cuda", backend="triton")
    first = int(dec.token)
    p2, p1 = int(ids[0, 248]), int(ids[0, 249])
    sess = TapSession(dec, 200)
    sess.extend(ids[0, 250:].tolist())
    free = sess.decode(30, eos=())
    eos = free[9]                          # pretend the 10th generated token is EOS
    first_hit = free.index(eos)
    dec.rewind_to(0, first, prev2=p2, prev1=p1)
    sess.reset()
    sess.extend(ids[0, 250:].tolist())
    out = sess.decode(30, eos=(eos,))
    assert out == free[:first_hit + 1]
    assert sess.n == 50 + first_hit + 1 and int(dec.token) == eos
    more = sess.decode(5, eos=())          # continuing after the rewind equals the free run
    assert more == free[first_hit + 1:first_hit + 6]


def test_bench_verify_synthetic_kv_runs():
    """The verify microbench needs no prefill: random codes in a full-length TurboKV cache, graph-timed."""
    from experiments.exp_33_long_drafter.bench_draft import bench_verify
    res = bench_verify([4096], [1, 16], ["triton"], model=_tiny())
    assert [r["T"] for r in res] == [1, 16] and all(r["ms"] and r["ms"] > 0 for r in res)


def test_tap_session_topk_keeps_argmax():
    """Recording the target's top-k logits does not change tokens; top-1 id = argmax."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import TapSession
    m = _tiny()
    ids = torch.randint(0, 512, (1, 660), device="cuda", generator=torch.Generator(device="cuda").manual_seed(2))
    pre, ext = ids[:, :600], ids[0, 600:].tolist()
    outs, tps = [], []
    for k in (0, 8):
        dec, _ = FastSpecDecoder.from_prefill(m, pre, 200, gammas=(4,), k_ws=2, sink=128, window=128,
                                              read_kernel="triton", backend="triton")
        sess = TapSession(dec, 200, topk=k, extra_taps=(5,) if k else ())
        sess.extend(ext)
        outs.append(sess.decode(30, eos=()))
        tps.append(sess.rows()[2])
        if k:
            tv, ti = sess.top_rows()
            _, pred, _ = sess.rows()
            assert ti.shape == (sess.n, 8)
            assert ((ti[:, 0] == pred) | (tv[:, 0] == tv[:, 1])).all()           # top-1 = argmax up to exact ties
            assert (tv[:, :-1] >= tv[:, 1:]).all()
    assert outs[0] == outs[1]
    assert tps[1].shape[1] == 4 and torch.equal(tps[0], tps[1][:, :3])          # extra taps appended after EAGLE's
