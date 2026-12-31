"""Exp 25 fast causal read (experiments/exp_25_self_spec/fast_read.py): the CUDA mma kernel behind
TurboSelfSpec(read_kernel="cuda").

  * the dimension permutations folded into the rotation matrices are permutations (CPU);
  * every row matches FP32 reference attention over keys [0, L0 + r], no less accurately than the Triton
    causal_decode (CUDA);
  * row invariance: each row of a T-row call is bit-identical to a one-row call at its length, for T = 1..16 and
    head dims 64 / 128, also across the MT = 1 / MT = 2 / two-row-block configurations (CUDA);
  * end to end on a tiny random Llama: verify rows bit-identical to plain steps and speculative output == plain
    greedy, with the fast read in both (CUDA).
"""
import pytest
import torch

from experiments.exp_25_self_spec.turbo_self_spec import TurboSelfSpec, dense_ref
from bigger_bird.attention.turbo_kv import TurboQuantizer

CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
cuda = pytest.mark.skipif(not CUDA, reason="CUDA sm_80+ required")


def test_perms_are_permutations():
    from experiments.exp_25_self_spec.fast_read import perms
    for d in (64, 128):
        qp, op = perms(d)
        assert sorted(qp.tolist()) == list(range(d)) and sorted(op.tolist()) == list(range(d))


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
@pytest.mark.parametrize("d,hk,h", [(128, 8, 32), (64, 2, 8)])
@pytest.mark.parametrize("t", [1, 3, 4, 5, 8, 9, 16])
def test_fast_read_matches_reference_and_is_row_invariant(d, hk, h, t):
    from experiments.exp_25_self_spec.causal_kernel import causal_decode
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    cap, l0 = 6151, 4093                                             # odd capacity: unaligned norm rows
    quant = TurboQuantizer(d, 4, "cuda")
    kc, kn, vc, vn = _random_cache(hk, cap, d, l0 + t)
    q = (torch.randn(t, h, d, generator=torch.Generator().manual_seed(1)) * 2).cuda()     # FP32 out: no BF16 cast
    rot = quant.rot.float().contiguous()
    length = torch.tensor([l0], device="cuda")
    kw = dict(scale=d ** -0.5, length=length)
    new = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, **kw)
    old = causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, **kw)
    err_new, err_old = [], []
    for r in range(t):
        ref = dense_ref(quant, q[r:r + 1].double(), kc, kn, vc, vn, l0 + r + 1, d ** -0.5)[0]
        err_new.append(float((new[r].double() - ref).abs().max()))
        err_old.append(float((old[r].double() - ref).abs().max()))
        one = fast_causal_decode(q[r:r + 1], kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5,
                                 length=torch.tensor([l0 + r], device="cuda"))
        assert torch.equal(one[0], new[r]), (r, float((one[0] - new[r]).abs().max()))
    assert max(err_new) < 2e-3, err_new
    assert max(err_new) <= 1.5 * max(err_old) + 1e-5, (err_new, err_old)


@cuda
def test_fast_read_rows_equal_across_t():
    """Row r of every T-row call (T = r + 1 .. 16) is the same bits: MT = 1 (T <= 4), MT = 2 (T <= 8) and two row
    blocks (T > 8) all compute a row identically."""
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    d, hk, h, cap, l0 = 128, 8, 32, 3001, 1500
    quant = TurboQuantizer(d, 4, "cuda")
    kc, kn, vc, vn = _random_cache(hk, cap, d, l0 + 16, seed=3)
    q = torch.randn(16, h, d, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()
    rot = quant.rot.float().contiguous()
    length = torch.tensor([l0], device="cuda")
    outs = {t: fast_causal_decode(q[:t], kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length)
            for t in range(1, 17)}
    for t in range(1, 17):
        for r in range(t):
            assert torch.equal(outs[t][r], outs[16][r]), (t, r)


@cuda
def test_fast_read_ignores_codes_past_the_rows_limit():
    """Changing cache slots past L0 + T must not change any row (zero-filled / masked), and changing slot L0 + r
    changes rows >= r only."""
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    d, hk, h, cap, l0, t = 128, 4, 16, 4000, 2999, 5
    quant = TurboQuantizer(d, 4, "cuda")
    kc, kn, vc, vn = _random_cache(hk, cap, d, l0 + t, seed=5)
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(4)).cuda().bfloat16()
    rot = quant.rot.float().contiguous()
    length = torch.tensor([l0], device="cuda")
    f = lambda: fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length)
    base = f()
    kc[:, l0 + t:], vc[:, l0 + t:] = 0, 0
    kn[:, l0 + t:], vn[:, l0 + t:] = float("nan"), float("nan")
    assert torch.equal(f(), base)
    kc[:, l0 + 2] ^= 0x5A
    vc[:, l0 + 2] ^= 0xA5
    out = f()
    assert torch.equal(out[:2], base[:2])
    assert not torch.equal(out[2:], base[2:])


# ------------------------------------------------------------------------------------------------ end to end
def _tiny(seed=0, layers=3, gain=(4, 8)):
    """Tiny random Llama with head dim 128 and 4 query heads per KV head (Nemotron / Llama-8B's GQA shape)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=256, hidden_size=512, intermediate_size=1024, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=1, max_position_embeddings=4096)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            a = layer.self_attn
            for w, s in ((a.q_proj, gain[0]), (a.k_proj, gain[0]), (a.v_proj, gain[1]), (a.o_proj, gain[1])):
                w.weight.mul_(s)
    return model.to("cuda", torch.bfloat16)


def _prompt(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (1, n), generator=g)


@cuda
@pytest.mark.parametrize("hd", [128, 64])
def test_fast_read_verify_rows_and_spec_equal_plain(hd):
    """read_kernel="cuda": every verify row reproduces the plain one-token step at its position bit for bit, and
    speculative output (gamma 1 / 3 / 6 / 9, i.e. MT 1, MT 2 and two row blocks at 4 heads per KV head) equals
    plain greedy exactly."""
    from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE
    model = _tiny() if hd == 128 else _tiny_d64()
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    dec, _ = TurboSelfSpec.from_prefill(model, _prompt(900).cuda(), 120, landmark=lm, gamma=(1, 3, 6, 9),
                                        read_kernel="cuda")
    assert dec.causal and dec.invariant and dec.read_kernel == "cuda"
    first = int(dec.token)
    plain, _ = dec.generate(60, gamma=PLAIN_TREE)
    for s in (0, 7, 30, 45):
        rows = dec.probe(s, plain, first, nxt=plain[s:s + 9], kind="verify", all_rows=True)
        for r in range(rows.shape[0]):
            one = dec.probe(s + r, plain, first, kind="verify")
            assert torch.equal(rows[r], one), (s, r, float((rows[r] - one).abs().max()))
    for g in (1, 3, 6, 9):
        dec.rewind_to(0, first)
        spec, info = dec.generate(60, gamma=g)
        assert spec == plain, g
        assert sum(info["accepted"]) > 0


def _tiny_d64():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            a = layer.self_attn
            for w, s in ((a.q_proj, 4), (a.k_proj, 4), (a.v_proj, 8), (a.o_proj, 8)):
                w.weight.mul_(s)
    return model.to("cuda", torch.bfloat16)


@cuda
def test_fast_read_plain_matches_triton_read_closely():
    """The two read kernels round differently but agree to attention-rounding precision: plain greedy logits of the
    first steps are within BF16 noise."""
    from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE
    model = _tiny()
    lm = {"C": 32, "sink": 64, "window": 256, "budget": 256}
    logits = {}
    for rk in ("triton", "cuda"):
        dec, _ = TurboSelfSpec.from_prefill(model, _prompt(700, seed=1).cuda(), 32, landmark=lm, gamma=(3,),
                                            read_kernel=rk)
        first = int(dec.token)
        plain, _ = dec.generate(12, gamma=PLAIN_TREE)
        logits[rk] = (plain, dec.probe(5, plain, first, kind="verify"))
    assert logits["triton"][0][:6] == logits["cuda"][0][:6]
    assert float((logits["triton"][1] - logits["cuda"][1]).abs().max()) < 0.1
