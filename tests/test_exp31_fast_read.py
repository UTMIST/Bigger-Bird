"""CUDA tests for extended fast_read (UM=2, MT=2 UM=2, tree masks, block-max harvesting, LSE output)
and FastSpecDecoder(read_kernel='cuda') bit-exactness + multi-turn extend."""
import math
import pytest
import torch

CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
cuda = pytest.mark.skipif(not CUDA, reason="CUDA sm_80+ required")


def _make_cache(hk, cap, d, n, seed=0):
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    g = torch.Generator(device="cpu").manual_seed(seed)
    quant = TurboQuantizer(d, 4, "cuda", seed=0)
    kc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8).cuda()
    vc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8).cuda()
    kn = (torch.rand(hk, cap, generator=g) * 3 + 1).half().cuda()
    vn = (torch.rand(hk, cap, generator=g) * 3 + 1).half().cuda()
    kc[:, n:], vc[:, n:] = 255, 255
    kn[:, n:], vn[:, n:] = 60000, 60000
    return quant, kc, kn, vc, vn


@cuda
@pytest.mark.parametrize("d,hk,h", [(128, 8, 32), (64, 2, 8)])
@pytest.mark.parametrize("tile_mode", ["v8", "um2", "coop", "coop2"])
def test_fast_read_modes_bit_identical_and_harvest_lse(d, hk, h, tile_mode):
    from experiments.exp_25_self_spec.fast_read import BS, fast_causal_decode
    from experiments.exp_31_fast_spec.verify_kernel import combine_residual_tail, compute_residual_tail, ws_attend
    from tests.test_exp31_kernels import _dense_causal_ref

    l0, t = 2048, 16
    cap = l0 + t + 32
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=13)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(7)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")

    # Baseline T=1 per row vs tile_mode T=16 with harvest + lse
    out16, bmax, lse16 = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                            harvest=True, return_lse=True, tile_mode=tile_mode)
    if tile_mode not in ("coop", "coop2"):
        out16_v8 = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, tile_mode="v8")
        assert torch.equal(out16, out16_v8), f"{tile_mode} differs from v8!"

    # Strict row invariance vs T=1 in the same mode
    for r in (0, 3, 7, 11, 15):
        out1 = fast_causal_decode(q[r:r + 1], kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                  length=torch.tensor([l0 + r], dtype=torch.int64, device="cuda"), tile_mode=tile_mode)
        assert torch.equal(out16[r], out1[0]), f"row {r} mismatch for {tile_mode}"

    # Verify output, harvested blk_max, and lse against FP32 reference
    ref, s_ref = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale)
    assert (out16.float() - ref.float()).abs().max().item() < 2e-2
    log2e = 1.4426950408889634
    nblk = l0 // BS
    s_l2 = (s_ref[:, :, :, :nblk * BS] * log2e).view(t, hk, h // hk, nblk, BS)
    ref_bmax = s_l2.amax(dim=(2, 4))
    assert (bmax[:, :, :nblk] - ref_bmax).abs().max().item() < 6e-2

    ref_lse = torch.logsumexp(s_ref, dim=-1).view(t, h) * log2e
    assert (lse16 - ref_lse).abs().max().item() < 6e-2

    # Verify 1-vector residual tail reconstruction with fast_read's lse + fused combine_residual_tail
    ws_blks = torch.tensor([[2, 4] for _ in range(hk)], dtype=torch.int32, device="cuda")
    o_ws, lse_ws = ws_attend(q[:1], kc, kn, vc, vn, ws_blks, quant.c_list, rot, scale=scale, length=length,
                             sink=128, window=256, blk_size=BS, return_lse=True)
    lt, vt = compute_residual_tail(out16[0], lse16[0], o_ws[0], lse_ws[0])
    o_rec = combine_residual_tail(o_ws, lse_ws, lt, vt)
    assert (o_rec.float() - out16[:1].float()).abs().max().item() < 2e-2


@cuda
@pytest.mark.parametrize("tile_mode", ["v8", "coop", "coop2"])
def test_fast_read_tree_mask(tile_mode):
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    from tests.test_exp31_kernels import _dense_causal_ref

    d, hk, h, l0, t = 128, 4, 16, 1024, 12
    cap = l0 + t + 32
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=19)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(9)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")

    # 1) Causal ancestor mask must be bit-identical to anc=None
    causal_anc = torch.tensor([(1 << (i + 1)) - 1 for i in range(t)], dtype=torch.int64, device="cuda")
    o_chain = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, tile_mode=tile_mode)
    o_tree_c = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, anc=causal_anc,
                                  tile_mode=tile_mode)
    assert torch.equal(o_chain, o_tree_c), f"causal tree mask not bit-identical for {tile_mode}"

    # 2) Arbitrary branching tree matches FP32 ref
    parents = [-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 7, 10]
    anc = []
    for i in range(t):
        m, c = 0, i
        while c >= 0:
            m |= 1 << c
            c = parents[c]
        anc.append(m)
    anc_t = torch.tensor(anc, dtype=torch.int64, device="cuda")
    o_tree = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, anc=anc_t,
                                tile_mode=tile_mode)
    ref, _ = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale, anc=anc_t)
    assert (o_tree.float() - ref.float()).abs().max().item() < 2e-2


@cuda
def test_fast_spec_decoder_cuda_read_bit_identical_and_extend():
    from transformers import LlamaConfig, LlamaForCausalLM
    from bigger_bird.runtime.fp8 import install_fp8
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=256, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=1, max_position_embeddings=4096)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    ids = torch.randint(0, 256, (1, 600), dtype=torch.long, device="cuda")
    dec, _ = FastSpecDecoder.from_prefill(m, ids, max_new=128, gammas=(4, 8, 12), k_ws=2, sink=128, window=128,
                                          read_kernel="cuda", tile_mode="coop2", residual_tail=True)
    first = int(dec.token)
    p2, p1 = int(ids[0, -2]), int(ids[0, -1])
    ref, _ = dec.generate(24, gamma=0, graph=True)
    for g in (4, 8, 12):
        dec.rewind_to(0, first, prev2=p2, prev1=p1)
        spec, _ = dec.generate(24, gamma=g, graph=True)
        assert spec == ref, f"chain g={g} mismatch with read_kernel='cuda'"
    dec.rewind_to(0, first, prev2=p2, prev1=p1)
    hier, _ = dec.generate(24, gamma=12, n_dfwd=4, hier_k=4, graph=True)
    assert hier == ref, "hier mismatch with read_kernel='cuda'"

    # Multi-turn extend parity: chunked extend (25 tokens > TPAD=16) == 25 one-token plain steps + generate(hier) == plain
    turn_q = list(range(10, 35))
    dec.rewind_to(0, first, prev2=p2, prev1=p1)
    for x in turn_q:
        dec.feed(x)
        dec.run(1, 0, graph=True)
    t_first_one_by_one = int(dec.token)
    ref2, _ = dec.generate(16, gamma=0, graph=True)

    dec.rewind_to(0, first, prev2=p2, prev1=p1)
    t_first_spec = dec.extend(turn_q, graph=True)
    assert t_first_spec == t_first_one_by_one, "chunked extend differs from 1-token plain steps!"
    spec2, _ = dec.generate(16, gamma=12, n_dfwd=4, hier_k=4, graph=True)
    assert spec2 == ref2, "multi-turn extend + hier mismatch!"


def test_eval_facts_fastspecchat_cpu():
    """eval_facts.FastSpecChat on tiny CPU model: same tokens for spec and plain across multi-turn extend."""
    pytest.importorskip("omegaconf")
    from transformers import LlamaConfig, LlamaForCausalLM
    from experiments.exp_21_kascade.eval_facts import FastSpecChat, decode_summary
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder

    torch.manual_seed(1)
    cfg = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    m = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 256, (1, 180), dtype=torch.long)
    questions = [[17, 5, 99, 3, 250, 41, 7], list(range(10, 30))]

    runs = {}
    for gamma, nd, hk in [(0, None, 1), (4, 2, 3)]:
        dec, _ = FastSpecDecoder.from_prefill(m, ids, 150, gammas=[gamma] if gamma else [], k_ws=2,
                                              sink=64, window=64, residual_tail=False, backend="torch")
        chat = FastSpecChat(dec, None, set(), gamma, nd, hk)
        first = int(dec.token)
        out = [chat.answer(first, 16)]
        for q in questions:
            chat.append(q)
            out.append(chat.answer(int(dec.token), 16))
        runs[gamma] = (out, chat.stats, decode_summary(chat.stats))

    assert runs[0][0] == runs[4][0], "FastSpecChat spec != plain!"
    stats, summ = runs[4][1], runs[4][2]
    assert len(stats) == 3 and [s["append_tokens"] for s in stats] == [0, 7, 20]
    assert all(s["tokens_per_verify"] >= 1 for s in stats)
    assert summ["gen_tokens_total"] == 3 * 15 and runs[0][2]["tokens_per_verify"] is None
