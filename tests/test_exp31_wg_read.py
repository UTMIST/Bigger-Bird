"""CUDA (sm_90) tests for exp 31 step 2's single-pass wgmma read (`wg_causal_decode`): accuracy vs an FP32
reference, strict row invariance across T = 1..16 (the lossless self-spec guarantee), tree masks, harvest, LSE."""
import pytest
import torch

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
h100 = pytest.mark.skipif(not H100, reason="Hopper sm_90 required")


def _make_cache(hk, cap, d, n, seed=0):
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    g = torch.Generator(device="cpu").manual_seed(seed)
    quant = TurboQuantizer(d, 4, "cuda", seed=0)
    kc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8).cuda()
    vc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8).cuda()
    kn = (torch.rand(hk, cap, generator=g) * 3 + 1).half().cuda()
    vn = (torch.rand(hk, cap, generator=g) * 3 + 1).half().cuda()
    kc[:, n:], vc[:, n:] = 255, 255
    kn[:, n:], vn[:, n:] = float("nan"), float("nan")      # garbage past the rows' limit must never leak
    return quant, kc, kn, vc, vn


def test_perm_is_involution():
    from experiments.exp_31_fast_spec.wg_read import perm
    p = perm(128)
    assert sorted(p.tolist()) == list(range(128))
    assert torch.equal(p[p], torch.arange(128))


@h100
@pytest.mark.parametrize("l0", [700, 4096, 20000])
def test_wg_read_matches_reference_and_rows_invariant(l0):
    from experiments.exp_31_fast_spec.wg_read import wg_causal_decode
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    from tests.test_exp31_kernels import _dense_causal_ref

    d, hk, h, t = 128, 8, 32, 16
    cap = l0 + t + 40
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=l0)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(7)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    out16, lse16 = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                    return_lse=True)
    ref, s_ref = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale)
    err = (out16.float() - ref.float()).abs().max().item()
    v8 = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, tile_mode="v8")
    err_v8 = (v8.float() - ref.float()).abs().max().item()
    assert err < 2e-2, (err, err_v8)
    ref_lse = torch.logsumexp(s_ref, dim=-1).view(t, h) * 1.4426950408889634
    assert (lse16 - ref_lse).abs().max().item() < 6e-2
    # strict row invariance: token r of a T=16 call == the same token alone (T=1 at length l0 + r) and in T=r+1
    for r in range(t):
        lr = torch.tensor([l0 + r], dtype=torch.int64, device="cuda")
        out1 = wg_causal_decode(q[r:r + 1], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=lr)
        assert torch.equal(out16[r], out1[0]), f"row {r} differs between T=16 and T=1"
        outp = wg_causal_decode(q[:r + 1], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
        assert torch.equal(out16[:r + 1], outp), f"prefix T={r + 1} differs"


@h100
def test_wg_read_tree_mask_harvest():
    from experiments.exp_31_fast_spec.wg_read import wg_causal_decode
    from tests.test_exp31_kernels import _dense_causal_ref

    d, hk, h, l0, t = 128, 4, 16, 1500, 12
    cap = l0 + t + 32
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=19)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(9)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    causal_anc = torch.tensor([(1 << (i + 1)) - 1 for i in range(t)], dtype=torch.int64, device="cuda")
    o_chain = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
    o_tree_c, bmax_c, lse_c = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                               anc=causal_anc, harvest=True, return_lse=True)
    assert torch.equal(o_chain, o_tree_c), "causal tree mask (+harvest) not bit-identical to the chain"
    o_h, bmax, lse = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                      harvest=True, return_lse=True)
    assert torch.equal(o_chain, o_h) and torch.equal(bmax, bmax_c) and torch.equal(lse, lse_c)
    ref, s_ref = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale)
    nblk = l0 // 128
    ref_bmax = (s_ref[:, :, :, :nblk * 128] * 1.4426950408889634).view(t, hk, h // hk, nblk, 128).amax(dim=(2, 4))
    assert (bmax[:, :, :nblk] - ref_bmax).abs().max().item() < 6e-2

    parents = [-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 7, 10]
    anc = []
    for i in range(t):
        m, c = 0, i
        while c >= 0:
            m |= 1 << c
            c = parents[c]
        anc.append(m)
    anc_t = torch.tensor(anc, dtype=torch.int64, device="cuda")
    o_tree = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, anc=anc_t)
    ref_t, _ = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale, anc=anc_t)
    assert (o_tree.float() - ref_t.float()).abs().max().item() < 2e-2
    # a tree node equals the chain row computed for its root-to-node path (rows 0, 1, 3 form the chain 0-1-3)
    path = [0, 1, 3]
    o_path = wg_causal_decode(q[path], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
    # positions differ (node 3 sits at L0 + 3 in the tree, L0 + 2 in the chain) only through masks over the same
    # keys, but the chain row would read key L0 + 2 = tree node 2 (not an ancestor) -> compare node 1 only
    assert torch.equal(o_tree[:2], o_path[:2])


def test_paths_from_parents_cpu():
    from experiments.exp_31_fast_spec.wg_read import paths_from_parents
    pi = paths_from_parents([-1, 0, 1, 1, 0]).tolist()      # leaves 2, 3, 4
    assert pi[0] == 3
    assert pi[1:6] == [0, 0, 0, 1, 2]                          # own: path 0 owns 0, 1, 2
    assert pi[17:22] == [0, 1, 2, 2, 1]                        # depths
    assert pi[33:36] == [3, 3, 2]
    assert pi[49:52] == [0, 1, 2] and pi[65:68] == [0, 1, 3] and pi[81:83] == [0, 4]


TREES = {
    "chain11_sib5": [-1] + list(range(10)) + [1, 4, 6, 8, 10],
    "bushy16": [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "chain16": [-1] + list(range(15)),
}


@h100
@pytest.mark.parametrize("tree", list(TREES))
@pytest.mark.parametrize("l0_mode", ["tile_straddle", "split_straddle", "mid"])
def test_wg_read_paths_rows_equal_committed_chain(tree, l0_mode):
    """Tree verify (PATHS) row i == the one-token plain step at depth(i) with i's path laid out as the committed
    chain (bit-identical output and LSE), for boundaries straddling a 64-key tile and a split."""
    from experiments.exp_31_fast_spec.wg_read import paths_from_parents, plan, wg_causal_decode
    parents = TREES[tree]
    t = len(parents)
    d, hk, h = 128, 8, 32
    cap = 40000
    _, split_len = plan(cap, hk, torch.device("cuda"))
    l0 = {"tile_straddle": 5 * 64 + 60, "split_straddle": split_len - 7, "mid": 2 * split_len + 1000}[l0_mode]
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=l0 + t)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(11)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    pi = paths_from_parents(parents, "cuda")
    out, lse = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, paths=pi,
                                return_lse=True)
    out_h, bmax, lse_h = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                          paths=pi, harvest=True, return_lse=True)
    assert torch.equal(out, out_h) and torch.equal(lse, lse_h)
    for i in range(t):
        chain, j = [], i
        while j >= 0:
            chain.append(j)
            j = parents[j]
        chain.reverse()
        ck, cn, cv, cvn = kc.clone(), kn.clone(), vc.clone(), vn.clone()
        for dpt, node in enumerate(chain):                     # committed layout: depth dpt at slot l0 + dpt
            ck[:, l0 + dpt], cn[:, l0 + dpt] = kc[:, l0 + node], kn[:, l0 + node]
            cv[:, l0 + dpt], cvn[:, l0 + dpt] = vc[:, l0 + node], vn[:, l0 + node]
        ck[:, l0 + len(chain):], cv[:, l0 + len(chain):] = 255, 255
        cn[:, l0 + len(chain):], cvn[:, l0 + len(chain):] = float("nan"), float("nan")
        li = torch.tensor([l0 + len(chain) - 1], dtype=torch.int64, device="cuda")
        o1, lse1 = wg_causal_decode(q[i:i + 1], ck, cn, cv, cvn, quant.c_list, rot, scale=scale, length=li,
                                    return_lse=True)
        assert torch.equal(out[i], o1[0]), f"{tree}/{l0_mode}: node {i} differs from its committed chain step"
        assert torch.equal(lse[i], lse1[0]), f"{tree}/{l0_mode}: node {i} LSE differs"
