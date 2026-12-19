"""CUDA (sm_90) tests for exp 31 `wg_read_v2` (`wg_causal_decode`): accuracy vs an FP32 reference,
strict row invariance across T = 1..16 (the lossless self-spec guarantee), tree masks, harvest, LSE,
PATHS mode (bit-identical to the 1-token plain step on the committed path), G / shape guards, and bit-equality
with `wg_read` (the default build runs wg_read's per-row arithmetic, software-pipelined)."""
import os

import pytest
import torch

H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
h100 = pytest.mark.skipif(not H100, reason="Hopper sm_90 required")
# WG_V2_FAST=1 builds change the per-row arithmetic: still row-invariant and accurate, but not bit-equal to wg_read
EXACT = int(os.environ.get("WG_V2_FAST", 0)) == 0


def _make_cache(hk, cap, d, n, seed=0):
    from modal_rd.turbo_kv import TurboQuantizer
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
    from experiments.exp_31_fast_spec.wg_read_v2 import perm
    p = perm(128)
    assert sorted(p.tolist()) == list(range(128))
    assert torch.equal(p[p], torch.arange(128))


def test_paths_from_parents_cpu():
    from experiments.exp_31_fast_spec.wg_read_v2 import paths_from_parents
    pi = paths_from_parents([-1, 0, 1, 1, 0]).tolist()      # leaves 2, 3, 4
    assert pi[0] == 3
    assert pi[1:6] == [0, 0, 0, 1, 2]
    assert pi[17:22] == [0, 1, 2, 2, 1]
    assert pi[33:36] == [3, 3, 2]
    assert pi[49:52] == [0, 1, 2] and pi[65:68] == [0, 1, 3] and pi[81:83] == [0, 4]


def test_g_and_shape_guards_cpu():
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode
    cb = torch.linspace(-7.5, 7.5, 16)
    rot = torch.eye(128)
    length = torch.tensor([16], dtype=torch.int64)
    kc = torch.zeros(4, 32, 64, dtype=torch.uint8)
    vc = torch.zeros_like(kc)
    kn = torch.ones(4, 32, dtype=torch.float16)
    vn = torch.ones_like(kn)
    # G = 3 invalid
    with pytest.raises(ValueError, match="G in"):
        wg_causal_decode(torch.zeros(1, 12, 128), kc, kn, vc, vn, cb, rot, scale=128 ** -0.5, length=length)
    # G = 8 invalid
    with pytest.raises(ValueError, match="G in"):
        wg_causal_decode(torch.zeros(1, 32, 128), kc, kn, vc, vn, cb, rot, scale=128 ** -0.5, length=length)
    # T = 17 > TPAD invalid
    with pytest.raises(ValueError, match="T \\* G <= 64"):
        wg_causal_decode(torch.zeros(17, 16, 128), kc, kn, vc, vn, cb, rot, scale=128 ** -0.5, length=length)
    # harvest with G = 2 invalid
    with pytest.raises(ValueError, match="harvest needs G = 4"):
        wg_causal_decode(torch.zeros(1, 8, 128), kc, kn, vc, vn, cb, rot, scale=128 ** -0.5, length=length,
                         harvest=True)


@h100
@pytest.mark.parametrize("l0", [5, 70, 150, 700, 4096, 20000])
def test_wg_read_v2_matches_reference_and_rows_invariant(l0):
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode
    from experiments.exp_31_fast_spec import wg_read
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
    # default build: bit-identical to wg_read (same per-row arithmetic, same split plan)
    old, old_lse = wg_read.wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                            return_lse=True)
    if EXACT:
        assert torch.equal(out16, old) and torch.equal(lse16, old_lse), "not bit-identical to wg_read"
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
def test_wg_read_v2_g1_g2_accuracy_and_invariance():
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode
    from tests.test_exp31_kernels import _dense_causal_ref

    d, hk, l0, t = 128, 8, 1024, 8
    cap = l0 + t + 32
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=31)
    rot = quant.rot.float().contiguous()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    for g in (1, 2):
        h = hk * g
        q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(13 + g)).cuda().bfloat16()
        out = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
        ref, _ = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale)
        assert (out.float() - ref.float()).abs().max().item() < 2e-2
        for r in (0, t - 1):
            lr = torch.tensor([l0 + r], dtype=torch.int64, device="cuda")
            o1 = wg_causal_decode(q[r:r + 1], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=lr)
            assert torch.equal(out[r], o1[0])


@h100
def test_wg_read_v2_tree_mask_harvest():
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode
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
    path = [0, 1, 3]
    o_path = wg_causal_decode(q[path], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
    assert torch.equal(o_tree[:2], o_path[:2])


TREES = {
    "chain11_sib5": [-1] + list(range(10)) + [1, 4, 6, 8, 10],
    "bushy16": [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "chain16": [-1] + list(range(15)),
}


@h100
@pytest.mark.parametrize("tree", list(TREES))
@pytest.mark.parametrize("l0_mode", ["tile_straddle", "split_straddle", "mid"])
def test_wg_read_v2_paths_rows_equal_committed_chain(tree, l0_mode):
    """Tree verify (PATHS) row i == the one-token plain step at depth(i) with i's path laid out as the committed
    chain (bit-identical output and LSE), for boundaries straddling a tile and a split."""
    from experiments.exp_31_fast_spec.wg_read_v2 import paths_from_parents, plan, wg_causal_decode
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
        for dpt, node in enumerate(chain):
            ck[:, l0 + dpt], cn[:, l0 + dpt] = kc[:, l0 + node], kn[:, l0 + node]
            cv[:, l0 + dpt], cvn[:, l0 + dpt] = vc[:, l0 + node], vn[:, l0 + node]
        ck[:, l0 + len(chain):], cv[:, l0 + len(chain):] = 255, 255
        cn[:, l0 + len(chain):], cvn[:, l0 + len(chain):] = float("nan"), float("nan")
        li = torch.tensor([l0 + len(chain) - 1], dtype=torch.int64, device="cuda")
        o1, lse1 = wg_causal_decode(q[i:i + 1], ck, cn, cv, cvn, quant.c_list, rot, scale=scale, length=li,
                                    return_lse=True)
        assert torch.equal(out[i], o1[0]), f"{tree}/{l0_mode}: node {i} differs from its committed chain step"
        assert torch.equal(lse[i], lse1[0]), f"{tree}/{l0_mode}: node {i} LSE differs"


@h100
@pytest.mark.skipif(not EXACT, reason="WG_V2_FAST build: arithmetic differs from wg_read by design")
def test_wg_read_v2_bit_equal_wg_read_tree_harvest_paths():
    """Default build == wg_read bit for bit in every mode (tree mask + harvest + LSE, PATHS + harvest)."""
    from experiments.exp_31_fast_spec import wg_read
    from experiments.exp_31_fast_spec.wg_read_v2 import paths_from_parents, wg_causal_decode
    d, hk, h, l0, t = 128, 8, 32, 9000 + 37, 16
    cap = l0 + t + 100
    scale = d ** -0.5
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=5)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(3)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    parents = TREES["chain11_sib5"]
    anc = []
    for i in range(t):
        m, c = 0, i
        while c >= 0:
            m |= 1 << c
            c = parents[c]
        anc.append(m)
    anc_t = torch.tensor(anc, dtype=torch.int64, device="cuda")
    pi = paths_from_parents(parents, "cuda")
    for kw in (dict(anc=anc_t, harvest=True, return_lse=True), dict(paths=pi, harvest=True, return_lse=True),
               dict(paths=pi, return_lse=True)):
        a = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, **kw)
        b = wg_read.wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, **kw)
        for x, y in zip(a, b):
            assert torch.equal(x, y), f"differs from wg_read with {sorted(kw)}"


# ---- flagged "kt" read (WG_V2_KT=1): keys on M, NOT row-invariant; same math, so accuracy is checked against the
# reference with the exact build's tolerance and its error is compared with the exact build's on the same inputs.
def test_kt_perm_cpu():
    from experiments.exp_31_fast_spec.wg_read_v2 import kt_perm, kt_n
    p = kt_perm(128)
    assert sorted(p.tolist()) == list(range(128))
    assert [kt_n(t, 4) for t in (1, 2, 3, 4, 5, 8, 9, 16)] == [8, 8, 16, 16, 32, 32, 64, 64]


def _kt_call(monkeypatch, *args, **kw):
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode
    monkeypatch.setenv("WG_V2_KT", "1")
    try:
        return wg_causal_decode(*args, **kw)
    finally:
        monkeypatch.setenv("WG_V2_KT", "0")


@h100
@pytest.mark.parametrize("l0", [5, 70, 150, 700, 4096, 20000])
@pytest.mark.parametrize("qs", [1.0, 16.0])
def test_kt_matches_reference(monkeypatch, l0, qs):
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode
    from tests.test_exp31_kernels import _dense_causal_ref

    d, hk, h = 128, 8, 32
    scale = d ** -0.5
    for t in (1, 2, 3, 5, 8, 12, 16):
        cap = l0 + t + 40
        quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=l0 + t)
        rot = quant.rot.float().contiguous()
        q = (torch.randn(t, h, d, generator=torch.Generator().manual_seed(7 + t)) * qs).cuda().bfloat16()
        length = torch.tensor([l0], dtype=torch.int64, device="cuda")
        out, lse = _kt_call(monkeypatch, q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                            return_lse=True)
        ex, ex_lse = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                      return_lse=True)
        ref, s_ref = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale)
        err = (out.float() - ref.float()).abs().max().item()
        err_ex = (ex.float() - ref.float()).abs().max().item()
        assert torch.isfinite(out).all() and err < 2e-2, (t, err, err_ex)
        ref_lse = torch.logsumexp(s_ref, dim=-1).view(t, h) * 1.4426950408889634
        assert (lse - ref_lse).abs().max().item() < 6e-2
        # same math as the exact build: outputs agree to a few bf16 ulps
        assert (out.float() - ex.float()).abs().max().item() < 2e-2
        assert (lse - ex_lse).abs().max().item() < 1e-3, t


@h100
def test_kt_g1_g2(monkeypatch):
    from tests.test_exp31_kernels import _dense_causal_ref

    d, hk, l0 = 128, 8, 1024
    scale = d ** -0.5
    for g in (1, 2):
        for t in (1, 3, 8, 16):
            cap = l0 + t + 32
            quant, kc, kn, vc, vn = _make_cache(hk, cap, d, l0 + t, seed=31 + t)
            rot = quant.rot.float().contiguous()
            length = torch.tensor([l0], dtype=torch.int64, device="cuda")
            h = hk * g
            q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(13 + g)).cuda().bfloat16()
            out = _kt_call(monkeypatch, q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
            ref, _ = _dense_causal_ref(quant, q, kc, kn, vc, vn, l0, scale)
            assert (out.float() - ref.float()).abs().max().item() < 2e-2, (g, t)


@h100
def test_kt_falls_back_for_tree_harvest_paths(monkeypatch):
    """kt only serves plain causal calls; tree / harvest / PATHS calls run the default build unchanged."""
    from experiments.exp_31_fast_spec.wg_read_v2 import wg_causal_decode, paths_from_parents

    d, hk, h, l0, t = 128, 8, 32, 3000, 5
    quant, kc, kn, vc, vn = _make_cache(hk, l0 + 64, d, l0 + t, seed=3)
    rot = quant.rot.float().contiguous()
    q = torch.randn(t, h, d, generator=torch.Generator().manual_seed(5)).cuda().bfloat16()
    length = torch.tensor([l0], dtype=torch.int64, device="cuda")
    anc = torch.tensor([1, 3, 5, 9, 17], dtype=torch.int64, device="cuda")
    paths = paths_from_parents([-1, 0, 0, 1, 1], device="cuda")
    for kw in ({"anc": anc}, {"paths": paths}, {"harvest": True}):
        a = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length, **kw)
        b = _kt_call(monkeypatch, q, kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length, **kw)
        a = a[0] if isinstance(a, tuple) else a
        b = b[0] if isinstance(b, tuple) else b
        assert torch.equal(a, b)
