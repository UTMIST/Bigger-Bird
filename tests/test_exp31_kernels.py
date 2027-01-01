"""Unit tests for exp 31 kernels: multi_row_verify (bit-identical row invariance T=1..16, tree mask, block-max
harvesting), ws_attend (working-set draft attention vs exact ref), and head_selective_attend."""
import math
import pytest
import torch

from bigger_bird.attention.turbo_kv import TurboQuantizer, rotated
from experiments.exp_31_fast_spec.verify_kernel import (
    HARVEST_BLK,
    harvest_topk_blocks,
    head_selective_attend,
    multi_row_verify,
    ws_attend,
    ws_attend_ref,
)


def _make_cache(n, hk=2, d=128, device="cpu", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    quant = TurboQuantizer(d, 4, device, seed=0)
    k = torch.randn(hk, n, d, generator=g, dtype=torch.bfloat16).to(device)
    v = torch.randn(hk, n, d, generator=g, dtype=torch.bfloat16).to(device)
    kc, kn = quant.encode(k)
    vc, vn = quant.encode(v)
    return quant, kc, kn, vc, vn


def _dense_causal_ref(quant, q, kc, kn, vc, vn, L0, scale, anc=None):
    t, h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    N = L0 + t
    rot = quant.rot.to(q.device).float()
    qr = (q.float() @ rot).view(t, hk, g, d)
    yk = rotated(quant, kc[:, :N], kn[:, :N])
    yv = rotated(quant, vc[:, :N], vn[:, :N])
    s = scale * torch.einsum("thgd,hnd->thgn", qr, yk)
    pos = torch.arange(N, device=q.device)
    if anc is not None:
        rel = pos[None, :] - L0
        in_tree = (rel >= 0) & (rel < t)
        tbit = ((anc[:, None].to(q.device) >> torch.where(in_tree, rel, torch.zeros_like(rel))) & 1) != 0
        vis = (pos[None, :] < L0) | (in_tree & tbit)
    else:
        lim = L0 + torch.arange(t, device=q.device)
        vis = pos[None, :] <= lim[:, None]
    s = s.masked_fill(~vis[:, None, None, :], -float("inf"))
    p = torch.softmax(s, dim=-1)
    out = torch.einsum("thgn,hnd->thgd", p, yv).reshape(t, h, d) @ rot.T
    return out.to(q.dtype), s


def test_harvest_topk_blocks_cpu():
    # Verify masking of sink and window blocks
    nblk = 32
    bmax = torch.arange(nblk, dtype=torch.float32).view(1, 1, nblk).expand(2, 4, nblk).clone()
    # Set high score inside sink (blk 0) and window (blk 30, 31), and one needle at blk 7
    bmax[:, :, 0] = 100.0
    bmax[:, :, 30:] = 100.0
    bmax[:, :, 7] = 50.0
    idx = harvest_topk_blocks(bmax, length=nblk * 128, k_ws=4, sink=128, window=256, blk_size=128)
    assert idx.shape == (2, 4, 4)
    assert idx.dtype == torch.int32
    for b in range(2):
        for kv in range(4):
            chosen = set(idx[b, kv].tolist())
            assert 7 in chosen
            assert 0 not in chosen
            assert 30 not in chosen and 31 not in chosen


def test_ws_attend_ref_cpu():
    quant, kc, kn, vc, vn = _make_cache(1024, hk=2, d=64, device="cpu")
    q = torch.randn(3, 8, 64, dtype=torch.bfloat16)
    ws_blks = torch.tensor([[2, 4], [3, 5]], dtype=torch.int32)
    out = ws_attend_ref(quant, q, kc, kn, vc, vn, ws_blks, length=1021, scale=1 / math.sqrt(64),
                        sink=128, window=256, blk_size=128)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rb", [16, 32, 64])
def test_multi_row_verify_bit_invariant_and_accurate(rb):
    dev = "cuda"
    L0 = 1024
    T = 16
    cap = L0 + T + 16
    hk, h, d = 4, 16, 128
    scale = 1.0 / math.sqrt(d)
    quant, kc, kn, vc, vn = _make_cache(cap, hk=hk, d=d, device=dev, seed=42)
    rot = quant.rot.float().contiguous().to(dev)
    q_all = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16)
    length = torch.tensor([L0], dtype=torch.long, device=dev)

    # Full T=16 verify (with harvesting)
    out16, bmax = multi_row_verify(q_all, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                   length=length, rb=rb, harvest=True)
    # Compare against FP32 reference
    ref, s_ref = _dense_causal_ref(quant, q_all, kc, kn, vc, vn, L0, scale)
    err = (out16.float() - ref.float()).abs().max().item()
    assert err < 2e-2, f"max err vs fp32 ref: {err}"

    # Bit-identical check: each row t in out16 must equal T=1 at length = L0 + t (using same rb)!
    for t_check in (0, 3, 7, 15):
        lt = torch.tensor([L0 + t_check], dtype=torch.long, device=dev)
        out1 = multi_row_verify(q_all[t_check:t_check + 1], kc, kn, vc, vn, quant.c_list, rot,
                                scale=scale, length=lt, rb=rb, harvest=False)
        diff = (out16[t_check] - out1[0]).abs().max().item()
        assert diff == 0.0, f"Row invariance broken for rb={rb}, t={t_check}: max diff={diff}"

    # Check harvested block max against exact log2 logits (blocks strictly before L0)
    nblk_full = L0 // HARVEST_BLK
    log2e = 1.4426950408889634
    s_log2 = (s_ref[:, :, :, :nblk_full * HARVEST_BLK] * log2e).view(T, hk, h // hk, nblk_full, HARVEST_BLK)
    ref_bmax = s_log2.amax(dim=(2, 4))
    bmax_err = (bmax[:, :, :nblk_full] - ref_bmax).abs().max().item()
    assert bmax_err < 5e-2, f"harvested bmax err: {bmax_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_row_verify_tree_mask():
    dev = "cuda"
    L0 = 600
    T = 8
    cap = L0 + T + 16
    hk, h, d = 2, 8, 128
    scale = 1.0 / math.sqrt(d)
    quant, kc, kn, vc, vn = _make_cache(cap, hk=hk, d=d, device=dev, seed=7)
    rot = quant.rot.float().contiguous().to(dev)
    q = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    # Branching tree: 0 -> (1, 2), 1 -> (3, 4), 2 -> (5, 6), 3 -> 7
    parents = [-1, 0, 0, 1, 1, 2, 2, 3]
    anc = []
    for i in range(T):
        mask = 0
        c = i
        while c >= 0:
            mask |= 1 << c
            c = parents[c]
        anc.append(mask)
    anc_t = torch.tensor(anc, dtype=torch.int64, device=dev)
    out = multi_row_verify(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, anc=anc_t, rb=64)
    ref, _ = _dense_causal_ref(quant, q, kc, kn, vc, vn, L0, scale, anc=anc_t)
    err = (out.float() - ref.float()).abs().max().item()
    assert err < 2e-2, f"tree verify max err: {err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ws_attend_and_head_selective_cuda():
    dev = "cuda"
    L0 = 2048
    T = 4
    cap = L0 + T + 16
    hk, h, d = 4, 16, 128
    scale = 1.0 / math.sqrt(d)
    quant, kc, kn, vc, vn = _make_cache(cap, hk=hk, d=d, device=dev, seed=11)
    rot = quant.rot.float().contiguous().to(dev)
    q = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    ws_blks = torch.tensor([[2, 5, 9, 11], [1, 4, 7, 10], [3, 6, 8, 12], [2, 3, 4, 5]], dtype=torch.int32, device=dev)

    out_ws = ws_attend(q, kc, kn, vc, vn, ws_blks, quant.c_list, rot, scale=scale, length=length,
                       sink=128, window=256, blk_size=128)
    ref_ws = ws_attend_ref(quant, q, kc, kn, vc, vn, ws_blks, length=L0, scale=scale,
                           sink=128, window=256, blk_size=128)
    err_ws = (out_ws.float() - ref_ws.float()).abs().max().item()
    assert err_ws < 2e-2, f"ws_attend max err: {err_ws}"

    # Head-selective: heads 0, 2 dense; heads 1, 3 ws
    head_dense = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device=dev)
    out_hs = head_selective_attend(q, kc, kn, vc, vn, ws_blks, head_dense, quant.c_list, rot,
                                   scale=scale, length=length, sink=128, window=256, blk_size=128, rb=64)
    ref_dense, _ = _dense_causal_ref(quant, q, kc, kn, vc, vn, L0, scale)
    for kv in range(hk):
        sl = slice(kv * 4, (kv + 1) * 4)
        tgt = ref_dense[:, sl] if head_dense[kv] else ref_ws[:, sl]
        err = (out_hs[:, sl].float() - tgt.float()).abs().max().item()
        assert err < 2e-2, f"head_selective kv={kv} err={err}"

    # Verify 1-vector residual tail exactness: ws + residual_tail == dense at harvested query!
    from experiments.exp_31_fast_spec.verify_kernel import combine_residual_tail, compute_residual_tail
    o_full, lse_full = multi_row_verify(q[:1], kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                                        rb=64, return_lse=True)
    o_ws1, lse_ws1 = ws_attend(q[:1], kc, kn, vc, vn, ws_blks, quant.c_list, rot, scale=scale, length=length,
                               sink=128, window=256, blk_size=128, return_lse=True)
    lt, vt = compute_residual_tail(o_full[0], lse_full[0], o_ws1[0], lse_ws1[0])
    o_rec = combine_residual_tail(o_ws1, lse_ws1, lt, vt)
    rec_err = (o_rec.float() - o_full.float()).abs().max().item()
    assert rec_err < 2e-2, f"residual tail reconstruction err={rec_err}"
