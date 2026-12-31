"""Unit tests for Exp 32 fast CUDA head-selective 4-bit TurboKV kernel."""
import math
import pytest
import torch

from bigger_bird.attention.turbo_kv import TurboQuantizer
from experiments.exp_32_trained_sparse.cuda_head_selective import (
    fast_head_selective_attend,
    head_selective_ref,
    split_head_ids,
)


def _make_cache(hk, cap, d, dev, seed=0):
    torch.manual_seed(seed)
    quant = TurboQuantizer(d, 4, dev, seed=0, uniform=True)
    k = torch.randn(hk, cap, d, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(hk, cap, d, device=dev, dtype=torch.bfloat16) * 0.5
    kc, kn = quant.encode(k)
    vc, vn = quant.encode(v)
    return quant, kc, kn, vc, vn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("nd", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("T", [1, 4, 13, 16])
def test_head_selective_matches_ref_causal(nd, T):
    dev = torch.device("cuda")
    hk, h, d = 8, 32, 128
    L0 = 1537
    cap = 2048
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, dev, seed=10 + nd)
    q = torch.randn(T, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    hd = torch.zeros(hk, dtype=torch.int32, device=dev)
    if nd > 0:
        hd[:nd] = 1
    d_ids, s_ids = split_head_ids(hd)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    scale = 1.0 / math.sqrt(d)

    out = fast_head_selective_attend(q, kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                     scale=scale, length=length, sink=128, window=512,
                                     dense_ids=d_ids, sparse_ids=s_ids)
    ref = head_selective_ref(quant, q, kc, kn, vc, vn, hd, L0, scale, sink=128, window=512)
    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err < 2e-2, f"nd={nd} T={T} max_err={max_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_head_selective_row_invariance_and_tree():
    dev = torch.device("cuda")
    hk, h, d = 8, 32, 128
    L0 = 1660  # near a 128-token block boundary so window-anchoring is stress-tested!
    cap = 2048
    quant, kc, kn, vc, vn = _make_cache(hk, cap, d, dev, seed=77)
    q16 = torch.randn(16, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    hd = torch.tensor([0, 1, 0, 0, 1, 0, 0, 0], dtype=torch.int32, device=dev)
    d_ids, s_ids = split_head_ids(hd)
    length = torch.tensor([L0], dtype=torch.long, device=dev)
    scale = 1.0 / math.sqrt(d)

    # Causal bit-identical row invariance between T=1 and T=16
    o1 = fast_head_selective_attend(q16[:1], kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                    scale=scale, length=length, sink=128, window=512,
                                    dense_ids=d_ids, sparse_ids=s_ids)
    o16 = fast_head_selective_attend(q16, kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                     scale=scale, length=length, sink=128, window=512,
                                     dense_ids=d_ids, sparse_ids=s_ids)
    assert torch.equal(o1[0], o16[0]), f"row0 mismatch: {(o1[0].float()-o16[0].float()).abs().max().item()}"

    # Tree ancestor mask matches reference AND chain tree matches causal!
    # Chain tree: node t has ancestors 0..t -> bitmask = (1 << (t + 1)) - 1
    chain_anc = torch.tensor([(1 << (t + 1)) - 1 for t in range(16)], dtype=torch.long, device=dev)
    o_tree_chain = fast_head_selective_attend(q16, kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                              scale=scale, length=length, sink=128, window=512,
                                              anc=chain_anc, dense_ids=d_ids, sparse_ids=s_ids)
    assert torch.equal(o_tree_chain, o16)

    # Branching tree: 0 -> 1 -> 2, 0 -> 3 -> 4, 1 -> 5
    branch_anc = torch.tensor([0b000001, 0b000011, 0b000111, 0b001001, 0b011001, 0b100011], dtype=torch.long, device=dev)
    o_br = fast_head_selective_attend(q16[:6], kc, kn, vc, vn, hd, quant.c_list, quant.rot,
                                      scale=scale, length=length, sink=128, window=512,
                                      anc=branch_anc, dense_ids=d_ids, sparse_ids=s_ids)
    r_br = head_selective_ref(quant, q16[:6], kc, kn, vc, vn, hd, L0, scale, sink=128, window=512, anc=branch_anc)
    assert (o_br.float() - r_br.float()).abs().max().item() < 2e-2
