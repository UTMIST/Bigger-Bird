"""Causal multi-row attention over the TurboKV cache whose per-row result does not depend on the row count.

The verify of self-speculative decoding (turbo_self_spec.py) runs T = gamma + 1 consecutive tokens; the plain step runs
one. For the verify to reproduce the plain step bit for bit, row t (token at slot L0 + t) must see exactly the
arithmetic the plain step at that slot sees. exp 23's `turbo_tree_decode` does not give that: the T nodes are scored
in a separate FP32 tree-block partial (the plain step scores earlier tokens from codes with an FP16 query), its split
count and tile configuration depend on T, and the query rotation is a GEMM whose shape depends on T.

`causal_decode` keeps exp 23's prefix kernel arithmetic (FP16 magic-number unpack, tensor-core dots, evenly spaced
codebook folded into per-key scalars) with these changes:
  * the T tokens' codes are written to the cache first and every row reads keys [0, L0 + t] from the cache through
    the same kernel (a per-row causal limit; keys past it are -inf, which leaves the online softmax bit-identical);
  * split boundaries depend only on the cache capacity (not on T or the current length), rows are processed in
    16-row blocks with one autotuned tile configuration per head dim, so a row's tiles, splits and merge are the same
    whatever T is (rows are padded per block; T <= 4 at 4 query heads per KV head fits one block);
  * the query rotation and output un-rotation run as fixed-shape GEMMs over 16 padded tokens.
The plain step is `causal_decode` with T = 1. Evenly spaced (uniform) codebooks only, as exp 23.
"""
import torch
import triton
import triton.language as tl

from experiments.exp_23_turbo_tree.kernel import _LOG2E, _ROUND, _configs, _merge, _unpack, evenly_spaced

TPAD = 16           # tokens per call at most; fixed row count of the rotation GEMMs
RB = 16             # rows per program (one MMA tile)
_SMS = {}


@triton.autotune(configs=_configs(), key=["D"])
@triton.jit
def _causal_partial(Q, KC, KN, VC, VN, PM, PL, PO, L_PTR,
                    skc0, skc1, skn0, svc0, svc1, svn0,
                    T, R, SPLIT_LEN, NS, STEP, OFF,
                    G: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                    BN: tl.constexpr):
    """Program (KV head, split, row block). Q: rotated FP16 rows [Hkv, R, D], row = t * G + g. Keys [0, L0 + T) of
    the cache (L0 from L_PTR); row of token t sees keys <= L0 + t."""
    kv = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    rows = tl.program_id(2) * RB + tl.arange(0, RB)
    L0 = tl.load(L_PTR).to(tl.int32)
    N = L0 + T
    lim = L0 + rows // G
    half = tl.arange(0, D // 2)
    rok = rows < R
    qrow = Q + (kv * R + rows)[:, None] * D
    q_lo = tl.load(qrow + half[None, :], rok[:, None], other=0)                     # FP16
    q_hi = tl.load(qrow + D // 2 + half[None, :], rok[:, None], other=0)
    qsum = tl.sum(q_lo.to(tl.float32), 1) + tl.sum(q_hi.to(tl.float32), 1)
    kscale = STEP * (SCALE * _LOG2E) / tl.sqrt(D * 1.0)                              # log2 domain
    j0 = split * SPLIT_LEN
    j1 = tl.minimum(j0 + SPLIT_LEN, N)
    acc_lo = tl.zeros((RB, D // 2), tl.float32)
    acc_hi = tl.zeros((RB, D // 2), tl.float32)
    denom = tl.zeros((RB,), tl.float32)
    psum = tl.zeros((RB,), tl.float32)
    mx = tl.full((RB,), -1.0e20, tl.float32)
    kcb = KC + kv * skc0
    vcb = VC + kv * svc0
    for j in range(j0, j1, BN):
        pos = j + tl.arange(0, BN)
        ok = pos < j1
        kb = tl.load(kcb + pos[:, None].to(tl.int64) * skc1 + half[None, :], ok[:, None], other=0)
        kn = tl.load(KN + kv * skn0 + pos, ok, other=0).to(tl.float32)
        k_lo, k_hi = _unpack(kb)
        s = tl.dot(q_lo, tl.trans(k_lo))
        s = tl.dot(q_hi, tl.trans(k_hi), s)
        s = (s - OFF * qsum[:, None]) * (kn * kscale)[None, :]
        s = tl.where(ok[None, :] & (pos[None, :] <= lim[:, None]), s, -float("inf"))
        new = tl.maximum(tl.maximum(mx, tl.max(s, 1)), -1.0e20)
        alpha = tl.exp2(mx - new)
        p = tl.exp2(s - new[:, None])
        vb = tl.load(vcb + pos[:, None].to(tl.int64) * svc1 + half[None, :], ok[:, None], other=0)
        vn = tl.load(VN + kv * svn0 + pos, ok, other=0).to(tl.float32)
        v_lo, v_hi = _unpack(vb)
        pn = (p * vn[None, :]).to(tl.float16)
        acc_lo = tl.dot(pn, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(pn, v_hi, acc_hi * alpha[:, None])
        psum = psum * alpha + tl.sum(pn.to(tl.float32), 1)
        denom = denom * alpha + tl.sum(p, 1)
        mx = new
    vscale = STEP / tl.sqrt(D * 1.0)
    acc_lo = (acc_lo - OFF * psum[:, None]) * vscale
    acc_hi = (acc_hi - OFF * psum[:, None]) * vscale
    o = (kv * NS + split) * RP + rows
    tl.store(PM + o, mx)
    tl.store(PL + o, denom)
    tl.store(PO + o[:, None] * D + half[None, :], acc_lo)
    tl.store(PO + o[:, None] * D + D // 2 + half[None, :], acc_hi)


def plan(cap, hk, device):
    """-> (splits, split_len): from the cache capacity only (never from T or the current length)."""
    if device.index not in _SMS:
        _SMS[device.index] = torch.cuda.get_device_properties(device).multi_processor_count
    splits = max(1, min(triton.cdiv(cap, 2 * _ROUND), triton.cdiv(4 * _SMS[device.index], hk)))
    split_len = triton.cdiv(triton.cdiv(max(cap, 1), splits), _ROUND) * _ROUND
    return triton.cdiv(max(cap, 1), split_len), split_len


def causal_decode(q, kc, kn, vc, vn, codebook, rot, *, scale, length):
    """q [T, H, d] (unrotated, post-RoPE; T <= 16) for the tokens at cache slots length .. length + T - 1, whose codes
    are already in kc / kn / vc / vn [Hkv, cap, ...]. Row t attends to cache keys [0, length + t]. length: 1-element
    int GPU tensor (CUDA-graph safe). rot [d, d] FP32. Returns [T, H, d] in q's dtype."""
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    if kc.shape[-1] * 2 != d or h % hk or d & (d - 1) or t > TPAD:
        raise ValueError("shape mismatch (or more than 16 tokens)")
    g = h // hk
    step, off = evenly_spaced(codebook)
    qp = torch.zeros(TPAD, h, d, device=q.device, dtype=torch.float32)
    qp[:t] = q
    qr = (qp.view(TPAD * h, d) @ rot).view(TPAD, h, d)[:t]                           # fixed-shape rotation
    qr = qr.reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, t * g, d).to(torch.float16).contiguous()
    r = t * g
    rp = triton.cdiv(r, RB) * RB
    ns, split_len = plan(cap, hk, q.device)
    pm = torch.empty(hk * ns * rp, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rp, d, device=q.device, dtype=torch.float32)
    _causal_partial[(hk, ns, rp // RB)](qr, kc, kn, vc, vn, pm, pl, po, length,
                                        kc.stride(0), kc.stride(1), kn.stride(0), vc.stride(0), vc.stride(1),
                                        vn.stride(0), t, r, split_len, ns, step, off, g, rp, RB, d, scale)
    out = torch.zeros(TPAD, h, d, device=q.device, dtype=torch.float32)
    _merge[(t * h,)](pm, pl, po, out, ns, h, g, rp, triton.next_power_of_2(ns), d, num_warps=4)
    return (out.view(TPAD * h, d) @ rot.T).view(TPAD, h, d)[:t].to(q.dtype)          # fixed-shape un-rotation
