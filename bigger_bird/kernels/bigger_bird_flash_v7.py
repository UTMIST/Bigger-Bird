"""Bigger Bird sparse prefill kernel, v7: v6 with the routed keys compacted and causally skipped.

v6 (and v3) read routed keys by index: every query tile loads the route indices, then gathers K and V rows one by
one from all over the prompt, and walks *all* routed slots, even those after its own window (fully masked tiles).
Shared routes are the same for every query tile of a head, so v7:
  * compacts them once per call: the wrapper gathers each query head's routed K/V rows into contiguous
    [BH, R_pad, D] buffers (R=512, D=128: 8 MB per layer for 32 heads) next to their sorted positions;
  * reads them in the kernel as dense [BN, D] tiles (one contiguous block per tile, no index -> address step);
  * skips routed tiles that lie after the query tile's window: positions are sorted, so the wrapper counts, per
    head and query tile, the slots before q0 + BM - window (torch.searchsorted) and the kernel stops there.
    Routes are picked by the last prompt queries and spread over the whole prompt, so a query tile at position p
    needs about p / n of them: half of the routed work on average.

Sink and window are v6's code (masked edges, unmasked interior, optional TMA). Same keys, same tile boundaries, same
arithmetic: a skipped tile is fully masked, and in v6 a fully masked tile adds exactly 0 to the running softmax, so
for the same block sizes v7 is bit-identical to v6 (positions sorted, as RDAttention.routes returns them; unsorted
input, or -1 slots, which v7 moves to the end, only change the summation order: H100 max diff 2.4e-4).

H100 (Trillium job 1548742, kernel only, v6 -> v7 at the same block sizes): W=16K / R=512 (v3 config) 1.01-1.09x;
R=4096 1.15-1.46x; W=4K / R=2048 1.3-1.65x; W=4K / R=8192 1.7-2.6x; same at 128K and 1M. Compaction ~0.3-0.9 ms.

Only one routing group (shared routes, route_chunk >= n). Other routings (vertical_scope, chunk, tile2) go to v6.
"""
import torch
import triton
import triton.language as tl

from bigger_bird.kernels.bigger_bird_flash_v6 import _ensure_allocator, _masked, bigger_bird_flash_v6


@triton.jit
def _attention_v7(Q, K, V, RK, RV, RP, CNT, OUT,
                  sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, sr0, sr1, sp0, sc0, sc1, so0, so1, so2,
                  N, T, OFFSET,
                  D: tl.constexpr, H: tl.constexpr, GROUPS: tl.constexpr,
                  FRONT: tl.constexpr, WINDOW,
                  SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  TMA: tl.constexpr, WS: tl.constexpr, STAGES: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    kvbh = (bh // H) * (H // GROUPS) + (bh % H) // GROUPS
    local_qs = block * BM + tl.arange(0, BM)
    qs = local_qs + OFFSET
    q0 = block * BM + OFFSET
    ds = tl.arange(0, BD).to(tl.int64)
    ns = tl.arange(0, BN).to(tl.int64)
    q = tl.load(Q + bh * sq0 + local_qs[:, None] * sq1 + ds[None, :] * sq2,
                (local_qs[:, None] < T) & (ds[None, :] < D), other=0)
    acc = tl.full((BM, BD), 0, tl.float32)
    denom = tl.full((BM,), 0, tl.float32)
    maximum = tl.full((BM,), -1.0e20, tl.float32)
    # Sink.
    for start in range(tl.cdiv(FRONT, BN)):
        pos = start * BN + ns
        valid = (pos[None, :] < FRONT) & (pos[None, :] <= qs[:, None])
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    # Window (as v6): masked lower ramp [lo, full_lo), unmasked interior [full_lo, full_hi), masked rest.
    lo = tl.maximum(q0 - WINDOW + 1, FRONT)
    full_lo = tl.maximum(lo, q0 + BM - WINDOW)
    n_full = tl.maximum(q0 + 1 - full_lo, 0) // BN
    full_hi = full_lo + n_full * BN
    for start in range(lo, full_lo, BN):
        pos = start + ns
        valid = ((pos[None, :] < full_lo) & (pos[None, :] <= qs[:, None])
                 & (pos[None, :] >= qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    if TMA:
        kdesc = tl.make_tensor_descriptor(K + kvbh * sk0, shape=[N, BD], strides=[sk1, 1], block_shape=[BN, BD])
        vdesc = tl.make_tensor_descriptor(V + kvbh * sv0, shape=[N, BD], strides=[sv1, 1], block_shape=[BN, BD])
        for start in tl.range(full_lo.to(tl.int32), full_hi.to(tl.int32), BN, num_stages=STAGES, warp_specialize=WS):
            keys = kdesc.load([start, 0])
            values = vdesc.load([start, 0])
            scores = tl.dot(q, tl.trans(keys)) * (SCALE * 1.4426950408889634)
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(scores - new_max[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    else:
        kbase = K + kvbh * sk0 + ds[:, None] * sk2
        vbase = V + kvbh * sv0 + ds[None, :] * sv2
        for start in range(full_lo, full_hi, BN):
            pos = start + ns
            keys = tl.load(kbase + pos[None, :] * sk1)
            values = tl.load(vbase + pos[:, None] * sv1)
            scores = tl.dot(q, keys) * (SCALE * 1.4426950408889634)
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2(maximum - new_max)
            p = tl.exp2(scores - new_max[:, None])
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    for start in range(full_hi, q0 + BM, BN):
        pos = start + ns
        valid = ((pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None])
                 & (pos[None, :] >= qs[:, None] - WINDOW + 1))
        acc, denom, maximum = _masked(q, K, V, pos, valid, kvbh, sk0, sk1, sk2, sv0, sv1, sv2, ds, D, N, SCALE,
                                      acc, denom, maximum)
    # Routed keys: compacted [R_pad, D] rows per query head, sorted positions (padding = N, zero K/V). Only the
    # first CNT[bh, block] slots can lie before some row's window; later tiles are fully masked and skipped.
    cnt = tl.load(CNT + bh * sc0 + block * sc1)
    rkbase = RK + bh * sr0 + ds[:, None]
    rvbase = RV + bh * sr0 + ds[None, :]
    for start in range(0, cnt, BN):
        slots = start + ns
        pos = tl.load(RP + bh * sp0 + slots)
        keys = tl.load(rkbase + slots[None, :] * sr1)
        values = tl.load(rvbase + slots[:, None] * sr1)
        valid = (pos[None, :] >= FRONT) & (pos[None, :] <= qs[:, None]) & (pos[None, :] < qs[:, None] - WINDOW + 1)
        # Same arithmetic as v6's _masked (in_bounds is all true here: padding is masked by `valid`).
        scores = tl.dot(q, keys) * (SCALE * 1.4426950408889634)
        scores = tl.where(valid, scores, -float("inf"))
        new_max = tl.maximum(tl.maximum(maximum, tl.max(scores, 1)), -1.0e20)
        alpha = tl.exp2(maximum - new_max)
        p = tl.exp2(scores - new_max[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
        denom = denom * alpha + tl.sum(p, 1)
        maximum = new_max
    out = acc / tl.maximum(denom[:, None], 1.0e-20)
    tl.store(OUT + bh * so0 + local_qs[:, None] * so1 + ds[None, :] * so2, out,
             (local_qs[:, None] < T) & (ds[None, :] < D))


def compact_routes(k, v, indices, *, n, t, num_heads, kv_groups, window, block_m, block_n):
    """Shared routes [BH, 1, R] (-1 = empty) -> sorted positions [BH, R_pad] int32 (padding = n), contiguous routed
    K / V rows [BH, R_pad, D] (zero padding) and per-query-tile slot counts [BH, cdiv(t, block_m)] int32."""
    bh, dev = indices.shape[0], k.device
    idx = indices[:, 0, :]
    r = idx.shape[-1]
    r_pad = max(block_n, triton.cdiv(r, block_n) * block_n)
    pos = torch.where(idx >= 0, idx, n).to(torch.int32).sort(-1).values
    pos = torch.nn.functional.pad(pos, (0, r_pad - r), value=n).contiguous()
    heads = torch.arange(bh, device=dev)
    kvh = (heads // num_heads) * (num_heads // kv_groups) + (heads % num_heads) // kv_groups
    take = pos.clamp(max=n - 1).long()
    pad = (pos >= n)[..., None]
    rk = k[kvh[:, None], take].masked_fill_(pad, 0)          # advanced indexing: a new contiguous [BH, R_pad, D]
    rv = v[kvh[:, None], take].masked_fill_(pad, 0)
    # A routed key can be valid for some row of tile b only if pos < (last row's position) - window + 1.
    bound = (torch.arange(triton.cdiv(t, block_m), device=dev, dtype=torch.int32) * block_m
             + (n - t) + block_m - window)
    cnt = torch.searchsorted(pos, bound[None].expand(bh, -1).contiguous()).to(torch.int32)
    return pos, rk, rv, cnt


def bigger_bird_flash_v7(q, k, v, indices, *, front=64, window=256, num_heads=32, route_chunk=None, kv_groups=1,
                         scale=1.0, block_m=64, block_n=64, num_warps=4, num_stages=2, token_mask=None,
                         tma=False, ws=False, out=None):
    """Drop-in for bigger_bird.kernels.bigger_bird_flash_v6.bigger_bird_flash_v6. Shared routes only: several routing groups
    (route_chunk < n) are passed on to v6 unchanged."""
    if token_mask is not None:
        raise ValueError("v7 kernel has no token_mask")
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Triton Bigger Bird requires CUDA FP16/BF16")
    if (k.shape != v.shape or q.ndim != 3 or q.shape[0] != k.shape[0] * kv_groups
            or q.shape[-1] != k.shape[-1] or num_heads % kv_groups):
        raise ValueError("Q [BH,T,D] and K/V [BH/kv_groups,N,D] must have matching heads and dimensions")
    if front < 0 or window < 1:
        raise ValueError("front >= 0 and window >= 1 required")
    bh, t, d = q.shape
    n = k.shape[1]
    if n - t < 0:
        raise ValueError("Key sequence must be at least as long as query sequence")
    if d != triton.next_power_of_2(d):
        raise ValueError("v7 kernel needs a power-of-two head dim (unmasked interior loads)")
    if indices.ndim == 2:
        indices = indices[:, None, :]
    if indices.shape[1] != 1:
        return bigger_bird_flash_v6(q, k, v, indices, front=front, window=window, num_heads=num_heads,
                                    route_chunk=route_chunk, kv_groups=kv_groups, scale=scale, block_m=block_m,
                                    block_n=block_n, num_warps=num_warps, num_stages=num_stages, tma=tma, ws=ws,
                                    out=out)
    if route_chunk is not None and route_chunk < n:
        raise ValueError("one routing group must cover the sequence (route_chunk >= n)")
    if indices.shape[0] != bh:
        raise ValueError("indices must have one row per query head")
    if tma:
        if k.stride(-1) != 1 or v.stride(-1) != 1:
            raise ValueError("tma=True needs unit-stride head dim")
        _ensure_allocator()
    pos, rk, rv, cnt = compact_routes(k, v, indices, n=n, t=t, num_heads=num_heads, kv_groups=kv_groups,
                                      window=window, block_m=block_m, block_n=block_n)
    if out is None:
        out = torch.empty((t, bh, d), dtype=q.dtype, device=q.device).permute(1, 0, 2)
    elif out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("out must match q's shape, dtype and device")
    _attention_v7[(triton.cdiv(t, block_m), bh)](
        q, k, v, rk, rv, pos, cnt, out, *q.stride(), *k.stride(), *v.stride(), rk.stride(0), rk.stride(1),
        pos.stride(0), *cnt.stride(), *out.stride(),
        n, t, n - t, d, num_heads, kv_groups, min(front, n), window, scale,
        block_m, block_n, d, tma, ws, num_stages, num_warps=num_warps, num_stages=num_stages)
    return out
