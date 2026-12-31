"""Bigger Bird sparse prefill kernel, v8: FlashAttention-3 for the window band, Triton for sink + routed keys.

The window band (each query's last `window` keys, causal) is ~97% of the work at 1M and is plain banded dense
attention, which FA3 runs near Hopper peak (warp-specialized TMA loads, ping-pong softmax/GEMM overlap) and Triton
does not. v8 splits Bigger Bird's key set for query i into two disjoint parts:

  band(i) = { j : i - window + 1 <= j <= i }                       -> FA3, causal, window_size=(window - 1, 0)
  far(i)  = { j in sink U routed : j < i - window + 1 }            -> Triton (v7's compacted routed loop)

(v3-v7 see sink j < front, the window [max(i - window + 1, front), i] and routed keys j >= front outside the window;
that is exactly band U far, with no key counted twice.) The far kernel reads FA3's output and log-sum-exp and merges
the two partial softmaxes exactly:

  out = (o_band * exp(lse_band) + acc_far) / (exp(lse_band) + denom_far)      (computed in a shared max frame)

and writes into `out` (Q's own buffer with out=q, as v3-v7). Results equal v7 to BF16 rounding (FA3's output is
rounded to BF16 before the merge), not bit for bit.

FA3 comes from `flash_attn_interface` if installed, otherwise the prebuilt Hugging Face kernels-hub build
(`kernels-community/flash-attn3`, torch stable-ABI CUDA 13; see fa3_func). Hopper (sm_90) only; elsewhere v8 runs v7. Other routings (vertical_scope, chunk, tile2) go to v7 / v6.
"""
import functools
import importlib.util
import os
import sys
import warnings

import torch
import triton
import triton.language as tl

from kernels.bigger_bird_flash_v7 import bigger_bird_flash_v7


FA3_REPO, FA3_REVISION = "kernels-community/flash-attn3", "v1"
FA3_BUILD = "torch-stable-abi29-cu130-x86_64-linux"      # torch stable ABI (>= 2.9) + CUDA 13: loads on torch 2.14


@functools.lru_cache(maxsize=None)
def fa3_func():
    """FA3's flash_attn_func: `flash_attn_interface` if installed, else the prebuilt kernels-hub build loaded straight
    from the Hugging Face cache (downloaded on first use; HF_HUB_OFFLINE=1 works once cached) or from $BB_FA3_DIR.
    The hub's own loader package is also called `kernels` and is shadowed by this repo's kernels/ package, so the
    build is imported here as the package `bb_flash_attn3` instead."""
    try:
        from flash_attn_interface import flash_attn_func
        return flash_attn_func
    except ImportError:
        pass
    path = os.environ.get("BB_FA3_DIR")
    if not path:
        from huggingface_hub import snapshot_download
        path = os.path.join(snapshot_download(FA3_REPO, revision=FA3_REVISION, allow_patterns=[f"build/{FA3_BUILD}/*"]),
                            "build", FA3_BUILD)
    name = "bb_flash_attn3"
    spec = importlib.util.spec_from_file_location(name, os.path.join(path, "__init__.py"),
                                                  submodule_search_locations=[path])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.flash_attn_func


@functools.lru_cache(maxsize=None)
def fa3_available(device=None):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device)[0] != 9:
        return False
    try:
        fa3_func()
    except Exception as exc:                  # v8 then runs v7: say so, a silent fallback hides the missing speedup
        warnings.warn(f"FA3 unavailable, bigger_bird_flash_v8 falls back to v7: {exc!r}")
        return False
    return True


@triton.jit
def _far_merge(Q, RK, RV, RP, CNT, OB, LSE, OUT,
               sq0, sq1, sq2, sr0, sr1, sp0, sc0, sc1, sb0, sb1, sb2, sl0, sl1, so0, so1, so2,
               T, OFFSET, D: tl.constexpr, WINDOW, SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BD: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    local_qs = block * BM + tl.arange(0, BM)
    qs = local_qs + OFFSET
    ds = tl.arange(0, BD).to(tl.int64)
    ns = tl.arange(0, BN).to(tl.int64)
    rows = (local_qs[:, None] < T) & (ds[None, :] < D)
    q = tl.load(Q + bh * sq0 + local_qs[:, None] * sq1 + ds[None, :] * sq2, rows, other=0)
    acc = tl.full((BM, BD), 0, tl.float32)
    denom = tl.full((BM,), 0, tl.float32)
    maximum = tl.full((BM,), -1.0e20, tl.float32)
    cnt = tl.load(CNT + bh * sc0 + block * sc1)
    rkbase = RK + bh * sr0 + ds[:, None]
    rvbase = RV + bh * sr0 + ds[None, :]
    for start in range(0, cnt, BN):
        slots = start + ns
        pos = tl.load(RP + bh * sp0 + slots)
        keys = tl.load(rkbase + slots[None, :] * sr1)
        values = tl.load(rvbase + slots[:, None] * sr1)
        valid = pos[None, :] < qs[:, None] - WINDOW + 1           # padding (pos = N) is never valid
        scores = tl.dot(q, keys) * (SCALE * 1.4426950408889634)
        scores = tl.where(valid, scores, -float("inf"))
        new_max = tl.maximum(tl.maximum(maximum, tl.max(scores, 1)), -1.0e20)
        alpha = tl.exp2(maximum - new_max)
        p = tl.exp2(scores - new_max[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), values)
        denom = denom * alpha + tl.sum(p, 1)
        maximum = new_max
    # Merge with the band: FA3 gives o_band (normalized) and lse_band (natural log), every row has >= 1 band key.
    band = tl.load(OB + bh * sb1 + local_qs[:, None] * sb0 + ds[None, :] * sb2, rows, other=0).to(tl.float32)
    lse = tl.load(LSE + bh * sl0 + local_qs * sl1, local_qs < T, other=0) * 1.4426950408889634
    top = tl.maximum(lse, maximum)
    w_band = tl.exp2(lse - top)
    w_far = tl.exp2(maximum - top)
    out = (band * w_band[:, None] + acc * w_far[:, None]) / (w_band + denom * w_far)[:, None]
    tl.store(OUT + bh * so0 + local_qs[:, None] * so1 + ds[None, :] * so2, out, rows)


def compact_far(k, v, indices, *, n, t, front, num_heads, kv_groups, window, block_m, block_n):
    """Sink positions [0, front) + shared routed positions >= front (-1 / sink duplicates dropped), sorted, padded
    with n to a multiple of block_n; their K / V rows gathered contiguous [BH, R_pad, D]; per-query-tile counts of
    slots that can precede some row's band."""
    bh, dev = indices.shape[0], k.device
    idx = indices[:, 0, :]
    routed = torch.where(idx >= front, idx, n).to(torch.int32)
    sink = torch.arange(front, device=dev, dtype=torch.int32)[None].expand(bh, -1)
    pos = torch.cat([sink, routed], -1).sort(-1).values
    r = pos.shape[-1]
    r_pad = max(block_n, triton.cdiv(r, block_n) * block_n)
    pos = torch.nn.functional.pad(pos, (0, r_pad - r), value=n).contiguous()
    heads = torch.arange(bh, device=dev)
    kvh = (heads // num_heads) * (num_heads // kv_groups) + (heads % num_heads) // kv_groups
    take = pos.clamp(max=n - 1).long()
    pad = (pos >= n)[..., None]
    rk = k[kvh[:, None], take].masked_fill_(pad, 0)
    rv = v[kvh[:, None], take].masked_fill_(pad, 0)
    bound = (torch.arange(triton.cdiv(t, block_m), device=dev, dtype=torch.int32) * block_m
             + (n - t) + block_m - window)
    cnt = torch.searchsorted(pos, bound[None].expand(bh, -1).contiguous()).to(torch.int32)
    return pos, rk, rv, cnt


def bigger_bird_flash_v8(q, k, v, indices, *, front=64, window=256, num_heads=32, route_chunk=None, kv_groups=1,
                         scale=1.0, block_m=64, block_n=64, num_warps=4, num_stages=2, token_mask=None,
                         tma=False, ws=False, out=None, chunk=262144):
    """Drop-in for kernels.bigger_bird_flash_v7.bigger_bird_flash_v7 (batch 1: q [H, T, D], k / v [H / groups, N, D]).
    block_m / block_n / num_warps / num_stages apply to the far-key kernel; tma / ws are unused (FA3 does the band).
    chunk: queries per FA3 call (extra memory ~ chunk * H * D * 2 bytes + LSE)."""
    if token_mask is not None:
        raise ValueError("v8 kernel has no token_mask")
    if indices.ndim == 2:
        indices = indices[:, None, :]
    bh, t, d = q.shape
    n = k.shape[1]
    if (indices.shape[1] != 1 or bh != num_heads or q.dtype != torch.bfloat16 and q.dtype != torch.float16
            or d not in (64, 96, 128, 192, 256) or not fa3_available(q.device)):
        return bigger_bird_flash_v7(q, k, v, indices, front=front, window=window, num_heads=num_heads,
                                    route_chunk=route_chunk, kv_groups=kv_groups, scale=scale, block_m=block_m,
                                    block_n=block_n, num_warps=num_warps, num_stages=num_stages, tma=tma, ws=ws,
                                    out=out)
    if route_chunk is not None and route_chunk < n:
        raise ValueError("one routing group must cover the sequence (route_chunk >= n)")
    if q.shape[0] != k.shape[0] * kv_groups or k.shape != v.shape or n < t:
        raise ValueError("Q [H,T,D] and K/V [H/kv_groups,N,D] must match; N >= T")
    if out is None:
        out = torch.empty((t, bh, d), dtype=q.dtype, device=q.device).permute(1, 0, 2)
    elif out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("out must match q's shape, dtype and device")
    front = min(front, n)
    window = min(window, n)
    chunk = max(block_m, chunk // block_m * block_m)
    far = None
    if window < n:
        far = compact_far(k, v, indices, n=n, t=t, front=front, num_heads=num_heads, kv_groups=kv_groups,
                          window=window, block_m=block_m, block_n=block_n)
    fa = fa3_func()
    # Query chunks bound FA3's own output / LSE buffers to `chunk` rows (at 4M a full [T, H, D] copy is 34 GB). Each
    # chunk's band reads keys [first query - window + 1, last query]; FA3 aligns causal masks bottom-right, so the
    # key slice ending at the chunk's last query gives the same band. The merge writes only the chunk's own rows, so
    # out=q stays safe: later chunks' Q rows are untouched until their own turn.
    for a in range(0, t, chunk):
        b = min(a + chunk, t)
        ks = max(0, n - t + a - window + 1)
        ke = n - t + b
        res = fa(q[:, a:b].transpose(0, 1)[None], k[:, ks:ke].transpose(0, 1)[None], v[:, ks:ke].transpose(0, 1)[None],
                 softmax_scale=scale, causal=True, window_size=(window - 1, 0), return_attn_probs=True)
        band, lse = res[0][0], res[1][0]                               # [b - a, H, D], [H, b - a] fp32
        if far is None:                                               # every visible key is in the band
            out[:, a:b].copy_(band.transpose(0, 1))
            continue
        pos, rk, rv, cnt = far
        cnt = cnt[:, a // block_m:]
        qa, oa = q[:, a:b], out[:, a:b]
        _far_merge[(triton.cdiv(b - a, block_m), bh)](
            qa, rk, rv, pos, cnt, band, lse, oa, *qa.stride(), rk.stride(0), rk.stride(1), pos.stride(0),
            *cnt.stride(), *band.stride(), *lse.stride(), *oa.stride(),
            b - a, n - t + a, d, window, scale, block_m, block_n, d, num_warps=num_warps, num_stages=num_stages)
        del res, band, lse
    return out
