"""Inference kernel for a shared prefix, independent articles and global question.

Only the question reads across article boundaries. Each program owns rows in
one segment and iterates over a packed list of prefix + causal local keys.
"""

import torch
import triton
import triton.language as tl

from bigger_bird.kernels.bigger_bird_flash import _step


@triton.jit
def _article(
    Q,
    K,
    V,
    Out,
    Tiles,
    N,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    i = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // (H // HK)
    tile = Tiles + 4 * i
    start = tl.load(tile)
    stop = tl.load(tile + 1)
    prefix = tl.load(tile + 2)
    local = tl.load(tile + 3)
    rows = start + tl.arange(0, BM)
    ds = tl.arange(0, D)
    off = (rows[:, None].to(tl.int64) * H + h) * D + ds[None, :]
    q = tl.load(Q + off, rows[:, None] < stop, other=0.0)
    acc = tl.full((BM, D), 0, tl.float32)
    denom = tl.full((BM,), 0, tl.float32)
    maximum = tl.full((BM,), -1.0e20, tl.float32)
    for b in range(tl.cdiv(prefix + stop - local, BN)):
        j = b * BN + tl.arange(0, BN)
        pos = tl.where(j < prefix, j, j - prefix + local)
        valid = (pos[None, :] <= rows[:, None]) & (pos[None, :] < stop)
        acc, denom, maximum = _step(
            q,
            K,
            V,
            pos,
            valid,
            Q,
            0,
            0,
            0,
            False,
            hk,
            D,
            HK * D,
            1,
            D,
            HK * D,
            1,
            ds,
            D,
            N,
            SCALE,
            acc,
            denom,
            maximum,
        )
    tl.store(Out + off, acc / tl.maximum(denom[:, None], 1e-20), rows[:, None] < stop)


def article_attention(q, k, v, tiles, scale):
    """Contiguous [tokens, heads, dim] with grouped K/V. Use atlas_blocks.layout for tiles."""
    n, h, d = q.shape
    hk = k.size(1)
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or d not in (64, 128)
        or k.shape != (n, hk, d)
        or v.shape != k.shape
        or h % hk
        or tiles.ndim != 2
        or tiles.shape[1] != 4
        or tiles.dtype != torch.int32
        or any(x.device != q.device or not x.is_contiguous() for x in (q, k, v, tiles))
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("invalid tensors for article attention")
    out = torch.empty_like(q)
    _article[(tiles.size(0), h)](
        q, k, v, out, tiles, n, h, hk, d, scale, 64, 64, num_warps=4, num_stages=2
    )
    return out
