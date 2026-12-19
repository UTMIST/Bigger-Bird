"""DuoAttention decode over a head-sorted 4-bit TurboKV cache: dense KV heads are a contiguous prefix of each layer.

`sort_kv_heads(model, alpha)` reorders every layer's KV heads (and their query-head groups) by descending trained
gate alpha, once, before FP8 install and prefill. The model computes the same function (o_proj sums its inputs in
a different order). Any global top-k head mask by alpha then keeps, in each layer, its first `nd` heads, so the
dense heads are the contiguous views `kc[:nd]` and the streaming heads `kc[nd:]`:

  dense  heads 0..nd-1  -> exp 25 `fast_causal_decode` (row-invariant mma read, ~2.5 TB/s at T <= 4 on H100)
  stream heads nd..hk-1 -> exp 32 `fast_stream_attend` (sink + window, split over 8 CTAs per head, fused rotations)

No copies of the cache and no head-index indirection in either kernel.
"""
import torch

from experiments.exp_32_trained_sparse.cuda_head_selective import fast_head_selective_attend, fast_stream_attend


def kv_head_order(alpha):
    """[L, Hkv] alpha -> [L, Hkv] long: each layer's KV heads by descending alpha (stable)."""
    return torch.stack([torch.sort(a, descending=True, stable=True).indices for a in alpha.float()])


@torch.no_grad()
def sort_kv_heads(model, alpha):
    """Permute each layer's KV heads into descending-alpha order in place (BF16 weights, before install_fp8).

    Returns (sorted alpha [L, Hkv], order [L, Hkv]); order[l, j] is the original KV head now at slot j."""
    cfg = model.config
    hk, h = cfg.num_key_value_heads, cfg.num_attention_heads
    g = h // hk
    order = kv_head_order(alpha)
    for li, layer in enumerate(model.model.layers):
        attn = getattr(layer.self_attn, "_rd_base", layer.self_attn)
        d = getattr(attn, "head_dim", None) or cfg.hidden_size // h
        o = order[li].to(attn.k_proj.weight.device)
        kv_rows = (o[:, None] * d + torch.arange(d, device=o.device)).reshape(-1)
        q_heads = (o[:, None] * g + torch.arange(g, device=o.device)).reshape(-1)
        q_rows = (q_heads[:, None] * d + torch.arange(d, device=o.device)).reshape(-1)
        for lin, rows in ((attn.q_proj, q_rows), (attn.k_proj, kv_rows), (attn.v_proj, kv_rows)):
            lin.weight.copy_(lin.weight.index_select(0, rows))
            if getattr(lin, "bias", None) is not None:
                lin.bias.copy_(lin.bias.index_select(0, rows))
        attn.o_proj.weight.copy_(attn.o_proj.weight.index_select(1, q_rows))
    return torch.gather(alpha.float(), 1, order), order


def prefix_mask(alpha_sorted, frac):
    """Global top round(frac * L * Hkv) heads by alpha, as per-layer prefixes: int32 [L, Hkv]."""
    from experiments.exp_32_trained_sparse.train_gates import make_head_dense_mask
    counts = make_head_dense_mask(alpha_sorted, frac).sum(1)
    hk = alpha_sorted.shape[1]
    return (torch.arange(hk)[None, :] < counts[:, None]).to(torch.int32)


def floor_mask(alpha, frac, floor):
    """Top round(frac * L * Hkv) heads by alpha with at least `floor` dense heads in every layer: each layer's top
    `floor` heads first, then the highest remaining alphas globally. int32 [L, Hkv]; on a head-sorted alpha every
    layer's dense heads are still a prefix."""
    L, hk = alpha.shape
    k = int(round(frac * L * hk))
    floor = max(0, min(int(floor), hk))
    if floor * L > k:
        raise ValueError(f"floor {floor} x {L} layers exceeds the {k}-head budget")
    a = alpha.float()
    mask = torch.zeros(L, hk, dtype=torch.int32)
    if floor:
        top = torch.sort(a, dim=1, descending=True, stable=True).indices[:, :floor]
        mask.scatter_(1, top, 1)
    rest = k - int(mask.sum())
    if rest > 0:
        score = a.masked_fill(mask.bool(), float("-inf")).reshape(-1)
        order = torch.sort(score, descending=True, stable=True).indices[:rest]
        mask.view(-1)[order] = 1
    return mask


def prefix_counts(head_dense):
    """[L, Hkv] prefix mask -> list of per-layer dense counts (raises if a layer's mask is not a prefix)."""
    counts = []
    for row in head_dense.int().cpu():
        nd = int(row.sum())
        if not bool(row[:nd].all()):
            raise ValueError(f"head mask {row.tolist()} is not a prefix; sort the KV heads first (sort_kv_heads)")
        counts.append(nd)
    return counts


def prefix_attend(q, kc, kn, vc, vn, nd, codebook, rot, *, scale, length, sink=128, window=512, anc=None,
                  tile_mode="v8", stream_ids=None, stream_kernel="split"):
    """Attention for q [T, H, D] with KV heads [0, nd) reading the whole cache and [nd, Hkv) sink + window only.

    `stream_ids`: preallocated int32 arange(Hkv - nd) (pass it inside CUDA graphs to avoid a host copy; only the
    "coop" stream kernel uses it). `stream_kernel`: "split" (fast_stream_attend) or "coop" (the original path)."""
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode

    t, h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    parts = []
    if nd > 0:
        parts.append(fast_causal_decode(q[:, :nd * g], kc[:nd], kn[:nd], vc[:nd], vn[:nd], codebook, rot,
                                        scale=scale, length=length, anc=anc, tile_mode=tile_mode))
    if nd < hk:
        if stream_kernel == "split":
            parts.append(fast_stream_attend(q[:, nd * g:], kc[nd:], kn[nd:], vc[nd:], vn[nd:], codebook, rot,
                                            scale=scale, length=length, sink=sink, window=window, anc=anc))
        else:                                               # "coop": the original one-CTA-per-head path
            if stream_ids is None:
                stream_ids = torch.arange(hk - nd, device=q.device, dtype=torch.int32)
            parts.append(fast_head_selective_attend(
                q[:, nd * g:], kc[nd:], kn[nd:], vc[nd:], vn[nd:], None, codebook, rot, scale=scale,
                length=length, sink=sink, window=window, anc=anc, dense_ids=stream_ids[:0], sparse_ids=stream_ids))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
