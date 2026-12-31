"""Stage T. Question-directed attention without article-to-article token edges."""

import numpy as np


def boundaries(docs, starts, offsets):
    """The chat prefix is global. Split on title starts and the question suffix."""
    beg = offsets[:, 0]
    end = offsets[:, 1]

    def token_at(pos):
        return int(np.flatnonzero((end > pos) & (end > beg))[0])

    ids = list(starts)
    bounds = [token_at(starts[i] - len(docs[i][0]) - 1) for i in ids]
    last = ids[-1]
    bounds.append(token_at(starts[last] + len(docs[last][1]) + 2))
    return bounds


def layout(n, bounds):
    """Tiles of [start, stop, shared prefix size, local start]. No dense mask."""
    if (
        not bounds
        or not 0 <= bounds[0] < bounds[-1] < n
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
    ):
        raise ValueError("expected sorted document boundaries and a question suffix")
    # Combine the header and first article. Both see all earlier tokens.
    segments = [(0, bounds[1], 0, 0)]
    segments.extend((s, e, bounds[0], s) for s, e in zip(bounds[1:], bounds[2:]))
    segments.append((bounds[-1], n, 0, 0))
    tiles = []
    edges = 0
    for s, e, prefix, base in segments:
        for start in range(s, e, 64):
            tiles.append([start, min(start + 64, e), prefix, base])
        edges += (e - s) * (prefix + s - base) + (e - s) * (e - s + 1) // 2
    return tiles, edges


def reference_mask(n, bounds, device):
    """Dense oracle for small tests only. Independent of tile construction."""
    import torch

    idx = torch.arange(n, device=device)
    group = torch.bucketize(idx, torch.tensor(bounds, device=device), right=True)
    return (idx[:, None] >= idx[None, :]) & (
        (group[:, None] == group[None, :])
        | (group[None, :] == 0)
        | (group[:, None] == len(bounds))
    )


def selfcheck():
    """Verify GQA, partial tiles and a global tail with BF16 against a dense masked reference."""
    import torch
    import torch.nn.functional as F
    from bigger_bird.kernels.article_flash import article_attention

    g = torch.Generator(device="cuda").manual_seed(123)
    errors = []
    for n, b in [
        (231, [19, 82, 121, 218]),
        (701, [33, 258, 260, 581, 630]),
        (64, [0, 51]),
    ]:
        tiles, _ = layout(n, b)
        tiles = torch.tensor(tiles, device="cuda", dtype=torch.int32)
        q, k, v = [
            torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16, generator=g)
            for h in [32, 8, 8]
        ]
        got = article_attention(q, k, v, tiles, 128**-0.5)
        m = reference_mask(n, b, "cuda")
        ref = F.scaled_dot_product_attention(
            q.transpose(0, 1).float(),
            k.transpose(0, 1).float().repeat_interleave(4, dim=0),
            v.transpose(0, 1).float().repeat_interleave(4, dim=0),
            attn_mask=m,
        ).transpose(0, 1)
        diff = (got.float() - ref).abs()
        errors.append([diff.mean().item(), diff.max().item()])
        assert diff.mean() < 0.003 and diff.max() < 0.035, errors
    return errors


def attention_scores(model, ids, bounds, mode="sparse", layers=24, *, dual_rows=0):
    """Nemotron prefill through layer 23. Extract the final query at every layer.

    The sparse and dense variants share positions, projections, signal and reader.
    'full' uses the same Triton kernel as 'sparse' but all causal edges, with
    contiguous tiles. 'dense' is PyTorch SDPA as in the initial development run.
    'oracle' validates the kernel with a full mask, only on small development cases.
    With dual_rows > 0 return [layers, 2, tokens]: Stage R's last-position
    and last-dual_rows attention signals from the same prefill.
    """
    import torch
    import torch.nn.functional as F
    from bigger_bird.attention.lean_prefill import _rope, query_mass
    from bigger_bird.kernels.article_flash import article_attention

    if mode not in ("sparse", "full", "dense", "oracle"):
        raise ValueError(mode)
    stack = model.model
    dev = model.device
    n = len(ids)
    if dual_rows < 0 or dual_rows > n or (mode in ("sparse", "oracle") and dual_rows > n - bounds[-1]):
        raise ValueError("all scored query rows must be in the global suffix")
    tiles = None
    if mode in ("sparse", "full"):
        rows = layout(n, bounds)[0] if mode == "sparse" else [
            [i, min(i + 64, n), 0, 0] for i in range(0, n, 64)
        ]
        tiles = torch.tensor(rows, dtype=torch.int32, device=dev)
    mask = reference_mask(n, bounds, dev) if mode == "oracle" else None
    h = stack.embed_tokens(torch.tensor(ids, device=dev))
    cos, sin = stack.rotary_emb(h[None], torch.arange(n, device=dev)[None])
    scores = []
    for layer in stack.layers[:layers]:
        a = layer.self_attn
        d = a.head_dim
        x = layer.input_layernorm(h)
        q = _rope(a.q_proj(x).view(n, -1, d), cos[0], sin[0])
        k = _rope(a.k_proj(x).view(n, -1, d), cos[0], sin[0])
        v = a.v_proj(x).view(n, -1, d)
        if tiles is not None:
            out = article_attention(q, k, v, tiles, a.scaling)
        else:
            out = F.scaled_dot_product_attention(
                *(t.transpose(0, 1)[None] for t in (q, k, v)),
                attn_mask=mask,
                is_causal=mask is None,
                scale=a.scaling,
                enable_gqa=True,
            )[0].transpose(0, 1)
        if dual_rows:
            last = torch.zeros(n, device=dev, dtype=torch.float32)
            mass = query_mass(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                              a.scaling, dual_rows, {"r1": last})
            scores.append(torch.stack((last, mass)))
        else:
            # Last prompt query can see the entire prefix in every mode.
            z = (
                torch.bmm(q[-1].view(k.shape[1], -1, d).float(), k.permute(1, 2, 0).float())
                * a.scaling
            )
            scores.append(z.softmax(-1).flatten(0, 1).amax(0))
        h = h + a.o_proj(out.reshape(n, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return torch.stack(scores).cpu().numpy()
