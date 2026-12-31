"""Memory-lean, layer-by-layer prefill for multi-million-token prompts on one GPU (BUDGET_RD.md, stage C).

Same math as the HF forward with RDAttention installed (plus bigger_bird.runtime.mlp_chunk, inplace_residual and cpu_embed), but
only one full-length residual stream and one layer's Q / K / V / attention output are live at a time:
  * input norm + Q/K/V projections + RoPE run in `chunk`-token slices straight into [n, heads, d] buffers (the HF
    layout), so the full-length norm output is never materialised;
  * the attention runs once over the whole layer: the Bigger Bird sparse kernel (`RDAttention.sparse_prefill`, with
    the length-dependent window when `window_pow` is set) or, for the dense baseline, causal SDPA without a cache;
  * o_proj + the residual add, then post-norm + MLP + the residual add, run in slices in place;
  * with `kv_evict`, each layer's K/V is cut to sink + window + kept keys right after its attention
    (`RDAttention.evict`), so the cache that decode reads stays ~33K keys per layer for v3.
Activations: ~29 KB per token (BF16 residual + Q + K + V + attention output) against ~50 KB for the HF path, so a
4M-token prompt fits on one B200 (~135 GB peak with the weights), and dense single-pass prefill fits too.

Training-free looping (`loop`, stage E; Chen et al. 2026, "Training-Free Looped Transformers", block mode): the layers
a..b form a block B and run K times as damped Euler steps, x <- x + (B(x) - x) / K, starting from the block input
(their K-stage Runge-Kutta with a_ij = 1/K; `beta` mixes in the single-pass output: beta * B(h) + (1 - beta) * x_K).
Every pass re-routes from its own queries (the sparse routes follow the refined hidden states) and writes its K/V to
its own cache slot (`loop_slot`), so decode (`experiments.prefill.looped_decode`) attends exactly as the prompt did.
"""
import math
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.models.llama.modeling_llama import rotate_half


def _rope(x, cos, sin):
    """x [c, heads, d]; cos / sin [c, d] (BF16, as HF's rotary embedding returns them)."""
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


def _cache(model, slots=None):
    cache = DynamicCache(config=model.config)
    slots = slots or model.config.num_hidden_layers
    while len(cache.layers) < slots:
        cache.layers.append(DynamicLayer())
    return cache


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def loop_slot(loop, n_layers, layer, rep):
    """Cache slot of `layer` in loop pass `rep` (pass 0 uses the layer's own slot; extra passes go after the layers)."""
    if rep == 0:
        return layer
    a, b = loop[0], loop[1]
    return n_layers + (rep - 1) * (b - a + 1) + (layer - a)


def loop_slots(loop, n_layers):
    return n_layers if loop is None else n_layers + (loop[2] - 1) * (loop[1] - loop[0] + 1)


_LSE = {}


def attn_lse(q, k, v, scale, causal=True):
    """Attention with its log-sum-exp: q [B, h, Lq, d], k / v [B, h, Lk, d] (same heads); causal = square, top-left.
    Returns out [B, h, Lq, d] in q's dtype and lse [B, h, Lq] FP32 = log sum_j exp(scale q.k_j). CUDA: a fused kernel
    that returns LSE (cuDNN, then flash, then memory-efficient; the last one that worked is tried first, kept in
    `_LSE["backend"]`); CPU: FP32 math."""
    L = q.shape[-2]
    if q.is_cuda:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        names = ["cudnn", "flash", "efficient"]
        if "backend" in _LSE:
            names.remove(_LSE["backend"])
            names.insert(0, _LSE["backend"])
        err = None
        for name in names:
            try:
                if name == "cudnn":
                    r = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, causal, False,
                                                                           scale=scale)
                elif name == "flash":
                    r = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, causal, False, scale=scale)
                else:
                    r = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, causal,
                                                                               scale=scale)
            except RuntimeError as e:                                   # backend unavailable for this shape / GPU
                err = e
                continue
            _LSE["backend"] = name
            lse = r[1].float()
            return r[0], lse.reshape(lse.shape[0], lse.shape[1], -1)[..., :L]
        raise err
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    if causal:
        s = s.masked_fill(torch.ones(L, L, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    lse = s.logsumexp(-1)
    return ((s - lse[..., None]).exp() @ v.float()).to(q.dtype), lse


def _runs(mask):
    """Maximal runs of equal value in a bool vector: [(start, end, value)]."""
    if mask.numel() == 0:
        return []
    cut = (torch.nonzero(mask[1:] != mask[:-1]).flatten() + 1).tolist()
    starts, ends = [0] + cut, cut + [mask.numel()]
    vals = mask[starts].tolist()
    return list(zip(starts, ends, vals))


def _merge(acc_o, acc_l, o, lse, s):
    """Fold attention over a disjoint key set (normalised output o, log-sum-exp lse) into rows s: of the running
    (acc_o FP32, acc_l): the softmax over the union of the key sets, exactly."""
    a = acc_l[:, s:]
    m = torch.maximum(a, lse)
    wa, wb = (a - m).exp(), (lse - m).exp()
    acc_o[:, s:] = (acc_o[:, s:] * wa[..., None] + o.float() * wb[..., None]) / (wa + wb)[..., None]
    acc_l[:, s:] = m + (wa + wb).log()


def _exact_rows(q, k, v, scale, lo, hi, dilute=None, block=64):
    """Rows lo:hi of causal attention (q [1, H, n, d], k / v [1, Hk, n, d]) computed directly in FP32, with the
    stage F far-key weights when `dilute` is given. For a few hundred rows (a question tail)."""
    H, Hk = q.shape[1], k.shape[1]
    g = H // Hk
    out = torch.empty(1, H, hi - lo, q.shape[-1], device=q.device, dtype=q.dtype)
    for r0 in range(lo, hi, block):
        r1 = min(hi, r0 + block)
        qi = torch.arange(r0, r1, device=q.device)[:, None]
        ki = torch.arange(r1, device=q.device)[None]
        bias = torch.zeros(r1 - r0, r1, device=q.device).masked_fill(ki > qi, float("-inf"))
        if dilute is not None:
            far = (qi - ki > dilute["window"]) & ~dilute["protect"][None, :r1]
            bias += far.float() * math.log(dilute["factor"])
        for h in range(Hk):
            s = q[0, h * g:(h + 1) * g, r0:r1].float() @ k[0, h, :r1].float().T * scale + bias
            out[0, h * g:(h + 1) * g, r0 - lo:r1 - lo] = (s.softmax(-1) @ v[0, h, :r1].float()).to(q.dtype)
            del s
    return out


def _diluted_all_rows(q, k, v, scale, dilute):
    """Every row diluted, from exact fused attentions per KV head merged by log-sum-exp (W = window; every call at the
    model's head dim, where cuDNN is fastest):
      near, same W-chunk:      keys [cW, i] of row i in chunk c (chunks batched; the tail chunk zero-padded);
      near, previous chunk:    keys [i - W, cW) = the previous chunk's keys at local index >= the row's local index,
                               which is causal after reversing both chunks (padded rows land first and are dropped);
      far:                     keys [0, i - W - 1], split into maximal runs [a, b) of protected / unprotected keys:
                               rows a+W+1 .. b+W see keys [a, i-W-1] (a shifted causal square), rows from b+W+1 see
                               all of [a, b) (rectangular, no mask); an unprotected run's LSE gets + log factor.
    Every piece is a positive sum over a disjoint key set, so the merge has no cancellation."""
    H, Hk, n, d = q.shape[1], k.shape[1], q.shape[2], q.shape[3]
    g = H // Hk
    W = dilute["window"]
    nW = -(-n // W)
    npad = nW * W
    logf = math.log(dilute["factor"])
    runs = _runs(dilute["protect"][:max(0, n - W - 1)])
    assert len(runs) <= 512, "too many protected spans"
    out = torch.empty_like(q)
    for j in range(Hk):
        qg = q[0, j * g:(j + 1) * g].contiguous()                                   # [g, n, d]
        kh, vh = k[0, j], v[0, j]
        qp = F.pad(qg, (0, 0, 0, npad - n)).view(g, nW, W, d).transpose(0, 1).contiguous()
        kp = F.pad(kh, (0, 0, 0, npad - n)).view(nW, 1, W, d).expand(nW, g, W, d).contiguous()
        vp = F.pad(vh, (0, 0, 0, npad - n)).view(nW, 1, W, d).expand(nW, g, W, d).contiguous()
        o, lse = attn_lse(qp, kp, vp, scale)                                        # near, same chunk
        acc_o = o.float().transpose(0, 1).reshape(g, npad, d)[:, :n].contiguous()
        acc_l = lse.transpose(0, 1).reshape(g, npad)[:, :n].contiguous()
        del o, lse
        if nW > 1:                                                                  # near, previous chunk
            o, lse = attn_lse(qp[1:].flip(2), kp[:-1].flip(2), vp[:-1].flip(2), scale)
            o = o.flip(2).transpose(0, 1).reshape(g, npad - W, d)[:, :n - W]
            lse = lse.flip(2).transpose(0, 1).reshape(g, npad - W)[:, :n - W]
            _merge(acc_o, acc_l, o, lse, W)
            del o, lse
        del qp, kp, vp
        for a, b, protected in runs:                                                # far, by runs
            w = 0.0 if protected else logf
            r0, r1 = a + W + 1, min(b + W + 1, n)                                   # boundary inside the run
            ks = lambda lo, hi, t: t[lo:hi][None, None].expand(1, g, hi - lo, d)
            o, lse = attn_lse(qg[None, :, r0:r1], ks(a, a + r1 - r0, kh), ks(a, a + r1 - r0, vh), scale)
            _merge(acc_o[:, :r1], acc_l[:, :r1], o[0], lse[0] + w, r0)
            del o, lse
            if b + W + 1 < n:                                                       # the whole run
                o, lse = attn_lse(qg[None, :, b + W + 1:], ks(a, b, kh), ks(a, b, vh), scale, causal=False)
                _merge(acc_o, acc_l, o[0], lse[0] + w, b + W + 1)
                del o, lse
        out[0, j * g:(j + 1) * g] = acc_o.to(q.dtype)
        del acc_o, acc_l, qg
    return out


def diluted_attention(q, k, v, scale, dilute):
    """Causal attention in which every key more than `dilute["window"]` positions behind its query and not in
    `dilute["protect"]` (bool [n]: sink, needles) has its weight multiplied by `dilute["factor"]` (score + log factor),
    for query rows in `dilute["rows"]` = (lo, hi). Multiplying a key's weight by D is exactly what D identical copies of
    it would do to the softmax, so this emulates D times as much far filler around the same needles (stage F).
    q [1, H, n, d], k / v [1, Hk, n, d] (GQA). Mostly-diluted rows: `_diluted_all_rows` (fused causal kernels), with
    the undiluted rows redone (a prefix: causal SDPA on the prefix; a tail of up to 16K rows: `_exact_rows`); a few
    diluted rows: dense SDPA, then those rows redone by `_exact_rows`."""
    if dilute.get("redo"):                              # stage P: (lo, hi, diluted?) rows that differ from `rows`
        out = diluted_attention(q, k, v, scale, {**dilute, "redo": None})
        for a, b, on in dilute["redo"]:
            out[:, :, a:b] = _exact_rows(q, k, v, scale, a, b, dilute if on else None)
        return out
    n = q.shape[-2]
    lo, hi = dilute["rows"]
    lo, hi = max(0, lo), min(n, hi)
    if hi - lo > n // 2:
        out = _diluted_all_rows(q, k, v, scale, dilute)
        if lo > 0:
            out[:, :, :lo] = F.scaled_dot_product_attention(q[:, :, :lo], k[:, :, :lo], v[:, :, :lo], is_causal=True,
                                                            scale=scale, enable_gqa=True)
        if hi < n:
            assert n - hi <= 16384, "undiluted tail too long for _exact_rows"
            out[:, :, hi:] = _exact_rows(q, k, v, scale, hi, n)
        return out
    assert hi - lo <= 16384, "diluted rows too many for _exact_rows"
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
    if hi > lo:
        out[:, :, lo:hi] = _exact_rows(q, k, v, scale, lo, hi, dilute)
    return out


def attention_probe(q, k, scale, rows, spans, dilute=None):
    """Exact causal attention of the query rows `rows` over every key (q [1, H, n, d], k [1, Hk, n, d]): per row, the
    probability mass on each span of key positions (mean and max over heads), and the effective number of keys
    exp(entropy) (mean over heads). Returns [len(rows), len(spans) * 2 + 1] FP32 on the CPU. For a sparse layer the
    rows must lie in its exact tail, where this is the attention the kernel computes; with `dilute` (a dense layer
    using `diluted_attention`) the same far-key weights are applied."""
    H, Hk = q.shape[1], k.shape[1]
    g = H // Hk
    out = []
    for r in rows:
        p = torch.empty(H, r + 1, device=q.device, dtype=torch.float32)
        bias = None
        if dilute is not None and dilute["rows"][0] <= r < dilute["rows"][1]:
            kp = torch.arange(r + 1, device=q.device)
            bias = ((r - kp > dilute["window"]) & ~dilute["protect"][:r + 1]).float() * math.log(dilute["factor"])
        for h in range(Hk):
            sc = q[0, h * g:(h + 1) * g, r].float() @ k[0, h, :r + 1].float().T * scale
            p[h * g:(h + 1) * g] = (sc if bias is None else sc + bias).softmax(-1)
        mass = torch.stack([p[:, sp[sp <= r]].sum(-1) for sp in spans], 1)        # [H, spans]
        ent = -(p * p.clamp_min(1e-30).log()).sum(-1)
        out.append(torch.cat([mass.mean(0), mass.amax(0), ent.exp().mean()[None]]))
        del p
    return torch.stack(out).cpu()


def query_mass(q, k, scale, r=64, extra=None):
    """[n] FP32: for every key, the max over query heads of the mean causal softmax probability that the last r
    queries put on it (q [1, H, n, d], k [1, Hk, n, d], GQA: KV head j serves query heads j*g..j*g+g-1). The same
    quantity the router scores keys by (`RDAttention._route_col`, max over heads), without the sink / window mask.
    `extra` = dict of zeroed [n] FP32 tensors to fill (any subset): "mean" = the mean, not max, over query heads;
    "last" = the last query's raw inner product with every key summed over query heads (GemFilter's score, stage H);
    "r1" = the max over query heads of the last query's own softmax (the r = 1 score, stage L)."""
    H, n, d = q.shape[1], k.shape[2], q.shape[3]
    hk = k.shape[1]
    g, r = H // hk, min(r, n)
    future = torch.arange(n, device=q.device)[None, :] > torch.arange(n - r, n, device=q.device)[:, None]   # [r, n]
    out = torch.zeros(n, device=q.device, dtype=torch.float32)
    for j in range(hk):                                  # one KV head at a time: [g*r, n] FP32 scores
        s = torch.matmul(q[0, j * g:(j + 1) * g, n - r:].reshape(g * r, d), k[0, j].transpose(0, 1)).float() * scale
        s = s.view(g, r, n).masked_fill_(future[None], -float("inf"))
        s = s.softmax(-1)                                # [g, r, n]
        p = s.mean(1)                                    # [g, n]
        torch.maximum(out, p.amax(0), out=out)
        if extra is not None:
            if "mean" in extra:
                extra["mean"] += p.sum(0) / H
            if "last" in extra:
                extra["last"] += k[0, j].float() @ q[0, j * g:(j + 1) * g, n - 1].float().sum(0)
            if "r1" in extra:
                torch.maximum(extra["r1"], s[:, -1].amax(0), out=extra["r1"])
        del s, p
    return out



def ext_mass(q, k, scale):
    """Stage M (key index): q [H, r, d] (some query rows), k [Hk, m, d] (another prompt's keys, kept from its prefill;
    GQA). Returns ([m], [m]) FP32: the max over query heads of the last row's softmax over these keys only, and of the
    mean over the r rows' softmaxes. No causal mask: every kept key comes before the query rows."""
    H, r, d = q.shape
    hk, m = k.shape[0], k.shape[1]
    g = H // hk
    r1 = torch.zeros(m, device=q.device, dtype=torch.float32)
    rm = torch.zeros_like(r1)
    for j in range(hk):
        p = (torch.matmul(q[j * g:(j + 1) * g].reshape(g * r, d), k[j].transpose(0, 1)).float() * scale).softmax(-1)
        p = p.view(g, r, m)
        torch.maximum(r1, p[:, -1].amax(0), out=r1)
        torch.maximum(rm, p.mean(1).amax(0), out=rm)
        del p
    return r1, rm

def head_mass(q, k, scale, groups, block=32, head=256, tail=256):
    """[H, len(groups), blocks] FP32 (stage H logging): for every query head, the mean causal softmax probability that
    a group's query rows put on each key, then its max over each of the `block`-token blocks `zoom_select` ranks.
    `groups` = lists of row indices. q [1, H, n, d], k [1, Hk, n, d] (GQA)."""
    H, n, d = q.shape[1], k.shape[2], q.shape[3]
    hk = k.shape[1]
    g, lo, hi = H // hk, head, n - tail
    nb = -(-(hi - lo) // block)
    rows = torch.tensor(sorted({r for x in groups for r in x}), device=q.device)
    at = {r: i for i, r in enumerate(rows.tolist())}
    future = torch.arange(n, device=q.device)[None, :] > rows[:, None]
    out = torch.empty(H, len(groups), nb, device=q.device, dtype=torch.float32)
    for j in range(hk):
        s = torch.matmul(q[0, j * g:(j + 1) * g][:, rows].reshape(g * len(rows), d), k[0, j].transpose(0, 1)).float()
        p = (s * scale).view(g, len(rows), n).masked_fill_(future[None], -float("inf")).softmax(-1)
        for i, x in enumerate(groups):
            mid = F.pad(p[:, [at[r] for r in x]].mean(1)[:, lo:hi], (0, nb * block - (hi - lo)))
            out[j * g:(j + 1) * g, i] = mid.view(g, nb, block).amax(-1)
        del s, p
    return out


def zoom_select(score, budget, block=32, halo=1, head=256, tail=256):
    """Sorted token positions for a re-read (stage G): the first `head` and last `tail` tokens, plus the `block`-token
    blocks of the middle with the highest score (max over the block's tokens), each with `halo` neighbouring blocks on
    both sides, added in score order until at least `budget` middle tokens are selected. `score` [n]."""
    n = score.numel()
    head = min(head, n)
    tail = min(tail, n - head)
    lo, hi = head, n - tail
    keep = torch.zeros(n, dtype=torch.bool)
    keep[:lo] = True
    keep[hi:] = True
    m = hi - lo
    if m > 0 and budget > 0:
        nb = -(-m // block)
        pad = torch.full((nb * block,), -float("inf"))
        pad[:m] = score[lo:hi].float().cpu()
        order = pad.view(nb, block).amax(1).argsort(descending=True).tolist()
        chosen, count = [False] * nb, 0
        for b in order:
            for c in range(max(0, b - halo), min(nb, b + halo + 1)):
                if not chosen[c]:
                    chosen[c] = True
                    count += min(block, m - c * block)
            if count >= budget:
                break
        keep[lo:hi] = torch.tensor(chosen).repeat_interleave(block)[:m]
    return keep.nonzero()[:, 0]


def _layer(layer, h, cos, sin, chunk, dense, cache, slot, probe=None, dilute=None, zoom=None):
    """One decoder layer over the whole prompt, updating `h` [n, hidden] in place. With a cache, the layer's K/V go to
    `cache.layers[slot]`: the full K/V (dense) or the evicted set (sparse, `RDAttention.evict`). `probe` = dict(rows,
    spans, out): `attention_probe` of this layer is appended to out. `dilute` (dense only): `diluted_attention`.
    `zoom` = dict(r, scores [layers, n]): row `slot` gets this layer's `query_mass` (read-only: h is unchanged); with
    "mean" and "last" [layers, n] too, its `extra` scores; with "groups" (lists of query rows), zoom["heads"] gets this
    layer's `head_mass` (log, FP16). zoom["seconds"] adds up the time recording takes, zoom["log_seconds"] `head_mass`'s."""
    n = h.shape[0]
    attn = layer.self_attn
    H, Hk, d = attn.num_heads, attn.num_kv_heads, attn.head_dim
    dev, dt = h.device, h.dtype
    qb = torch.empty(n, H, d, device=dev, dtype=dt)
    kb = torch.empty(n, Hk, d, device=dev, dtype=dt)
    vb = torch.empty(n, Hk, d, device=dev, dtype=dt)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        x = layer.input_layernorm(h[None, s:e])[0]
        qb[s:e] = _rope(attn.q_proj(x).view(e - s, H, d), cos[s:e], sin[s:e])
        kb[s:e] = _rope(attn.k_proj(x).view(e - s, Hk, d), cos[s:e], sin[s:e])
        vb[s:e] = attn.v_proj(x).view(e - s, Hk, d)
        del x
    q, k, v = qb.permute(1, 0, 2)[None], kb.permute(1, 0, 2)[None], vb.permute(1, 0, 2)[None]
    if probe is not None:
        probe["out"].append(attention_probe(q, k, attn.scaling, probe["rows"], probe["spans"], dilute if dense else None))
    if zoom is not None:
        _sync()
        t0 = time.perf_counter()
        extra = {x: zoom[x][slot] for x in ("mean", "last", "r1") if x in zoom} or None
        if zoom["r"] > 0:
            zoom["scores"][slot] = query_mass(q, k, attn.scaling, zoom["r"], extra)
        if "keep" in zoom and zoom["keep"][0] <= slot < zoom["keep"][1]:     # stage M: keep this layer's keys
            lo, hi = zoom["keep"][2], zoom["keep"][3]
            zoom["keys"][slot] = k[0, :, lo:hi].clone()
        if "ext" in zoom and slot in zoom["ext"]:                            # stage M: score another prompt's keys
            zoom["ext_r1"][slot], zoom["ext_rm"][slot] = ext_mass(q[0, :, n - zoom["ext_rows"]:], zoom["ext"][slot],
                                                                  attn.scaling)
        _sync()
        zoom["seconds"] = zoom.get("seconds", 0.0) + time.perf_counter() - t0
        if zoom.get("groups"):                          # logging only: its time is kept apart
            t0 = time.perf_counter()
            zoom.setdefault("heads", []).append(head_mass(q, k, attn.scaling, zoom["groups"]).clamp_min(1e-12).log().half().cpu())
            zoom["log_seconds"] = zoom.get("log_seconds", 0.0) + time.perf_counter() - t0
    if dense:
        if dilute is not None:
            out = diluted_attention(q, k, v, attn.scaling, dilute)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn.scaling, enable_gqa=True)
        if cache is not None:
            cache.layers[slot].keys, cache.layers[slot].values = k, v
    else:
        w0, idx0 = attn.window, attn.layer_idx
        if attn.window_pow:
            attn.window = attn.scaled_window(n)
        try:
            out = attn.sparse_prefill(q, k, v)
            if cache is not None:
                attn.layer_idx = slot                  # evict writes cache.layers[layer_idx]
                attn.evict(cache, q, k, v)
        finally:
            attn.window, attn.layer_idx = w0, idx0
    del q, k, v, qb, kb, vb
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        h[s:e] += attn.o_proj(out[0, :, s:e].transpose(0, 1).reshape(e - s, H * d))
    del out
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        h[s:e] += layer.mlp(layer.post_attention_layernorm(h[None, s:e]))[0]


def damped_step(x, y, K, chunk=65536):
    """x <- x + (y - x) / K in FP32, in place (K = 1 copies y)."""
    if K == 1:
        x.copy_(y)
        return
    for s in range(0, x.shape[0], chunk):
        e = min(x.shape[0], s + chunk)
        xs = x[s:e].float()
        x[s:e] = (xs + (y[s:e].float() - xs) / K).to(x.dtype)


def _damped_from_host(h, x_host, K, chunk):
    """h <- x + (h - x) / K where h holds the block output and x (the block input) sits in host memory."""
    for s in range(0, h.shape[0], chunk):
        e = min(h.shape[0], s + chunk)
        xs = x_host[s:e].to(h.device, non_blocking=True).float()
        h[s:e] = (xs + (h[s:e].float() - xs) / K).to(h.dtype)


@torch.inference_mode()
def lean_prefill(model, ids, *, chunk=65536, dense=False, last=1, loop=None, keep_dense=False, loop_offload=None,
                 positions=None, probe=None, dilute=None, zoom=None, upto=None):
    """Prefill `ids` [1, n]. Returns (cache with the evicted K/V per layer, or None; FP32 logits of the last position
    [vocab], or of the last `last` positions [last, vocab] when last > 1; prefill seconds). Sparse layers must use
    `kv_evict` (a full sparse-prefilled cache is not kept). `keep_dense` keeps the full dense cache (short prompts).
    `loop` = (a, b, K, beta) loops layers a..b (module doc); the cache then has `loop_slots` slots. `loop_offload`
    (default: n >= 1M) keeps the block input in pinned host memory during each pass instead of a second GPU residual
    stream (33 GB at 4M); beta must be 0 then. `positions` [n] (default 0..n-1) are the RoPE position ids (stage F
    stretches them); `probe` = dict(rows, spans, out) records `attention_probe` per layer (unlooped prefill only);
    `dilute` (dense only, stage F) = dict(factor, window, protect, rows): see `diluted_attention`. `zoom` = dict(r)
    (unlooped only, stage G) gets zoom["scores"] [layers, n] FP32: each layer's `query_mass` of the last r queries; with
    zoom["extra"] true also zoom["mean"] and zoom["last"] [layers, n], with zoom["r1"] true zoom["r1"] [layers, n]
    (see `query_mass`); r = 0 records no query_mass. Stage M: zoom["keep"] = (a, b, lo, hi) keeps layers a..b-1's keys
    of positions lo..hi-1 in zoom["keys"][layer] ([Hk, hi - lo, d], after RoPE); zoom["ext"] = {layer: such keys} with
    zoom["ext_rows"] = r scores them by the last r query rows (`ext_mass`) into zoom["ext_r1"] / zoom["ext_rm"][layer]. `upto`: run only
    the first `upto` layers (GemFilter's filter pass; the returned logits then mean nothing)."""
    n = ids.shape[1]
    layers = model.model.layers if upto is None else model.model.layers[:upto]
    attn0 = layers[0].self_attn
    evict = not dense and attn0.kv_evict
    if not dense and not evict:
        raise ValueError("lean_prefill keeps no full cache: use dense=True or a kv_evict arm")
    if loop is not None and not (0 <= loop[0] <= loop[1] < len(layers) and loop[2] >= 1 and 0 <= loop[3] <= 1):
        raise ValueError(f"bad loop {loop}")
    hidden = model.config.hidden_size
    dev, dt = model.lm_head.weight.device, model.lm_head.weight.dtype
    _sync()
    t0 = time.perf_counter()
    h = torch.empty(n, hidden, device=dev, dtype=dt)
    cos = torch.empty(n, attn0.head_dim, device=dev, dtype=dt)
    sin = torch.empty_like(cos)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        h[s:e] = model.model.embed_tokens(ids[:, s:e])[0]
        pos = torch.arange(s, e, device=dev) if positions is None else positions[s:e].to(dev)
        c, si = model.model.rotary_emb(h[None, s:e], pos[None])
        cos[s:e], sin[s:e] = c[0], si[0]
    cache = _cache(model, loop_slots(loop, len(layers))) if evict or keep_dense else None
    if probe is not None and loop is not None:
        raise ValueError("probe needs an unlooped prefill")
    if dilute is not None and not dense:
        raise ValueError("dilute is a dense-attention experiment")
    if zoom is not None:
        if loop is not None:
            raise ValueError("zoom needs an unlooped prefill")
        zoom.setdefault("r", 64)
        if "keep" in zoom:
            zoom["keys"] = {}
        if "ext" in zoom:
            zoom["ext_r1"], zoom["ext_rm"] = {}, {}
        names = ("scores", "mean", "last") if zoom.get("extra") else ("scores",)
        for name in names + (("r1",) if zoom.get("r1") else ()):
            zoom[name] = torch.zeros(len(layers), n, device=dev, dtype=torch.float32)
    i = 0
    while i < len(layers):
        if loop is None or i != loop[0]:
            _layer(layers[i], h, cos, sin, chunk, dense, cache, i, probe, dilute, zoom)
            i += 1
            continue
        a, b, K, beta = loop
        offload = n >= 1 << 20 if loop_offload is None else loop_offload
        if offload and beta:
            raise ValueError("loop_offload needs beta = 0")
        x_host = torch.empty(n, hidden, dtype=dt, pin_memory=torch.cuda.is_available()) if offload and K > 1 else None
        y0 = None
        for rep in range(K):
            if offload:                                # run the block in place on h; the block input waits on the host
                if x_host is not None:
                    x_host.copy_(h)
                y = h
            else:
                y = h.clone()
            for j in range(a, b + 1):
                _layer(layers[j], y, cos, sin, chunk, dense, cache, loop_slot(loop, len(layers), j, rep))
            if rep == 0 and beta:
                y0 = y.clone()
            if offload:
                if x_host is not None:
                    _damped_from_host(h, x_host, K, chunk)
            else:
                damped_step(h, y, K, chunk)
            del y
        del x_host
        if beta:
            damped_step(h, y0, 1 / beta, chunk)        # h <- beta * B(h_in) + (1 - beta) * x_K
            del y0
        i = b + 1
    logits = model.lm_head(model.model.norm(h[None, n - last:]))[0].float()
    logits = logits[-1] if last == 1 else logits
    _sync()
    return cache, logits, time.perf_counter() - t0
