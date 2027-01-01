"""Chunk summaries and sublinear token selection for one decode step over the 4-bit TurboKV cache.

Everything works in TurboKV's rotated space: keys are y_hat = c[code] * |y| / sqrt(d) and the query is rotated once,
q R, so q . x_hat = (q R) . y_hat (bigger_bird/attention/turbo_kv.py, bigger_bird/kernels/turbo_decode.py). Summaries are built from y_hat,
the vectors attention actually uses, so a bound on y_hat scores is a bound on the 4-bit attention logits.

Per layer and KV head the cached keys are split into chunks of C tokens (the last one may be shorter). A chunk
summary is one of
  mean      mean key (landmark, ShadowKV-style), score q . m                       (fp16/fp8 mean + fp16 max |k|)
  bound     q . m + |q| * max_i |k_i - m|: an upper bound on max_i q . k_i        (Cauchy-Schwarz; Quest-like but
            needs no per-channel min/max, which a random rotation makes useless)
  lowrank   rank-r basis B of the centered keys (LOCKS-style) with per-direction coefficient ranges and the residual
            radius: q . m + sum_j max(a_j^lo (Bq)_j, a_j^hi (Bq)_j) + |q| * max_i |e_i|, also an upper bound
The stored mean and basis are rounded to the storage dtype first and the radius / ranges are measured against the
rounded values and rounded outward, so the bounds hold for what is stored.

Selection for one decode step, per KV head (the G query heads of a GQA group share one selection):
  1. always keep `sink` first and `window` last tokens (exact logits, read anyway);
  2. score candidate chunks; per query head turn the score into an estimated log-mass
     log(len) + scale * score - logsumexp(all estimates + exact sink/window logits), aggregate over the G heads
     (`agg`: "lse" = max of these normalized estimates, "max" = max of raw logits);
  3. keep the top floor(budget * rescore / C) chunks, or fewer with Twilight-style `top_p` (stop once every head's
     estimated mass reaches p);
  4. `rescore` > 1: score the kept chunks' tokens exactly from their 4-bit codes and keep the top `budget` tokens;
  5. exact softmax attention over the kept tokens.
Optional two-level hierarchy (HISA-style): `groups` are summaries over super-chunks of C * S tokens; only the
chunks of the top `group_keep` groups are scored.
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch

STORE = {"fp16": torch.float16, "fp8": torch.float8_e4m3fn, "fp32": torch.float32}
VARIANTS = ("mean", "bound", "lowrank")


def _stored(x, store):
    return x.to(STORE[store]).float()


def _up(x):
    """Round to fp16 so the stored value is >= x (relative margin 2^-10 > fp16 rounding 2^-11, plus an absolute
    1e-6 for values near zero)."""
    return (x + x.abs() * 2 ** -10 + 1e-6).half().float()


def _down(x):
    return (x - x.abs() * 2 ** -10 - 1e-6).half().float()


@dataclass
class Summary:
    C: int
    n: int                                  # tokens summarized
    lens: torch.Tensor                      # [nc] tokens per chunk
    mean: torch.Tensor                      # [hk, nc, d] as stored (fp16 / fp8 values in fp32)
    radius: torch.Tensor                    # [hk, nc] max_i |k_i - mean| (rounded up)
    maxnorm: torch.Tensor                   # [hk, nc] max_i |k_i| (rounded up)
    store: str = "fp16"
    basis: Optional[torch.Tensor] = None    # [hk, nc, r, d]
    cmin: Optional[torch.Tensor] = None     # [hk, nc, r] coefficient ranges (rounded outward)
    cmax: Optional[torch.Tensor] = None
    resid: Optional[torch.Tensor] = None    # [hk, nc] max_i |residual after the rank-r part| (rounded up)

    @property
    def rank(self):
        return 0 if self.basis is None else self.basis.shape[2]

    @property
    def chunks(self):
        return self.lens.shape[0]


def build_summaries(yk, C, rank=0, store="fp16"):
    """yk [hk, n, d] rotated dequantized keys -> Summary over ceil(n / C) chunks (last one partial)."""
    hk, n, d = yk.shape
    nc = -(-n // C)
    x = torch.nn.functional.pad(yk.float(), (0, 0, 0, nc * C - n)).view(hk, nc, C, d)
    valid = (torch.arange(nc * C, device=yk.device) < n).view(nc, C)
    lens = valid.sum(1)
    w = valid[None, :, :, None].float()
    mean = _stored((x * w).sum(2) / lens[None, :, None], store)
    diff = (x - mean[:, :, None]) * w
    radius = _up(diff.norm(dim=-1).amax(-1))
    maxnorm = _up((x * w).norm(dim=-1).amax(-1))
    s = Summary(C, n, lens, mean, radius, maxnorm, store)
    if rank:
        vh = torch.linalg.svd(diff, full_matrices=False).Vh                  # [hk, nc, min(C, d), d]
        basis = _stored(vh[:, :, :rank], store)
        if basis.shape[2] < rank:                                             # C < rank: pad with zero directions
            basis = torch.nn.functional.pad(basis, (0, 0, 0, rank - basis.shape[2]))
        a = diff @ basis.transpose(-1, -2)                                    # [hk, nc, C, r]
        e = diff - a @ basis
        inf = torch.tensor(float("inf"))
        v = valid[None, :, :, None]
        s.basis = basis
        s.cmin = _down(torch.where(v, a, inf).amin(2))
        s.cmax = _up(torch.where(v, a, -inf).amax(2))
        s.resid = _up((e * valid[None, :, :, None]).norm(dim=-1).amax(-1))
    return s


def chunk_scores(summ, q, variant):
    """q [hk, G, d] rotated, unscaled -> [hk, G, nc] chunk scores (raw dot-product units)."""
    s = torch.einsum("hgd,hcd->hgc", q, summ.mean)
    if variant == "mean":
        return s
    qn = q.norm(dim=-1)[..., None]
    if variant == "bound":
        return s + qn * summ.radius[:, None]
    if variant == "lowrank":
        qb = torch.einsum("hgd,hcrd->hgcr", q, summ.basis)
        return s + torch.maximum(qb * summ.cmin[:, None], qb * summ.cmax[:, None]).sum(-1) + qn * summ.resid[:, None]
    raise ValueError(variant)


def _chunk_lse(logits, C, n):
    """Exact log of the softmax numerator mass per chunk: [hk, G, n] -> [hk, G, ceil(n / C)]."""
    hk, g, _ = logits.shape
    nc = -(-n // C)
    x = torch.nn.functional.pad(logits, (0, nc * C - n), value=-float("inf")).view(hk, g, nc, C)
    return torch.logsumexp(x, -1)


def select(q, yk, n, summ=None, *, variant="bound", budget=1024, sink=64, window=256, scale=None, agg="lse",
           top_p=None, rescore=1, groups=None, group_keep=None, C=None, logits=None):
    """Token selection for one decode step. q [hk, G, d] rotated; yk [hk, >= n, d] rotated 4-bit keys; the query
    sees keys [0, n). Returns a bool keep mask [hk, n] (sink + window + selected). `logits` [hk, G, n]: the
    scaled exact 4-bit logits if already computed (evaluation only; the oracles and `rescore` need them).

    variant: "mean" / "bound" / "lowrank" (summary scores), or references that read every key:
      "oracle_chunk"  chunks ranked by their true (4-bit) softmax mass: best possible choice at granularity C;
      "oracle_token"  exact top-`budget` tokens by 4-bit score (finding 6's full-scan top-k).
    """
    hk, g, d = q.shape
    scale = scale if scale is not None else d ** -0.5
    C = summ.C if summ is not None else (C or 1)
    dev = q.device
    pos = torch.arange(n, device=dev)
    always = (pos < sink) | (pos >= n - window)
    keep = always.expand(hk, n).clone()
    if always.all():
        return keep
    if logits is None and (variant.startswith("oracle") or rescore > 1):
        logits = scale * torch.einsum("hgd,hnd->hgn", q, yk[:, :n].float())
    a_idx = always.nonzero()[:, 0]
    a_logits = scale * torch.einsum("hgd,hnd->hgn", q, yk[:, a_idx].float())

    if variant == "oracle_token":
        tok = logits.masked_fill(always, -float("inf"))
        lse = torch.logsumexp(logits, -1, keepdim=True)
        agg_tok = (tok - lse).amax(1) if agg == "lse" else tok.amax(1)
        k = min(budget, int((~always).sum()))
        idx = agg_tok.topk(k, -1).indices
        keep.scatter_(1, idx, True)
        return keep

    nc = -(-n // C)
    starts = torch.arange(nc, device=dev) * C
    ends = torch.clamp(starts + C, max=n)
    cand = (ends > sink) & (starts < n - window)
    if variant == "oracle_chunk":
        est = _chunk_lse(logits.masked_fill(always, -float("inf")), C, n)
    else:
        # Keys appended after the summaries were built must lie in the window; a summary may include keys past
        # n only in chunks that are no candidates (window >= C).
        if summ.n < n - window:
            raise ValueError("summaries do not cover the keys outside the window")
        if window < C and n < summ.n:
            raise ValueError("window must be >= C when summaries cover future keys")
        s = chunk_scores(summ, q, variant)[..., :nc]
        if s.shape[-1] < nc:                                                   # chunks past summ.n: in the window
            s = torch.nn.functional.pad(s, (0, nc - s.shape[-1]), value=-float("inf"))
        est = scale * s + (ends - starts).float().log()
    ninf = -float("inf")
    est = est.masked_fill(~cand, ninf)
    if groups is not None:
        if groups.C % C:
            raise ValueError("group size must be a multiple of C")
        ng = -(-n // groups.C)
        gs = groups.C * torch.arange(ng, device=dev)
        ge = torch.clamp(gs + groups.C, max=n)
        gcand = (ge > sink) & (gs < n - window)
        gest = (scale * chunk_scores(groups, q, "bound" if variant == "lowrank" else variant)[..., :ng]
                + (ge - gs).float().log()).masked_fill(~gcand, ninf)
        glse = torch.logsumexp(torch.cat([a_logits, gest], -1), -1, keepdim=True)
        gagg = (gest - glse).amax(1) if agg == "lse" else gest.amax(1)
        gk = min(group_keep, int(gcand.sum()))
        gkeep = torch.zeros(hk, ng, dtype=torch.bool, device=dev)
        gkeep.scatter_(1, gagg.topk(gk, -1).indices, True)
        gkeep &= torch.isfinite(gagg)
        est = est.masked_fill(~gkeep[:, torch.arange(nc, device=dev) * C // groups.C][:, None], ninf)
    lse = torch.logsumexp(torch.cat([a_logits, est], -1), -1, keepdim=True)
    if agg == "lse":
        a = (est - lse).amax(1)                                                # [hk, nc]
    elif agg == "max":
        a = est.amax(1) if variant == "oracle_chunk" else (scale * s).masked_fill(~cand, ninf).amax(1)
        if groups is not None:
            a = a.masked_fill(~torch.isfinite(est.amax(1)), ninf)
    else:
        raise ValueError(agg)
    n_sel = min(budget * rescore // C, int(cand.sum()))
    order = a.argsort(-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(nc, device=dev).expand(hk, nc))
    limit = torch.full((hk, 1), n_sel, device=dev)
    if top_p is not None:
        mass = (est - lse).exp().gather(2, order[:, None].expand(hk, g, nc))   # in selection order
        base = (a_logits - lse[..., 0:1]).exp().sum(-1, keepdim=True)          # sink + window mass
        cum = base + mass.cumsum(-1)
        need = (cum.amin(1) < top_p).sum(-1, keepdim=True) + 1                 # chunks until every head reaches p
        limit = torch.clamp(need, max=n_sel)
    chosen = (rank < limit) & torch.isfinite(a)
    tok = chosen[:, pos // C] & ~always
    if rescore > 1:
        t = logits.masked_fill(~tok[:, None], ninf)
        ag = (t - lse).amax(1) if agg == "lse" else t.amax(1)
        k = min(budget, n)
        idx = ag.topk(k, -1)
        tok = torch.zeros_like(tok).scatter_(1, idx.indices, torch.isfinite(idx.values))
    return keep | tok


def attend(q, yk, yv, keep, scale=None):
    """Exact softmax attention of q [hk, G, d] over the kept tokens. -> (out [hk, G, d], probs [hk, G, n])."""
    d = q.shape[-1]
    scale = scale if scale is not None else d ** -0.5
    n = keep.shape[1]
    logits = scale * torch.einsum("hgd,hnd->hgn", q, yk[:, :n].float())
    p = torch.softmax(logits.masked_fill(~keep[:, None], -float("inf")), -1)
    return torch.einsum("hgn,hnd->hgd", p, yv[:, :n].float()), p


def fidelity(dense_out, dense_p, out, keep, topk=32, needle=None, needle_min=0.05):
    """Per-query-head metrics of a sparse step against dense attention over the same 4-bit cache."""
    cos = torch.nn.functional.cosine_similarity(out, dense_out, dim=-1)
    rel = (out - dense_out).norm(dim=-1) / dense_out.norm(dim=-1).clamp(min=1e-12)
    kept = keep[:, None].float()
    mass = (dense_p * kept).sum(-1)
    k = min(topk, dense_p.shape[-1])
    top = dense_p.topk(k, -1).indices
    recall = keep[:, None].expand_as(dense_p).gather(-1, top).float().mean(-1)
    res = {"cos": cos.flatten(), "rel_l2": rel.flatten(), "mass": mass.flatten(), "recall": recall.flatten(),
           "tokens": keep.sum(-1).float()}
    if needle is not None:
        a, b = needle
        nm = dense_p[..., a:b].sum(-1)                                          # dense mass on the needle span
        heads = nm >= needle_min
        cap = (dense_p[..., a:b] * kept[..., a:b]).sum(-1) / nm.clamp(min=1e-12)
        res["needle_mass"] = cap[heads]
        res["needle_heads"] = heads.sum()
    return res


# ---- bytes read per decode step (one layer, one KV head) ----

def token_bytes(d):
    """One K or V vector in the 4-bit cache: d/2 bytes of packed codes + an fp16 norm."""
    return d // 2 + 2


def summary_bytes(d, variant="bound", rank=0, store="fp16", tail=False):
    e = 1 if store == "fp8" else 2
    b = d * e + 2                                     # mean + one fp16 scalar (radius, or max |k| for "mean")
    if tail:
        b += d * e                                    # mean value (read for unselected chunks; counted for all)
    if variant == "lowrank":
        b += rank * d * e + 2 * rank * 2 + 2          # basis, coefficient ranges, residual radius
    return b


def step_bytes(N, d=128, C=64, variant="bound", rank=0, store="fp16", budget=1024, sink=64, window=256,
               rescore=1, group=None, group_keep=None, tail=False):
    """Bytes one decode step reads for one layer and KV head, vs dense attention over the 4-bit cache."""
    tb = token_bytes(d)
    sb = summary_bytes(d, variant, rank, store, tail)
    if group:
        gb = summary_bytes(d, "bound", 0, store)
        scan = math.ceil(N / (C * group)) * gb + group_keep * group * sb
    else:
        scan = math.ceil(N / C) * sb
    always = (sink + window) * 2 * tb
    sel = budget * rescore * tb + budget * tb          # keys of the chosen chunks, values of the kept tokens
    dense = N * 2 * tb
    total = scan + always + sel
    return {"N": N, "scan": scan, "always": always, "selected": sel, "total": total, "dense": dense,
            "reduction": dense / total}


# ---- optional: landmark estimate of the unselected chunks (tail correction) ----

def value_means(yv, C, store="fp16"):
    """[hk, n, d] rotated values -> [hk, ceil(n / C), d] chunk mean values (as stored)."""
    hk, n, d = yv.shape
    nc = -(-n // C)
    x = torch.nn.functional.pad(yv.float(), (0, 0, 0, nc * C - n)).view(hk, nc, C, d)
    lens = (torch.arange(nc * C, device=yv.device) < n).view(nc, C).sum(1)
    return _stored(x.sum(2) / lens[None, :, None], store)


def attend_tail(q, yk, yv, keep, summ, vmean, scale=None, logits=None):
    """Exact attention over the kept tokens plus one landmark term per chunk with no kept token: the chunk
    contributes len * exp(scale * q . mean_k) to the softmax denominator and that weight times mean_v to the
    numerator. Cost: one more fp16 vector (mean value) per chunk, read only for unselected chunks' scores already
    computed during selection. -> out [hk, G, d]."""
    hk, g, d = q.shape
    scale = scale if scale is not None else d ** -0.5
    n = keep.shape[1]
    C = summ.C
    nc = -(-n // C)
    if logits is None:
        logits = scale * torch.einsum("hgd,hnd->hgn", q, yk[:, :n].float())
    pad = nc * C - n
    kept_chunk = torch.nn.functional.pad(keep, (0, pad)).view(hk, nc, C).any(-1)            # [hk, nc]
    starts = torch.arange(nc, device=q.device) * C
    lens = (torch.clamp(starts + C, max=n) - starts).float()
    ns = min(nc, summ.chunks)
    lm = scale * torch.einsum("hgd,hcd->hgc", q, summ.mean[:, :ns]) + lens[:ns].log()
    kept_chunk, vmean = kept_chunk[:, :ns], vmean[:, :ns]
    nc = ns
    lm = lm.masked_fill(kept_chunk[:, None], -float("inf"))
    tok = logits.masked_fill(~keep[:, None], -float("inf"))
    mx = torch.maximum(tok.amax(-1, keepdim=True), lm.amax(-1, keepdim=True))
    pt, pl = (tok - mx).exp(), (lm - mx).exp()
    num = torch.einsum("hgn,hnd->hgd", pt, yv[:, :n].float()) + torch.einsum("hgc,hcd->hgd", pl, vmean[:, :nc])
    return num / (pt.sum(-1) + pl.sum(-1))[..., None]
