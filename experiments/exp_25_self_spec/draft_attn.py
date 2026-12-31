"""Sparse-KV self-draft attention: the target model's own weights with attention restricted to a cheap view of its cache.

One HF attention function (`SelfSpecAttention`, registered as `NAME`) serves both passes of self-speculative decoding:

  mode "full"   plain SDPA over the whole cache (exactly HF's `sdpa` path): prefill and the verify pass.
  mode "draft"  for each KV head, attention over
                  - the selected cache tokens: `sink` first + `window` last committed tokens + the chunks picked by
                    exp 24's landmark selection (`landmark.select`: fp8 mean-key summaries per C-token chunk,
                    lse aggregation over the GQA group, top budget / C chunks);
                  - optional landmark tail (exp 24 `attend_tail`, done here as pseudo-keys): every chunk with no
                    kept token contributes one key = its mean key with logit bias log(len) and value = its mean value;
                  - the draft tokens of the current round (their own k/v, causal or tree mask from the caller).
                Budget 0 without tail is the StreamingLLM sink + window draft (MagicDec / TriForce's cheapest view).

Selection is computed from the first query row of a draft forward (the round's root token) and, with
`refresh="round"` (TriForce-style retrieval cache), reused for every draft forward until `end_draft()`; with
`refresh="step"` it is recomputed every draft forward. Chunk summaries cover the committed cache only (complete
chunks), are built incrementally as the cache grows and never include draft tokens, so the draft is causal.

`hide` (offline acceptance profiling only): a key range [lo, hi) of the cache the draft must not see. The profiler
keeps one exact cache of a whole greedy trace and drafts from position t by hiding the trace's future tokens.

The draft output only has to be a good guess: the full-cache verify pass decides every emitted token, so output is
lossless regardless of what the draft does. The draft math runs in fp32 on gathered keys (bytes read ~ selected
tokens + summaries, not the cache), which is what an H100 kernel would read; HF-level wall clock is not the target.
"""
import math

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from experiments.exp_24_landmark_sparse.landmark import Summary, build_summaries, select, value_means

NAME = "exp25_selfspec"


def _host(x, store):
    """MPS has no fp8: build fp8 summaries on the CPU and move them back."""
    return x.cpu() if store == "fp8" and x.device.type == "mps" else x


def extend_summary(summ, keys, C, store):
    """Summaries of `keys` [hk, n_full, d] (n_full a multiple of C), reusing the chunks `summ` already covers."""
    n_full = keys.shape[1]
    if summ is not None and summ.n >= n_full:
        return summ
    s0 = 0 if summ is None else summ.n
    new = build_summaries(_host(keys[:, s0:n_full], store), C, store=store)
    if new.mean.device != keys.device:
        new = Summary(C, new.n, new.lens.to(keys.device), new.mean.to(keys.device), new.radius.to(keys.device),
                      new.maxnorm.to(keys.device), store)
    if summ is None:
        return new
    return Summary(C, n_full, torch.cat([summ.lens, new.lens]), torch.cat([summ.mean, new.mean], 1),
                   torch.cat([summ.radius, new.radius], 1), torch.cat([summ.maxnorm, new.maxnorm], 1), store)


def extend_vmean(vm, values, C, store):
    """Chunk mean values of `values` [hk, n_full, d], reusing the `vm` [hk, nc_old, d] already computed."""
    n_full = values.shape[1]
    have = 0 if vm is None else vm.shape[1] * C
    if have >= n_full:
        return vm
    new = value_means(_host(values[:, have:n_full], store), C, store).to(values.device)
    return new if vm is None else torch.cat([vm, new], 1)


class SelfSpecAttention:
    """HF attention function with a full mode (SDPA) and a sparse self-draft mode. See the module docstring."""

    def __init__(self, C=32, budget=1024, sink=64, window=256, variant="mean", store="fp8", rescore=1, tail=True,
                 refresh="round", agg="lse"):
        if window < C:
            raise ValueError("window must be >= C (open chunks must lie in the window)")
        if refresh not in ("round", "step"):
            raise ValueError(refresh)
        self.C, self.budget, self.sink, self.window = C, budget, sink, window
        self.variant, self.store, self.rescore, self.tail = variant, store, rescore, tail
        self.refresh, self.agg = refresh, agg
        self.mode = "full"
        self.nc = None
        self.hide = None
        self.layers = {}          # layer_idx -> {"summ": Summary, "vmean": tensor}
        self.sel = {}             # layer_idx -> selection reused within a draft round
        self.kept = []            # selected cache tokens per (layer, KV head), last round (stats)

    def config(self):
        return {"C": self.C, "budget": self.budget, "sink": self.sink, "window": self.window, "variant": self.variant,
                "store": self.store, "rescore": self.rescore, "tail": self.tail, "refresh": self.refresh}

    def reset(self):
        """Forget summaries (new prompt) and leave draft mode."""
        self.layers.clear()
        self.end_draft()

    def begin_draft(self, nc, hide=None):
        """Draft mode: the committed cache is keys [0, nc); later keys are this round's draft tokens."""
        self.mode, self.nc, self.hide = "draft", int(nc), hide
        self.sel.clear()
        self.kept = []

    def end_draft(self):
        self.mode, self.nc, self.hide = "full", None, None
        self.sel.clear()

    # ------------------------------------------------------------------------------------------------ selection
    def _select(self, st, q0, K, V, nc, scale):
        """q0 [hk, G, d] fp32, K / V [hk, >= nc, d] -> (idx [hk, kmax], valid [hk, kmax], tail k, tail v, tail bias)."""
        hk, _, d = q0.shape
        dev = q0.device
        C = self.C
        pos = torch.arange(nc, device=dev)
        always = (pos < self.sink) | (pos >= nc - self.window)
        n_full = (nc // C) * C
        summ = None
        if n_full and (self.budget > 0 or self.tail) and not bool(always.all()):
            st["summ"] = extend_summary(st.get("summ"), K[:, :n_full], C, self.store)
            summ = st["summ"]
        if summ is None:
            keep = always.expand(hk, nc).clone()
        elif self.budget == 0:
            keep = always.expand(hk, nc).clone()
        else:
            keep = select(q0, K[:, :nc], nc, summ, variant=self.variant, budget=self.budget, sink=self.sink,
                          window=self.window, scale=scale, agg=self.agg, rescore=self.rescore)
        counts = keep.sum(1)
        kmax = int(counts.max()) if nc else 0
        order = torch.sort(keep.to(torch.int8), dim=1, descending=True, stable=True).indices
        idx = order[:, :kmax]
        valid = torch.arange(kmax, device=dev)[None] < counts[:, None]
        tk = tv = tb = None
        if self.tail and summ is not None:
            ns = min(summ.chunks, nc // C)
            st["vmean"] = extend_vmean(st.get("vmean"), V[:, :ns * C], C, self.store)
            kept_chunk = keep[:, :ns * C].view(hk, ns, C).any(-1)
            tb = summ.lens[:ns].float().log().to(dev).expand(hk, ns).masked_fill(kept_chunk, -math.inf)
            tk, tv = summ.mean[:, :ns], st["vmean"][:, :ns]
        self.kept.append(counts)
        return idx, valid, tk, tv, tb

    # ------------------------------------------------------------------------------------------------ attention
    def __call__(self, module, query, key, value, attention_mask, **kw):
        if self.mode == "full":
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
        return self._draft(module, query, key, value, attention_mask, kw.get("scaling"))

    def _draft(self, module, query, key, value, attention_mask, scaling):
        b, h, m, d = query.shape
        if b != 1:
            raise ValueError("batch 1 only")
        hk, n = key.shape[1], key.shape[2]
        g = h // hk
        nc = self.nc
        scale = scaling if scaling is not None else d ** -0.5
        K, V = key[0], value[0]
        li = module.layer_idx
        st = self.layers.setdefault(li, {})
        sel = self.sel.get(li)
        if sel is None:
            q0 = query[0, :, 0].float().reshape(hk, g, d)
            sel = self._select(st, q0, K, V, nc, scale)
            if self.refresh == "round":
                self.sel[li] = sel
        idx, valid, tk, tv, tb = sel
        dev = query.device
        ar = torch.arange(hk, device=dev)[:, None]
        parts_k, parts_v, parts_b = [], [], []
        if idx.shape[1]:
            parts_k.append(K[ar, idx])
            parts_v.append(V[ar, idx])
            parts_b.append(torch.zeros(hk, 1, idx.shape[1], device=dev).masked_fill(~valid[:, None], -math.inf))
        # this round's draft tokens: keys [nc, n), visibility from the caller's mask (causal if none)
        cols = torch.arange(nc, n, device=dev)
        if attention_mask is None:
            allowed = cols[None] <= (n - m + torch.arange(m, device=dev))[:, None]
        else:
            am = attention_mask[0, 0, :, :n]
            allowed = am[:, nc:n] if am.dtype == torch.bool else am[:, nc:n] > torch.finfo(am.dtype).min / 2
        if self.hide is not None:
            lo, hi = self.hide
            allowed = allowed & ~((cols >= lo) & (cols < hi))[None]
        parts_k.append(K[:, nc:n])
        parts_v.append(V[:, nc:n])
        parts_b.append(torch.zeros(m, n - nc, device=dev).masked_fill(~allowed, -math.inf).expand(hk, m, n - nc))
        if tk is not None:
            parts_k.append(tk.to(K.dtype))
            parts_v.append(tv.to(V.dtype))
            parts_b.append(tb[:, None].expand(hk, m, tb.shape[1]))
        bias = torch.cat([p.expand(hk, m, p.shape[-1]) for p in parts_b], -1)            # [hk, m, L]
        ks = torch.cat(parts_k, 1).float()
        vs = torch.cat(parts_v, 1).float()
        q = query[0].float().reshape(hk, g, m, d)
        logits = scale * torch.einsum("hgmd,hld->hgml", q, ks) + bias[:, None]
        out = torch.einsum("hgml,hld->hgmd", torch.softmax(logits, -1), vs)
        return out.reshape(h, m, d).transpose(0, 1)[None].to(query.dtype), None


def install(model, attn):
    """Register `attn` as the model's attention function (both passes go through it; mode "full" is plain SDPA)."""
    AttentionInterface.register(NAME, attn)
    AttentionMaskInterface.register(NAME, sdpa_mask)
    try:
        model.set_attn_implementation(NAME)
    except Exception:                                                               # older / other transformers
        model.config._attn_implementation = NAME
    return attn
