"""Sparse-prefill / dense-decode attention arms for Llama R&D on Modal.

`vs` (vertical + sink + local) per layer and head:
  * sink:      first `sink` tokens, exact (attention-sink protection)
  * local:     causal sliding window of `window` tokens, exact
  * vertical:  `vertical` key columns chosen per head by the mean (or max,
               `route_pool`) attention probability of `n_route` prompt queries:
               the last ones (`route_queries="last"`) or evenly spread ("spread")
  * exact_tail: the final `exact_tail` prompt queries attend exactly, O(r * n)
  * vertical_scope: if > 0, only queries in the final ~`vertical_scope` tokens
               (rounded to `scope_chunk` groups) use the routed columns
One joint softmax over the union via the existing Triton kernel
(bigger_bird/kernels/bigger_bird_flash.py). Prefill attention work is
O(n * (sink + window + vertical)) plus O(n_route * n) routing: linear in n for
fixed budgets. Decode uses exact attention over the full KV cache (O(n) per
token). Routing uses the final prompt queries, so prompt routing is not
prefix-invariant (same limitation as exp19 `last_query`).

`kv_evict=True` (sparse prefill only): once a layer's prefill attention is done, its KV cache is
rewritten to just the keys the sparse pattern can ever use for that KV head: sink + last `window`
+ the head group's routed columns (padded to a rectangular `g * budget` with the next-best columns).
Prefill output is unchanged; cached decode then attends only those keys, so the cache shrinks from
n to ~sink + window + g * budget tokens per layer. Question-conditioned: a different question
on the same context needs a fresh prefill.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, rotate_half

from bigger_bird.kernels.bigger_bird_flash_ref import bigger_bird_flash_ref

try:
    from bigger_bird.kernels.bigger_bird_flash import bigger_bird_flash as _triton_flash
except ImportError:  # no Triton (CPU/MPS dev box)
    _triton_flash = None


def bigger_bird_flash(q, *args, impl="v8", tma=False, out=None, **kwargs):
    """Triton kernel for CUDA FP16/BF16; otherwise the slow pure-PyTorch reference (same semantics).
    impl: v3 (bigger_bird/kernels/bigger_bird_flash.py), v6 (unmasked window interior) or v7 (v6 + compacted routed K/V with
    causal tile skipping) or v8 (FA3 for the window band + v7's routed loop, exact merge; the default since
    2026-12-13, Hopper only, otherwise it runs v7). tma: v6/v7 tensor-descriptor loads (Hopper+).
    `out` (shape of q, any strides; may be q itself) receives the result instead of a new tensor."""
    if impl not in ("v3", "v6", "v7", "v8"):
        raise ValueError("kernel_impl must be v3, v6, v7 or v8")
    if _triton_flash is not None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        if impl == "v3" or q.shape[-1] & (q.shape[-1] - 1):     # v6/v7 need a power-of-two head dim
            return _triton_flash(q, *args, out=out, **kwargs)
        if impl == "v6":
            from bigger_bird.kernels.bigger_bird_flash_v6 import bigger_bird_flash_v6 as fn
        elif impl == "v7":
            from bigger_bird.kernels.bigger_bird_flash_v7 import bigger_bird_flash_v7 as fn
        else:       # v8: FA3 window band + Triton sink/routed keys, exact merge (Hopper; else falls back to v7)
            from bigger_bird.kernels.bigger_bird_flash_v8 import bigger_bird_flash_v8 as fn
        return fn(q, *args, tma=tma, out=out, **kwargs)
    res = bigger_bird_flash_ref(q, *args, **kwargs)
    return res if out is None else out.copy_(res)


ROPE_CHUNK = 8192
CHUNK_BACKEND = None        # chunked dense prefill: "sdpa" (fused, bottom-right causal) or "triton" fallback


def rope_inplace(x, cos, sin, chunk=ROPE_CHUNK):
    """`apply_rotary_pos_emb` on x [b, h, t, d] in place, `chunk` positions at a time.

    RoPE is position-wise, so this is bit-identical to the HF version, but the transients are
    chunk-sized instead of 3-4 full copies of Q (~1.6 GB at 65K tokens). x must be a tensor we own."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    for s in range(0, x.shape[-2], chunk):
        xs = x[..., s:s + chunk, :]
        xs.copy_(xs * cos[..., s:s + chunk, :] + rotate_half(xs) * sin[..., s:s + chunk, :])
    return x


def vertical_budget(n, vertical, vertical_sqrt):
    """Fixed budget, or c*sqrt(n) (rounded to 64) when vertical_sqrt=c > 0."""
    if vertical_sqrt > 0:
        return int(math.ceil(vertical_sqrt * math.sqrt(n) / 64) * 64)
    return vertical


def forward_pool(score, p, back=0):
    """[H, n] -> [H, n]: each key takes the best score among itself, the p - 1 keys before it and the `back`
    keys after it, so the continuation of an important token (the rest of a copied number or span) and the
    text leading up to it (e.g. the key a value is bound to) rank with it."""
    p = max(p, 1)
    return F.max_pool1d(F.pad(score[:, None], (p - 1, back), value=-float("inf")), p + back, stride=1)[:, 0]


class RDAttention(nn.Module):
    def __init__(self, base, *, sink=64, window=4096, vertical=2048, vertical_sqrt=0.0,
                 n_route=64, route_pool="mean", route_queries="last", exact_tail=0,
                 vertical_scope=0, scope_chunk=4096, kv_evict=False, evict_keep=0, evict_pool=0, evict_obs=0,
                 evict_obs_max=False, evict_pool_back=0, evict_window=0, evict_full_layers=0, dense=False, block_m=64, block_n=64,
                 num_warps=4, num_stages=2, route_mode="shared", route_block=256, key_block=64, block_score="quest",
                 summary="none", summary_m=62, window_pow=0.0, budget_ref=131072, kernel_impl="v8",
                 kernel_tma=False, route_extra="none", route_extra_k=512, out_in_q=True, route_bridge=0):
        super().__init__()
        cfg = base.config
        self.layer_idx = base.layer_idx
        self.head_dim = base.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.groups = self.num_heads // self.num_kv_heads
        self.scaling = base.scaling
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = base.q_proj, base.k_proj, base.v_proj, base.o_proj
        self.sink, self.window, self.vertical, self.vertical_sqrt = sink, window, vertical, vertical_sqrt
        if route_pool not in ("mean", "max"):
            raise ValueError("route_pool must be mean or max")
        self.n_route, self.route_pool, self.dense, self.block_m, self.block_n = n_route, route_pool, dense, block_m, block_n
        if route_queries not in ("last", "spread"):
            raise ValueError("route_queries must be last or spread")
        if scope_chunk % block_m or scope_chunk & (scope_chunk - 1):
            raise ValueError("scope_chunk must be a power of two multiple of block_m")
        self.exact_tail, self.route_queries = exact_tail, route_queries
        self.vertical_scope, self.scope_chunk = vertical_scope, scope_chunk
        self.num_warps, self.num_stages = num_warps, num_stages
        self.kv_evict = kv_evict
        self.evict_keep, self.evict_pool, self.evict_obs = evict_keep, evict_pool, evict_obs
        self.evict_full_layers, self.evict_window = evict_full_layers, evict_window
        self.evict_obs_max, self.evict_pool_back = evict_obs_max, evict_pool_back
        if route_mode not in ("shared", "chunk") or block_score not in ("quest", "mean"):
            raise ValueError("route_mode must be shared or chunk; block_score quest or mean")
        self.route_mode, self.route_block, self.key_block, self.block_score = route_mode, route_block, key_block, block_score
        # v5 (R&D): block-pyramid summaries of the far region (bigger_bird/kernels/bigger_bird_flash_v5.py). "pyr" excludes the
        # routed blocks from their summaries (needs route_mode="chunk", key_block=64); "pyr_dc" leaves them in.
        self.summary, self.summary_m = summary, summary_m
        # Length-dependent window: W(n) = window * (n / budget_ref) ** window_pow, rounded up to 64 (0 = fixed).
        # With vertical_sqrt the routed budget scales too; together they give a sqrt(n) budget at window_pow=0.5.
        self.window_pow, self.budget_ref = window_pow, budget_ref
        # "v6": bigger_bird/kernels/bigger_bird_flash_v6.py (same attention, unmasked window interior) for the sparse prefill
        # and the exact tail. "v7": v6 + routed K/V compacted into contiguous per-head buffers and routed tiles after
        # a query tile's window skipped (bigger_bird/kernels/bigger_bird_flash_v7.py; bit-identical to v6).
        # Default v8 (2026-12-13, H100): FA3 runs the window band, Triton the sink + routed keys, merged exactly
        # (BF16 rounding vs v7). Attention vs v7: 1.6-1.74x at 128K-4M; prefill vs v7 1.16x at ~127K, 1.16x (fixed) /
        # 1.27x (sqrt(n)) at 1M, same generated text. Without Hopper + FA3 it runs v7 (block_m 64, no TMA on the H100;
        # on the B200, v6/v7 + TMA with block_m=128 was faster, BUDGET_RD.md stage C.1).
        if kernel_impl not in ("v3", "v6", "v7", "v8"):
            raise ValueError("kernel_impl must be v3, v6, v7 or v8")
        self.kernel_impl, self.kernel_tma = kernel_impl, kernel_tma     # kernel_tma: v6 TMA loads (Hopper+)
        # Per-tile routes on top of the shared (question) routes (stage D): "tile2" adds `route_extra_k` tokens per
        # 64-query tile from the v5t token router, so haystack tokens (e.g. a fact) can reach the far tokens they
        # themselves attend to. The shared routes still drive eviction.
        if route_extra not in ("none", "tile2"):
            raise ValueError("route_extra must be none or tile2")
        self.route_extra, self.route_extra_k = route_extra, route_extra_k
        # Routing loop (stage E.3): the last `route_bridge` tokens are an earlier pass's reply appended after the prompt;
        # half of the routed budget follows the prompt's last `n_route` queries and half the reply tokens' queries
        # (`interleave_topk`). Off (0) by default.
        self.route_bridge = route_bridge
        # Runtime per prompt (not constructor settings): `route_force` positions are always routed (oracle diagnostic),
        # `route_track` positions are counted in the routes (`track`: mean fraction over heads, any-head fraction, count).
        self.route_force = None
        self.route_track = None
        self.track = None
        # The sparse prefill kernel writes its output into Q's buffer (exact: each kernel program reads its own Q
        # tile once and stores to the same tile; nothing reads Q afterwards). Saves one [H, n, d] tensor.
        self.out_in_q = out_in_q
        self.last_routes = None
        self._evict_score = None
        self.kept = None            # [Hkv, m] absolute positions left in the cache after eviction
        self._col = None

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, **kwargs):
        b, t, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if torch.is_grad_enabled() and q.requires_grad:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        else:
            q, k = rope_inplace(q, *position_embeddings), rope_inplace(k, *position_embeddings)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        n = k.shape[-2]
        if b != 1:
            raise ValueError("batch size 1 only")
        if self.dense or t < n or n <= self.sink + self.window:
            # Exact attention: dense layers, cached decode (t < n), or short prompts.
            out = self.exact_attention(q, k, v, t, n)
        else:
            w0 = self.window
            if self.window_pow:
                self.window = self.scaled_window(n)
            try:
                out = self.sparse_prefill(q, k, v)
                if self.kv_evict and past_key_values is not None:
                    self.evict(past_key_values, q, k, v)
            finally:
                self.window = w0
        # Free Q ([H, t, d], the size of the attention output) before o_proj allocates its [t, H*d] result:
        # with the kernel's strided output, out -> [t, H*d] is a view, so o_proj's peak is out + result, not q + out + result.
        # After eviction the full-length K and V are held only by these locals, so freeing them saves 2 * Hkv * t * d too.
        del q, k, v
        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(out), None

    def scaled_window(self, n):
        """Length-dependent window W(n) = window * (n / budget_ref) ** window_pow, rounded up to 64."""
        return int(math.ceil(self.window * (n / self.budget_ref) ** self.window_pow / 64) * 64)

    def exact_attention(self, q, k, v, t, n):
        if getattr(k, "turbo", None) is not None:      # compressed KV cache (bigger_bird/attention/turbo_kv.py), one decode token
            return k.attend(q, self.scaling)
        if 1 < t < n:
            return self.chunk_attention(q, k, v, t, n)
        return F.scaled_dot_product_attention(q, k, v, is_causal=t == n and t > 1,
                                              scale=self.scaling, enable_gqa=True)

    def chunk_attention(self, q, k, v, t, n):
        """Exact attention for a chunked-prefill step: the t queries are the last t of n positions, so the
        causal mask is bottom-right aligned. Fused SDPA (no [t, n] mask) if it accepts the inputs, else the
        Triton kernel with window = n (exact causal rows, as for the exact tail). `CHUNK_BACKEND` records which."""
        global CHUNK_BACKEND
        if CHUNK_BACKEND != "triton":
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(t, n),
                                                         scale=self.scaling, enable_gqa=True)
                CHUNK_BACKEND = "sdpa"
                return out
            except RuntimeError:
                if CHUNK_BACKEND == "sdpa":
                    raise
                CHUNK_BACKEND = "triton"
        none = torch.full((self.num_heads, 1, 1), -1, dtype=torch.int32, device=q.device)
        return bigger_bird_flash(q[0], k[0], v[0], none, front=0, window=n, token_mask=None, route_chunk=None,
                                 num_heads=self.num_heads, kv_groups=self.groups, scale=self.scaling,
                                 block_m=self.block_m, block_n=self.block_n, num_warps=self.num_warps,
                                 num_stages=self.num_stages)[None]

    def routes(self, q, k):
        """Per-head top-V key columns by mean softmax prob of the last n_route queries.

        K stays at KV-head width: each KV head scores all `groups` of its query heads in one
        matmul, so no repeat_interleave'd copy of K is made. With `route_bridge` = m the prompt is the first n - m
        tokens: half of the budget goes to its last n_route queries and half to the m reply queries; with
        `route_force` those positions are routed on top of the budget."""
        n = k.shape[-2]
        budget = min(vertical_budget(n, self.vertical, self.vertical_sqrt), max(0, n - self.sink - self.window))
        m = self.route_bridge
        if not 0 <= m < n:
            raise ValueError("route_bridge must leave at least one prompt token")
        r = min(self.n_route, n - m)
        if self.route_queries == "spread":
            if m:
                raise ValueError("route_bridge needs route_queries=last")
            # Queries evenly spaced over the prompt: globally attended columns, not question-specific.
            qpos = torch.linspace(self.sink + self.window, n - 1, r, device=q.device).long()
        else:
            qpos = torch.arange(n - m - r, n - m, device=q.device)
        # The last prompt queries end before the appended reply. Mask from their
        # actual start, even when the reply is longer than the routing window.
        lo = n - m - r if self.route_queries == "last" else self.sink + self.window
        col = self._route_col(q, k, qpos, lo=lo)
        if m:
            if self.route_force is not None:
                raise ValueError("route_bridge and route_force are exclusive")
            colb = self._route_col(q, k, torch.arange(n - m, n, device=q.device), lo=n - m)
            idx = interleave_topk(col, colb, budget)
            if self.kv_evict:   # eviction fills its extra slots by the better of the two (each scaled to its max)
                self._col = torch.maximum(col / col.amax(-1, keepdim=True).clamp_min(1e-30),
                                          colb / colb.amax(-1, keepdim=True).clamp_min(1e-30))
            del colb
        else:
            force = self.route_force
            if force is not None:
                force = force[(force >= self.sink) & (force < n - self.window)].unique()
                col[:, force] = 2.0                                     # above any probability
                budget = min(budget + force.numel(), max(0, n - self.sink - self.window))
            if self.kv_evict:
                self._col = col
            idx = col.topk(budget, dim=-1).indices.sort(-1).values.to(torch.int32)
        self._track(idx, n)
        return idx

    def _route_col(self, q, k, qpos, *, lo=0):
        """[H, n] FP32 mean (or max, `route_pool`) causal softmax probability of the queries at `qpos`; the sink and the
        final window are set to -1 (the window branch covers them)."""
        n = k.shape[-2]
        r = qpos.numel()
        g, hk = self.groups, self.num_kv_heads
        qa = q[0][:, qpos, :].reshape(hk, g * r, self.head_dim)         # [Hkv, g*r, d]
        qpos_g = qpos.repeat(g)                                         # row j*r+i -> position of query i
        col = torch.zeros(self.num_heads, n, device=q.device, dtype=torch.float32)
        keypos = torch.arange(n, device=q.device)
        # Keys before the earliest routing query are never masked: build the causal mask for the columns from there on.
        causal_mask = keypos[None, lo:] > qpos_g[:, None]               # [g*r, n - lo] bool
        step = max(1, 8 // g)                                           # ~8 query heads per matmul
        for k0 in range(0, hk, step):
            k1 = min(k0 + step, hk)
            mm = torch.matmul(qa[k0:k1], k[0, k0:k1].transpose(-1, -2))
            # FP32 work one KV head at a time with an in-place scale (same ops, bit-identical). Peak per key: the BF16
            # matmul + two [g*r] FP32 rows, instead of two [step*g*r] FP32 rows (step 2, g 4, r 64: 4 -> 3 KB).
            for j in range(k1 - k0):
                s = mm[j].float().mul_(self.scaling)
                s[:, lo:].masked_fill_(causal_mask, -float("inf"))
                p = s.softmax(-1).view(g, r, n)
                del s
                col[(k0 + j) * g:(k0 + j + 1) * g] = p.amax(1) if self.route_pool == "max" else p.mean(1)
                del p
            del mm
        col[:, :self.sink] = -1
        col[:, n - self.window:] = -1                                   # handled by the window branch
        return col

    def _track(self, idx, n):
        """Share of the `route_track` positions (routable ones only) in this layer's routes."""
        t = self.route_track
        if t is None:
            self.track = None
            return
        t = t[(t >= self.sink) & (t < n - self.window)]
        if not t.numel():
            self.track = None
            return
        member = torch.zeros(idx.shape[0], n, dtype=torch.bool, device=idx.device)
        member.scatter_(1, idx.long(), True)
        hit = member[:, t]
        self.track = (float(hit.float().mean()), float(hit.any(0).float().mean()), int(t.numel()))

    def chunk_routes(self, q, k):
        """Per-query-chunk routing (v4 R&D): [H, ceil(n / route_block), budget] token indices, -1 = empty.

        Each chunk of `route_block` queries is scored by its mean query against key blocks of `key_block`
        tokens (block_score="quest": per-channel min/max upper bound, so one strong token is not averaged
        away; "mean": mean key). The top budget // key_block blocks that lie wholly before the chunk's
        earliest window (and after the sink) are expanded to token indices. Routing cost per head is
        O(n^2 / (route_block * key_block) * d): below the sparse attention cost n * budget * d while
        n < route_block * key_block * budget."""
        n = k.shape[-2]
        C, kb, S, W = self.route_block, self.key_block, self.sink, self.window
        H, g, hk, d = self.num_heads, self.groups, self.num_kv_heads, self.head_dim
        nc, nb = -(-n // C), (n - S) // kb
        nsel = min(max(1, self.vertical // kb), max(nb, 1))
        out = torch.full((H, nc, nsel * kb), -1, dtype=torch.int32, device=q.device)
        if nb <= 0:
            return out
        kk = k[0, :, S:S + nb * kb].reshape(hk, nb, kb, d)
        qpad = F.pad(q[0], (0, 0, 0, nc * C - n))
        cnt = torch.full((nc,), C, device=q.device, dtype=torch.float32)
        cnt[-1] = n - (nc - 1) * C
        qc = qpad.reshape(H, nc, C, d).float().sum(2) / cnt[None, :, None]              # [H, nc, d]
        cstart = torch.arange(nc, device=q.device) * C
        bend = S + (torch.arange(nb, device=q.device) + 1) * kb
        ok = bend[None, :] <= (cstart - W + 1)[:, None]                                   # [nc, nb]
        ar = torch.arange(kb, device=q.device, dtype=torch.int32)
        for h in range(hk):
            qh = qc[h * g:(h + 1) * g]                                                    # [g, nc, d]
            if self.block_score == "quest":
                kmax, kmin = kk[h].amax(1).float(), kk[h].amin(1).float()                 # [nb, d]
                sc = qh.clamp(min=0) @ kmax.T + qh.clamp(max=0) @ kmin.T
            else:
                sc = qh @ kk[h].float().mean(1).T
            sc.masked_fill_(~ok[None], -float("inf"))
            top = sc.topk(nsel, dim=-1)
            tok = (S + top.indices.to(torch.int32)[..., None] * kb + ar).reshape(g, nc, -1)
            live = top.values.isfinite()[..., None].expand(-1, -1, -1, kb).reshape(g, nc, -1)
            out[h * g:(h + 1) * g] = torch.where(live, tok, torch.full_like(tok, -1))
        return out

    def sparse_prefill(self, q, k, v):
        n = k.shape[-2]
        if self.route_mode == "chunk":
            if self.vertical_scope or self.kv_evict:
                raise ValueError("route_mode=chunk does not support vertical_scope or kv_evict")
            C = self.route_block
            if C % self.block_m or C & (C - 1):
                raise ValueError("route_block must be a power of two multiple of block_m")
            idx = self.chunk_routes(q, k)
        elif self.route_mode == "tile2":
            # v5t: linear-time coarse-to-fine token router per 64-query tile (bigger_bird/attention/routing_v5.py).
            if self.vertical_scope or self.kv_evict or self.block_m != 64:
                raise ValueError("route_mode=tile2 needs block_m=64 and no vertical_scope / kv_evict")
            from bigger_bird.attention.routing_v5 import tile2_routes
            idx = tile2_routes(q, k, sink=self.sink, window=self.window, vertical=self.vertical,
                               groups=self.groups, scale=self.scaling)
        else:
            idx = self.routes(q, k)
        # Per-tile route tensors are large ([H, n/64, R] per layer); keep only the shared router's (eviction, diagnostics).
        self.last_routes = idx if self.route_mode == "shared" else None
        bh = self.num_heads
        # Q/K/V go to the kernel as strided views (K/V at KV-head width, GQA resolved in-kernel):
        # no pre-scaled Q copy and no repeat_interleave'd K/V.
        Q, K, V = q[0], k[0], v[0]
        kernel = bigger_bird_flash
        flash = dict(num_heads=self.num_heads, kv_groups=self.groups, scale=self.scaling,
                     block_m=self.block_m, block_n=self.block_n,
                     num_warps=self.num_warps, num_stages=self.num_stages)
        impl = dict(impl=self.kernel_impl, tma=self.kernel_tma)
        if self.route_mode in ("chunk", "tile2"):
            chunk, routed = (self.route_block if self.route_mode == "chunk" else 64), idx
        elif self.route_extra != "none":
            if self.vertical_scope or self.block_m != 64:
                raise ValueError("route_extra needs block_m=64 and no vertical_scope")
            from bigger_bird.attention.routing_v5 import tile2_routes
            extra = tile2_routes(q, k, sink=self.sink, window=self.window, vertical=self.route_extra_k,
                                 groups=self.groups, scale=self.scaling)                     # [H, n/64, Rx]
            member = torch.zeros(n, dtype=torch.bool, device=q.device)
            for h in range(bh):                             # per head: an int64 index over all heads is 8.6 GB at 4M
                member.zero_()
                member[idx[h].long()] = True
                e = extra[h]
                dup = member[e.clamp(min=0).long()] & (e >= 0)
                extra[h] = e.masked_fill(dup, -1)           # a key routed twice would count twice in the softmax
            del member
            chunk = 64
            routed = torch.cat([idx[:, None, :].expand(-1, extra.shape[1], -1), extra], -1)
            del extra
        elif self.vertical_scope:
            # Only query chunks overlapping the final `vertical_scope` tokens use routed columns;
            # earlier queries see sink + local only.
            chunk = self.scope_chunk
            groups = -(-n // chunk)
            starts = torch.arange(groups, device=q.device) * chunk
            active = (starts + chunk > n - self.vertical_scope)[None, :, None]
            routed = torch.where(active, idx[:, None, :], torch.full_like(idx[:, None, :], -1))
        else:
            chunk, routed = None, idx.view(bh, 1, -1)
        # Eviction scores read Q, which the kernel is about to overwrite: compute them first.
        inplace = self.out_in_q and self.summary == "none" and not (torch.is_grad_enabled() and q.requires_grad)
        if inplace and self.kv_evict and self.evict_obs:
            self._evict_score = self.evict_scores(q, k)
        r = min(self.exact_tail, n)
        tail = None
        if r:
            # Final r prompt queries (question / answer cue) attend exactly: O(r * n). Same kernel
            # with window=n (dense causal row), so no [H, r, n] score/mask workspace. Run before the main kernel,
            # which (with out_in_q) overwrites the Q rows this reads.
            none = torch.full((bh, 1, 1), -1, dtype=torch.int32, device=q.device)
            tail = kernel(Q[:, n - r:], K, V, none, front=0, window=n,
                          token_mask=None, route_chunk=None, **flash, **impl)
        if self.summary != "none":
            from bigger_bird.kernels.bigger_bird_flash_v5 import bigger_bird_flash_v5, build_pyramid
            if self.summary not in ("pyr", "pyr_dc"):
                raise ValueError("summary must be none, pyr or pyr_dc")
            if self.summary == "pyr" and (self.route_mode != "chunk" or self.key_block != 64):
                raise ValueError("summary='pyr' excludes routed 64-token blocks: needs route_mode='chunk', key_block=64")
            out = bigger_bird_flash_v5(Q, K, V, routed.contiguous(), front=self.sink, window=self.window,
                                       route_chunk=chunk, summary=build_pyramid(K, V, self.sink),
                                       summary_m=self.summary_m, exclude=self.summary == "pyr", **flash)[None]
        else:
            out = kernel(Q, K, V, routed.contiguous(), front=self.sink, window=self.window,
                         token_mask=None, route_chunk=chunk, out=Q if inplace else None, **flash, **impl)[None]
        if tail is not None:
            out[:, :, n - r:] = tail[None]
        return out


    def evict_scores(self, q, k):
        """[Hkv, n] key importance from the last `evict_obs` queries: exact softmax, mean (or with `evict_obs_max`,
        max) over those queries, max over each KV head's query group. Max keeps a key that any single query
        (e.g. one key name in a multi-part question) attends to strongly."""
        n, g, hk = k.shape[-2], self.groups, self.num_kv_heads
        r = min(self.evict_obs, n)
        qa = q[0][:, n - r:, :].reshape(hk, g * r, self.head_dim)
        qpos = torch.arange(n - r, n, device=q.device).repeat(g)
        causal_mask = torch.arange(n - r, n, device=q.device)[None, :] > qpos[:, None]     # keys before n - r: never masked
        out = torch.empty(hk, n, device=q.device, dtype=torch.float32)
        for h in range(hk):                                             # one KV head at a time: [g*r, n] fp32
            s = torch.matmul(qa[h], k[0, h].transpose(-1, -2)).float().mul_(self.scaling)
            s[:, n - r:].masked_fill_(causal_mask, -float("inf"))
            p = s.softmax(-1).view(g, r, n)
            del s
            out[h] = (p.amax(1) if self.evict_obs_max else p.mean(1)).amax(0)
        return out

    def evict(self, cache, q, k, v):
        """Rewrite this layer's cache to sink + routed + window keys per KV head (see module doc).

        Tuning (defaults reproduce the original policy): `evict_full_layers` leaves the first layers
        uncompressed; `evict_keep` sets kept middle slots per KV head (0 = g * budget); `evict_obs` > 0
        scores keys by the exact attention of the last `evict_obs` queries instead of the routing scores;
        `evict_window` keeps a longer recent window in the cache than prefill used (0 = `window`);
        `evict_pool` = p also keeps the p - 1 keys following each high-scoring key, so a multi-token
        span (e.g. a number being copied) is kept whole; `evict_pool_back` = b also keeps the b keys before it."""
        n, d = k.shape[-2], k.shape[-1]
        g, hk = self.groups, self.num_kv_heads
        idx, col, self._col = self.last_routes, self._col, None
        if self.layer_idx < self.evict_full_layers:
            self.kept = torch.arange(n, device=k.device)[None].expand(hk, -1)
            return
        member = torch.zeros(self.num_heads, n, dtype=torch.bool, device=k.device)
        member.scatter_(1, idx.long(), True)
        pre, self._evict_score = self._evict_score, None
        if self.evict_obs:
            score = pre if pre is not None else self.evict_scores(q, k)
        else:
            score = col.view(hk, g, n).amax(1)
        if self.evict_pool > 1 or self.evict_pool_back:
            score = forward_pool(score, self.evict_pool, self.evict_pool_back)
        # Every head's routed column is kept; leftover slots go to the best remaining columns.
        prio = member.view(hk, g, n).any(1).float() * 2 + score
        w = min(max(self.window, self.evict_window), n - self.sink)
        prio[:, :self.sink] = -float("inf")
        prio[:, n - w:] = -float("inf")
        extra = min(max(self.evict_keep, g * idx.shape[-1]) if self.evict_keep else g * idx.shape[-1],
                    n - self.sink - w)
        sel = prio.topk(extra, dim=-1).indices.sort(-1).values
        ar = torch.arange(n, device=k.device)
        pos = torch.cat([ar[None, :self.sink].expand(hk, -1), sel, ar[None, n - w:].expand(hk, -1)], 1)
        gi = pos[None, :, :, None].expand(1, hk, -1, d)
        layer = cache.layers[self.layer_idx]
        layer.keys, layer.values = k.gather(2, gi), v.gather(2, gi)
        self.kept = pos


def interleave_topk(a, b, budget):
    """[H, budget] sorted int32 keys per row: the first `budget` distinct keys of a1, b1, a2, b2, ... where a_i / b_i is
    the row's i-th best key by `a` / `b` (an equal split of the budget, with a key both want counted once)."""
    h, n = a.shape
    ia = a.topk(budget, dim=-1).indices
    ib = b.topk(budget, dim=-1).indices
    ranks = torch.arange(budget, device=a.device, dtype=torch.float32)[None].expand(h, -1)
    rank = torch.full((h, n), float("inf"), device=a.device)
    rank.scatter_(1, ia, 2 * ranks)
    rank.scatter_reduce_(1, ib, 2 * ranks + 1, reduce="amin")
    return (-rank).topk(budget, dim=-1).indices.sort(-1).values.to(torch.int32)


def install(model, arm, dense_layers=(), **kw):
    """Patch every decoder layer; `dense_layers` stay exact (ablation only)."""
    for i, layer in enumerate(model.model.layers):
        base = layer.self_attn
        base = getattr(base, "_rd_base", base)
        new = RDAttention(base, dense=(arm == "dense_rd" or i in dense_layers), **kw)
        new._rd_base = base
        layer.self_attn = new
    return model
