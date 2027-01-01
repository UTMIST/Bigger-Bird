"""Unified CUDA-graph decoder for Exp 32 (`Exp32Decoder`).

Supports all 4 arms over the 4-bit TurboKV cache with FP8 target weights:
  1. `duo_direct`     (LOSSY):    T=1 DuoAttention head-selective CUDA attention, no speculation.
  2. `duo_eagle`      (LOSSY):    CompactEagleDrafter + GPU Prompt-Lookup/TR Hybrid Tree verified by
                                  DuoAttention head-selective CUDA attention (100% bit-identical to `duo_direct`!).
  3. `lossless_eagle` (LOSSLESS): Same trained drafter + Hybrid Tree verified by full 8/8 dense CUDA attention
                                  (100% bit-identical to full 4-bit dense decode!).
  4. `lossless_hier`  (LOSSLESS): 3-tier hierarchical speculation: EAGLE -> DuoAttention -> periodic 16-token
                                  full 8/8 dense verify (100% bit-identical to full 4-bit dense decode!).
"""
import math
import time

import torch
import torch.nn.functional as F

from bigger_bird.attention.turbo_kv import TurboKVCache
from experiments.exp_32_trained_sparse.cuda_head_selective import (
    TPAD,
    fast_head_selective_attend,
    head_selective_ref,
    plan_dense_splits,
    split_head_ids,
)
from experiments.exp_32_trained_sparse.drafter import CompactEagleDrafter, _rope_cos_sin
from experiments.exp_32_trained_sparse.prefix_attend import prefix_attend, prefix_counts

try:
    import triton
    import triton.language as tl
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    from experiments.exp_31_fast_spec.fused_rows import (
        FusedLayerWeights,
        fused_gate_up_silu,
        fused_linear,
        fused_quant_write,
        fused_rope_split,
    )
    _HAS_TRITON = True
except ModuleNotFoundError as e:
    if e.name != "triton":
        raise
    triton = tl = rms_rows = FusedLayerWeights = None
    fused_gate_up_silu = fused_linear = fused_quant_write = fused_rope_split = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _compact_kv_kernel(KC, KN, VC, VN, SRC_SLOTS, L0_PTR, A_PTR,
                           skc0, skc1, skn0, svc0, svc1, svn0,
                           HK: tl.constexpr, HALF: tl.constexpr, MAX_A: tl.constexpr):
        """Compact accepted tree KV slots [L0 + src_slots[1..a]] -> [L0 + 1..a] in ONE kernel per layer (~2 us)."""
        kv = tl.program_id(0)
        L0 = tl.load(L0_PTR).to(tl.int64)
        a = tl.load(A_PTR).to(tl.int32)
        hs = tl.arange(0, HALF)
        for step in range(1, MAX_A + 1):
            if step <= a:
                src_off = tl.load(SRC_SLOTS + step).to(tl.int64)
                if src_off != step:
                    s_pos = L0 + src_off
                    d_pos = L0 + step
                    kc_v = tl.load(KC + kv * skc0 + s_pos * skc1 + hs)
                    vc_v = tl.load(VC + kv * svc0 + s_pos * svc1 + hs)
                    kn_v = tl.load(KN + kv * skn0 + s_pos)
                    vn_v = tl.load(VN + kv * svn0 + s_pos)
                    tl.store(KC + kv * skc0 + d_pos * skc1 + hs, kc_v)
                    tl.store(VC + kv * svc0 + d_pos * svc1 + hs, vc_v)
                    tl.store(KN + kv * skn0 + d_pos, kn_v)
                    tl.store(VN + kv * svn0 + d_pos, vn_v)


# Static 16-node Hybrid Tree:
#   0: root
#   1..7: depth-7 EAGLE primary chain
#   8, 9: EAGLE 2nd/3rd best at step 0 (parent 0)
#   10:   EAGLE 2nd best at step 1 (parent 1)
#   11:   EAGLE 2nd best at step 2 (parent 2)
#   12..15: depth-4 GPU Prompt-Lookup / Token-Recycling chain (parent 0 -> 12 -> 13 -> 14 -> 15)
HYBRID_TREE_PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 0, 12, 13, 14]


def _build_tree_tables(parents, device):
    """Precompute ancestor bitmasks [N], depths [N], and full root-to-node path table [N, max_d+1]."""
    n = len(parents)
    depths = [0] * n
    anc = [0] * n
    paths = []
    for i in range(n):
        p = []
        cur = i
        while cur >= 0:
            p.append(cur)
            cur = parents[cur]
        p.reverse()
        depths[i] = len(p) - 1
        mask = 0
        for node in p:
            mask |= (1 << node)
        anc[i] = mask
        paths.append(p)
    max_d = max(depths)
    path_tbl = torch.zeros((n, max_d + 1), dtype=torch.long)
    for i, p in enumerate(paths):
        for k, node in enumerate(p):
            path_tbl[i, k] = node
    return (
        torch.tensor(parents, dtype=torch.long, device=device),
        torch.tensor(depths, dtype=torch.long, device=device),
        torch.tensor(anc, dtype=torch.long, device=device),
        path_tbl.to(device),
        max_d,
    )


class _FastDraftWeights:
    """Packs CompactEagleDrafter linear weights into FP8 for ultra-fast Triton GEMV/GEMM (~0.18 ms/step on H100)."""

    def __init__(self, drafter: CompactEagleDrafter, lm_head, shortlist_ids=None, dev=None):
        from bigger_bird.runtime.fp8 import quantize_rows

        self.drafter = drafter
        dev = dev or next(drafter.parameters()).device

        def _pack(lin):
            q, s = quantize_rows(lin.weight.detach().to(dev))
            return q.view(torch.uint8).contiguous(), s.view(-1).float().contiguous()

        self.w_feat, self.s_feat = _pack(drafter.fc_feat)
        self.w_emb, self.s_emb = _pack(drafter.fc_emb)
        self.w_fuse, self.s_fuse = _pack(drafter.fc_fuse)

        # Concatenate q/k/v for ONE kernel!
        wq, sq = _pack(drafter.q_proj)
        wk, sk = _pack(drafter.k_proj)
        wv, sv = _pack(drafter.v_proj)
        self.w_qkv = torch.cat([wq, wk, wv], dim=0).contiguous()
        self.s_qkv = torch.cat([sq, sk, sv], dim=0).contiguous()
        self.w_o, self.s_o = _pack(drafter.o_proj)
        self.w_g, self.s_g = _pack(drafter.gate_proj)
        self.w_u, self.s_u = _pack(drafter.up_proj)
        self.w_d, self.s_d = _pack(drafter.down_proj)
        self.w_out, self.s_out = _pack(drafter.out_proj)

        # FR-Spec frequent vocab shortlist (32K FP8 lm_head = 134 MB = ~65 us on H100!)
        lm_w = lm_head.weight.detach().to(dev)
        if shortlist_ids is not None:
            self.short_ids = shortlist_ids.to(device=dev, dtype=torch.long).contiguous()
            sub_w = lm_w.index_select(0, self.short_ids)
        else:
            self.short_ids = None
            sub_w = lm_w
        q_lm, s_lm = quantize_rows(sub_w)
        self.w_lm_d = q_lm.view(torch.uint8).contiguous()
        self.s_lm_d = s_lm.view(-1).float().contiguous()


class Exp32Decoder:
    """Unified CUDA-graph-capturable decoder for DuoAttention + CompactEagleDrafter + Lossless modes."""

    HASH_SZ = 1 << 18

    @staticmethod
    def _h2(a, b):
        return ((a * 1000003) ^ (b * 1009)) & (Exp32Decoder.HASH_SZ - 1)

    @staticmethod
    def _h3(a, b, c):
        return ((a * 1000003) ^ (b * 9176) ^ (c * 1009)) & (Exp32Decoder.HASH_SZ - 1)

    def __init__(self, model, capacity, quant, *, buffers=None, head_dense=None, sink=128, window=512,
                 drafter: CompactEagleDrafter = None, shortlist_ids=None, draft_window=512, backend="auto",
                 attn="indexed", tile_mode="v8", linear="exp31"):
        """attn: "indexed" = cuda_head_selective over any head mask; "prefix" = the KV heads were sorted with
        prefix_attend.sort_kv_heads, so every layer's dense heads are a prefix (exp 25 fast_read for them)."""
        cfg = model.config
        self.model = model
        self.layers = model.model.layers
        self.L = len(self.layers)
        self.quant = quant
        self.hk, self.h = cfg.num_key_value_heads, cfg.num_attention_heads
        attn0 = self.layers[0].self_attn
        self.d = getattr(getattr(attn0, "_rd_base", attn0), "head_dim", None) or cfg.hidden_size // self.h
        self.hidden_size = cfg.hidden_size
        self.dev = dev = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype
        self.capacity = capacity
        self.sink = int(sink)
        self.window = int(window)
        self.default_window = self.window   # facts_multi /w<N> arms change self.window per arm

        if backend == "auto":
            backend = "cuda" if (dev.type == "cuda" and _HAS_TRITON) else "torch"
        self.backend = backend

        # Head-selective masks: active mask (`head_dense`) AND full-dense mask (`full_dense`) for lossless modes
        self.full_dense = torch.ones((self.L, self.hk), dtype=torch.int32, device=dev)
        self.head_dense = (head_dense.to(device=dev, dtype=torch.int32).contiguous()
                           if head_dense is not None else self.full_dense)
        self.active_splits = [split_head_ids(self.head_dense[i]) for i in range(self.L)]
        self.full_splits = [split_head_ids(self.full_dense[i]) for i in range(self.L)]
        if attn not in ("indexed", "prefix"):
            raise ValueError(f"unknown attn {attn!r}")
        self.attn, self.tile_mode = attn, tile_mode
        self.graphs = {}
        self.set_linear(linear)
        self.full_nd = [self.hk] * self.L
        self.prefix_nd = prefix_counts(self.head_dense) if attn == "prefix" else None
        self.stream_ids = torch.arange(self.hk, device=dev, dtype=torch.int32)

        # 4-bit TurboKV buffers
        hk, d = self.hk, self.d
        if buffers is None:
            codes = lambda: [torch.zeros(hk, capacity, d // 2, dtype=torch.uint8, device=dev) for _ in range(self.L)]
            norms = lambda: [torch.zeros(hk, capacity, dtype=torch.float16, device=dev) for _ in range(self.L)]
            self.kc, self.kn, self.vc, self.vn = codes(), norms(), codes(), norms()
        else:
            self.kc, self.kn, self.vc, self.vn = (list(b) for b in buffers)

        self.rot = quant.rot.float().contiguous().to(dev)
        self.edges = quant.edges.float().contiguous().to(dev)
        self.scaling = []
        for layer in self.layers:
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            self.scaling.append(getattr(layer.self_attn, "scaling", None) or getattr(base, "scaling", None)
                                or 1.0 / math.sqrt(d))

        rot_emb = model.model.rotary_emb
        self.inv_freq = rot_emb.inv_freq.float().contiguous().to(dev)
        self.rot_scale = float(getattr(rot_emb, "attention_scaling", 1.0))

        # Pre-allocate fused target weights + attention scratch (zero dynamic allocs inside CUDA graph!)
        if self.backend == "cuda":
            self.fw = [FusedLayerWeights(layer) for layer in self.layers]
            lm_w = model.lm_head.weight.detach()
            if hasattr(model.lm_head, "weight_fp8"):
                self.w_lm = model.lm_head.weight_fp8.view(torch.uint8).contiguous()
                self.s_lm = model.lm_head.weight_scale.float().contiguous()
            else:
                self.w_lm = lm_w.contiguous()
                self.s_lm = None
            # Sized for any dense-head count per layer so set_head_dense() can switch masks in place.
            max_part = max(nd * plan_dense_splits(capacity, nd, dev)[0] for nd in range(1, hk + 1)) * 64
            self.attn_scratch = (
                torch.empty(max_part, device=dev, dtype=torch.float32),
                torch.empty(max_part, device=dev, dtype=torch.float32),
                torch.empty(max_part, d, device=dev, dtype=torch.float32),
                torch.zeros(TPAD, self.h, d, device=dev, dtype=torch.float32),
            )
        else:
            self.fw = None
            self.attn_scratch = None

        # Drafter setup
        self.drafter = drafter.to(device=dev, dtype=self.dtype).eval() if drafter is not None else None
        self.tap_layers = tuple(drafter.tap_layers) if drafter is not None else (2, 15, 31)
        self.tap_map = {li: idx for idx, li in enumerate(self.tap_layers)}
        self.tap_bufs = [torch.zeros((TPAD, self.hidden_size), dtype=self.dtype, device=dev)
                         for _ in self.tap_layers]

        if self.drafter is not None:
            self.d_W = int(draft_window)
            self.d_kc = torch.zeros((self.drafter.n_kv, self.d_W, self.drafter.head_dim), dtype=self.dtype, device=dev)
            self.d_vc = torch.zeros((self.drafter.n_kv, self.d_W, self.drafter.head_dim), dtype=self.dtype, device=dev)
            self.d_pos = torch.zeros(1, dtype=torch.long, device=dev)
            self.d_pos0 = torch.zeros(1, dtype=torch.long, device=dev)
            self.d_root_state = torch.zeros((1, self.drafter.d_draft), dtype=self.dtype, device=dev)
            self.d_root_state0 = torch.zeros((1, self.drafter.d_draft), dtype=self.dtype, device=dev)
            self.d_inv_freq = (1.0 / (self.drafter.rope_base ** (
                torch.arange(0, self.drafter.head_dim, 2, device=dev, dtype=torch.float32) / self.drafter.head_dim)))
            self.d_slots_ar = torch.arange(self.d_W, device=dev)
            if self.backend == "cuda":
                self.dfw = _FastDraftWeights(self.drafter, model.lm_head, shortlist_ids=shortlist_ids, dev=dev)
            else:
                self.dfw = None
                self.short_ids = shortlist_ids.to(device=dev, dtype=torch.long) if shortlist_ids is not None else None
        else:
            self.dfw = None

        # Tree tables + GPU prompt-lookup / Token Recycling tables
        self.t_parents, self.t_depths, self.t_anc, self.t_paths, self.t_max_d = _build_tree_tables(
            HYBRID_TREE_PARENTS, dev)
        self.tree_toks = torch.zeros(TPAD, dtype=torch.long, device=dev)
        self.src_slots = torch.zeros(self.t_max_d + 1, dtype=torch.long, device=dev)

        vocab = cfg.vocab_size
        self.tr_next = torch.full((vocab,), -1, dtype=torch.long, device=dev)
        self.bi_next = torch.full((self.HASH_SZ,), -1, dtype=torch.long, device=dev)
        self.tri_next = torch.full((self.HASH_SZ,), -1, dtype=torch.long, device=dev)

        # Graph-safe state counters
        z = lambda *s: torch.zeros(*s, dtype=torch.long, device=dev)
        self.length, self.position, self.step_i, self.token = z(1), z(1), z(1), z(1, 1)
        self.L0, self.P0, self.S0, self.root = z(1), z(1), z(1), z(1)
        self.recent, self.recent0 = z(3), z(3)
        self.ar3 = torch.tensor([1, 2, 3], dtype=torch.long, device=dev)
        self.ar = torch.arange(TPAD, device=dev)
        self.out = z(capacity + 64)
        # top-1 softmax probability of the target row that produced out[i] (the confidence switch reads it)
        self.conf_out = torch.zeros(capacity + 64, dtype=torch.float32, device=dev)
        self.last_conf = torch.zeros(TPAD, dtype=torch.float32, device=dev)
        self.rounds, self.acc_log = z(1), z(capacity + 2)
        self.graphs = {}

    @classmethod
    @torch.inference_mode()
    def from_prefill(cls, model, input_ids, max_new, *, bits=4, stage_above=262144, position_offset=0,
                     drafter=None, **kw):
        """Prefill `input_ids` into 4-bit TurboKVCache while capturing exact tap-layer hidden states at the last token."""
        n = input_ids.shape[1]
        cap = n + max_new + 32
        cache = TurboKVCache(model, cap, bits, stage_on_cpu=n > stage_above)
        pos = torch.arange(position_offset, position_offset + n, device=input_ids.device)[None]

        tap_layers = tuple(drafter.tap_layers) if drafter is not None else (2, 15, 31)
        last_taps = {}
        hooks = []

        def _mk(li):
            def _h(_m, _i, o):
                t = o[0] if isinstance(o, tuple) else o
                last_taps[li] = t[0, -1:].detach().clone()
            return _h

        for li in tap_layers:
            if li < len(model.model.layers):
                hooks.append(model.model.layers[li].register_forward_hook(_mk(li)))

        sync = torch.cuda.synchronize if input_ids.is_cuda else (lambda: None)
        sync()
        t0 = time.perf_counter()
        try:
            out = model(input_ids=input_ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
        sync()
        prefill_s = time.perf_counter() - t0
        first = int(out.logits[0, -1].argmax())
        del out
        cache.after_prefill()
        bufs = ([x.kc for x in cache.layers], [x.kn for x in cache.layers],
                [x.vc for x in cache.layers], [x.vn for x in cache.layers])
        dec = cls(model, cap, cache.layers[0].q, buffers=bufs, drafter=drafter, **kw)
        dec.index_prompt(input_ids)
        p2 = int(input_ids[0, -2]) if n >= 2 else 0
        p1 = int(input_ids[0, -1]) if n >= 1 else 0
        dec.start(n, position_offset + n, first, prev2=p2, prev1=p1)
        if dec.drafter is not None and len(last_taps) == len(tap_layers):
            taps_list = [last_taps[li].to(dec.dev, dec.dtype) for li in tap_layers]
            dec.d_root_state.copy_(dec._project_taps(taps_list))
        return dec, prefill_s

    def set_linear(self, linear):
        """Target-forward FP8 linears: "exp31" = fused_rows (default), "splitk" = exp 32 fp8_gemv (row-invariant
        split-K skinny GEMM). BF16 weights (scale None) always use fused_rows; the drafter keeps fused_rows.
        Drops captured graphs."""
        if linear == "splitk":
            from experiments.exp_32_trained_sparse.fp8_gemv import SplitKCounters, fp8_gate_up_silu, fp8_linear
            cnt = self.fp8_counters = SplitKCounters(self.dev)       # this decoder's own (single-stream) semaphores
            self._lin = lambda x, w, sc, res=None: (fused_linear(x, w, sc, res=res) if sc is None
                                                    else fp8_linear(x, w, sc, res=res, counters=cnt))
            self._gu = lambda x, wg, sg, wu, su: (fused_gate_up_silu(x, wg, sg, wu, su) if sg is None
                                                  else fp8_gate_up_silu(x, wg, sg, wu, su, counters=cnt))
        elif linear == "exp31":
            self._lin, self._gu = fused_linear, fused_gate_up_silu
        else:
            raise ValueError(f"unknown linear {linear!r}")
        self.linear = linear
        self.graphs = {}

    @torch.inference_mode()
    def set_head_dense(self, head_dense):
        """Switch the DuoAttention dense-head mask [L, Hkv] (None = all heads dense). Drops captured graphs."""
        hd = self.full_dense if head_dense is None else head_dense.to(device=self.dev, dtype=torch.int32)
        self.head_dense = hd.contiguous()
        self.active_splits = [split_head_ids(self.head_dense[i]) for i in range(self.L)]
        if self.attn == "prefix":
            self.prefix_nd = prefix_counts(self.head_dense)
        self.graphs = {}

    @torch.inference_mode()
    def index_prompt(self, input_ids):
        ids1 = input_ids.view(-1).to(device=self.dev, dtype=torch.long)
        if ids1.numel() >= 2:
            self.tr_next.index_copy_(0, ids1[:-1], ids1[1:])
        if ids1.numel() >= 3:
            self.bi_next.index_copy_(0, self._h2(ids1[:-2], ids1[1:-1]), ids1[2:])
        if ids1.numel() >= 4:
            self.tri_next.index_copy_(0, self._h3(ids1[:-3], ids1[1:-2], ids1[2:-1]), ids1[3:])

    @torch.inference_mode()
    def start(self, length, position, first_token, prev2=0, prev1=0):
        self.length.fill_(length)
        self.position.fill_(position)
        self.step_i.zero_()
        self.token.fill_(first_token)
        self.recent[0].fill_(prev2)
        self.recent[1].fill_(prev1)
        self.recent[2].fill_(first_token)
        self.rounds.zero_()
        if self.drafter is not None:
            self.d_pos.zero_()
            self.d_kc.zero_()
            self.d_vc.zero_()

    @torch.inference_mode()
    def feed(self, token):
        self.token.fill_(token)
        self.recent[2].fill_(token)

    @torch.inference_mode()
    def rewind_to(self, step, token, prev2=0, prev1=0):
        r = int(self.step_i) - step
        if r < 0:
            raise ValueError("cannot rewind forward")
        self.length.sub_(r)
        self.position.sub_(r)
        self.step_i.fill_(step)
        self.token.fill_(token)
        self.recent[0].fill_(prev2)
        self.recent[1].fill_(prev1)
        self.recent[2].fill_(token)
        if self.drafter is not None:
            self.d_pos.clamp_(min=0)
            self.d_pos.sub_(min(r, int(self.d_pos)))

    # ---------------------------------------------------------------------------------------- Target Forward
    def _cos_sin(self, positions, dtype):
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.rot_scale).to(dtype), (emb.sin() * self.rot_scale).to(dtype)

    def _target_forward_cuda(self, toks, *, full_dense=False, anc=None, pos_offsets=None):
        t = toks.shape[0]
        model = self.model.model
        h = model.embed_tokens(toks)
        pos_rel = self.ar[:t] if pos_offsets is None else pos_offsets
        cos, sin = self._cos_sin(self.position + pos_rel, h.dtype)
        slots = self.length + self.ar[:t]
        hd_mat = self.full_dense if full_dense else self.head_dense
        splits = self.full_splits if full_dense else self.active_splits

        for i in range(self.L):
            fw = self.fw[i]
            x = rms_rows(fw.in_norm, h)
            qkv = self._lin(x, fw.w_qkv, fw.s_qkv)
            q, k, v = fused_rope_split(qkv, cos, sin, self.h, self.hk, self.d)
            fused_quant_write(k, v, self.rot, self.edges, self.kc[i], self.kn[i], self.vc[i], self.vn[i], slots)
            if self.attn == "prefix":
                nd = (self.full_nd if full_dense else self.prefix_nd)[i]
                o = prefix_attend(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], nd, self.quant.c_list,
                                  self.rot, scale=self.scaling[i], length=self.length, sink=self.sink,
                                  window=self.window, anc=anc, tile_mode=self.tile_mode,
                                  stream_ids=self.stream_ids[:self.hk - nd])
                h = self._lin(o.reshape(t, -1), fw.w_o, fw.s_o, res=h)
                xm = rms_rows(fw.post_norm, h)
                mid = self._gu(xm, fw.w_g, fw.s_g, fw.w_u, fw.s_u)
                h = self._lin(mid, fw.w_d, fw.s_d, res=h)
                if i in self.tap_map:
                    self.tap_bufs[self.tap_map[i]][:t].copy_(h)
                continue
            d_ids, s_ids = splits[i]
            o = fast_head_selective_attend(
                q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], hd_mat[i],
                self.quant.c_list, self.rot, scale=self.scaling[i], length=self.length,
                sink=self.sink, window=self.window, anc=anc,
                dense_ids=d_ids, sparse_ids=s_ids, scratch=self.attn_scratch)
            h = self._lin(o.reshape(t, -1), fw.w_o, fw.s_o, res=h)
            xm = rms_rows(fw.post_norm, h)
            mid = self._gu(xm, fw.w_g, fw.s_g, fw.w_u, fw.s_u)
            h = self._lin(mid, fw.w_d, fw.s_d, res=h)
            if i in self.tap_map:
                self.tap_bufs[self.tap_map[i]][:t].copy_(h)
        xn = rms_rows(model.norm, h)
        logits = self._lin(xn, self.w_lm, self.s_lm)
        self._store_conf(logits)
        return logits.argmax(-1)

    def _store_conf(self, logits):
        """last_conf[:t] = each row's top-1 probability (fp32 softmax over the full vocabulary)."""
        self.last_conf[:logits.shape[0]].copy_(torch.softmax(logits.float(), dim=-1).amax(-1))

    def _target_forward_torch(self, toks, *, full_dense=False, anc=None, pos_offsets=None):
        """Exact CPU/PyTorch reference target forward (used by CPU unit tests)."""
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        t = toks.shape[0]
        model = self.model.model
        h = model.embed_tokens(toks.view(1, t))
        pos_rel = self.ar[:t] if pos_offsets is None else pos_offsets
        cos, sin = self._cos_sin(self.position + pos_rel, h.dtype)
        cos, sin = cos[None], sin[None]
        slots = self.length + self.ar[:t]
        L0 = int(self.length)
        hd_mat = self.full_dense if full_dense else self.head_dense

        for i, layer in enumerate(self.layers):
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            x = layer.input_layernorm(h)
            q = base.q_proj(x).view(1, t, self.h, self.d).transpose(1, 2)
            k = base.k_proj(x).view(1, t, self.hk, self.d).transpose(1, 2)
            v = base.v_proj(x).view(1, t, self.hk, self.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kc_t, kn_t = self.quant.encode(k[0])
            vc_t, vn_t = self.quant.encode(v[0])
            self.kc[i].index_copy_(1, slots, kc_t)
            self.kn[i].index_copy_(1, slots, kn_t)
            self.vc[i].index_copy_(1, slots, vc_t)
            self.vn[i].index_copy_(1, slots, vn_t)
            qt = q[0].transpose(0, 1)
            o = head_selective_ref(self.quant, qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i],
                                   hd_mat[i], L0, self.scaling[i], sink=self.sink, window=self.window, anc=anc)
            h = h + base.o_proj(o.reshape(1, t, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            if i in self.tap_map:
                self.tap_bufs[self.tap_map[i]][:t].copy_(h[0])
        logits = self.model.lm_head(model.norm(h))[0]
        self._store_conf(logits)
        return logits.argmax(-1)

    def _target_forward(self, toks, *, full_dense=False, anc=None, pos_offsets=None):
        if self.backend == "cuda":
            return self._target_forward_cuda(toks, full_dense=full_dense, anc=anc, pos_offsets=pos_offsets)
        return self._target_forward_torch(toks, full_dense=full_dense, anc=anc, pos_offsets=pos_offsets)

    # ---------------------------------------------------------------------------------------- Fast Drafter
    def _project_taps(self, taps_list):
        """[len(tap_layers) x [T, hidden]] -> [T, d_draft]."""
        dr = self.drafter
        if self.backend == "cuda":
            normed = [rms_rows(norm, t) for norm, t in zip(dr.feat_norms, taps_list)]
            return fused_linear(torch.cat(normed, dim=-1), self.dfw.w_feat, self.dfw.s_feat)
        return dr.project_target_features(taps_list)

    def _draft_step(self, state, tok_ids, pos_slots, *, write_kv=True, topk=1):
        """Graph-safe 1-layer drafter step for T <= 16 tokens (~0.18 ms on H100).

        `state`: [T, d_draft], `tok_ids`: [T] int64, `pos_slots`: [T] int64 local positions.
        Returns (next_state [T, d_draft], topk_ids [T, topk] or None if topk==0).
        """
        dr = self.drafter
        T = state.shape[0]
        tok_emb = self.model.model.embed_tokens(tok_ids)
        pos_mod = pos_slots % self.d_W
        freqs = pos_mod.float()[:, None] * self.d_inv_freq[None, :]
        emb_r = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb_r.cos().to(self.dtype), emb_r.sin().to(self.dtype)

        if self.backend == "cuda":
            dfw = self.dfw
            e = fused_linear(rms_rows(dr.emb_norm, tok_emb), dfw.w_emb, dfw.s_emb)
            s = rms_rows(dr.state_norm, state)
            x_in = fused_linear(torch.cat([s, e], dim=-1), dfw.w_fuse, dfw.s_fuse)
            xn = rms_rows(dr.in_norm, x_in)
            qkv = fused_linear(xn, dfw.w_qkv, dfw.s_qkv)
            q, kk, vv = fused_rope_split(qkv, cos, sin, dr.n_q, dr.n_kv, dr.head_dim)
            # q: [T, n_q, D], kk/vv: [n_kv, T, D]
            if write_kv:
                self.d_kc.index_copy_(1, pos_mod, kk)
                self.d_vc.index_copy_(1, pos_mod, vv)
            # Local sliding-window attention (d_W = 512, L2 resident!)
            g = dr.n_q // dr.n_kv
            q_g = q.transpose(0, 1).view(dr.n_kv, g, T, dr.head_dim)
            vis = self.d_slots_ar[None, :] <= pos_mod[:, None]  # [T, d_W]
            scores = torch.einsum("hgtd,hwd->hgtw", q_g.float(), self.d_kc.float()) * dr.scale
            scores = scores.masked_fill(~vis[None, None], -float("inf"))
            probs = F.softmax(scores, dim=-1).to(self.dtype)
            o = torch.einsum("hgtw,hwd->hgtd", probs, self.d_vc).reshape(dr.n_q, T, dr.head_dim).transpose(0, 1)
            h_mid = fused_linear(o.reshape(T, -1), dfw.w_o, dfw.s_o, res=x_in)
            xm = rms_rows(dr.post_norm, h_mid)
            mid = fused_gate_up_silu(xm, dfw.w_g, dfw.s_g, dfw.w_u, dfw.s_u)
            h_next = fused_linear(mid, dfw.w_d, dfw.s_d, res=h_mid)
            if topk <= 0:
                return h_next, None
            out_h = fused_linear(rms_rows(dr.out_norm, h_next), dfw.w_out, dfw.s_out)
            xn_lm = rms_rows(self.model.model.norm, out_h)
            logits = fused_linear(xn_lm, dfw.w_lm_d, dfw.s_lm_d)
            if topk == 1:
                idx = logits.argmax(-1, keepdim=True)
            else:
                idx = logits.topk(topk, dim=-1).indices
            if dfw.short_ids is not None:
                idx = dfw.short_ids.index_select(0, idx.view(-1)).view(T, topk)
            return h_next, idx
        else:
            h_next, out_h = dr.step_infer(state, tok_emb, self.d_kc, self.d_vc, pos_slots, int(self.d_pos))
            if topk <= 0:
                return h_next, None
            logits = self.model.lm_head(self.model.model.norm(out_h))
            if topk == 1:
                return h_next, logits.argmax(-1, keepdim=True)
            return h_next, logits.topk(topk, dim=-1).indices

    # ---------------------------------------------------------------------------------------- Extend & Steps
    @torch.inference_mode()
    def extend(self, ids, *, full_dense=False):
        """Append follow-up question tokens in row-invariant chunks of TPAD=16, refreshing prompt lookup + drafter."""
        ids = [int(x) for x in ids]
        if not ids:
            return int(self.token)
        if int(self.length) + len(ids) + 32 > self.capacity:
            raise ValueError("Exp32Decoder capacity exceeded in extend()")
        prev_p1 = int(self.recent[1])
        if len(ids) >= 2:
            self.index_prompt(torch.tensor(ids, dtype=torch.long, device=self.dev))
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
        pos = 0
        total = len(ids)
        while pos < total:
            tc = min(TPAD, total - pos)
            chunk = ids_t[pos:pos + tc]
            pred = self._target_forward(chunk, full_dense=full_dense)
            self.out.index_copy_(0, self.step_i + self.ar[:tc], pred)
            self.conf_out.index_copy_(0, self.step_i + self.ar[:tc], self.last_conf[:tc])
            self.token.copy_(pred[-1].view(1, 1))
            self.length.add_(tc)
            self.position.add_(tc)
            self.step_i.add_(tc)
            # Refresh drafter local KV on the last chunk's transitions (keeps local question context warm!)
            if self.drafter is not None:
                if tc >= 2:
                    taps_prev = [tb[:tc - 1] for tb in self.tap_bufs]
                    st_prev = self._project_taps(taps_prev)
                    p_slots = self.d_pos + self.ar[:tc - 1]
                    self._draft_step(st_prev, chunk[1:tc], p_slots, write_kv=True, topk=0)
                    self.d_pos.add_(tc - 1)
                if pos + tc == total:
                    taps_last = [tb[tc - 1:tc] for tb in self.tap_bufs]
                    self.d_root_state.copy_(self._project_taps(taps_last))
            pos += tc
        p2 = ids[-2] if len(ids) >= 2 else prev_p1
        p1 = ids[-1]
        self.recent[0].fill_(p2)
        self.recent[1].fill_(p1)
        self.recent[2].copy_(self.token.view(1)[0])
        return int(self.token)

    def _step_plain(self, full_dense=False):
        nxt = self._target_forward(self.token.view(1), full_dense=full_dense)
        self.out.index_copy_(0, self.step_i, nxt)
        self.conf_out.index_copy_(0, self.step_i, self.last_conf[:1])
        seq = torch.cat([self.recent, nxt], dim=0)
        self.recent.copy_(seq.index_select(0, self.ar3))
        self.token.copy_(nxt.view(1, 1))
        self.length.add_(1)
        self.position.add_(1)
        self.step_i.add_(1)

    def _round_chain(self, gamma, *, full_dense=False):
        """Graph-safe EAGLE chain round of length `gamma` (0 KV compaction, 100% bit-identical to plain)."""
        self.L0.copy_(self.length)
        self.P0.copy_(self.position)
        self.S0.copy_(self.step_i)
        self.root.copy_(self.token.view(1))
        self.recent0.copy_(self.recent)
        self.d_pos0.copy_(self.d_pos)
        self.d_root_state0.copy_(self.d_root_state)

        # Draft `gamma` tokens with 1-layer CompactEagleDrafter
        cur_state = self.d_root_state
        cur_tok = self.root
        draft_list = []
        for k in range(gamma):
            cur_state, top1 = self._draft_step(cur_state, cur_tok, self.d_pos0 + k, write_kv=True, topk=1)
            cur_tok = top1[:, 0]
            draft_list.append(cur_tok)
        drafts = torch.cat(draft_list, dim=0)  # [gamma]

        # Single-pass target verify over [root, drafts]
        t = gamma + 1
        vtoks = torch.cat([self.root, drafts], dim=0)
        pred = self._target_forward(vtoks, full_dense=full_dense)

        # Exact greedy chain acceptance
        a = (drafts == pred[:gamma]).long().cumprod(0).sum().view(1)
        self.out.index_copy_(0, self.S0 + self.ar[:t], pred)
        self.conf_out.index_copy_(0, self.S0 + self.ar[:t], self.last_conf[:t])
        seq = torch.cat([self.recent0, pred], dim=0)
        self.recent.copy_(seq.index_select(0, a + self.ar3))
        self.token.copy_(self.recent[2:3].view(1, 1))

        # Update online n-gram tables
        vseq = torch.cat([self.recent0[:2], vtoks], dim=0)
        self.tr_next.index_copy_(0, vtoks, pred)
        self.bi_next.index_copy_(0, self._h2(vseq[1:1 + t], vseq[2:2 + t]), pred)
        self.tri_next.index_copy_(0, self._h3(vseq[0:t], vseq[1:1 + t], vseq[2:2 + t]), pred)

        # Refresh the drafter from the verified target taps of all t = gamma + 1 rows: its KV slots 1..gamma get
        # (exact state at row j, draft j) and the next root state is row a's (a == gamma when every draft is kept).
        st_v = self._project_taps([tb[:t] for tb in self.tap_bufs])
        self._draft_step(st_v[:gamma], drafts, self.d_pos0 + 1 + self.ar[:gamma], write_kv=True, topk=0)
        self.d_root_state.copy_(st_v.index_select(0, a))
        self.d_pos.copy_(self.d_pos0 + a + 1)

        self.length.copy_(self.L0 + a + 1)
        self.position.copy_(self.P0 + a + 1)
        self.step_i.copy_(self.S0 + a + 1)
        self.acc_log.index_copy_(0, self.rounds, a)
        self.rounds.add_(1)

    def _round_hybrid_tree16(self, *, full_dense=False):
        """Graph-safe 16-node Hybrid Tree round: depth-7 EAGLE chain + EAGLE top-2/3 branches + depth-4 PLD/TR!"""
        self.L0.copy_(self.length)
        self.P0.copy_(self.position)
        self.S0.copy_(self.step_i)
        self.root.copy_(self.token.view(1))
        self.recent0.copy_(self.recent)
        self.d_pos0.copy_(self.d_pos)
        self.d_root_state0.copy_(self.d_root_state)

        # 1) Primary EAGLE chain (7 steps) + free top-2/top-3 alternatives from steps 0, 1, 2
        cur_state = self.d_root_state
        cur_tok = self.root
        s0, top0 = self._draft_step(cur_state, cur_tok, self.d_pos0, write_kv=True, topk=3)
        s1, top1 = self._draft_step(s0, top0[:, 0], self.d_pos0 + 1, write_kv=True, topk=2)
        s2, top2 = self._draft_step(s1, top1[:, 0], self.d_pos0 + 2, write_kv=True, topk=2)
        s3, top3 = self._draft_step(s2, top2[:, 0], self.d_pos0 + 3, write_kv=True, topk=1)
        s4, top4 = self._draft_step(s3, top3[:, 0], self.d_pos0 + 4, write_kv=True, topk=1)
        s5, top5 = self._draft_step(s4, top4[:, 0], self.d_pos0 + 5, write_kv=True, topk=1)
        _,  top6 = self._draft_step(s5, top5[:, 0], self.d_pos0 + 6, write_kv=True, topk=1)

        # 2) Depth-4 GPU Prompt-Lookup / Token-Recycling branch (0.00 ms extra drafter compute!)
        pa, pb, pc = self.recent0[0:1], self.recent0[1:2], self.root
        z = torch.zeros_like(pa)
        pld = []
        for _ in range(4):
            n3 = self.tri_next.index_select(0, self._h3(pa, pb, pc))
            n2 = self.bi_next.index_select(0, self._h2(pb, pc))
            n1 = self.tr_next.index_select(0, pc)
            nxt_p = torch.where(n3 >= 0, n3, torch.where(n2 >= 0, n2, torch.where(n1 >= 0, n1, z)))
            pld.append(nxt_p)
            pa, pb, pc = pb, pc, nxt_p

        # Assemble 16 tree tokens matching HYBRID_TREE_PARENTS
        toks_16 = torch.cat([
            self.root,
            top0[:, 0], top1[:, 0], top2[:, 0], top3[:, 0], top4[:, 0], top5[:, 0], top6[:, 0],
            top0[:, 1], top0[:, 2], top1[:, 1], top2[:, 1],
            pld[0], pld[1], pld[2], pld[3],
        ], dim=0)  # [16]

        # 3) Single-pass tree verify (all 16 nodes in ONE target forward!)
        pred = self._target_forward(toks_16, full_dense=full_dense, anc=self.t_anc, pos_offsets=self.t_depths)

        # 4) Exact GPU-native tree acceptance (no host sync, graph-safe!)
        parent_safe = self.t_parents.clamp(min=0)
        tok_match = (toks_16 == pred.index_select(0, parent_safe))
        ok = (self.ar == 0)
        for _ in range(self.t_max_d):
            ok = ok | (ok.index_select(0, parent_safe) & tok_match)
        score = torch.where(ok, self.t_depths * 32 + (31 - self.ar), torch.full_like(self.t_depths, -1))
        best = score.argmax().view(1)
        a = self.t_depths.index_select(0, best)  # accepted draft count (0..7)
        path = self.t_paths.index_select(0, best)[0]  # [max_d + 1] node indices along accepted path

        # Emit [pred[path[0]], ..., pred[path[a]]]
        emitted_preds = pred.index_select(0, path)  # [max_d + 1]
        self.out.index_copy_(0, self.S0 + self.ar[:self.t_max_d + 1], emitted_preds)
        seq = torch.cat([self.recent0, emitted_preds], dim=0)
        self.recent.copy_(seq.index_select(0, a + self.ar3))
        self.token.copy_(self.recent[2:3].view(1, 1))

        # Compact accepted 1M KV slots [L0 + path[1..a]] -> [L0 + 1..a]
        if self.backend == "cuda":
            for i in range(self.L):
                _compact_kv_kernel[(self.hk,)](
                    self.kc[i], self.kn[i], self.vc[i], self.vn[i], path, self.L0, a,
                    self.kc[i].stride(0), self.kc[i].stride(1), self.kn[i].stride(0),
                    self.vc[i].stride(0), self.vc[i].stride(1), self.vn[i].stride(0),
                    self.hk, self.d // 2, self.t_max_d, num_warps=2)
        else:
            ai = int(a)
            L0i = int(self.L0)
            for s in range(1, ai + 1):
                src_off = int(path[s])
                if src_off != s:
                    for i in range(self.L):
                        self.kc[i][:, L0i + s] = self.kc[i][:, L0i + src_off]
                        self.kn[i][:, L0i + s] = self.kn[i][:, L0i + src_off]
                        self.vc[i][:, L0i + s] = self.vc[i][:, L0i + src_off]
                        self.vn[i][:, L0i + s] = self.vn[i][:, L0i + src_off]

        # Online n-gram updates from accepted path
        acc_toks = toks_16.index_select(0, path)
        vseq = torch.cat([self.recent0[:2], acc_toks], dim=0)
        # Update only up to a+1? Updating all max_d+1 along path is safe; accepted prefix overwrites last
        self.tr_next.index_copy_(0, acc_toks, emitted_preds)
        self.bi_next.index_copy_(0, self._h2(vseq[1:1 + self.t_max_d + 1], vseq[2:2 + self.t_max_d + 1]), emitted_preds)
        self.tri_next.index_copy_(0, self._h3(vseq[:self.t_max_d + 1], vseq[1:1 + self.t_max_d + 1],
                                              vseq[2:2 + self.t_max_d + 1]), emitted_preds)

        # Refresh drafter KV along accepted path + root_state at `best`
        taps_path = [tb.index_select(0, path) for tb in self.tap_bufs]
        st_path = self._project_taps(taps_path)  # [max_d + 1, d_draft]
        self._draft_step(st_path[:self.t_max_d], acc_toks[1:self.t_max_d + 1],
                         self.d_pos0 + 1 + self.ar[:self.t_max_d], write_kv=True, topk=0)
        self.d_root_state.copy_(st_path.index_select(0, a))
        self.d_pos.copy_(self.d_pos0 + a + 1)

        self.length.copy_(self.L0 + a + 1)
        self.position.copy_(self.P0 + a + 1)
        self.step_i.copy_(self.S0 + a + 1)
        self.acc_log.index_copy_(0, self.rounds, a)
        self.rounds.add_(1)

    # ---------------------------------------------------------------------------------------- CUDA Graphs
    def _save(self):
        st = [self.length.clone(), self.position.clone(), self.step_i.clone(), self.token.clone(),
              self.recent.clone(), self.rounds.clone()]
        if self.drafter is not None:
            st.extend([self.d_pos.clone(), self.d_root_state.clone(), self.d_kc.clone(), self.d_vc.clone()])
        return tuple(st)

    def _restore(self, saved):
        targets = [self.length, self.position, self.step_i, self.token, self.recent, self.rounds]
        if self.drafter is not None:
            targets.extend([self.d_pos, self.d_root_state, self.d_kc, self.d_vc])
        for x, y in zip(targets, saved):
            x.copy_(y)

    def _fn(self, mode):
        if mode == "duo_direct":
            return lambda: self._step_plain(full_dense=False)
        if mode == "dense_direct":
            return lambda: self._step_plain(full_dense=True)
        if mode == "duo_tree16":
            return lambda: self._round_hybrid_tree16(full_dense=False)
        if mode == "lossless_tree16":
            return lambda: self._round_hybrid_tree16(full_dense=True)
        if isinstance(mode, tuple) and mode[0] == "duo_chain":
            g = int(mode[1])
            return lambda: self._round_chain(g, full_dense=False)
        if isinstance(mode, tuple) and mode[0] == "lossless_chain":
            g = int(mode[1])
            return lambda: self._round_chain(g, full_dense=True)
        raise ValueError(f"unknown mode: {mode}")

    @torch.inference_mode()
    def capture(self, mode):
        if self.backend != "cuda":
            return
        saved = self._save()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._fn(mode)()
                self._restore(saved)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._fn(mode)()
        self._restore(saved)
        self.graphs[mode] = g

    @torch.inference_mode()
    def run(self, n, mode, graph=True):
        graph = graph and self.backend == "cuda"
        if graph and mode not in self.graphs:
            self.capture(mode)
        for _ in range(n):
            self.graphs[mode].replay() if graph else self._fn(mode)()

    @torch.inference_mode()
    def generate(self, max_tokens, eos=(), mode="duo_tree16", block=None, graph=True):
        eos = set(eos)
        start, r0 = int(self.step_i), int(self.rounds)
        is_spec = mode not in ("duo_direct", "dense_direct")
        if mode == "lossless_hier":
            return self._generate_lossless_hier(max_tokens, eos, graph=graph)
        per = 8 if "tree16" in str(mode) else (int(mode[1]) + 1 if isinstance(mode, tuple) else 1)
        block = block or 1                     # one graph replay per host check: no rounds run past EOS
        slack = max(per, 16)
        room = lambda: self.capacity - int(self.length) - slack
        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        if graph and self.backend == "cuda" and mode not in self.graphs:
            self.capture(mode)
        sync()
        t0 = time.perf_counter()
        toks = []
        while len(toks) < max_tokens:
            if room() < slack:
                raise ValueError("Exp32Decoder capacity exceeded")
            left = max_tokens - len(toks)
            b = max(1, min(block, -(-left // per) if is_spec else left, room() // slack))
            self.run(b, mode, graph)
            toks = self.out[start:int(self.step_i)].tolist()
            if eos.intersection(toks):
                break
        sync()
        secs = time.perf_counter() - t0
        cut = next((j + 1 for j, x in enumerate(toks) if x in eos), min(len(toks), max_tokens))
        if len(toks) > cut:
            self.rewind_to(start + cut, toks[cut - 1])
        acc = self.acc_log[r0:int(self.rounds)].tolist() if is_spec else []
        return toks[:cut], {
            "rounds": len(acc) if is_spec else len(toks),
            "accepted": acc,
            "seconds": secs,
            "emitted": len(toks),
            "tokens_per_verify": sum(a + 1 for a in acc) / len(acc) if acc else 1.0,
        }

    @torch.inference_mode()
    def _generate_lossless_hier(self, max_tokens, eos, *, tier1_mode="duo_tree16", verify_k=15, graph=True):
        """3-Tier Lossless Hierarchical Speculation:
          Tier 0 (CompactEagleDrafter) -> Tier 1 (DuoAttention sparse verify) drafts `verify_k` tokens (~1.3 ms/tok)
          -> Tier 2 (Full 8/8 Dense 16-token verify) accepts all matching tokens + 1 bonus token (100% EXACT!).
        """
        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        if graph and self.backend == "cuda" and tier1_mode not in self.graphs:
            self.capture(tier1_mode)
        start = int(self.step_i)
        full_verifies = 0
        full_acc = []
        sync()
        t0 = time.perf_counter()
        toks = []
        while len(toks) < max_tokens:
            L0 = int(self.length)
            P0 = int(self.position)
            S0 = int(self.step_i)
            root_tok = int(self.token)
            rec0 = self.recent.clone()
            d_pos0 = int(self.d_pos) if self.drafter is not None else 0
            d_st0 = self.d_root_state.clone() if self.drafter is not None else None

            # Tier 0+1: generate at least `verify_k` DuoAttention draft tokens
            need = min(verify_k, max_tokens - len(toks))
            while int(self.step_i) - S0 < need:
                self.run(1, tier1_mode, graph=graph)
            drafts = self.out[S0:S0 + need].clone()

            # Rewind state and run ONE full 8/8 dense verify over [root, drafts]
            self.length.fill_(L0)
            self.position.fill_(P0)
            self.step_i.fill_(S0)
            vtoks = torch.cat([torch.tensor([root_tok], dtype=torch.long, device=self.dev), drafts], dim=0)
            pred = self._target_forward(vtoks, full_dense=True)
            a = int((drafts == pred[:need]).long().cumprod(0).sum())
            n_emit = a + 1
            self.out[S0:S0 + n_emit] = pred[:n_emit]
            self.length.fill_(L0 + n_emit)
            self.position.fill_(P0 + n_emit)
            self.step_i.fill_(S0 + n_emit)
            self.token.fill_(int(pred[a]))
            seq = torch.cat([rec0, pred[:n_emit]], dim=0)
            self.recent.copy_(seq[-3:])
            if self.drafter is not None:
                taps_a = [tb[a:a + 1] for tb in self.tap_bufs]
                self.d_root_state.copy_(self._project_taps(taps_a))
                self.d_pos.fill_(d_pos0 + n_emit)
            full_verifies += 1
            full_acc.append(a)

            toks = self.out[start:int(self.step_i)].tolist()
            if eos.intersection(toks):
                break
        sync()
        secs = time.perf_counter() - t0
        cut = next((j + 1 for j, x in enumerate(toks) if x in eos), min(len(toks), max_tokens))
        if len(toks) > cut:
            self.rewind_to(start + cut, toks[cut - 1])
        return toks[:cut], {
            "rounds": full_verifies,
            "accepted": full_acc,
            "seconds": secs,
            "emitted": len(toks),
            "tokens_per_verify": sum(a + 1 for a in full_acc) / max(len(full_acc), 1),
        }

    @torch.inference_mode()
    def time_parts(self, iters=15):
        """Time individual CUDA-graph steps (duo_direct, dense_direct, duo_tree16, lossless_tree16, draft_1step)."""
        saved = self._save()
        out = {}
        modes = ["duo_direct", "dense_direct"]
        if self.drafter is not None:
            modes += [("duo_chain", 3), ("lossless_chain", 3), ("duo_chain", 5), "duo_tree16", "lossless_tree16"]
        for m in modes:
            self.capture(m)
            g = self.graphs[m]
            g.replay()
            self._restore(saved)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            out[str(m)] = round(e0.elapsed_time(e1) / iters, 3)
            self._restore(saved)
        return out
