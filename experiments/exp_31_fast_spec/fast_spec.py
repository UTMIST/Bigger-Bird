"""Exp 31: FastSpecDecoder — Lossless single-pass multi-row (T <= 16) self-speculative decoder with
Verify-Harvested Working-Set KV drafting, fused row-invariant FP8 kernels, optional sublayer-skipped drafting,
and optional Prototype B (Retrieval-Head Selective Sparse KV).

Key innovations over exp 25 (TurboSelfSpec):
1. Single-pass multi-row verify (`multi_row_verify`, RB=64): reads the 35.4 GB 1M 4-bit KV cache ONCE for up to
   T = 16 tokens (gamma <= 15), eliminating the T = 5 doubling cliff (26.2 -> 45.1 ms).
2. Verify-Harvested Working-Set KV: the verify kernel records exact per-128-token-block max logits for free
   (~0.1% overhead). After commit, ONE batched top-k over [L, Hkv, Nblk] populates a small L2-resident working set
   (e.g., 1024-2048 exact tokens per head). Draft attention becomes ONE tiny kernel (`ws_attend`, ~15-25 us/layer)
   instead of exp 24's 10-kernel landmark scan (~150-200 us/layer) — eliminating the 2.15 GB landmark buffers,
   eliminating 32-token mean dilution, and cutting draft attention ~10x.
3. Fused row-invariant FP8 kernels (`fused_rows.py`): concatenated QKV, fused RoPE + quant-write, fused
   gate_up_silu, fused linear+residual, all padded to TP=16 -> bit-identical for T = 1..16 and ~2x faster
   non-attention (~3.3 ms vs ~7.0 ms).
4. Optional training-free sublayer skipping during draft (`skip_mlp` / `skip_layer`) + FP8 draft `lm_head`:
   slashes draft weight bytes by 40-55% with ZERO extra VRAM while verify stays 100% bit-identical to plain!
5. Optional Prototype B (`head_dense` [L, Hkv] mask): retrieval-head selective sparse verify where only the
   calibrated top-P% retrieval KV heads scan the full 1M cache and the rest run sink + window (+ WS).
"""
import math
import time

import torch

from bigger_bird.attention.turbo_kv import TurboKVCache
from experiments.exp_31_fast_spec.verify_kernel import (
    HARVEST_BLK,
    TPAD,
    combine_residual_tail,
    compute_residual_tail,
    harvest_topk_blocks,
    head_selective_attend,
    multi_row_verify,
    split_head_ids,
    ws_attend,
    ws_attend_fused,
    ws_tail_refresh_fused,
    ws_attend_ref,
)

try:
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    from experiments.exp_31_fast_spec.fused_rows import (
        FusedLayerWeights,
        fused_gate_up_silu,
        fused_linear,
        fused_quant_write,
        fused_rope_split,
    )
    from experiments.exp_31_fast_spec.w4_rows import w4_gate_up_silu, w4_linear
    from experiments.exp_31_fast_spec.autotune_pin import enable as _pin_autotune
    _pin_autotune()                      # autotune choices identical across processes (BK itself is pinned in fused_rows)
    _HAS_CUDA_KERNELS = True
except ModuleNotFoundError as e:
    if e.name != "triton":
        raise
    rms_rows = FusedLayerWeights = fused_gate_up_silu = fused_linear = fused_quant_write = fused_rope_split = None
    w4_linear = w4_gate_up_silu = None
    _HAS_CUDA_KERNELS = False


# exp 31 default lossless config. Drafting: exp 33's trained drafter at EVERY length (David, 2026-12-19), with the
# gated suffix lookup (David, 2026-12-20): drafter_glue.prefill_with_drafter(..., suffix_lookup=True) +
# generate(**drafter_glue.default_arm(n_ctx)); default_arm(n_ctx, lsfx=False) is the drafter-only (tree + lookup 3)
# opt-out. Self-drafting is the other opt-out:
# no drafter attached, generate(**DEFAULT_ARM) (tree verify g12 / 4 hierarchical draft forwards of 4 / 3 siblings)
# over the self-draft view default_view(n_ctx): evicted draft view (8192 prompt tokens by eviction score + every
# generated token), no residual tail. Both use the wg_read_v2 (exact) read kernel; default_view also goes to
# from_prefill on the drafter path (the view is then unused by ext rounds). The constructor's own defaults stay
# "ws" + tail: exp 32 / exp 33 code builds decoders with them.
DEFAULT_VIEW = dict(draft_view="evict", ev_keep=8192, residual_tail=False, ev_gen=True, ev_dyn=0)
DEFAULT_ARM = dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3)                 # the self-draft arm (opt-out)
# wg_read_v2's default (exact, WG_V2_FAST=0) build is bit-identical to wg_read (output and LSE), so it needs no new
# facts gate and is the default (1M: ~658 vs 748 us/layer at T = 1). WG_V2_FAST=1 changes the arithmetic (~2e-6):
# it needs its own 1M facts gate (combined with linears="splitk" in experiments/exp_31_fast_spec/scripts/exp31_facts_combo.sbatch).
DEFAULT_READ_KERNEL = "wg2"
# Up to 512K context, the default view also gets 16 verify-harvested blocks, refreshed every round. Job 11706808,
# held-out half: -14..-24% ms/token at 128K, -2..-10% at 512K, +0..+4% at 1M. The 512K cutoff was picked AFTER
# seeing those held-out prompts (post hoc), so re-check it on fresh docs in the next held-out bench
# (bench_honest --extra-views ev8k_gen ev8k_gen_dyn16). Output is lossless either way.
REFRESH_VIEW = dict(DEFAULT_VIEW, ev_dyn=16, ev_refresh=1)
REFRESH_MAX_CTX = 524288


def default_view(n_ctx):
    """The default draft view (configure_view / from_prefill kwargs) for a prompt of n_ctx tokens."""
    return dict(REFRESH_VIEW if n_ctx <= REFRESH_MAX_CTX else DEFAULT_VIEW)


def tree_paths(parents, paths_len=None):
    """Graph-safe wg_read.paths_from_parents. parents: long [T] on any device (-1 for node 0, the root; else a node
    index < own index), T static <= 16. Returns (PATHS int32 [PATHS_LEN], identical to paths_from_parents(parents),
    depth long [T], anc bool [T, T] with anc[i, j] = j is i or an ancestor of i). T-step gathers, no host sync."""
    if paths_len is None:
        from experiments.exp_31_fast_spec.wg_read import PATHS_LEN as paths_len
    t = parents.shape[0]
    dev = parents.device
    ar = torch.arange(t, device=dev)
    root = parents < 0
    par = parents.clamp(min=0)
    depth = torch.zeros(t, dtype=torch.long, device=dev)
    for _ in range(t):
        depth = torch.where(root, 0, depth.index_select(0, par) + 1)
    anc = ar[:, None] == ar[None, :]
    cur, alive = ar.clone(), torch.ones(t, dtype=torch.bool, device=dev)
    for _ in range(t - 1):
        alive = alive & ~root.index_select(0, cur)
        cur = torch.where(alive, par.index_select(0, cur), cur)
        anc = anc | ((ar[None, :] == cur[:, None]) & alive[:, None])
    leaf = ~((parents[None, :] == ar[:, None]) & ~root[None, :]).any(1)
    rank = torch.cumsum(leaf.long(), 0) - 1                             # path index of each leaf
    m = anc & leaf[:, None]                                             # [leaf i, node j on its path]
    big = torch.full_like(rank, 1 << 20)
    own = torch.where(m, rank[:, None], big[:, None]).amin(0)
    pi = torch.zeros(paths_len + 1, dtype=torch.int32, device=dev)       # last entry: dump slot for masked writes
    dump = paths_len
    idx = torch.where(m, 49 + 16 * rank[:, None] + depth[None, :], dump).reshape(-1)
    pi.scatter_(0, idx, ar[None, :].expand(t, t).reshape(-1).to(torch.int32))
    pi.scatter_(0, torch.where(leaf, 33 + rank, dump), (depth + 1).to(torch.int32))
    pi[0] = leaf.sum().to(torch.int32)
    pi[1:1 + t] = own.to(torch.int32)
    pi[17:17 + t] = depth.to(torch.int32)
    return pi[:paths_len], depth, anc


class FastSpecDecoder:
    """CUDA-graph-capturable FastSpec decoder (Prototype A lossless + Prototype B optional head-sparse)."""

    HASH_SZ = 1 << 18  # 262K entries (2 MB per table) for GPU-native 1M prompt-lookup + Token Recycling

    @staticmethod
    def _h2(a, b):
        return ((a * 1000003) ^ (b * 1009)) & (FastSpecDecoder.HASH_SZ - 1)

    @staticmethod
    def _h3(a, b, c):
        return ((a * 1000003) ^ (b * 9176) ^ (c * 1009)) & (FastSpecDecoder.HASH_SZ - 1)

    def __init__(self, model, capacity, quant, *, buffers=None, gammas=(4, 8, 12), k_ws=24,
                 sink=128, window=256, ema_decay=0.85, rb=64, skip_mlp=(), skip_layer=(),
                 fp8_draft_head=True, residual_tail=True, head_dense=None, read_kernel="triton",
                 tile_mode="auto", backend="auto", draft_int4=None, fused_draft_glue=True, draft_view="ws",
                 ev_keep=0, ev_blk=32, ev_gen=True, ev_dyn=0, ev_refresh=1, linears="exp31", suffix_lookup=False,
                 sfx_bits=22):
        """draft_int4: None (FP8 draft linears), "all" (INT4 RTN g128 copies of every draft linear + lm_head) or
        "mlp" (INT4 gate/up/down + lm_head, q/k/v/o stay FP8). fused_draft_glue: draft attention via
        ws_attend_fused (2 fused glue kernels). Both touch only the draft; verify / plain stay FP8 + exact.
        draft_view: "ws" (sink + window + k_ws verify-harvested 128-token blocks) or "evict" (sink + window + the
        ev_keep prompt tokens, in ev_blk-token blocks, that Bigger Bird's eviction score keeps: softmax attention of
        the last prompt queries, max over queries and the GQA group; scored once at prefill by index_evict). Either
        view takes the 1-vector residual tail (refreshed from every verify) when residual_tail. "evict" turns off
        the verify-side block harvest (k_ws = 0) unless ev_dyn > 0.
        ev_gen (evict): the view also holds every generated token (blocks from the prompt's end on), so a long answer
        keeps seeing its own earlier text after it leaves the window. ev_dyn (evict): plus up to ev_dyn verify-harvested
        128-token blocks per head (EMA top-k, the "ws" selection, minus blocks already in the view), harvested every
        ev_refresh-th round only (the other rounds run a harvest-free verify graph).
        linears: "exp31" (fused_rows) or "splitk" (exp 32's row-invariant split-K FP8 GEMM) for every FP8 linear of
        draft AND verify (a different K summation order: the target's numerics change, still row-invariant).
        suffix_lookup: keep a suffix_lookup.SuffixIndex of the context (prompt, extend() turns, committed ext rows)
        for the hit-gated drafter round (generate(ext=(k, D, 15, 0), lsfx=(g_long, n_long, g_short, n_short)));
        ~(9 * 2^sfx_bits + capacity) * 4 bytes. Draft side only."""
        cfg = model.config
        self.model = model
        self.layers = model.model.layers
        self.L = len(self.layers)
        self.quant = quant
        self.hk, self.h = cfg.num_key_value_heads, cfg.num_attention_heads
        attn0 = self.layers[0].self_attn
        self.d = getattr(getattr(attn0, "_rd_base", attn0), "head_dim", None) or cfg.hidden_size // self.h
        self.dev = dev = model.lm_head.weight.device
        self.capacity = capacity
        self.gen_capacity = capacity     # slots the decode may use (from_prefill: the tight budget, < capacity)
        self.k_ws = int(k_ws)
        self.sink = int(sink)
        self.window = int(window)
        self.ema_decay = float(ema_decay)
        self.rb = int(rb)
        self.residual_tail = bool(residual_tail)
        if draft_view not in ("ws", "evict"):
            raise ValueError("draft_view must be 'ws' or 'evict'")
        self.draft_view = draft_view
        self.ev_blk = int(ev_blk)
        self._k_ws0 = self.k_ws
        self.ev_gen, self.ev_dyn, self.ev_refresh = bool(ev_gen), int(ev_dyn), max(1, int(ev_refresh))
        if HARVEST_BLK % self.ev_blk:
            raise ValueError("ev_blk must divide the harvest block")
        if draft_view == "evict":
            if ev_keep <= 0 or ev_keep % self.ev_blk:
                raise ValueError("draft_view='evict' needs ev_keep > 0, a multiple of ev_blk")
            self.k_ws = self.ev_dyn
        self.ev_nb = int(ev_keep) // self.ev_blk if draft_view == "evict" else 0
        self.ev_ns = self.ev_ngen = self.ev_g0 = 0       # static / generated-token entries of ev_blocks, first gen block
        self._ev_sorted = None
        self.ev_splits = self._ev_split_count(self.ev_nb)
        self._noh = False                                # capturing a harvest-free round variant
        if linears not in ("exp31", "splitk"):
            raise ValueError("linears must be 'exp31' or 'splitk'")
        self.linears = linears
        if linears == "splitk":
            from experiments.exp_32_trained_sparse.fp8_gemv import SplitKCounters, fp8_gate_up_silu, fp8_linear
            self._sk_lin, self._sk_gu = fp8_linear, fp8_gate_up_silu
            # this decoder's own tile semaphores: its graphs never share counters with another decoder's
            self._sk_cnt = SplitKCounters(dev)
        self._rt = None                                                  # attached external drafter (attach_drafter)
        self._rt_taps = ()
        self._rt0 = None                                                 # drafter snapshot (snapshot_drafter)
        self._ext_bufs = {}                                              # ext_round buffers per tree size
        self._ext_last = {}                                              # last ext round's drafter rows per size
        self.ext_fused = dev.type == "cuda"                              # fused Triton round bookkeeping
        self.sfx = None                                                  # suffix-match index (suffix_lookup=True)
        if suffix_lookup:
            from experiments.exp_31_fast_spec.suffix_lookup import SuffixIndex
            self.sfx = SuffixIndex(capacity + TPAD + 32, dev, bits=sfx_bits)
        self._lsfx_bufs = None
        self.ev_index_s = 0.0
        self._ev_q = None                                                # (q rows per layer, n, position offset)
        self.skip_mlp = set(int(x) for x in skip_mlp)
        self.skip_layer = set(int(x) for x in skip_layer)
        self.head_dense = head_dense.to(device=dev, dtype=torch.int32).contiguous() if head_dense is not None else None
        self.head_splits = [split_head_ids(self.head_dense[i]) for i in range(self.L)] if self.head_dense is not None else None
        self.gammas = sorted({int(g) for g in ((gammas,) if isinstance(gammas, int) else gammas)} - {0})
        self.gmax = max(self.gammas, default=0)
        if self.gmax + 1 > TPAD:
            raise ValueError(f"max(gamma) + 1 must be <= {TPAD}")

        if backend == "auto":
            backend = "triton" if dev.type == "cuda" and _HAS_CUDA_KERNELS else "torch"
        self.backend = backend
        if read_kernel not in ("triton", "cuda", "wg", "wg2"):
            raise ValueError("read_kernel must be 'triton', 'cuda', 'wg' or 'wg2'")
        self.read_kernel = read_kernel
        self.wg_family = read_kernel in ("wg", "wg2")                  # flat T <= 16 read with the PATHS tree layout
        self.tile_mode = tile_mode
        if read_kernel == "cuda" and backend == "triton":
            from experiments.exp_25_self_spec.fast_read import fast_causal_decode
            self._fast_read = fast_causal_decode
        elif read_kernel == "wg" and backend == "triton":
            # sm_90a wgmma single-pass read: one cache pass for T <= 16, used by plain AND verify (row-invariant)
            from experiments.exp_31_fast_spec.wg_read import wg_causal_decode
            self._fast_read = wg_causal_decode
        elif read_kernel == "wg2" and backend == "triton":
            # Neon's wg_read_v2 (drop-in: wg_causal_decode with wg_read's signature, PATHS layout and row invariance).
            # It changes the target's arithmetic vs "wg": plain and verify must both use it, and accuracy needs a gate.
            from experiments.exp_31_fast_spec import wg_read, wg_read_v2
            if getattr(wg_read_v2, "PATHS_LEN", wg_read.PATHS_LEN) != wg_read.PATHS_LEN:
                raise ValueError("wg_read_v2 must keep wg_read's PATHS layout")
            self._fast_read = wg_read_v2.wg_causal_decode
        else:
            self._fast_read = None

        # Adopt or allocate 4-bit TurboKV cache buffers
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

        # RoPE inv_freq for exact bit-invariant elementwise cos/sin
        rot_emb = model.model.rotary_emb
        self.inv_freq = rot_emb.inv_freq.float().contiguous().to(dev)
        self.rot_scale = float(getattr(rot_emb, "attention_scaling", 1.0))

        # Pack fused weights on CUDA
        if self.backend == "triton":
            self.fw = [FusedLayerWeights(layer) for layer in self.layers]
            lm_w = model.lm_head.weight.detach()
            if hasattr(model.lm_head, "weight_fp8"):
                self.w_lm = model.lm_head.weight_fp8.view(torch.uint8).contiguous()
                self.s_lm = model.lm_head.weight_scale.float().contiguous()
            else:
                self.w_lm = lm_w.contiguous()
                self.s_lm = None
            # Optional FP8 copy of lm_head for DRAFT only (saves 525 MB HBM read/draft; verify stays exact!)
            if fp8_draft_head and self.s_lm is None:
                from bigger_bird.runtime.fp8 import quantize_rows
                q_lm, s_lm = quantize_rows(lm_w)
                self.w_lm_draft = q_lm.view(torch.uint8).contiguous()
                self.s_lm_draft = s_lm.view(-1).float().contiguous()
            else:
                self.w_lm_draft, self.s_lm_draft = self.w_lm, self.s_lm
        else:
            self.fw = None
        if draft_int4 not in (None, "all", "mlp"):
            raise ValueError("draft_int4 must be None, 'all' or 'mlp'")
        self.draft_int4 = draft_int4 if self.backend == "triton" else None
        self.fused_draft_glue = bool(fused_draft_glue) and self.backend == "triton"
        self.dw = None
        if self.draft_int4:
            from experiments.exp_31_fast_spec.w4_rows import W4DraftLayer, quantize_fp8
            self.dw = [W4DraftLayer(fw, mlp_only=self.draft_int4 == "mlp") for fw in self.fw]
            self.w4_lm = quantize_fp8(self.w_lm, self.s_lm, mat=True)

        # Working-set + 1-vector residual tail buffers (NO 2.15 GB landmark summaries!)
        self.nblk = (capacity + HARVEST_BLK - 1) // HARVEST_BLK
        self.ws_blocks = torch.full((self.L, hk, max(self._k_ws0, self.ev_dyn, 1)), -1, dtype=torch.int32, device=dev)
        self.ev_blocks = torch.full((self.L, hk, max(self.ev_nb, 1)), -1, dtype=torch.int32, device=dev)
        self.vrows = TPAD if self.wg_family else self.gmax + 1      # verify rows (trees need up to TPAD)
        self.blk_max = torch.full((self.L, self.vrows, hk, self.nblk), -1.0e20, dtype=torch.float32, device=dev)
        self.ema_scores = torch.full((self.L, hk, self.nblk), -1.0e20, dtype=torch.float32, device=dev)
        # Verify-harvested 1-vector residual tail per head (~131 KB total across all 32 layers!)
        self.q_ver = torch.zeros((self.L, self.vrows, self.h, d), dtype=torch.bfloat16, device=dev)
        self.o_ver = torch.zeros((self.L, self.vrows, self.h, d), dtype=torch.bfloat16, device=dev)
        self.lse_ver = torch.full((self.L, self.vrows, self.h), -1.0e20, dtype=torch.float32, device=dev)
        self.lse_tail = torch.full((self.L, self.h), -1.0e20, dtype=torch.float32, device=dev)
        self.v_tail = torch.zeros((self.L, self.h, d), dtype=torch.float32, device=dev)

        # Graph-safe state counters
        z = lambda *s: torch.zeros(*s, dtype=torch.long, device=dev)
        self.length, self.position, self.step_i, self.token = z(1), z(1), z(1), z(1, 1)
        self.out = z(capacity + self.gmax + 32)
        self.out2 = z(capacity + self.gmax + 32)                          # draft 2nd-best token per position
        self.marg = torch.zeros(capacity + self.gmax + 32, dtype=torch.float32, device=dev)   # top1 - top2 logit
        self.root, self.L0, self.P0, self.S0 = z(1), z(1), z(1), z(1)
        self.recent, self.recent0 = z(3), z(3)
        self.ar3 = torch.tensor([1, 2, 3], dtype=torch.long, device=dev)
        self.rounds, self.acc_log = z(1), z(capacity + 2)
        self.ar = torch.arange(TPAD, device=dev)
        self.graphs = {}
        self._tree_tpl = {}
        self._kv_ptrs = None
        self.sib_hits = torch.zeros(1, dtype=torch.long, device=dev)
        # GPU-native 1M prompt-lookup + Token Recycling tables (trigram / bigram / unigram)
        vocab = cfg.vocab_size
        # one extra "dump" slot each (index vocab / HASH_SZ, never read): updates from rows with no real draft go there
        self.vocab = vocab
        self.tr_next = torch.full((vocab + 1,), -1, dtype=torch.long, device=dev)
        self.bi_next = torch.full((self.HASH_SZ + 1,), -1, dtype=torch.long, device=dev)
        self.tri_next = torch.full((self.HASH_SZ + 1,), -1, dtype=torch.long, device=dev)
        self._lookup0 = None    # table snapshot at the last index_prompt() (rewind_to(..., reset_lookup=True))

    @staticmethod
    def round_slack_max(gmax):
        """Cache slots one round may write past length: verify <= TPAD rows, a hier draft up to n_dfwd * hier_k
        (n_dfwd <= gamma, hier_k <= 4), plus one."""
        return max(2 * TPAD, 4 * gmax + 2) + 16

    CAP_PAD = 8192
    SLACK_GMAX = 16
    FAST_HOST_CHECK = True               # generate(): one pinned async read + one wait per host check

    @classmethod
    def capacity_for(cls, n, max_new):
        """KV slots allocated for an n-token prompt: n + CAP_PAD * ceil((max_new + slack) / CAP_PAD), the slack sized
        for any gamma <= SLACK_GMAX. The wg / wg2 read kernels plan their splits from the allocated capacity
        (kc.shape[1]), so it must not depend on the draft config or on max_new: before this, cap = n + max_new +
        round_slack_max(gmax) put long gate idx 14 (n = 979,504) on split_len 14,848 for plain / drafter decoders and
        14,976 for self-draft g12 (another reduction order: 151 vs 172 tokens). Now one plan per prompt length for
        every max_new + slack <= CAP_PAD (all bench and gate runs)."""
        need = int(max_new) + cls.round_slack_max(cls.SLACK_GMAX)
        return n + cls.CAP_PAD * max(1, -(-need // cls.CAP_PAD))

    @classmethod
    @torch.inference_mode()
    def from_prefill(cls, model, input_ids, max_new, *, gammas=(4, 8, 12), bits=4, stage_above=262144,
                     position_offset=0, ev_obs=64, capture_evict_q=False, prefill_cache=None, **kw):
        """prefill_cache: a prefill_cache.PrefillCache. On a key hit the prefill forward is replaced by a reload of
        its outputs (KV codes / norms, first token, last logits, the index_evict queries); on a miss the forward runs
        and its outputs are saved. prefill_cache.last: hit, load_s / compute_s, save_s, key. The returned seconds are
        the reload time on a hit (the forward's time on a miss)."""
        n = input_ids.shape[1]
        gmax = max((gammas,) if isinstance(gammas, int) else tuple(gammas) or (0,))
        if gmax > cls.SLACK_GMAX:
            raise ValueError(f"gamma {gmax} > SLACK_GMAX {cls.SLACK_GMAX}: capacity_for's slack would not cover it")
        cap = cls.capacity_for(n, max_new)
        sync = torch.cuda.synchronize if input_ids.is_cuda else (lambda: None)
        pc, ent = prefill_cache, None
        if pc is not None:
            pkey = pc.key(model, input_ids, bits=bits, position_offset=position_offset, ev_obs=ev_obs)
            pc.last = {"key": pkey, "hit": False}
            cache = TurboKVCache(model, cap, bits, stage_on_cpu=False)
            sync()
            t0 = time.perf_counter()
            ent = pc.load(pkey, cache.layers)
            sync()
            if ent is not None:
                prefill_s = time.perf_counter() - t0
                pc.last.update(hit=True, load_s=prefill_s)
                _, first, _, qcap = ent
                if not (kw.get("draft_view") == "evict" or capture_evict_q):
                    qcap = {}
            else:
                del cache
        if ent is None:
            cache = TurboKVCache(model, cap, bits, stage_on_cpu=n > stage_above)
            prefill_s, first, qcap, logits = cls._prefill_forward(
                model, input_ids, cache, position_offset, ev_obs,
                kw.get("draft_view") == "evict" or capture_evict_q or pc is not None, sync)
            if pc is not None:
                pc.last["compute_s"] = prefill_s
                t0 = time.perf_counter()
                pc.save(pkey, cache.layers, n, first, logits, qcap)
                pc.last["save_s"] = time.perf_counter() - t0
                if not (kw.get("draft_view") == "evict" or capture_evict_q):
                    qcap = {}
        bufs = ([x.kc for x in cache.layers], [x.kn for x in cache.layers],
                [x.vc for x in cache.layers], [x.vn for x in cache.layers])
        dec = cls(model, cap, cache.layers[0].q, buffers=bufs, gammas=gammas, **kw)
        dec.gen_capacity = n + max_new + cls.round_slack_max(gmax)      # the evicted view's generated-token blocks
        dec.index_prompt(input_ids)
        if dec.sfx is not None:
            dec.sfx.append(input_ids.view(-1), 0)
        if qcap:
            dec._ev_q = ([qcap[i] for i in range(dec.L)], n, position_offset)
            if dec.draft_view == "evict":
                sync()
                t1 = time.perf_counter()
                dec.index_evict(*dec._ev_q)
                sync()
                dec.ev_index_s = time.perf_counter() - t1
        p2 = int(input_ids[0, -2]) if n >= 2 else 0
        p1 = int(input_ids[0, -1]) if n >= 1 else 0
        dec.start(n, position_offset + n, first, prev2=p2, prev1=p1)
        return dec, prefill_s

    @staticmethod
    def _prefill_forward(model, input_ids, cache, position_offset, ev_obs, want_q, sync):
        """The prompt forward into `cache`. Returns (seconds, first token, {layer: last ev_obs q_proj rows} if
        want_q else {}, the last position's logits)."""
        n = input_ids.shape[1]
        pos = torch.arange(position_offset, position_offset + n, device=input_ids.device)[None]
        qcap, hooks = {}, []
        if want_q:                                                      # last ev_obs prompt queries (pre-RoPE)
            for i, layer in enumerate(model.model.layers):
                def keep(mod, args, out, i=i):
                    rows = out.reshape(-1, out.shape[-1])
                    prev = qcap.get(i)
                    rows = rows if prev is None or rows.shape[0] >= ev_obs else torch.cat([prev, rows])
                    qcap[i] = rows[-ev_obs:].detach().clone()
                attn = layer.self_attn
                hooks.append(getattr(attn, "_rd_base", attn).q_proj.register_forward_hook(keep))
        sync()
        t0 = time.perf_counter()
        try:
            out = model(input_ids=input_ids, position_ids=pos, past_key_values=cache, use_cache=True,
                        logits_to_keep=1)
        finally:
            for hk_ in hooks:
                hk_.remove()
        sync()
        prefill_s = time.perf_counter() - t0
        logits = out.logits[0, -1].detach().clone()
        first = int(logits.argmax())
        del out
        cache.after_prefill()
        return prefill_s, first, qcap, logits

    @staticmethod
    def _lww_copy(table, keys, vals):
        """table[keys] = vals, the LAST write winning for duplicate keys. index_copy_ with duplicate indices leaves
        the winner unspecified on CUDA, and prompts repeat tokens / n-grams: the tables (and so self-draft / lookup
        acceptance) differed between processes (stackS4 11871723: tr_next differed between two prefills of one
        prompt in one process). A stable sort keeps the last occurrence of every key."""
        ks, order = torch.sort(keys, stable=True)
        last = torch.ones_like(ks, dtype=torch.bool)
        last[:-1] = ks[1:] != ks[:-1]
        sel = order[last]
        table.index_copy_(0, keys.index_select(0, sel), vals.index_select(0, sel))

    @staticmethod
    def _last_only(keys, ok):
        """ok & no later ok row with the same key (graph-safe, small n: a round's rows). Rows dropped here go to the
        tables' dump slot, so each real key is written once, by its last row: deterministic last-write-wins."""
        i = torch.arange(keys.shape[0], device=keys.device)
        later = (keys[None, :] == keys[:, None]) & (i[None, :] > i[:, None]) & ok[None, :]
        return ok & ~later.any(1)

    @torch.inference_mode()
    def index_prompt(self, input_ids):
        """Populate GPU-native trigram/bigram/unigram lookup tables from prompt tokens (~1 ms for 1M tokens)."""
        ids1 = input_ids.view(-1).to(device=self.dev, dtype=torch.long)
        if ids1.numel() >= 2:
            self._lww_copy(self.tr_next, ids1[:-1], ids1[1:])
        if ids1.numel() >= 3:
            self._lww_copy(self.bi_next, self._h2(ids1[:-2], ids1[1:-1]), ids1[2:])
        if ids1.numel() >= 4:
            self._lww_copy(self.tri_next, self._h3(ids1[:-3], ids1[1:-2], ids1[2:-1]), ids1[3:])
        self._lookup0 = tuple(t.clone() for t in (self.tr_next, self.bi_next, self.tri_next))

    @torch.inference_mode()
    def index_evict(self, qs, n, position_offset=0, key_chunk=131072, keep_scores=False):
        """Bigger Bird eviction scores for the draft view, once per prompt: per layer and KV head, every prompt key's
        importance is its exact softmax weight from the last r prompt queries (qs[i]: [r, H * D] pre-RoPE q_proj
        rows, causal), max over those queries and the head's query group (exp 21 `evict_obs_max`). Block score =
        max over its ev_blk keys; the top ev_keep / ev_blk blocks after the sink go to ev_blocks (sorted)."""
        d, g, hk = self.d, self.h // self.hk, self.hk
        bs, nsb = self.ev_blk, -(-self.sink // self.ev_blk)
        nblk = -(-n // bs)
        nfull = n // bs                                  # whole prompt blocks; a partial last block goes to "gen"
        kk = min(self.ev_nb, max(nfull - nsb, 1))
        g0 = nfull
        ngen = (-(-min(self.gen_capacity, self.capacity) // bs) - g0) if self.ev_gen else 0
        tot = kk + ngen + (HARVEST_BLK // bs) * self.ev_dyn
        self.ev_blocks = torch.full((self.L, hk, max(tot, 1)), -1, dtype=torch.int32, device=self.dev)
        self.ev_ns, self.ev_ngen, self.ev_g0 = kk, ngen, g0
        self.ev_splits = self._ev_split_count(tot)
        if ngen:
            self.ev_blocks[:, :, kk:kk + ngen] = torch.arange(g0, g0 + ngen, dtype=torch.int32, device=self.dev)
        self.ev_scores = [[None] * hk for _ in range(self.L)] if keep_scores else None
        for i in range(self.L):
            q = qs[i].to(self.dev).view(-1, self.h, d)
            r = q.shape[0]
            qpos = torch.arange(position_offset + n - r, position_offset + n, device=self.dev)
            cos, sin = self._cos_sin(qpos, torch.float32)
            q = q.float()
            q = q * cos[:, None] + torch.cat([-q[..., d // 2:], q[..., :d // 2]], -1) * sin[:, None]
            kpos_q = (qpos - position_offset).repeat(g)                  # [g * r] key index each query may see
            for h in range(hk):
                qa = q[:, h * g:(h + 1) * g].transpose(0, 1).reshape(g * r, d) * self.scaling[i]
                logits = []
                for c0 in range(0, n, key_chunk):
                    c1 = min(c0 + key_chunk, n)
                    k = self.quant.decode(self.kc[i][h, c0:c1], self.kn[i][h, c0:c1], torch.float32)
                    s = qa @ k.T
                    kp = torch.arange(c0, c1, device=self.dev)
                    logits.append(s.masked_fill_(kp[None, :] > kpos_q[:, None], -float("inf")))
                lse = torch.logsumexp(torch.cat([x.logsumexp(-1, keepdim=True) for x in logits], -1), -1)
                score = torch.cat([(x - lse[:, None]).exp_().amax(0) for x in logits])        # [n]
                del logits
                pad = nblk * bs - n
                bsc = torch.nn.functional.pad(score, (0, pad), value=0.0).view(nblk, bs).amax(1)
                bsc[:nsb] = -1.0
                if keep_scores:
                    self.ev_scores[i][h] = bsc.clone()
                idx = bsc[:max(nfull, 1)].topk(kk).indices.sort().values.to(torch.int32)
                self.ev_blocks[i, h, :kk] = idx
        self._ev_sorted = self.ev_blocks[:, :, :kk].reshape(self.L * hk, kk).long().contiguous()

    @torch.inference_mode()
    def configure_view(self, draft_view, ev_keep=0, residual_tail=None, ev_gen=None, ev_dyn=None, ev_refresh=None):
        """Switch the draft's attention view in place (benchmarks: one prefill, several views). Needs the prompt
        queries kept by from_prefill(capture_evict_q=True) for "evict". Drops captured graphs; the target is
        untouched, so plain-step output does not change."""
        if draft_view == "evict":
            if self._ev_q is None:
                raise ValueError("configure_view('evict') needs from_prefill(..., capture_evict_q=True)")
            if ev_keep <= 0 or ev_keep % self.ev_blk:
                raise ValueError("ev_keep must be a positive multiple of ev_blk")
            self.ev_nb = ev_keep // self.ev_blk
            if ev_gen is not None:
                self.ev_gen = bool(ev_gen)
            if ev_dyn is not None:
                self.ev_dyn = int(ev_dyn)
            if ev_refresh is not None:
                self.ev_refresh = max(1, int(ev_refresh))
            if self.ws_blocks.shape[-1] < self.ev_dyn:
                self.ws_blocks = torch.full((self.L, self.hk, self.ev_dyn), -1, dtype=torch.int32, device=self.dev)
            self.k_ws = self.ev_dyn
            self.draft_view = "evict"
            sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
            sync()
            t1 = time.perf_counter()
            self.index_evict(*self._ev_q)
            sync()
            self.ev_index_s = time.perf_counter() - t1
        elif draft_view == "ws":
            self.k_ws, self.draft_view, self.ev_index_s = self._k_ws0, "ws", 0.0
            if self.ws_blocks.shape[-1] < self.k_ws:
                self.ws_blocks = torch.full((self.L, self.hk, self.k_ws), -1, dtype=torch.int32, device=self.dev)
        else:
            raise ValueError("draft_view must be 'ws' or 'evict'")
        if residual_tail is not None:
            self.residual_tail = bool(residual_tail)
        self.graphs.clear()
        self.ws_blocks.fill_(-1)
        self.lse_tail.fill_(-1.0e20)
        self.v_tail.zero_()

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
        self.ws_blocks.fill_(-1)
        self.ema_scores.fill_(-1.0e20)
        self.lse_tail.fill_(-1.0e20)
        self.v_tail.zero_()

    @torch.inference_mode()
    def prime_working_set(self):
        """Optional 1-step read-only harvest from the pending token so round 0 already has an exact working set
        and 1-vector residual tail."""
        if (self.k_ws <= 0 and not self.residual_tail) or self.backend != "triton":
            return
        saved = self._save()
        z0 = torch.zeros(1, dtype=torch.long, device=self.dev)
        self._forward_triton(self.token.view(1), is_draft=False, harvest=True)
        self._update_ws(z0, self.length + 1, self.length)
        self._restore_keep_ws(saved)

    def _restore_keep_ws(self, saved):
        for x, y in zip((self.length, self.position, self.step_i, self.token, self.recent, self.rounds), saved[:6]):
            x.copy_(y)

    @torch.inference_mode()
    def rewind_to(self, step, token, prev2=0, prev1=0, reset_lookup=False, keep_view=False, reset_drafter=False):
        """reset_lookup=True also restores the prompt-lookup / Token Recycling tables to their state at the last
        index_prompt(). Benchmarks that re-generate the same continuation once per arm need it: the tables learn
        online from verified tokens, so without it every later arm drafts from the earlier arms' text.
        Output slots from `step` on are cleared, so no later round can read tokens of the rewound run.
        keep_view=True keeps the harvested working set / residual tail (a short rewind of the same run).
        reset_drafter=True restores the attached drafter to its snapshot_drafter() state (rewind to that step)."""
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
        self.out[step:].fill_(-1)
        self.out2[step:].fill_(-1)
        self.marg[step:].zero_()
        if not keep_view:
            self.ws_blocks.fill_(-1)
            self.ema_scores.fill_(-1.0e20)
            self.lse_tail.fill_(-1.0e20)
            self.v_tail.zero_()
            ev = getattr(self, "ev_blocks", None)
            if self.draft_view == "evict" and ev is not None and self.ev_dyn > 0:
                ev[:, :, self.ev_ns + self.ev_ngen:].fill_(-1)          # the harvested part (_ev_dyn_update)
        if reset_lookup:
            if self._lookup0 is None:
                raise ValueError("reset_lookup: index_prompt() was never called")
            for t, t0 in zip((self.tr_next, self.bi_next, self.tri_next), self._lookup0):
                t.copy_(t0)
            if self.sfx is not None:
                self.sfx.reset()
        if reset_drafter:
            if self._rt0 is None:
                raise ValueError("reset_drafter: snapshot_drafter() was never called")
            for x, y in zip(self._rt_state(), self._rt0):
                x.copy_(y)

    @torch.inference_mode()
    def feed(self, token):
        self.token.fill_(token)
        self.recent[2].fill_(token)

    @torch.inference_mode()
    def warm_extend(self):
        """Run extend()'s eager target forwards once at every chunk shape (T = 1..TPAD, with and without the final
        chunk's harvest), state restored, so the first follow-up turn doesn't pay first-launch JIT / load costs in
        its timed append (a 63.9 ms/token spike on turn 2). The K / V written past `length` are scratch."""
        if self.backend != "triton" or self.capacity - int(self.length) < TPAD:
            return
        saved = self._save()
        harv = self.head_dense is None and self.gmax > 0 and (self.k_ws > 0 or self.residual_tail)
        for t in range(1, TPAD + 1):
            for h in ((False, True) if harv and t <= min(TPAD, self.gmax + 1) else (False,)):
                x = self.token.view(1).repeat(t)
                if self._rt is not None:                 # extend()'s tapped forward + drafter advance
                    _, taps = self._forward(x, is_draft=False, harvest=h, taps=self._rt_taps)
                    self._rt.advance(taps, x, torch.tensor([t], dtype=torch.long, device=self.dev))
                else:
                    self._forward(x, is_draft=False, harvest=h)
        self._restore(saved)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def extend(self, ids, graph=True, reindex_evict=False, last_next=None):
        """Append follow-up turn token ids (teacher-forced in row-invariant chunks of up to TPAD=16 tokens,
        bit-identical to 1-token plain steps while reading the 1M cache ~12x fewer times), refresh GPU prompt-lookup
        tables, and harvest exact working-set + 1-vector residual tail on the final chunk. Returns new pending token.
        reindex_evict (evicted draft view, triton): rebuild the view with index_evict from the last ev_obs appended
        rows' queries, as if the whole sequence had been one prompt (drafter_glue appends the prompt's tail this
        way; without it the view was scored by queries `tail` tokens before the question). Draft side only.
        last_next (attached drafter): the next id the drafter's last primed row pairs with, instead of this pass's
        own prediction (prime_drafter passes the prefill's first token, so the drafter matches the gated target)."""
        ids = [int(x) for x in ids]
        if not ids:
            return int(self.token)
        if int(self.length) + len(ids) + self.gmax + 16 > self.capacity:
            raise ValueError("FastSpecDecoder capacity exceeded in extend()")
        prev_p1 = int(self.recent[1])
        if len(ids) >= 2:
            self.index_prompt(torch.tensor(ids, dtype=torch.long, device=self.dev))
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
        if self.sfx is not None:                         # the turn's tokens take slots length .. length + len - 1
            self.sfx.append(ids_t, int(self.length))
        reindex = reindex_evict and self.draft_view == "evict" and self.backend == "triton"
        ev_obs = self._ev_q[0][0].shape[0] if self._ev_q is not None else 64
        qrows = {} if reindex else None
        do_harv_last = (self.head_dense is None and self.backend == "triton" and self.gmax > 0
                        and (self.k_ws > 0 or self.residual_tail))
        max_harv_chunk = max(1, min(TPAD, self.gmax + 1))
        pos = 0
        total = len(ids)
        while pos < total:
            rem = total - pos
            if do_harv_last and rem <= max_harv_chunk:
                tc = rem
                is_last_harv = True
            elif do_harv_last:
                tc = min(TPAD, rem - 1)
                is_last_harv = False
            else:
                tc = min(TPAD, rem)
                is_last_harv = False
            chunk = ids_t[pos:pos + tc]
            prev_len = self.length.clone() if is_last_harv else None
            qk = {"qrows": qrows} if reindex and pos + tc > total - ev_obs else {}
            if self._rt is not None:                     # attached drafter: tapped rows advance its ring
                pred, taps = self._forward(chunk, is_draft=False, harvest=is_last_harv, taps=self._rt_taps, **qk)
                if pos + tc < total:
                    tail1 = ids_t[pos + tc:pos + tc + 1]
                elif last_next is not None:
                    tail1 = torch.tensor([int(last_next)], dtype=torch.long, device=self.dev)
                else:
                    tail1 = pred[-1:].view(-1).long()
                nxt = torch.cat([chunk[1:], tail1])
                self._rt.advance(taps, nxt, torch.tensor([tc], dtype=torch.long, device=self.dev))
            else:
                pred = self._forward(chunk, is_draft=False, harvest=is_last_harv, **qk)
            self.out.index_copy_(0, self.step_i + self.ar[:tc], pred)
            self.token.copy_(pred[-1].view(1, 1))
            self.length.add_(tc)
            self.position.add_(tc)
            self.step_i.add_(tc)
            if is_last_harv:
                acc_idx = torch.tensor([tc - 1], dtype=torch.long, device=self.dev)
                self._update_ws(acc_idx, self.length, base_len=prev_len)
            pos += tc
        if reindex and qrows:
            qs = [torch.cat(qrows[i])[-ev_obs:] for i in range(self.L)]
            n, off = int(self.length), int(self.position) - int(self.length)
            sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
            sync()
            t1 = time.perf_counter()
            self.index_evict(qs, n, off)
            sync()
            self.ev_index_s += time.perf_counter() - t1
            self._ev_q = (qs, n, off)
            self.graphs.clear()                          # ev_blocks was reallocated
        p2 = ids[-2] if len(ids) >= 2 else prev_p1
        p1 = ids[-1]
        self.recent[0].fill_(p2)
        self.recent[1].fill_(p1)
        self.recent[2].copy_(self.token.view(1)[0])
        return int(self.token)

    def _cos_sin(self, positions, dtype):
        """Elementwise bit-invariant RoPE cos/sin for positions [T] -> ([T, D], [T, D])."""
        freqs = positions.float()[:, None] * self.inv_freq[None, :]     # [T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)                         # [T, D]
        return (emb.cos() * self.rot_scale).to(dtype), (emb.sin() * self.rot_scale).to(dtype)

    def _ev_split_count(self, nb):
        """Splits for the evicted view: _ws_partial walks its blocks sequentially (one 32-key iteration each), so
        keep ~8 blocks per program (the ws view runs ~10 iterations per program); 128 caps the merge's width."""
        return max(4, min(128, -(-(nb + 12) // 8)))

    def _view(self, i):
        """(block list, block size, splits) of the draft's attention view in layer i."""
        if self.draft_view == "evict":
            return self.ev_blocks[i], self.ev_blk, self.ev_splits
        return (self.ws_blocks[i, :, :self.k_ws] if self.k_ws > 0 else None), HARVEST_BLK, 4

    def _update_ws(self, acc_idx, new_len, base_len=None):
        """Graph-safe working-set + 1-vector residual tail update from harvested verify state."""
        if self.k_ws > 0:
            row0 = self.blk_max[:, 0]                                       # [L, Hkv, Nblk]
            rowa = self.blk_max.index_select(1, acc_idx).squeeze(1)         # [L, Hkv, Nblk]
            cur = torch.maximum(row0, rowa)
            if self.ema_decay > 0.0:
                self.ema_scores.copy_(torch.maximum(self.ema_scores * self.ema_decay, cur))
                scores = self.ema_scores
            else:
                scores = cur
            idx = harvest_topk_blocks(scores, new_len, self.k_ws, sink=self.sink, window=self.window, blk_size=HARVEST_BLK)
            self.ws_blocks[:, :, :self.k_ws].copy_(idx)
            if self.draft_view == "evict":
                self._ev_dyn_update(idx)
        if self.residual_tail and self.backend == "triton":
            tail_len = (self.L0 if base_len is None else base_len) + acc_idx
            for i in range(self.L):
                if i in self.skip_layer:
                    continue
                qa = self.q_ver[i].index_select(0, acc_idx)                 # [1, H, D]
                oa = self.o_ver[i].index_select(0, acc_idx)[0]              # [H, D]
                lsea = self.lse_ver[i].index_select(0, acc_idx)[0]          # [H]
                ws_i, blk, nsp = self._view(i)
                if self.fused_draft_glue:
                    ws_tail_refresh_fused(qa, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i,
                                          self.quant.c_list, self.rot, scale=self.scaling[i], length=tail_len,
                                          out_full=oa, lse_full=lsea, lse_tail=self.lse_tail[i],
                                          v_tail=self.v_tail[i], sink=self.sink, window=self.window, blk_size=blk,
                                          splits=nsp)
                    continue
                o_ws, lse_ws = ws_attend(qa, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i,
                                         self.quant.c_list, self.rot, scale=self.scaling[i], length=tail_len,
                                         sink=self.sink, window=self.window, blk_size=blk, splits=nsp,
                                         return_lse=True)
                lt, vt = compute_residual_tail(oa, lsea, o_ws[0], lse_ws[0])
                self.lse_tail[i].copy_(lt)
                self.v_tail[i].copy_(vt)

    def _ev_dyn_update(self, idx):
        """Evict view: harvested 128-token blocks idx [L, Hkv, ev_dyn] -> ev_blk sub-blocks in ev_blocks' dynamic tail,
        minus sub-blocks the static or generated-token part already holds (-1 = skipped by the kernel)."""
        r = HARVEST_BLK // self.ev_blk
        lh = self.L * self.hk
        b = idx.long().view(lh, -1, 1)
        sub = (b * r + torch.arange(r, device=self.dev)).view(lh, -1)
        ok = (b >= 0).expand(-1, -1, r).reshape(lh, -1)
        st = self._ev_sorted
        pos = torch.searchsorted(st, sub).clamp_(max=st.shape[1] - 1)
        dup = st.gather(1, pos) == sub
        if self.ev_gen:
            dup |= sub >= self.ev_g0
        sub = torch.where(ok & ~dup, sub, torch.full_like(sub, -1))
        self.ev_blocks[:, :, self.ev_ns + self.ev_ngen:].copy_(sub.view(self.L, self.hk, -1))

    def _lin(self, x, w, s, res=None):
        if self.linears == "splitk" and s is not None:
            return self._sk_lin(x, w, s, res=res, counters=self._sk_cnt)
        return fused_linear(x, w, s, res=res)

    def _gate_up(self, x, wg, sg, wu, su):
        if self.linears == "splitk" and sg is not None:
            return self._sk_gu(x, wg, sg, wu, su, counters=self._sk_cnt)
        return fused_gate_up_silu(x, wg, sg, wu, su)

    def _forward_triton(self, toks, *, is_draft, harvest=False, depth=None, paths=None, top2=False, taps=None,
                        qrows=None):
        """depth / paths: tree verify (RoPE at position + depth, node i's K / V at slot length + i, wg PATHS read).
        top2 (draft): return (top1, top2, top1 - top2 logit margin). taps (layer indices): also return the hidden
        states entering those layers, [T, len(taps), H] (exp 33's drafter features)."""
        t = toks.shape[0]
        model = self.model.model
        h = model.embed_tokens(toks)                                    # [T, H_dim]
        cos, sin = self._cos_sin(self.position + (self.ar[:t] if depth is None else depth), h.dtype)
        slots = self.length + self.ar[:t]
        tapped = {}
        for i in range(self.L):
            if taps and i in taps:
                tapped[i] = h                                           # the fused kernels never write h in place
            if is_draft and i in self.skip_layer:
                continue
            fw = self.fw[i]
            x = rms_rows(fw.in_norm, h)
            dw = self.dw[i] if is_draft and self.dw is not None else None
            qkv = w4_linear(x, dw.qkv) if dw is not None and not dw.mlp_only else self._lin(x, fw.w_qkv, fw.s_qkv)
            if qrows is not None:                                       # pre-RoPE q rows (index_evict input)
                qrows.setdefault(i, []).append(qkv[:, :self.h * self.d].clone())
            q, k, v = fused_rope_split(qkv, cos, sin, self.h, self.hk, self.d)
            fused_quant_write(k, v, self.rot, self.edges, self.kc[i], self.kn[i], self.vc[i], self.vn[i], slots)
            if is_draft and self.fused_draft_glue:
                ws_i, blk, nsp = self._view(i)
                o = ws_attend_fused(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i, self.quant.c_list,
                                    self.rot, scale=self.scaling[i], length=self.length,
                                    lse_tail=self.lse_tail[i] if self.residual_tail else None,
                                    v_tail=self.v_tail[i] if self.residual_tail else None,
                                    sink=self.sink, window=self.window, blk_size=blk, splits=nsp)
            elif is_draft:
                ws_i, blk, nsp = self._view(i)
                if self.residual_tail:
                    o_ws, lse_ws = ws_attend(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i,
                                             self.quant.c_list, self.rot, scale=self.scaling[i], length=self.length,
                                             sink=self.sink, window=self.window, blk_size=blk, splits=nsp,
                                             return_lse=True)
                    o = combine_residual_tail(o_ws, lse_ws, self.lse_tail[i], self.v_tail[i])
                else:
                    o = ws_attend(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i, self.quant.c_list, self.rot,
                                  scale=self.scaling[i], length=self.length, sink=self.sink, window=self.window,
                                  blk_size=blk, splits=nsp)
            elif self.head_dense is not None:
                ws_i = self.ws_blocks[i] if self.k_ws > 0 else None
                d_ids, s_ids = self.head_splits[i]
                o = head_selective_attend(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i,
                                          self.head_dense[i], self.quant.c_list, self.rot, scale=self.scaling[i],
                                          length=self.length, sink=self.sink, window=self.window,
                                          blk_size=HARVEST_BLK, rb=self.rb, dense_ids=d_ids, sparse_ids=s_ids)
            else:
                do_h = harvest and self.k_ws > 0 and not self._noh
                do_t = harvest and self.residual_tail and not self._noh
                bm = self.blk_max[i, :t] if do_h else None
                if self._fast_read is not None:
                    res = self._fast_read(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.quant.c_list,
                                          self.rot, scale=self.scaling[i], length=self.length,
                                          harvest=do_h, blk_max=bm, return_lse=do_t, tile_mode=self.tile_mode,
                                          **({} if paths is None else {"paths": paths}))
                    if do_t:
                        o, lse = res
                        self.q_ver[i, :t].copy_(q)
                        self.o_ver[i, :t].copy_(o)
                        self.lse_ver[i, :t].copy_(lse)
                    else:
                        o = res
                elif do_t:
                    o, lse = multi_row_verify(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.quant.c_list,
                                              self.rot, scale=self.scaling[i], length=self.length, rb=self.rb,
                                              harvest=do_h, blk_max=bm, return_lse=True)
                    self.q_ver[i, :t].copy_(q)
                    self.o_ver[i, :t].copy_(o)
                    self.lse_ver[i, :t].copy_(lse)
                else:
                    o = multi_row_verify(q, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.quant.c_list, self.rot,
                                         scale=self.scaling[i], length=self.length, rb=self.rb,
                                         harvest=do_h, blk_max=bm)
            if dw is not None and not dw.mlp_only:
                h = w4_linear(o.reshape(t, -1), dw.o, res=h)
            else:
                h = self._lin(o.reshape(t, -1), fw.w_o, fw.s_o, res=h)
            if not (is_draft and i in self.skip_mlp):
                xm = rms_rows(fw.post_norm, h)
                if dw is not None:
                    h = w4_linear(w4_gate_up_silu(xm, dw.g, dw.u), dw.d, res=h)
                else:
                    mid = self._gate_up(xm, fw.w_g, fw.s_g, fw.w_u, fw.s_u)
                    h = self._lin(mid, fw.w_d, fw.s_d, res=h)
        xn = rms_rows(model.norm, h)
        if is_draft and self.dw is not None:
            logits = w4_linear(xn, self.w4_lm)
        elif is_draft:
            logits = self._lin(xn, self.w_lm_draft, self.s_lm_draft)
        else:
            logits = self._lin(xn, self.w_lm, self.s_lm)
        if top2:
            v, ix = torch.topk(logits.float(), 2, dim=-1)
            return ix[:, 0], ix[:, 1], v[:, 0] - v[:, 1]
        if taps:
            return logits.argmax(-1), torch.stack([tapped[i] for i in taps], 1)
        return logits.argmax(-1)

    def _forward_torch(self, toks, *, is_draft, harvest=False, top2=False):
        """CPU/reference path (used by CPU unit tests)."""
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        from experiments.exp_25_self_spec.turbo_self_spec import dense_ref
        t = toks.shape[0]
        model = self.model.model
        h = model.embed_tokens(toks.view(1, t))
        cos, sin = self._cos_sin(self.position + self.ar[:t], h.dtype)
        cos, sin = cos[None], sin[None]
        slots = self.length + self.ar[:t]
        L0 = int(self.length)
        for i, layer in enumerate(self.layers):
            if is_draft and i in self.skip_layer:
                continue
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
            if is_draft:
                ws_i = self.ws_blocks[i] if self.k_ws > 0 else None
                o = ws_attend_ref(self.quant, qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i, L0,
                                  self.scaling[i], sink=self.sink, window=self.window, blk_size=HARVEST_BLK)
            else:
                from tests.test_exp31_kernels import _dense_causal_ref
                o, s_ref = _dense_causal_ref(self.quant, qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], L0,
                                             self.scaling[i])
                if harvest and self.k_ws > 0:
                    nb = (L0 + t) // HARVEST_BLK
                    if nb > 0:
                        s_l2 = (s_ref[:, :, :, :nb * HARVEST_BLK] * 1.4426950408889634).view(
                            t, self.hk, self.h // self.hk, nb, HARVEST_BLK)
                        self.blk_max[i, :t, :, :nb] = s_l2.amax(dim=(2, 4))
            h = h + base.o_proj(o.reshape(1, t, -1))
            if not (is_draft and i in self.skip_mlp):
                h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(model.norm(h))[0]
        if top2:
            v, ix = torch.topk(logits.float(), 2, dim=-1)
            return ix[:, 0], ix[:, 1], v[:, 0] - v[:, 1]
        return logits.argmax(-1)

    def _forward(self, toks, *, is_draft, harvest=False, **kw):
        if self.backend == "triton":
            return self._forward_triton(toks, is_draft=is_draft, harvest=harvest, **kw)
        return self._forward_torch(toks, is_draft=is_draft, harvest=harvest, top2=kw.get("top2", False))

    def _step_plain(self, harvest=False):
        prev_len = self.length.clone() if (harvest and self.residual_tail) else None
        nxt = self._forward(self.token.view(1), is_draft=False, harvest=harvest)
        self.out.index_copy_(0, self.step_i, nxt)
        seq = torch.cat([self.recent, nxt], dim=0)
        self.recent.copy_(seq.index_select(0, self.ar3))
        self.token.copy_(nxt.view(1, 1))
        self.length.add_(1)
        self.position.add_(1)
        self.step_i.add_(1)
        if harvest and (self.k_ws > 0 or self.residual_tail):
            self._update_ws(torch.zeros(1, dtype=torch.long, device=self.dev), self.length, base_len=prev_len)

    def _step_draft(self):
        nxt = self._forward(self.token.view(1), is_draft=True, harvest=False)
        self.out.index_copy_(0, self.step_i, nxt)
        self.token.copy_(nxt.view(1, 1))
        self.length.add_(1)
        self.position.add_(1)
        self.step_i.add_(1)

    def _round(self, gamma):
        self.L0.copy_(self.length)
        self.P0.copy_(self.position)
        self.S0.copy_(self.step_i)
        self.root.copy_(self.token.view(1))
        for _ in range(gamma):
            self._step_draft()
        drafts = self.out.index_select(0, self.S0 + self.ar[:gamma])
        self.length.copy_(self.L0)
        self.position.copy_(self.P0)
        self.step_i.copy_(self.S0)
        t = gamma + 1
        pred = self._forward(torch.cat([self.root, drafts]), is_draft=False, harvest=(self.head_dense is None))
        a = (drafts == pred[:gamma]).long().cumprod(0).sum().view(1)
        self.out.index_copy_(0, self.S0 + self.ar[:t], pred)
        self.token.copy_(pred.gather(0, a).view(1, 1))
        self.length.copy_(self.L0 + a + 1)
        self.position.copy_(self.P0 + a + 1)
        self.step_i.copy_(self.S0 + a + 1)
        self.acc_log.index_copy_(0, self.rounds, a)
        self.rounds.add_(1)
        if self.head_dense is None and (self.k_ws > 0 or self.residual_tail) and not self._noh:
            self._update_ws(a, self.length)

    def _step_draft_hier(self, hier_k, top2=False):
        """One multi-row draft forward over a free GPU trigram/bigram/TR lookahead chain of length `hier_k`
        (1.0x cost of 1-token draft because TP=16!). Advances draft cursor by 1..hier_k accepted tokens."""
        a = self.recent[0:1]
        b = self.recent[1:2]
        c_list = [self.recent[2:3]]
        z = torch.zeros_like(a)
        for _ in range(hier_k - 1):
            cur = c_list[-1]
            n3 = self.tri_next.index_select(0, self._h3(a, b, cur))
            n2 = self.bi_next.index_select(0, self._h2(b, cur))
            n1 = self.tr_next.index_select(0, cur)
            nxt = torch.where(n3 >= 0, n3, torch.where(n2 >= 0, n2, torch.where(n1 >= 0, n1, z)))
            c_list.append(nxt)
            a, b = b, cur
        chain = torch.cat(c_list, dim=0)                                # [hier_k]
        if top2:
            dpred, d2, mg = self._forward(chain, is_draft=True, harvest=False, top2=True)
            self.out2.index_copy_(0, self.step_i + self.ar[:hier_k], d2)
            self.marg.index_copy_(0, self.step_i + self.ar[:hier_k], mg)
        else:
            dpred = self._forward(chain, is_draft=True, harvest=False)  # [hier_k]
        ad = (chain[1:] == dpred[:-1]).long().cumprod(0).sum().view(1)  # 0 .. hier_k - 1
        self.out.index_copy_(0, self.step_i + self.ar[:hier_k], dpred)
        seq = torch.cat([self.recent, dpred], dim=0)
        self.recent.copy_(seq.index_select(0, ad + self.ar3))
        self.token.copy_(self.recent[2:3].view(1, 1))
        step = ad + 1
        self.length.add_(step)
        self.position.add_(step)
        self.step_i.add_(step)

    def _round_hier(self, gamma, n_dfwd, hier_k):
        """Hierarchical round: `n_dfwd` multi-row draft forwards (each evaluating `hier_k` free lookahead tokens)
        followed by ONE single-pass verify of `gamma + 1` tokens. 100% bit-identical lossless & CUDA-graph safe."""
        self.L0.copy_(self.length)
        self.P0.copy_(self.position)
        self.S0.copy_(self.step_i)
        self.root.copy_(self.token.view(1))
        self.recent0.copy_(self.recent)
        for _ in range(n_dfwd):
            self._step_draft_hier(hier_k)
        # only the `produced` slots this round's draft accepted are drafts; later slots hold stale tokens (earlier
        # rounds, or a rewound run's ground truth) and must never be verified as drafts
        valid = self.ar[:gamma] < (self.step_i - self.S0)
        drafts = torch.where(valid, self.out.index_select(0, self.S0 + self.ar[:gamma]), 0)
        self.length.copy_(self.L0)
        self.position.copy_(self.P0)
        self.step_i.copy_(self.S0)
        t = gamma + 1
        vtoks = torch.cat([self.root, drafts])
        pred = self._forward(vtoks, is_draft=False, harvest=(self.head_dense is None))
        a = ((drafts == pred[:gamma]) & valid).long().cumprod(0).sum().view(1)
        self.out.index_copy_(0, self.S0 + self.ar[:t], pred)
        seq = torch.cat([self.recent0, pred], dim=0)
        self.recent.copy_(seq.index_select(0, a + self.ar3))
        self.token.copy_(self.recent[2:3].view(1, 1))
        # Online Token Recycling + bigram/trigram update from verified predictions (rows with a real input only)
        vseq = torch.cat([self.recent0[:2], vtoks], dim=0)
        rv = torch.cat([valid[:1], valid])                              # row 0 (root) is always real
        self._learn(rv, vtoks, self._h2(vseq[1:1 + t], vseq[2:2 + t]),
                    self._h3(vseq[0:t], vseq[1:1 + t], vseq[2:2 + t]), pred)
        self.length.copy_(self.L0 + a + 1)
        self.position.copy_(self.P0 + a + 1)
        self.step_i.copy_(self.S0 + a + 1)
        self.acc_log.index_copy_(0, self.rounds, a)
        self.rounds.add_(1)
        if self.head_dense is None and (self.k_ws > 0 or self.residual_tail) and not self._noh:
            self._update_ws(a, self.length)

    def _learn(self, rows_ok, toks, h2, h3, pred):
        """Token Recycling / bigram / trigram update; rows without a real input go to the tables' dump slot."""
        lo = self._last_only
        self.tr_next.index_copy_(0, torch.where(lo(toks, rows_ok), toks, self.vocab), pred)
        self.bi_next.index_copy_(0, torch.where(lo(h2, rows_ok), h2, self.HASH_SZ), pred)
        self.tri_next.index_copy_(0, torch.where(lo(h3, rows_ok), h3, self.HASH_SZ), pred)

    # ------------------------------------------------------------------------------------------------ CUDA graphs
    def _tree_template(self, gamma, nsib):
        """Static parts of a chain(gamma) + nsib leaf-sibling tree's PATHS buffer (wg_read layout)."""
        from experiments.exp_31_fast_spec.wg_read import PATHS_LEN
        key = (gamma, nsib)
        if key not in self._tree_tpl:
            pi = torch.zeros(PATHS_LEN, dtype=torch.int32)
            pi[0] = 1 + nsib
            for k in range(nsib):
                pi[1 + gamma + 1 + k] = 1 + k                           # sibling k owns path 1 + k
            pi[17:17 + gamma + 1] = torch.arange(gamma + 1)
            pi[33] = gamma + 1
            pi[49:49 + 16 * (1 + nsib)] = torch.arange(16).repeat(1 + nsib)
            self._tree_tpl[key] = pi.to(self.dev)
        return self._tree_tpl[key]

    def _round_tree(self, gamma, n_dfwd, hier_k, nsib):
        """Hierarchical drafting + ONE tree verify: the gamma-token draft chain plus `nsib` leaf siblings (the
        draft's 2nd-best token) at the least-confident drafted depths; T = 1 + gamma + nsib <= 16 nodes. The wg
        PATHS read gives each node exactly the plain step's arithmetic on its own path, and an accepted sibling's
        K / V moves to its committed slot, so the output stays bit-identical to the plain step."""
        t = 1 + gamma + nsib
        self.L0.copy_(self.length)
        self.P0.copy_(self.position)
        self.S0.copy_(self.step_i)
        self.root.copy_(self.token.view(1))
        self.recent0.copy_(self.recent)
        for _ in range(n_dfwd):
            self._step_draft_hier(hier_k, top2=True)
        produced = self.step_i - self.S0                                 # drafted positions this round
        dpos = self.S0 + self.ar[:gamma]
        valid = self.ar[:gamma] < produced                              # later slots are stale, never drafts
        drafts = torch.where(valid, self.out.index_select(0, dpos), 0)
        alt = torch.where(valid, self.out2.index_select(0, dpos), 0)
        mg = torch.where(valid, self.marg.index_select(0, dpos), torch.full_like(self.marg[:gamma], float("inf")))
        sel = torch.topk(-mg, nsib).indices                              # 0-based draft index -> depth sel + 1
        sib = alt.index_select(0, sel)
        sib_ok = sel < produced
        self.length.copy_(self.L0)
        self.position.copy_(self.P0)
        self.step_i.copy_(self.S0)
        pi = self._tree_template(gamma, nsib).clone()
        sel32 = sel.to(torch.int32)
        pi[18 + gamma:18 + gamma + nsib] = sel32 + 1                     # sibling depths
        pi[34:34 + nsib] = sel32 + 2                                     # sibling path lengths
        rows = pi[65:65 + 16 * nsib].view(nsib, 16)                      # pnode rows of paths 1..nsib
        sib_nodes = (gamma + 1 + self.ar[:nsib]).to(torch.int32)
        rows.copy_(torch.where(self.ar[:16][None, :] == (sel[:, None] + 1), sib_nodes[:, None], rows))
        depth = torch.cat([self.ar[:gamma + 1], sel + 1])
        vtoks = torch.cat([self.root, drafts, sib])
        pred = self._forward(vtoks, is_draft=False, harvest=(self.head_dense is None), depth=depth, paths=pi)
        a = ((drafts == pred[:gamma]) & valid).long().cumprod(0).sum().view(1)
        pa = pred.index_select(0, a)
        hitv = (sel == a) & (sib == pa) & (a < gamma) & sib_ok
        hit = hitv.any().long().view(1)
        kk = hitv.long().argmax().view(1)
        snode = gamma + 1 + kk
        self.out.index_copy_(0, self.S0 + self.ar[:gamma + 1], pred[:gamma + 1])
        bpos = self.S0 + a + 1
        bonus = torch.where(hit.bool(), pred.index_select(0, snode), self.out.index_select(0, bpos))
        self.out.index_copy_(0, bpos, bonus)
        n_acc = a + 1 + hit
        seq = torch.cat([self.recent0, self.out.index_select(0, self.S0 + self.ar[:gamma + 2])], dim=0)
        self.recent.copy_(seq.index_select(0, n_acc + self.ar3 - 1))
        self.token.copy_(self.recent[2:3].view(1, 1))
        # accepted sibling: K / V of slot L0 + snode -> L0 + a + 1 (a self-copy when no sibling was accepted)
        dst = self.L0 + a + 1
        src = torch.where(hit.bool(), self.L0 + snode, dst)
        self._kv_move(src, dst)
        cv = vtoks[:gamma + 1]
        cp = pred[:gamma + 1]
        vseq = torch.cat([self.recent0[:2], cv], dim=0)
        rv = torch.cat([valid[:1], valid])                              # chain rows; row 0 (root) is real
        lo = self._last_only
        k2 = self._h2(vseq[1:2 + gamma], vseq[2:3 + gamma])
        k3 = self._h3(vseq[0:1 + gamma], vseq[1:2 + gamma], vseq[2:3 + gamma])
        self.tr_next.index_copy_(0, torch.where(lo(vtoks, torch.cat([rv, sib_ok])), vtoks, self.vocab), pred)
        self.bi_next.index_copy_(0, torch.where(lo(k2, rv), k2, self.HASH_SZ), cp)
        self.tri_next.index_copy_(0, torch.where(lo(k3, rv), k3, self.HASH_SZ), cp)
        self.length.copy_(self.L0 + n_acc)
        self.position.copy_(self.P0 + n_acc)
        self.step_i.copy_(self.S0 + n_acc)
        self.acc_log.index_copy_(0, self.rounds, n_acc - 1)
        self.rounds.add_(1)
        self.sib_hits.add_(hit)
        if self.head_dense is None and (self.k_ws > 0 or self.residual_tail) and not self._noh:
            row = torch.where(hit.bool(), snode, a)
            self._update_ws(row, self.length, base_len=self.L0 + n_acc - 1 - row)

    # ------------------------------------------------------------------------------- exp 33 drafter hook (ready)
    def attach_drafter(self, rt, tap_layers):
        """Attach an external tree drafter (exp 33 DraftRuntime: tree(k, depth, total) -> (tokens, parents 0-based
        node index with 0 = root, depth); advance(taps [r, n_taps, H], ids_next [r], valid [1])) and the layers whose
        input hidden states it takes. generate(..., ext=(k, depth, total)) then runs _round_external rounds, one CUDA
        graph each. Drops captured graphs (the state set changes). Rewinding the decoder does not rewind the drafter:
        reset and re-advance it after rewind_to."""
        if not self.wg_family or self.backend != "triton":
            raise ValueError("external tree rounds need read_kernel='wg' / 'wg2' (PATHS) on the triton backend")
        self._rt, self._rt_taps = rt, tuple(int(x) for x in tap_layers)
        self._rt0 = None
        self._ext_last = {}
        self.graphs.clear()

    def detach_drafter(self):
        self._rt, self._rt_taps, self._rt0 = None, (), None
        self.graphs.clear()

    @torch.inference_mode()
    def prime_drafter(self, tail_ids):
        """Prime the attached drafter on the prompt's last len(tail_ids) tokens WITHOUT changing the target: the
        decoder (prefilled on the whole prompt, tail_ids = its last tokens) re-runs the tail as tapped extend()
        chunks from length - len(tail) (their taps advance the drafter's ring), then its K / V slots, counters,
        tables, views and outputs are restored bit for bit. So the target's state is exactly the plain prefill's
        (the gated path), and only the drafter's context comes from decode-path hidden states (draft side).
        Before this, drafter_glue prefilled all but the tail and appended it with extend(): the tail (the question)
        was then encoded by the decode kernels instead of the prefill, a different target state than the gate's."""
        tail_ids = [int(x) for x in tail_ids]
        t, n = len(tail_ids), int(self.length)
        if self._rt is None or not 2 <= t <= n:
            raise ValueError("prime_drafter needs an attached drafter and 2 <= len(tail) <= length")
        rt_n = len(self._rt_state())
        tgt = self._state()[:len(self._state()) - rt_n] if rt_n else self._state()
        saved = [x.clone() for x in tgt]
        kv = [[x[:, n - t:n].clone() for x in xs] for xs in (self.kc, self.kn, self.vc, self.vn)]
        lookup0, ev_q, ev_s = self._lookup0, self._ev_q, self.ev_index_s
        pend = int(self.token)
        try:
            self.length.sub_(t)
            self.position.sub_(t)
            self.recent[0].fill_(tail_ids[0])                            # (unused: tables are restored below)
            got = self.extend(tail_ids, last_next=pend)
        finally:
            for x, y in zip(tgt, saved):
                x.copy_(y)
            for xs, ys in zip((self.kc, self.kn, self.vc, self.vn), kv):
                for x, y in zip(xs, ys):
                    x[:, n - t:n].copy_(y)
            self._lookup0, self._ev_q, self.ev_index_s = lookup0, ev_q, ev_s
            self.graphs.clear()
        return got == pend                               # the decode path re-derived the prefill's next token

    def snapshot_drafter(self):
        """Remember the attached drafter's state (e.g. right after priming it on the prompt tail); rewind_to(...,
        reset_drafter=True) restores it, so every benchmark arm starts the drafter from the same state."""
        self._rt0 = tuple(x.clone() for x in self._rt_state())

    def verify_tree(self, toks, parents, taps=None):
        """One lossless tree verify at length / position: toks [T] (node 0 = the pending root), parents long [T]
        (-1 for the root, else < own index), T <= 16. Node i's K / V go to slot length + i; the wg PATHS read gives
        each node exactly the plain step's arithmetic on its own path. Returns (pred [T], taps or None, depth,
        anc) and moves no counters."""
        pi, depth, anc = tree_paths(parents)
        out = self._forward(toks, is_draft=False, harvest=False, depth=depth, paths=pi, taps=taps or None)
        pred, tp = out if taps else (out, None)
        return pred, tp, depth, anc

    @staticmethod
    def accept_tree(toks, parents, pred, depth, anc):
        """Greedy acceptance of a verified tree: node i is correct iff its token equals its parent's prediction and
        its parent is correct. The accepted path is the deepest correct node's root chain (ties: lowest index).
        Returns (a = accepted depth [1], path [T] node index at depth d for d <= a, rest 0). Graph-safe."""
        t = toks.shape[0]
        root = parents < 0
        par = parents.clamp(min=0)
        ok = root | (toks == pred.index_select(0, par))
        for _ in range(t - 1):
            ok = ok & (root | ok.index_select(0, par))
        ar = torch.arange(t, device=toks.device)
        best = torch.where(ok, depth * 64 + (63 - ar), -1).argmax().view(1)
        a = depth.index_select(0, best)
        on = anc.index_select(0, best)[0]                               # nodes on the best node's root chain
        path = torch.zeros(t + 1, dtype=torch.long, device=toks.device)
        path.scatter_(0, torch.where(on, depth, t), ar)
        return a, path[:t]

    def _kv_compact(self, path, a, t):
        """Move each accepted node's K / V from slot L0 + path[d] to L0 + d, d = 1..a, in increasing depth (path[d] >=
        d, so no move overwrites a later move's source); other entries are self-copies. One launch."""
        from experiments.exp_31_fast_spec.verify_kernel import kv_move_seq
        if self._kv_ptrs is None:
            mk = lambda xs: torch.tensor([x.data_ptr() for x in xs], dtype=torch.int64, device=self.dev)
            self._kv_ptrs = (mk(self.kc), mk(self.kn), mk(self.vc), mk(self.vn))
        d = self.ar[1:t]
        dst = self.L0 + d
        src = torch.where(d <= a, self.L0 + path[1:t], dst)
        kv_move_seq(self._kv_ptrs, self.kc[0], self.kn[0], src, dst, self.L)

    def _round_external(self, k, dd, total, nl=0, gate=None):
        """One round with the attached drafter: draft tree (total nodes + root) plus an optional lookup branch (nl
        tokens of the trigram / bigram / Token Recycling chain under the root, exp 33's "+lookup_n" arms), tree
        verify with taps, accept the deepest correct path, compact its K / V, commit tokens and lookup tables,
        advance the drafter on the root + accepted rows. Static shapes; the whole round is one CUDA graph. Output ==
        the plain greedy step's. ext_fused (default on CUDA): the bookkeeping is two Triton kernels (ext_round.py)
        instead of ~200 torch launches; ext_fused=False runs the torch reference."""
        from experiments.exp_31_fast_spec.verify_kernel import kv_move_seq
        t = total + nl + 1
        tok, par, _ = self._rt.tree(k, dd, total)
        if gate:                                         # hit-gated suffix round: the 16-row tree is chosen per round
            from experiments.exp_31_fast_spec.suffix_lookup import lsfx_prep
            n_long, n_short = gate[1], gate[3]
            lb = self._lsfx_bufs
            if lb is None:
                z = lambda n: torch.zeros(n, dtype=torch.long, device=self.dev)
                lb = self._lsfx_bufs = {"full": (z(15), z(15)), "short": (z(15), z(15)), "long": (z(15), z(15)),
                                        "atok": z(16), "apar": z(16), "info": z(3)}
            # select() rewrites the runtime's output views: copy each selection before the next
            for name, nn in (("full", 15), ("short", 15 - n_short), ("long", 15 - n_long)):
                x = (tok, par) if name == "full" else self._rt.select(k, dd, nn)
                lb[name][0][:nn].copy_(x[0].view(-1))
                lb[name][1][:nn].copy_(x[1].view(-1))
            lsfx_prep(self.sfx, self, lb["atok"], lb["apar"], lb["info"], lb["long"], lb["short"], lb["full"],
                      gate)
            tok, par = lb["atok"][1:], lb["apar"][1:]
        if self._kv_ptrs is None:
            mk = lambda xs: torch.tensor([x.data_ptr() for x in xs], dtype=torch.int64, device=self.dev)
            self._kv_ptrs = (mk(self.kc), mk(self.kn), mk(self.vc), mk(self.vn))
        if self.ext_fused:
            from experiments.exp_31_fast_spec.ext_round import ExtBuffers, ext_accept, ext_prep
            from experiments.exp_31_fast_spec.wg_read import PATHS_LEN
            buf = self._ext_bufs.get(t)
            if buf is None:
                buf = self._ext_bufs[t] = ExtBuffers(t, PATHS_LEN, self.dev)
            ext_prep(self, buf, tok.view(-1).long(), par.view(-1).long(), nl)
            pred, taps = self._forward(buf.toks, is_draft=False, harvest=False, depth=buf.depth, paths=buf.paths,
                                       taps=self._rt_taps)
            ext_accept(self, buf, pred)
            if gate:
                from experiments.exp_31_fast_spec.suffix_lookup import sfx_commit
                sfx_commit(self.sfx, self, buf)
            path, emit, n_acc, src, dst = buf.path, buf.emit, buf.nacc, buf.src, buf.dst
        else:
            from experiments.exp_31_fast_spec.ext_round import accept_torch, prep_torch
            toks, parents, pi, depth, anc = prep_torch(self, tok, par, nl)
            pred, taps = self._forward(toks, is_draft=False, harvest=False, depth=depth, paths=pi,
                                       taps=self._rt_taps)
            path, emit, n_acc, src, dst = accept_torch(self, toks, parents, pred, depth, anc)
        kv_move_seq(self._kv_ptrs, self.kc[0], self.kn[0], src, dst, self.L)
        tsel = taps.index_select(0, path)
        self._rt.advance(tsel, emit, n_acc)
        last = self._ext_last.get(t)                     # this round's drafter rows, for a stop inside the round
        if last is None:                                 # (allocated by the eager warmup run, before capture)
            last = self._ext_last[t] = (torch.empty_like(tsel), torch.empty_like(emit), torch.empty_like(n_acc))
        for x, y in zip(last, (tsel, emit, n_acc)):
            x.copy_(y)

    def _rewind_drafter(self, t, drop):
        """A stop inside the last ext round (EOS or max_tokens) keeps only its first n_acc - drop rows. Undo the
        round's drafter advance and re-advance the kept rows, so the drafter's ring, row count and `last` (the next
        tree's root state) are as if the round had stopped at the cut (n -= drop alone left `last` at a dropped
        row). Draft side only."""
        taps, emit, n_acc = self._ext_last[t]
        n_last = int(n_acc)
        keep = n_last - drop
        if not 1 <= keep <= n_last:                      # cannot happen (the cut lies in the last round)
            raise RuntimeError(f"drafter rewind: drop {drop} of a {n_last}-row round")
        self._rt.n.sub_(n_last)
        self._rt.advance(taps[:keep].contiguous(), emit[:keep].contiguous(),
                         torch.tensor([keep], dtype=torch.long, device=self.dev))

    def _kv_move(self, src, dst):
        """Copy one cache slot (codes + norms, every layer and KV head) src -> dst ([1] long tensors), one launch."""
        from experiments.exp_31_fast_spec.verify_kernel import kv_move
        if self._kv_ptrs is None:
            mk = lambda xs: torch.tensor([x.data_ptr() for x in xs], dtype=torch.int64, device=self.dev)
            self._kv_ptrs = (mk(self.kc), mk(self.kn), mk(self.vc), mk(self.vn))
        kv_move(self._kv_ptrs, self.kc[0], self.kn[0], src, dst, self.L)

    def _state(self):
        """Every buffer a step / round mutates except the KV cache past `length` (rewritten before it is read) and
        per-forward scratch (blk_max, q/o/lse_ver): graph warmup + capture run a round for real, and must not leave
        its tokens, n-grams or counters behind."""
        return (self.length, self.position, self.step_i, self.token, self.recent, self.rounds, self.ws_blocks,
                self.ema_scores, self.lse_tail, self.v_tail, self.out, self.out2, self.marg, self.acc_log,
                self.sib_hits, self.tr_next, self.bi_next, self.tri_next, self.ev_blocks, self.recent0) + \
            (self.sfx.state() if self.sfx is not None else ()) + self._rt_state()

    def _rt_state(self):
        """The attached drafter's mutable buffers (exp 33 DraftRuntime: KV ring, slot positions, next position,
        last hidden), so graph warmup / capture of an external round leaves the drafter untouched too."""
        rt = self._rt
        if rt is None:
            return ()
        if hasattr(rt, "state"):
            return tuple(rt.state())
        return (rt.Kc, rt.Vc, rt.slot_pos, rt.n, rt.last)

    def _save(self):
        return tuple(x.clone() for x in self._state())

    def _restore(self, saved):
        for x, y in zip(self._state(), saved):
            x.copy_(y)

    def _fn(self, key):
        if isinstance(key, tuple) and key[0] == "noh":                  # the round without verify harvest / update
            inner = self._fn(key[1])

            def run_noh():
                self._noh = True
                try:
                    inner()
                finally:
                    self._noh = False
            return run_noh
        if isinstance(key, tuple) and key[0] == "tree":
            _, gamma, n_dfwd, hier_k, nsib = key
            return lambda: self._round_tree(gamma, n_dfwd, hier_k, nsib)
        if isinstance(key, tuple) and key[0] == "ext":
            return lambda: self._round_external(*key[1:5], gate=key[6:] if len(key) > 5 else None)
        if isinstance(key, tuple):
            gamma, n_dfwd, hier_k = key
            return lambda: self._round_hier(gamma, n_dfwd, hier_k)
        return self._step_plain if key == 0 else (lambda: self._round(key))

    @torch.inference_mode()
    def capture(self, key):
        saved = self._save()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._fn(key)()
                self._restore(saved)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._fn(key)()
        self._restore(saved)
        self.graphs[key] = g

    @torch.inference_mode()
    def run(self, n, key, graph=True):
        graph = graph and self.backend == "triton"
        if graph and key not in self.graphs:
            self.capture(key)
        for _ in range(n):
            self.graphs[key].replay() if graph else self._fn(key)()

    @torch.inference_mode()
    def generate(self, max_tokens, eos=(), gamma=0, n_dfwd=None, hier_k=1, block=None, graph=True, tree_sib=0,
                 ext=None, lsfx=None):
        """ext=(k, depth, total[, n_lookup]): rounds of the attached external tree drafter (attach_drafter), plus an
        n_lookup-token lookup branch; total + n_lookup + 1 <= 16 nodes. A stop inside a round also rewinds the
        drafter's ring by the rows emitted past it.
        lsfx=(g_long, n_long, g_short, n_short) with ext=(k, depth, 15, 0): the hit-gated suffix round
        (suffix_lookup.py; needs suffix_lookup=True and the fused drafter runtime): per round, an earlier
        occurrence of the context's suffix of order >= g_long gives n_long copy rows + the drafter's top-(15 -
        n_long) nodes, order >= g_short gives n_short + top-(15 - n_short), else the drafter's top-15."""
        if ext is not None:
            ext = tuple(int(x) for x in ext) + ((0,) if len(ext) == 3 else ())
            if self._rt is None or ext[2] + ext[3] + 1 > self.vrows:
                raise ValueError("ext rounds need attach_drafter() and total + n_lookup + 1 <= 16 nodes")
            if block not in (None, 1):                  # a stop before a block's last round cannot be rewound
                raise ValueError("ext rounds need block=1 (the drafter rewind redoes only the last round)")
            gamma, n_dfwd, hier_k, tree_sib = ext[2] + ext[3], None, 1, 0
        elif gamma > 0 and gamma not in self.gammas:
            raise ValueError(f"gamma {gamma} not in {self.gammas}")
        if lsfx is not None:
            from experiments.exp_31_fast_spec.suffix_lookup import ORDERS
            lsfx = tuple(int(x) for x in lsfx)
            if (ext is None or ext[2:] != (15, 0) or self.sfx is None or not hasattr(self._rt, "select")
                    or not self.ext_fused or len(lsfx) != 4 or lsfx[0] not in ORDERS or lsfx[2] not in ORDERS
                    or not 0 < lsfx[3] <= lsfx[1] < 15 or lsfx[0] < lsfx[2]):
                raise ValueError("lsfx needs ext=(k, D, 15, 0), suffix_lookup=True, the fused drafter runtime, "
                                 "ext_fused, g_long >= g_short in suffix_lookup.ORDERS and 0 < n_short <= n_long < 15")
        key = (gamma, n_dfwd, hier_k) if (gamma > 0 and n_dfwd is not None and hier_k > 1) else gamma
        if ext is not None:
            key = ("ext",) + ext + ((("lsfx",) + lsfx) if lsfx is not None else ())
        if tree_sib:
            if not self.wg_family or n_dfwd is None or 1 + gamma + tree_sib > self.vrows:
                raise ValueError("tree verify needs read_kernel 'wg' / 'wg2', hierarchical drafting and 1+gamma+sib <= 16")
            key = ("tree", gamma, n_dfwd, hier_k, tree_sib)
        eos = set(eos)
        if ext is None and gamma > 0 and (self.k_ws > 0 or self.residual_tail) and self.head_dense is None:
            if int(self.ws_blocks[0, 0, 0]) < 0 and int(self.length) > self.sink + self.window + HARVEST_BLK:
                self.prime_working_set()
        start, r0, h0 = int(self.step_i), int(self.rounds), int(self.sib_hits)
        rec0 = self.recent.tolist()                                      # [prev2, prev1, pending token]
        per = max(gamma, 0) + 1 + (1 if tree_sib else 0)
        slack = max(per, (n_dfwd or 0) * hier_k + 1, 1 + gamma + tree_sib)
        # one round (or plain step) per host check: a check costs ~0.1 ms against 8-55 ms rounds, and larger blocks
        # ran up to block-1 wasted rounds past EOS / max_tokens inside the timed region
        block = block or 1
        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        periodic = (gamma > 0 and self.draft_view == "evict" and self.k_ws > 0 and self.ev_refresh > 1
                    and self.head_dense is None)
        key_noh = ("noh", key) if periodic else key
        if graph and self.backend == "triton":
            for k_ in dict.fromkeys((key, key_noh)):
                if k_ not in self.graphs:
                    self.capture(k_)
        # host check after each block: ONE wait per check. step_i, length and the block's new output slots go to a
        # pinned buffer in three async copies behind the block, then one event wait (was 3-4 blocking reads:
        # int(length) for room(), int(step_i), and a .tolist() of every token so far). Same tokens, same state.
        win = block * slack + 1                          # a block emits at most block * slack tokens
        fast = self.FAST_HOST_CHECK and self.dev.type == "cuda" and start + win <= self.out.shape[0]
        if fast:
            hb = torch.empty(win + 2, dtype=torch.long, pin_memory=True)
            ev = torch.cuda.Event()
        length = int(self.length)
        sync()
        t0 = time.perf_counter()
        toks = []
        nrun = 0
        while len(toks) < max_tokens:
            if self.capacity - length < slack:
                raise ValueError("FastSpecDecoder capacity exceeded")
            left = max_tokens - len(toks)
            b = max(1, min(block, -(-left // per) if gamma > 0 else left, (self.capacity - length) // slack))
            if periodic:                                 # harvest + view refresh on every ev_refresh-th round
                b = 1
                self.run(1, key if nrun % self.ev_refresh == 0 else key_noh, graph)
            else:
                self.run(b, key, graph)
            nrun += b
            s0 = start + len(toks)
            if fast and s0 + win <= self.out.shape[0]:
                hb[0:1].copy_(self.step_i, non_blocking=True)
                hb[1:2].copy_(self.length, non_blocking=True)
                hb[2:].copy_(self.out[s0:s0 + win], non_blocking=True)
                ev.record()
                ev.synchronize()
                step, length = int(hb[0]), int(hb[1])
                if step - s0 > win:
                    raise RuntimeError("generate: a block emitted more tokens than its window")
                new = hb[2:2 + step - s0].tolist()
            else:
                step, length = int(self.step_i), int(self.length)
                new = self.out[s0:step].tolist()
            toks += new
            if eos.intersection(new):
                break
        sync()
        secs = time.perf_counter() - t0
        cut = next((j + 1 for j, x in enumerate(toks) if x in eos), min(len(toks), max_tokens))
        if len(toks) > cut:
            seq = rec0 + toks                                            # seq[cut + 2] = toks[cut - 1]
            self.rewind_to(start + cut, seq[cut + 2], prev2=seq[cut], prev1=seq[cut + 1], keep_view=True)
            if ext is not None:                          # drafter rows past the cut: redo the last round's advance
                self._rewind_drafter(ext[2] + ext[3] + 1, len(toks) - cut)
            if lsfx is not None:                         # suffix windows past the cut (draft side only; untimed)
                self.sfx.truncate(int(self.length))
        acc = self.acc_log[r0:int(self.rounds)].tolist() if gamma > 0 else []
        return toks[:cut], {"rounds": len(acc) if gamma > 0 else len(toks), "accepted": acc,
                            "seconds": secs, "emitted": len(toks), "sib_hits": int(self.sib_hits) - h0}

    @torch.inference_mode()
    def dump_draft(self, seq, first_step=0, chunk=TPAD, refresh=False):
        """Offline-acceptance dump along a recorded greedy trajectory. seq = [pending token at step first_step] +
        the plain continuation (the tokens the plain step emitted from there). In chunks of `chunk` rows: one draft
        forward (the draft's top-1 / top-2 / top1 - top2 margin per position, given the true prefix; draft K/V within
        the chunk, as within a round) then one target forward over the same rows, which rewrites target K/V and must
        reproduce the trajectory (`target_ok`). refresh: harvest in the target forward and refresh the draft view
        (ws / ev_dyn) from its last row, once per chunk. Leaves length / position at step first_step + len(seq) - 1
        with cleared draft state; rewind_to() before generating again."""
        seq_t = torch.tensor(seq, dtype=torch.long, device=self.dev)
        n = len(seq) - 1                                                  # positions with a known next token
        d1 = torch.empty(n, dtype=torch.long, device=self.dev)
        d2 = torch.empty_like(d1)
        mg = torch.empty(n, dtype=torch.float32, device=self.dev)
        ok = torch.empty(n, dtype=torch.bool, device=self.dev)
        base_len = int(self.length) - (int(self.step_i) - first_step)
        base_pos = int(self.position) - (int(self.step_i) - first_step)
        harvest = refresh and self.head_dense is None and (self.k_ws > 0 or self.residual_tail)
        for c in range(0, n, chunk):
            t = min(chunk, n - c)
            rows = seq_t[c:c + t]
            self.length.fill_(base_len + c)
            self.position.fill_(base_pos + c)
            a, b, m = self._forward(rows, is_draft=True, top2=True)
            d1[c:c + t], d2[c:c + t], mg[c:c + t] = a, b, m
            prev_len = self.length.clone()
            pred = self._forward(rows, is_draft=False, harvest=harvest)
            ok[c:c + t] = pred == seq_t[c + 1:c + 1 + t]
            if harvest:
                self.length.fill_(base_len + c + t)
                self._update_ws(torch.tensor([t - 1], device=self.dev), self.length, base_len=prev_len)
        self.length.fill_(base_len + n)
        self.position.fill_(base_pos + n)
        self.step_i.fill_(first_step + n)
        return {"top1": d1.cpu(), "top2": d2.cpu(), "margin": mg.cpu(), "target_ok": ok.cpu()}

    @torch.inference_mode()
    def time_parts(self, gammas, iters=15, rounds=()):
        """CUDA-graph ms of plain, draft, and verify(gamma+1) — state restored. rounds: extra keys as generate()
        takes them ((gamma, n_dfwd, hier_k) or ("tree", gamma, n_dfwd, hier_k, nsib)) timed as whole rounds, plus
        draft_hier4 / update_ws, so a round's cost can be split into its parts. Lookup tables are not restored:
        rewind_to(..., reset_lookup=True) afterwards."""
        # graphs replay (iters + 3) times without a restore in between; each round advances up to 1 + gmax + 1
        need = (iters + 3) * (self.gmax + 2) + 16
        if self.capacity - int(self.length) < need:
            raise ValueError(f"time_parts needs {need} free cache slots past length; rewind first")
        saved = self._save()
        parts = {
            "plain": lambda: self._step_plain(harvest=False),
            "draft": lambda: self._step_draft(),
        }
        for g in gammas:
            t = g + 1
            parts[f"verify{t}"] = (lambda tt: lambda: self._forward(
                self.token.view(1).repeat(tt), is_draft=False, harvest=(self.head_dense is None)))(t)
        if rounds:
            row0 = torch.zeros(1, dtype=torch.long, device=self.dev)
            parts["draft_hier4"] = lambda: self._step_draft_hier(4)
            if self.head_dense is None and (self.k_ws > 0 or self.residual_tail):
                parts["update_ws"] = lambda: self._update_ws(row0, self.length)
            for key in rounds:
                parts["round_" + "_".join(str(x) for x in key)] = self._fn(key)
        out = {}
        for name, fn in parts.items():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn()
                    self._restore(saved)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            self._restore(saved)
            g.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            out[name] = round(e0.elapsed_time(e1) / iters, 3)
            self._restore(saved)
            del g
        return out

    @torch.inference_mode()
    def time_ext_parts(self, ext, iters=15):
        """CUDA-graph ms of an external-drafter round's parts (drafter attached): the whole round with fused and with
        torch bookkeeping, the drafter tree, the tapped tree verify, the drafter advance, and the bookkeeping alone
        (prep + accept + K / V moves; fused vs torch). State restored after each part; lookup tables and the
        drafter are restored too (both are in _state)."""
        from experiments.exp_31_fast_spec.ext_round import ExtBuffers, accept_torch, ext_accept, ext_prep, prep_torch
        from experiments.exp_31_fast_spec.verify_kernel import kv_move_seq
        from experiments.exp_31_fast_spec.wg_read import PATHS_LEN
        k, dd, total, nl = (tuple(int(x) for x in ext) + (0,))[:4]
        t = total + nl + 1
        if self.capacity - int(self.length) < (iters + 3) * (t + 1) + 16:
            raise ValueError("time_ext_parts: not enough free cache slots past length")
        saved = self._save()
        fused0 = self.ext_fused
        if self._kv_ptrs is None:
            mk = lambda xs: torch.tensor([x.data_ptr() for x in xs], dtype=torch.int64, device=self.dev)
            self._kv_ptrs = (mk(self.kc), mk(self.kn), mk(self.vc), mk(self.vn))
        tok, par, _ = self._rt.tree(k, dd, total)
        tok, par = tok.view(-1).long().clone(), par.view(-1).long().clone()
        buf, buf2 = ExtBuffers(t, PATHS_LEN, self.dev), ExtBuffers(t, PATHS_LEN, self.dev)
        ext_prep(self, buf, tok, par, nl)
        pred, taps = self._forward(buf.toks, is_draft=False, harvest=False, depth=buf.depth, paths=buf.paths,
                                   taps=self._rt_taps)
        pred, taps = pred.clone(), taps.clone()
        ext_accept(self, buf, pred)
        self._restore(saved)

        def round_with(fused):
            def run():
                self.ext_fused = fused
                self._round_external(k, dd, total, nl)
            return run

        def book_fused():
            ext_prep(self, buf2, tok, par, nl)
            ext_accept(self, buf2, pred)
            kv_move_seq(self._kv_ptrs, self.kc[0], self.kn[0], buf2.src, buf2.dst, self.L)

        def book_torch():
            toks, parents, _, depth, anc = prep_torch(self, tok, par, nl)
            _, _, _, src, dst = accept_torch(self, toks, parents, pred, depth, anc)
            kv_move_seq(self._kv_ptrs, self.kc[0], self.kn[0], src, dst, self.L)

        parts = {
            "ext_round_fused": round_with(True),
            "ext_round_torch": round_with(False),
            "ext_tree": lambda: self._rt.tree(k, dd, total),
            "ext_verify": lambda: self._forward(buf.toks, is_draft=False, harvest=False, depth=buf.depth,
                                                paths=buf.paths, taps=self._rt_taps),
            "ext_advance": lambda: self._rt.advance(taps.index_select(0, buf.path), buf.emit, buf.nacc),
            "ext_book_fused": book_fused,
            "ext_book_torch": book_torch,
        }
        out = {}
        try:
            for name, fn in parts.items():
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        fn()
                        self._restore(saved)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                self._restore(saved)
                g.replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(iters):
                    g.replay()
                e1.record()
                torch.cuda.synchronize()
                out[name] = round(e0.elapsed_time(e1) / iters, 3)
                self._restore(saved)
                del g
        finally:
            self.ext_fused = fused0
            self._restore(saved)
        return out
