"""TreeDecoder: lossless (greedy) speculative decoding with Token Recycling, prompt lookup, and opt-in EAGLE-3.

Each step verifies a T-node draft tree in one forward (tree_kernels.py), accepts the longest path whose tokens match
the model's own greedy predictions, emits it plus one more token, moves the accepted nodes' k/v into place and drafts
the next tree.

Default (`eagle=None`): drafts come from Token Recycling (Luo et al., 2024) + GPU prompt lookup, all inside one CUDA
graph per step.

Opt-in (`eagle=<Eagle3Drafter>`): target hidden states at layers `(2, L // 2, L - 3)` are tapped during the
CUDA-graphed verify pass and fed into the EAGLE-3 drafter, whose dynamic tree is merged with Token Recycling and
prompt-lookup branches into a deduplicated hybrid trie (<= 64 nodes). Because Token Recycling and prompt lookup stay
in the tree, a weak EAGLE draft cannot degrade below the model-free baseline.

The output is the greedy continuation of the target model: a drafted token is kept only if it equals the model's
argmax at that position. (Verification runs T tokens through BF16 GEMMs instead of GEMVs, so a near-tied argmax can
still flip, as with any change of kernel.)

Compressed cache (`turbo=<TurboQuantizer>`, evenly spaced codebook): the prefix is kept as TurboKV 4-bit codes + FP16
norms ([L, 2, Hkv, cap, d/2], k and v), and verification attends with exp 23's `turbo_tree_decode`. Each layer
writes the T nodes' BF16 k/v to a small tree block, quantizes it in one kernel (`quant_tree`: the exact TurboKV
codes, plus their decode in the rotated space) and attends over the prefix codes and the *quantized* tree block
under the ancestor mask. So node t sees exactly what the one-token turbo decode (quantize the new token, then
attend) would see after its ancestors were decoded one by one: tree speculation stays greedy-lossless w.r.t. the
turbo decode. After acceptance the accepted nodes' codes (path order) are appended at LEN.. LEN + depth; rejected
nodes are simply not copied (slots past the new length are never read). All of it is fixed-shape GPU work, so the
whole step still runs as one CUDA graph. `tree=[], pld=0` gives T = 1: a fused one-token turbo decoder.
"""
import torch

from experiments.exp_22_decode_speed import tree_kernels as tk
from experiments.exp_22_decode_speed.eagle3 import (
    HiddenStateTap,
    build_hybrid_tree,
    tap_layer_indices,
    tree_metadata,
)
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder


def default_template(size):
    """Static Token Recycling tree from rank probabilities measured on R1 traces (spec_tree_sim.py)."""
    from experiments.exp_22_decode_speed.spec_tree_sim import template
    p = [0.48, 0.12, 0.05, 0.03, 0.02, 0.015, 0.01, 0.008]
    return template(p, size)


class _GpuTrLookup:
    """Lazy row view over TreeDecoder's GPU Token Recycling table `A` for hybrid trie construction."""

    def __init__(self, table):
        self._table = table
        self._cache = {}

    def get(self, tok):
        tok = int(tok)
        if tok < 0 or tok >= self._table.shape[0]:
            return None
        row = self._cache.get(tok)
        if row is None:
            row = self._table[tok].tolist()
            self._cache[tok] = row
        return row


class TreeDecoder(FusedDecoder):
    def __init__(self, model, capacity, tree=None, ktop=8, recycle=True, pld=8, hist_capacity=None,
                 eagle=None, eagle_tokens=16, eagle_depth=5, eagle_top_k=8, turbo=None):
        """tree: Token Recycling template [(parent, rank)] (parent -1 = root, else an earlier template node);
        pld: length of the prompt-lookup chain added below the root (0 = none); hist_capacity: prompt + generated
        tokens searched by prompt lookup (default: max(capacity, 2M));
        eagle: optional Eagle3Drafter for hybrid EAGLE-3 + TR + PLD drafting (default None = TR + PLD only);
        turbo: a bigger_bird.attention.turbo_kv.TurboQuantizer (evenly spaced levels) to keep the cache as TurboKV codes."""
        tr_tmpl = list(tree if tree is not None else default_template(15))
        self.tr_tmpl = tr_tmpl
        self.eagle = eagle
        self.eagle_tokens = int(eagle_tokens) if eagle is not None else 0
        self.eagle_depth = int(eagle_depth) if eagle is not None else 0
        self.eagle_top_k = int(eagle_top_k) if eagle is not None else 0

        if eagle is None:
            tree_nodes = list(tr_tmpl)
            self.chain0, self.gamma = len(tree_nodes) + 1, pld
            for i in range(pld):                                # chain nodes: root -> c0 -> c1 -> ...
                tree_nodes.append((-1 if i == 0 else len(tree_nodes) - 1, 0))
            self.T = len(tree_nodes) + 1
        else:
            self.chain0, self.gamma = 1, pld
            self.T = 1 + self.eagle_tokens + len(tr_tmpl) + pld
            tree_nodes = []

        if self.T > 64:
            raise ValueError("tree of at most 64 nodes (64-bit ancestor masks)")
        # a step writes T tree slots past the cache and may emit up to depth + 1 tokens beyond the requested count
        if turbo is None:
            super().__init__(model, capacity + 2 * self.T)
        else:                                       # BF16 kall / vall hold only the tree block: [L, Hkv, T, d]
            super().__init__(model, self.T)
            self.capacity = capacity + 2 * self.T
        dev = self.hbuf.device
        T = self.T

        if eagle is None:
            parent = [-1] + [p + 1 for p, _ in tree_nodes]      # template parents are 0-based over non-root nodes
            rank = [0] + [r for _, r in tree_nodes]
            depth, anc, _ = tree_metadata(parent)
            self.maxdepth = max(depth)
        else:
            # Compute TR template depth bound so maxdepth covers EAGLE, TR, and PLD branches
            tr_depths = []
            for p, _ in tr_tmpl:
                tr_depths.append(1 if p == -1 else tr_depths[p] + 1)
            self.maxdepth = max([0, self.eagle_depth, pld] + tr_depths)
            parent = [-1] + [0] * (T - 1)
            rank = [0] * T
            depth, anc, _ = tree_metadata(parent)

        self.parent = torch.tensor(parent, dtype=torch.int32, device=dev)
        self.rank = torch.tensor(rank, dtype=torch.int32, device=dev)
        self.depth = torch.tensor(depth, dtype=torch.int32, device=dev)
        self.anc = torch.tensor(anc, dtype=torch.int64, device=dev)
        self.tok = torch.full((T,), -1, dtype=torch.int64, device=dev)
        self.tok[0] = 0
        V = self.head_w.shape[0]
        self.ktop, self.recycle = ktop, recycle
        self.A = torch.zeros(V, ktop, dtype=torch.int32, device=dev)
        self.H = torch.zeros(T, self.hidden, device=dev, dtype=self.dt)
        self.Q = torch.zeros(T, self.h * self.d, device=dev, dtype=self.dt)
        self.O = torch.zeros_like(self.Q)
        self.ACT = torch.zeros(T, self.inter, device=dev, dtype=self.dt)
        self.splits_t, self.split_len_t = tk.attn_splits_t(self.capacity, self.hk, dev)
        rp = max(16, 1 << (self.h // self.hk * T - 1).bit_length())
        self.pm_t = torch.empty(self.hk * self.splits_t * rp, device=dev, dtype=torch.float32)
        self.pl_t = torch.empty_like(self.pm_t)
        self.po_t = torch.empty(self.hk * self.splits_t * rp, self.d, device=dev, dtype=torch.float32)
        p = -(-V // tk.LaunchT.head["BN"])
        self.pv_t = torch.empty(T * p * ktop, device=dev, dtype=torch.float32)
        self.pi_t = torch.empty(T * p * ktop, device=dev, dtype=torch.int32)
        self.pred = torch.zeros(T, dtype=torch.int64, device=dev)
        self.path = torch.zeros(self.maxdepth + 1, dtype=torch.int32, device=dev)
        self.nacc = torch.zeros(1, dtype=torch.int32, device=dev)
        self.topk = torch.zeros(T, ktop, dtype=torch.int64, device=dev)
        self.hist = torch.zeros(hist_capacity or max(capacity, 1 << 21), dtype=torch.int64, device=dev)
        self.hlen = torch.zeros(1, dtype=torch.int64, device=dev)
        self.best = torch.zeros(1, dtype=torch.int64, device=dev)
        if self.embed_w is None:
            raise ValueError("TreeDecoder needs the embedding table on the GPU")
        if turbo is not None:
            self._init_turbo(turbo)

        # EAGLE-3 state: 3-layer hidden-state tap buffer + prefill hook on the target model
        self._tap_slots = {}
        self.tap_h = None
        self._prefill_tap = None
        if self.eagle is not None:
            if self.eagle._shared_embed is None:
                self.eagle.bind_embeddings(model.model.embed_tokens)
            self.tap_layers = tap_layer_indices(len(self.layers))
            for slot, layer_idx in enumerate(self.tap_layers):
                self._tap_slots.setdefault(layer_idx, []).append(slot)
            self.tap_h = torch.zeros(T, 3 * self.hidden, device=dev, dtype=self.dt)
            self._prefill_tap = HiddenStateTap(model, tap_layers=self.tap_layers, fc=self.eagle.fc).install()

    def _init_turbo(self, turbo):
        from experiments.exp_23_turbo_tree.kernel import evenly_spaced
        evenly_spaced(turbo.c_list)                 # raises for Lloyd-Max codebooks
        if self.d & (self.d - 1):
            raise ValueError("turbo tree decode needs a power-of-two head dim")
        dev, L, T, hk, d, cap = self.hbuf.device, len(self.layers), self.T, self.hk, self.d, self.capacity
        self.turbo = turbo
        self.codes = torch.zeros(L, 2, hk, cap, d // 2, dtype=torch.uint8, device=dev)
        self.norms = torch.zeros(L, 2, hk, cap, dtype=torch.float16, device=dev)
        self.kc, self.vc = [c[0] for c in self.codes], [c[1] for c in self.codes]
        self.kn, self.vn = [x[0] for x in self.norms], [x[1] for x in self.norms]
        self.out = torch.zeros(cap, dtype=torch.long, device=dev)
        self.t_codes = torch.zeros(L, 2, hk, T, d // 2, dtype=torch.uint8, device=dev)    # this step's tree block
        self.t_norms = torch.zeros(L, 2, hk, T, dtype=torch.float16, device=dev)
        self.t_rot = torch.zeros(2, hk, T, d, dtype=torch.float32, device=dev)
        self.t_len = torch.zeros(1, dtype=torch.long, device=dev)      # tree k/v go to block slots 0..T-1
        self.t_rotm = turbo.rot.float().contiguous().to(dev)
        self.t_edges = turbo.edges.float().contiguous().to(dev)
        self.t_cb = turbo.c.float().contiguous().to(dev)
        self.t_slots = torch.arange(self.maxdepth + 1, device=dev)

    def _turbo_layer(self, i, w):
        """Tree block k/v -> codes + rotated decode, then attention over prefix codes + quantized tree block."""
        from experiments.exp_23_turbo_tree.kernel import quant_tree, turbo_tree_decode
        T = self.T
        tk.qkv_rope_t(self.H, w["ln1"], w["qkv"], w["qkv_s"], self.inv_freq, self.position, self.t_len, self.depth,
                      self.Q, self.k[i], self.v[i], T, nq=self.h, nkv=self.hk, d=self.d, eps=self.eps,
                      rot_scale=self.rot_scale, fp8=w["qkv_s"] is not None)
        quant_tree(self.k[i], self.v[i], self.t_rotm, self.t_edges, self.t_cb, self.t_codes[i], self.t_norms[i],
                   self.t_rot)
        o = turbo_tree_decode(self.Q.view(T, self.h, self.d), self.kc[i], self.kn[i], self.vc[i], self.vn[i],
                              self.turbo.c_list, self.t_rotm, scale=w["scaling"], n=self.length,
                              tree_k=self.t_rot[0], tree_v=self.t_rot[1], anc=self.anc, tree_rotated=True)
        self.O.view(T, self.h, self.d).copy_(o)

    def _append_turbo(self):
        """Append the accepted path's codes (PATH[0..NACC)) at slots LEN.. (before `advance` moves LEN). Entries of
        PATH past NACC are stale but valid node indices; they land past the new length and are overwritten later."""
        idx = self.path.long()
        slots = self.length + self.t_slots
        self.codes.index_copy_(3, slots, self.t_codes.index_select(3, idx))
        self.norms.index_copy_(3, slots, self.t_norms.index_select(3, idx))

    def close(self):
        if self._prefill_tap is not None:
            self._prefill_tap.remove()
            self._prefill_tap = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @torch.inference_mode()
    def set_history(self, ids):
        """Prompt tokens for prompt lookup (call before feeding the first generated token)."""
        ids = torch.as_tensor(ids, dtype=torch.int64).flatten()
        if ids.numel() + 1 > self.hist.numel():
            raise ValueError("prompt longer than hist_capacity")
        self.hist[:ids.numel()].copy_(ids)
        self.hlen.fill_(ids.numel())

    @torch.inference_mode()
    def load(self, cache, prompt_len, first_token, tapped_hidden=None):
        """Load a prefilled KV cache and prime the EAGLE-3 drafter (if enabled and tapped states are available)."""
        if self.eagle is not None:
            self.eagle.reset_kv()
            if tapped_hidden is None:
                for tap in (self._prefill_tap, getattr(self.model, "_eagle_prefill_tap", None)):
                    if tap is not None and tap.has_data():
                        tapped_hidden = tap.get(clear=True)
                        break
            hl = int(self.hlen)
            if tapped_hidden is not None and hl > 0 and tapped_hidden.shape[1] == hl:
                shifted = torch.cat((
                    self.hist[1:hl],
                    torch.tensor([int(first_token)], device=self.hist.device, dtype=torch.int64),
                )).unsqueeze(0)
                self.eagle.prefill(tapped_hidden, shifted)
        super().load(cache, prompt_len, first_token)

    def _draft_hybrid(self):
        """Build a deduplicated hybrid trie (EAGLE-3 + PLD + TR) and load it into the GPU tree buffers."""
        root = int(self.tok[0])
        e_tree = None
        if self.eagle is not None and self.eagle.last_hidden is not None and self.eagle_tokens > 0:
            e_tree = self.eagle.draft_tree(
                root, total_tokens=self.eagle_tokens, depth=self.eagle_depth, top_k=self.eagle_top_k,
            )
        pld_chain = []
        if self.gamma:
            self.best.zero_()
            tk.pld_search(self.hist, self.hlen, self.best)
            key = int(self.best)
            self.best.zero_()
            if key > 0:
                j = key & 0xFFFFFFFF
                hl = int(self.hlen)
                if j + 1 < hl:
                    pld_chain = self.hist[j + 1:min(j + 1 + self.gamma, hl)].tolist()
        tr_view = _GpuTrLookup(self.A) if self.tr_tmpl else None
        toks, parents, _ = build_hybrid_tree(
            root,
            eagle_tree=e_tree,
            tr_table=tr_view,
            tr_tmpl=self.tr_tmpl,
            pld_chain=pld_chain,
            max_nodes=self.T,
            max_depth=self.maxdepth,
            eagle_budget=self.eagle_tokens if (self.tr_tmpl or self.gamma) else (self.T - 1),
        )
        # Pad unused slots with tok = -1 (ignored by _accept and _advance)
        pad = self.T - len(toks)
        if pad > 0:
            toks.extend([-1] * pad)
            parents.extend([0] * pad)
        depths, anc_i64, _ = tree_metadata(parents)
        dev = self.tok.device
        self.tok.copy_(torch.tensor(toks, dtype=torch.int64, device=dev))
        self.parent.copy_(torch.tensor(parents, dtype=torch.int32, device=dev))
        self.depth.copy_(torch.tensor(depths, dtype=torch.int32, device=dev))
        self.anc.copy_(torch.tensor(anc_i64, dtype=torch.int64, device=dev))
        tk.embed_t(self.tok, self.embed_w, self.H, self.T)
        self.token.copy_(self.tok[:1].view(1, 1))

    def _draft(self):
        if self.eagle is not None:
            self._draft_hybrid()
            return
        if self.gamma:
            tk.pld_search(self.hist, self.hlen, self.best)
        tk.draft(self.tok, self.parent, self.rank, self.A, self.T, self.hist, self.hlen, self.best, self.chain0,
                 self.gamma)
        tk.embed_t(self.tok, self.embed_w, self.H, self.T)

    @torch.inference_mode()
    def feed(self, token, append=True):
        """Set the next input token; `append`: also add it to the prompt-lookup history."""
        self.token.fill_(token)
        self.tok[0] = token
        if append:
            self.hist[int(self.hlen)] = token
            self.hlen += 1
        self._draft()

    def _verify_step(self):
        T, g = self.T, self.h // self.hk
        fp8 = self.w[0]["qkv_s"] is not None
        for i, w in enumerate(self.w):
            if self.eagle is not None:
                for slot in self._tap_slots.get(i, ()):
                    self.tap_h[:, slot * self.hidden:(slot + 1) * self.hidden].copy_(self.H)
            if self.turbo is not None:
                self._turbo_layer(i, w)
            else:
                tk.qkv_rope_t(self.H, w["ln1"], w["qkv"], w["qkv_s"], self.inv_freq, self.position, self.length,
                              self.depth, self.Q, self.k[i], self.v[i], T, nq=self.h, nkv=self.hk, d=self.d,
                              eps=self.eps, rot_scale=self.rot_scale, fp8=fp8)
                tk.attention_t(self.Q, self.k[i], self.v[i], self.length, self.anc, self.pm_t, self.pl_t, self.po_t,
                               self.O, T, splits=self.splits_t, split_len=self.split_len_t, groups=g,
                               scale=w["scaling"])
            tk.gemv_residual_t(self.O, w["o"], w["o_s"], self.H, T, "o", fp8=fp8)
            tk.gate_up_t(self.H, w["ln2"], w["gu"], w["gu_s"], self.ACT, T, eps=self.eps, fp8=fp8)
            tk.gemv_residual_t(self.ACT, w["dn"], w["dn_s"], self.H, T, "down", fp8=fp8)
        tk.head_t(self.H, self.norm_w, self.head_w, self.pv_t, self.pi_t, self.pred, self.topk, T, eps=self.eps)
        tk.accept(self.tok, self.parent, self.pred, T, self.path, self.nacc, self.out, self.step_i, self.hist,
                  self.hlen, self.maxdepth)
        if self.turbo is not None:
            self._append_turbo()
        else:
            tk.compact(self.kall, self.vall, self.length, self.path, self.nacc, self.maxdepth)
        tk.advance(self.tok, self.topk, self.A, T, self.nacc, self.out, self.step_i, self.length, self.position,
                   self.hlen, recycle=self.recycle)
        if self.eagle is None:
            self._draft()
            self.token.copy_(self.tok[:1].view(1, 1))

    def _eagle_update_and_draft(self):
        n = int(self.nacc)
        step_after = int(self.step_i)
        path_idx = self.path[:n].long()
        acc_h = self.tap_h.index_select(0, path_idx).unsqueeze(0)
        acc_next = self.out[step_after - n:step_after].unsqueeze(0)
        self.eagle.advance(acc_h, acc_next)
        self._draft_hybrid()

    def step(self):
        self._verify_step()
        if self.eagle is not None:
            self._eagle_update_and_draft()

    def _bufs(self):
        bufs = (self.length, self.position, self.token, self.step_i, self.tok, self.H, self.A, self.hist, self.hlen,
                self.best)
        if self.eagle is not None:
            return bufs + (self.parent, self.depth, self.anc)
        return bufs

    def _state(self):
        return [t.clone() for t in self._bufs()]

    def _restore(self, saved):
        for t, x in zip(self._bufs(), saved):
            t.copy_(x)

    @torch.inference_mode()
    def capture(self):
        """Capture the verify step (plus model-free drafting when `eagle is None`) as one CUDA graph."""
        if self.eagle is None:
            return super().capture()
        saved = self._state()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._verify_step()
                self._restore(saved)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._verify_step()
        self._restore(saved)

    @torch.inference_mode()
    def run(self, steps, graph=True):
        if graph and self.graph is None:
            self.capture()
        for _ in range(steps):
            if self.eagle is None:
                self.graph.replay() if graph else self.step()
            else:
                self.graph.replay() if graph else self._verify_step()
                self._eagle_update_and_draft()

    @torch.inference_mode()
    def rewind(self, r):
        super().rewind(r)
        self.hlen.sub_(r)
        if self.eagle is not None:
            self.eagle.rewind(r)

    @torch.inference_mode()
    def generate(self, max_tokens, eos=(), block=4, graph=True):
        """Greedy tokens until one is in `eos` (kept) or `max_tokens`. Returns (tokens, verify steps run)."""
        start, steps, toks = int(self.step_i), 0, []
        eos = set(eos)
        while len(toks) < max_tokens:
            # each step emits <= maxdepth + 1 tokens and needs T free slots: never run past the buffers
            room = (self.capacity - int(self.length) - self.T) // (self.maxdepth + 1)
            if room < 1:
                raise ValueError("TreeDecoder buffer full")
            b = max(1, min(block, room, -(-(max_tokens - len(toks)) // (self.maxdepth + 1)) if steps else block))
            self.run(b, graph)
            steps += b
            end = int(self.step_i)
            toks = self.out[start:end].tolist()
            if eos.intersection(toks):
                break
        cut = next((j + 1 for j, t in enumerate(toks) if t in eos), min(len(toks), max_tokens))
        if len(toks) > cut:
            self.rewind(len(toks) - cut)
            self.feed(toks[cut - 1], append=False)
        return toks[:cut], steps


@torch.inference_mode()
def turbo_tree_prefill(model, input_ids, max_new, bits=4, **tree_kw):
    """Eager HF prefill into a bigger_bird.attention.turbo_kv.TurboKVCache (exact attention, codes stored), then a TreeDecoder
    over those codes (`tree_kw`: tree / pld / eagle ... ; `tree=[], pld=0` = fused one-token turbo decode).
    Returns (decoder, first generated token); the first token is already fed. Same semantics as
    bigger_bird.attention.graph_decode.graph_prefill(..., turbo_bits=bits) with the stock StaticDecoder."""
    from bigger_bird.attention.turbo_kv import TurboKVCache
    n = input_ids.shape[1]
    cache = TurboKVCache(model, n + 8, bits)
    pos = torch.arange(n, device=input_ids.device)[None]
    out = model(input_ids=input_ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first = int(out.logits[0, -1].argmax())
    dec = TreeDecoder(model, n + max_new + 8, turbo=cache.layers[0].q, **tree_kw)
    dec.set_history(input_ids[0])
    dec.load(cache, n, first)
    return dec, first


@torch.inference_mode()
def turbo_tree_generate(model, input_ids, max_new, eos=(), bits=4, block=4, graph=True, **tree_kw):
    """Greedy generation over a TurboKV cache with tree speculation. Returns (tokens incl. the first, verify steps)."""
    dec, first = turbo_tree_prefill(model, input_ids, max_new, bits, **tree_kw)
    if first in set(eos) or max_new <= 1:
        return [first], 0
    toks, steps = dec.generate(max_new - 1, eos, block, graph)
    dec.close()
    return [first] + toks, steps
