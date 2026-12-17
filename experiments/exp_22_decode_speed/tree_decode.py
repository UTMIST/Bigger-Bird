"""TreeDecoder: lossless (greedy) speculative decoding with Token Recycling drafts, one CUDA graph per step.

Each step verifies a T-node draft tree in one forward (tree_kernels.py), accepts the longest path whose tokens match
the model's own greedy predictions, emits it plus one more token, moves the accepted nodes' k/v into place and drafts
the next tree, all on the GPU. Drafts come from Token Recycling (Luo et al., 2024): A[v] holds the top-k tokens the
model predicted after its latest verified occurrence of token v (every verified node is recycled, accepted or not),
and the tree expands A along a static template (spec_tree_sim.template). A persists across prompts.

The output is the greedy continuation of the target model: a drafted token is kept only if it equals the model's
argmax at that position. (Verification runs T tokens through BF16 GEMMs instead of GEMVs, so a near-tied argmax can
still flip, as with any change of kernel.)
"""
import torch

from experiments.exp_22_decode_speed import tree_kernels as tk
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder


def default_template(size):
    """Static Token Recycling tree from rank probabilities measured on R1 traces (spec_tree_sim.py)."""
    from experiments.exp_22_decode_speed.spec_tree_sim import template
    p = [0.48, 0.12, 0.05, 0.03, 0.02, 0.015, 0.01, 0.008]
    return template(p, size)


class TreeDecoder(FusedDecoder):
    def __init__(self, model, capacity, tree=None, ktop=8, recycle=True, pld=8, hist_capacity=None):
        """tree: Token Recycling template [(parent, rank)] (parent -1 = root, else an earlier template node);
        pld: length of the prompt-lookup chain added below the root (0 = none); hist_capacity: prompt + generated
        tokens searched by prompt lookup (default: max(capacity, 2M))."""
        tree = list(tree if tree is not None else default_template(15))
        self.chain0, self.gamma = len(tree) + 1, pld
        for i in range(pld):                                # chain nodes: root -> c0 -> c1 -> ...
            tree.append((-1 if i == 0 else len(tree) - 1, 0))
        self.T = len(tree) + 1
        if self.T > 64:
            raise ValueError("tree of at most 64 nodes (64-bit ancestor masks)")
        # a step writes T tree slots past the cache and may emit up to depth + 1 tokens beyond the requested count
        super().__init__(model, capacity + 2 * self.T)
        dev = self.hbuf.device
        T = self.T
        parent = [-1] + [p + 1 for p, _ in tree]            # template parents are 0-based over non-root nodes
        rank = [0] + [r for _, r in tree]
        depth = [0] * T
        anc = [1] * T
        for t in range(1, T):
            depth[t] = depth[parent[t]] + 1
            anc[t] = anc[parent[t]] | (1 << t)
        self.maxdepth = max(depth)
        self.parent = torch.tensor(parent, dtype=torch.int32, device=dev)
        self.rank = torch.tensor(rank, dtype=torch.int32, device=dev)
        self.depth = torch.tensor(depth, dtype=torch.int32, device=dev)
        self.anc = torch.tensor([a - (1 << 64) if a >= 1 << 63 else a for a in anc], dtype=torch.int64, device=dev)
        self.tok = torch.zeros(T, dtype=torch.int64, device=dev)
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

    @torch.inference_mode()
    def set_history(self, ids):
        """Prompt tokens for prompt lookup (call before feeding the first generated token)."""
        ids = torch.as_tensor(ids, dtype=torch.int64).flatten()
        if ids.numel() + 1 > self.hist.numel():
            raise ValueError("prompt longer than hist_capacity")
        self.hist[:ids.numel()].copy_(ids)
        self.hlen.fill_(ids.numel())

    def _draft(self):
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

    def step(self):
        T, g = self.T, self.h // self.hk
        fp8 = self.w[0]["qkv_s"] is not None
        for i, w in enumerate(self.w):
            tk.qkv_rope_t(self.H, w["ln1"], w["qkv"], w["qkv_s"], self.inv_freq, self.position, self.length,
                          self.depth, self.Q, self.k[i], self.v[i], T, nq=self.h, nkv=self.hk, d=self.d, eps=self.eps,
                          rot_scale=self.rot_scale, fp8=fp8)
            tk.attention_t(self.Q, self.k[i], self.v[i], self.length, self.anc, self.pm_t, self.pl_t, self.po_t,
                           self.O, T, splits=self.splits_t, split_len=self.split_len_t, groups=g, scale=w["scaling"])
            tk.gemv_residual_t(self.O, w["o"], w["o_s"], self.H, T, "o", fp8=fp8)
            tk.gate_up_t(self.H, w["ln2"], w["gu"], w["gu_s"], self.ACT, T, eps=self.eps, fp8=fp8)
            tk.gemv_residual_t(self.ACT, w["dn"], w["dn_s"], self.H, T, "down", fp8=fp8)
        tk.head_t(self.H, self.norm_w, self.head_w, self.pv_t, self.pi_t, self.pred, self.topk, T, eps=self.eps)
        tk.accept(self.tok, self.parent, self.pred, T, self.path, self.nacc, self.out, self.step_i, self.hist,
                  self.hlen, self.maxdepth)
        tk.compact(self.kall, self.vall, self.length, self.path, self.nacc, self.maxdepth)
        tk.advance(self.tok, self.topk, self.A, T, self.nacc, self.out, self.step_i, self.length, self.position,
                   self.hlen, recycle=self.recycle)
        self._draft()
        self.token.copy_(self.tok[:1].view(1, 1))

    def _bufs(self):
        return (self.length, self.position, self.token, self.step_i, self.tok, self.H, self.A, self.hist, self.hlen,
                self.best)

    def _state(self):
        return [t.clone() for t in self._bufs()]

    def _restore(self, saved):
        for t, x in zip(self._bufs(), saved):
            t.copy_(x)

    @torch.inference_mode()
    def run(self, steps, graph=True):
        if graph and self.graph is None:
            self.capture()
        for _ in range(steps):
            self.graph.replay() if graph else self.step()

    @torch.inference_mode()
    def rewind(self, r):
        super().rewind(r)
        self.hlen.sub_(r)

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
