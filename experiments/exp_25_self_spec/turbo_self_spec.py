"""Lossless greedy self-speculative decoding entirely on the 4-bit TurboKV cache (batch 1, training-free).

The model drafts for itself with landmark sparse attention (exp 24) over the same 4-bit cache it verifies with, so
self-drafting fits at 1M tokens on one H100 (a BF16 cache would need ~128 GB). One round, gamma = G:

  1. Draft: G one-token steps from the pending token t0 with `turbo_decode_landmark` (sink + window + top chunks +
     landmark tail). Each step writes its token's codes at the next slot, like a normal decode step, so later draft
     steps see the earlier drafts. Gives d1 .. dG.
  2. Rewind length / position / step to the round start L0 (the draft codes are now past the end: garbage).
  3. Verify: one forward over [t0, d1 .. dG] (T = G + 1 rows). Per layer the T new k/v are quantized
     (exp 23 `quant_tree`), their codes written at slots L0 .. L0 + G (overwriting the drafts'), and
     causal_kernel.causal_decode attends row t over the cache keys [0, L0 + t]. Row t therefore sees exactly what
     the one-token step at position L0 + t sees (every earlier token quantized, its own k/v quantized). On CUDA it
     also computes it with the same arithmetic: the plain step ("plain_tree") is the same forward with T = 1, every
     linear / RMSNorm runs through row-count-invariant kernels (fp8_rows.py) and the attention kernel's splits, tiles
     and GEMM shapes do not depend on T, so verify row t is bit-identical to the plain step and the speculative
     output equals plain greedy token for token (gamma + 1 <= 16). The torch backend (FP32 reference attention) and
     the older exp 23 path (causal=False: `turbo_tree_decode`, prefix + FP32 block split) are lossless only up to
     floating-point near-ties.
  4. Accept a = the leading run of d_{i+1} == argmax row i. Emit argmax rows 0 .. a (a + 1 tokens); the next input is
     argmax row a.
  5. Commit / roll back: length := L0 + a + 1. That is the whole rollback for the codes: slots >= length are never
     read, and the next round overwrites them before reading. Landmark state is the only derived state:
     invariant "every chunk holding a token < length has the summary of exactly its tokens < length". A commit can
     only break it in the chunks holding [L0, L0 + a + 1) (G + 1 <= C, so at most two): the chunk of L0 (it was last
     summarized with draft codes, or earlier rejected tokens, in its tail) and the chunk of the new last token. Both
     are re-summarized from the committed codes (`landmark_summarize(n=...)` rebuilds a chunk from scratch). Draft
     steps never summarize: they write only into window chunks, and the landmark kernel reads summaries of chunks
     before the window only. Stale summaries of chunks >= length are never read and are rebuilt when a commit
     reaches them.

All of 1-5 is fixed-shape GPU work with the length / position / step counters in GPU tensors, so one round is one
CUDA graph replay (no host sync per round). Plain decoding: "plain_tree" (gamma = PLAIN_TREE; the lossless
reference, and the faster plain step at long context) or "plain" (bigger_bird.attention.graph_decode.StaticDecoder's turbo_decode
step on the same buffers; a second baseline whose kernel rounds differently, so it can part ways with both at a
near-tie). Plain steps do not keep the summaries, so the first speculative block after plain steps re-summarizes
from where they started.

Backends: "triton" (CUDA: turbo_decode / turbo_decode_landmark / landmark_summarize / quant_tree / causal_decode,
CUDA graphs; FP8 weights (bigger_bird.runtime.fp8) on the verify's few rows go through fp8_rows.py instead of FP8Linear's
dequantize-then-GEMM) and "torch" (any device, eager, the PyTorch references; used by the CPU tests).

    dec = TurboSelfSpec.from_prefill(model, ids, max_new, landmark={...}, gamma=(2, 4))
    toks, info = dec.generate(256, eos, gamma=4)          # speculative
    dec.rewind_to(start); toks_ref, _ = dec.generate(256, eos, gamma=0)   # plain one-token turbo greedy
"""
import math
import time

import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from bigger_bird.attention.turbo_kv import TurboKVCache, landmark_config, landmark_decode_ref, landmark_summarize_ref, rotated

try:
    from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode, turbo_decode_landmark
    from experiments.exp_23_turbo_tree.kernel import evenly_spaced, quant_tree, turbo_tree_decode
    from experiments.exp_25_self_spec.fp8_rows import linear as _linear, mlp as _mlp, rms_rows
    from experiments.exp_25_self_spec.causal_kernel import TPAD, causal_decode
except ModuleNotFoundError as e:          # no Triton (CPU): backend "torch" only
    if e.name != "triton":
        raise
    landmark_summarize = turbo_decode = turbo_decode_landmark = quant_tree = turbo_tree_decode = None
    causal_decode, TPAD = None, 16
    evenly_spaced = rms_rows = None
    _linear, _mlp = (lambda m, x, invariant=False: m(x)), (lambda m, x, invariant=False: m(x))


def dense_ref(quant, q, kc, kn, vc, vn, n, scale, block=None, chunk=65536):
    """PyTorch reference (FP32 math): q [T, H, d] (unrotated) over cached tokens [0, n), plus an optional block
    (yk, yv) [Hkv, T, d] of the T rows' own k/v in the rotated space under a causal mask. -> [T, H, d] in q's dtype.
    The prefix is processed in `chunk`-token pieces with an online softmax (bounded memory at 1M tokens)."""
    t, h, d = q.shape
    hk = kc.shape[0]
    rot = quant.rot.to(q.device).float()
    qr = (q.float() @ rot).view(t, hk, h // hk, d)
    m = torch.full((t, hk, h // hk, 1), -float("inf"), device=q.device)
    den = torch.zeros_like(m)
    num = torch.zeros(t, hk, h // hk, d, device=q.device)

    def add(yk, yv, keep=None):
        nonlocal m, den, num
        s = scale * torch.einsum("thgd,hnd->thgn", qr, yk)
        if keep is not None:
            s = s.masked_fill(~keep[:, None, None], -float("inf"))
        m2 = torch.maximum(m, s.amax(-1, keepdim=True))
        a, p = torch.exp(m - m2), torch.exp(s - m2)
        den = den * a + p.sum(-1, keepdim=True)
        num = num * a + torch.einsum("thgn,hnd->thgd", p, yv)
        m = m2

    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        add(rotated(quant, kc[:, s0:s1], kn[:, s0:s1]), rotated(quant, vc[:, s0:s1], vn[:, s0:s1]))
    if block is not None:
        add(block[0].float(), block[1].float(), torch.ones(t, t, dtype=torch.bool, device=q.device).tril())
    out = (num / den).reshape(t, h, d) @ rot.T
    return out.to(q.dtype)


PLAIN_TREE = -1          # `gamma` value for plain one-token decoding through exp 23's kernel


class TurboSelfSpec:
    """Plain and self-speculative greedy decoding over one set of TurboKV buffers (see the module doc)."""

    def __init__(self, model, capacity, quant, landmark=None, gamma=(4,), buffers=None, backend="auto",
                 exact_codes=False, stock_encode=False, invariant=None, causal=None, log_margins=False,
                 read_kernel="triton"):
        """capacity: cache slots (prompt + generated + max(gamma) + 1 of verify slack). quant: the cache's
        TurboQuantizer. landmark: exp 24 config for the draft (bigger_bird.attention.turbo_kv.LANDMARK keys). gamma: the draft
        lengths to support (one CUDA graph each). buffers: (kc, kn, vc, vn) per-layer lists to adopt instead of
        allocating (a prefilled TurboKVCache's). Quantizer: on CUDA every new token (plain, draft, verify) goes
        through exp 23's one-kernel quant_tree; stock_encode=True makes one-token steps use TurboQuantizer.encode
        (StaticDecoder's turbo step exactly) and, with exact_codes=True, the verify block too (diagnostics:
        quant_tree and encode differ in < 1e-3 of codes, FP32 sums in another order).
        invariant (default: on with the Triton backend): plain steps and the verify run every linear (FP8 or BF16
        weights, lm_head included) and RMSNorm through the row-count-invariant kernels of fp8_rows.py, so a verify
        row computes bit-identical projections / norms to the plain step; only the attention kernels (prefix /
        block split) differ, in FP32 rounding. Draft steps keep the stock modules.
        causal (default: on with the Triton backend): the verify and the "plain_tree" step attend with
        causal_kernel.causal_decode (the rows' codes written first, row t reads keys [0, L0 + t] from the cache with
        T-independent splits / tiles / GEMM shapes), so with `invariant` a verify row is bit-identical to the plain
        one-token step at its position (gamma + 1 <= 16). Off: exp 23's turbo_tree_decode (FP32 block split).
        log_margins: plain steps also record the top1 - top2 logit margin of each token in `margins`.
        read_kernel (with causal): "triton" (causal_kernel.causal_decode, default) or "cuda" (fast_read.py's
        fast_causal_decode: CUDA mma kernel, same contract and row invariance, faster full-cache read on an H100)."""
        cfg = model.config
        self.model, self.layers, self.quant = model, model.model.layers, quant
        self.hk, self.h = cfg.num_key_value_heads, cfg.num_attention_heads
        attn0 = self.layers[0].self_attn
        self.d = getattr(getattr(attn0, "_rd_base", attn0), "head_dim", None) or cfg.hidden_size // self.h
        self.dev = dev = model.lm_head.weight.device
        self.lm = landmark_config(landmark)
        self.C = self.lm["C"]
        self.gammas = sorted({int(g) for g in ((gamma,) if isinstance(gamma, int) else gamma)} - {0})
        gmax = max(self.gammas, default=0)
        if gmax + 1 > min(self.C, 64):
            raise ValueError("gamma + 1 must be <= landmark C and <= 64 (one verify block, at most two chunks)")
        if backend == "auto":
            backend = "triton" if dev.type == "cuda" and turbo_decode is not None else "torch"
        if backend == "triton":
            if turbo_decode is None or dev.type != "cuda":
                raise ValueError("backend 'triton' needs CUDA and Triton")
            evenly_spaced(quant.c_list)                 # exp 23's kernel: evenly spaced codebook only
        self.backend, self.exact_codes, self.stock_encode = backend, exact_codes, stock_encode
        self.invariant = backend == "triton" if invariant is None else invariant
        if self.invariant and backend != "triton":
            raise ValueError("invariant kernels need the Triton backend")
        self.causal = backend == "triton" if causal is None else causal
        if self.causal and (backend != "triton" or gmax + 1 > TPAD):
            raise ValueError("causal attention needs the Triton backend and gamma + 1 <= 16")
        if read_kernel not in ("triton", "cuda") or (read_kernel == "cuda" and not self.causal):
            raise ValueError("read_kernel: 'triton' or 'cuda' (the latter with causal attention)")
        self.read_kernel = read_kernel
        if read_kernel == "cuda":
            from experiments.exp_25_self_spec.fast_read import fast_causal_decode
            self._causal_read = fast_causal_decode
        else:
            self._causal_read = causal_decode
        self.capacity = capacity
        hk, d = self.hk, self.d
        if buffers is None:
            codes = lambda: [torch.zeros(hk, capacity, d // 2, dtype=torch.uint8, device=dev) for _ in self.layers]
            norms = lambda: [torch.zeros(hk, capacity, dtype=torch.float16, device=dev) for _ in self.layers]
            self.kc, self.kn, self.vc, self.vn = codes(), norms(), codes(), norms()
        else:
            self.kc, self.kn, self.vc, self.vn = (list(b) for b in buffers)
            if self.kc[0].shape[1] < capacity:
                raise ValueError("adopted buffers smaller than capacity")
        nc = -(-capacity // self.C)
        self.mk = [torch.zeros(hk, nc, d, dtype=torch.uint8, device=dev) for _ in self.layers]
        self.mv = [torch.zeros_like(x) for x in self.mk]
        z = lambda *s: torch.zeros(*s, dtype=torch.long, device=dev)
        self.length, self.position, self.step_i, self.token = z(1), z(1), z(1), z(1, 1)
        self.out = z(capacity + gmax + 1)
        self.root, self.L0, self.P0, self.S0 = z(1), z(1), z(1), z(1)
        self.rounds, self.acc_log = z(1), z(capacity + 1)
        self.margins = torch.zeros(capacity + gmax + 1, device=dev) if log_margins else None
        self.ar = torch.arange(gmax + 1, device=dev)
        self.anc = ((1 << (self.ar + 1)) - 1).to(torch.int64)                    # causal ancestor bits
        self.rot = quant.rot.float().contiguous().to(dev)
        self.edges, self.cb = quant.edges.float().contiguous().to(dev), quant.c.float().contiguous().to(dev)
        self.blk = {}                 # T -> quant_tree outputs (codes, norms, rotated decode) of the verify block
        self.scaling = []
        for layer in self.layers:
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            self.scaling.append(getattr(layer.self_attn, "scaling", None) or getattr(base, "scaling", None)
                                or 1 / math.sqrt(d))
        self.graphs = {}
        self.keep_logits, self.last_logits = False, None
        self.stale_from = None        # first position whose landmark summary plain steps left stale (CPU int)

    # ------------------------------------------------------------------------------------------------ setup / state
    @classmethod
    @torch.inference_mode()
    def from_prefill(cls, model, input_ids, max_new, landmark=None, gamma=(4,), bits=4, stage_above=262144,
                     position_offset=0, **kw):
        """Eager prefill of input_ids [1, n] into a TurboKVCache (codes staged on the CPU above `stage_above`
        tokens, as eval_facts.py / exp 24 do at 1M), then adopt its buffers (no copy) and set the first token.
        Returns (decoder, prefill seconds)."""
        n = input_ids.shape[1]
        gmax = max((gamma,) if isinstance(gamma, int) else tuple(gamma) or (0,))
        cap = n + max_new + gmax + 9
        cache = TurboKVCache(model, cap, bits, stage_on_cpu=n > stage_above)
        pos = torch.arange(position_offset, position_offset + n, device=input_ids.device)[None]
        sync = torch.cuda.synchronize if input_ids.is_cuda else (lambda: None)
        sync()
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        sync()
        prefill_s = time.perf_counter() - t0
        first = int(out.logits[0, -1].argmax())
        del out
        cache.after_prefill()                                   # staged codes -> GPU
        bufs = ([x.kc for x in cache.layers], [x.kn for x in cache.layers], [x.vc for x in cache.layers],
                [x.vn for x in cache.layers])
        dec = cls(model, cap, cache.layers[0].q, landmark, gamma, buffers=bufs, **kw)
        dec.start(n, position_offset + n, first)
        return dec, prefill_s

    @torch.inference_mode()
    def start(self, length, position, first_token):
        """The buffers hold `length` committed tokens: summarize them and set the pending token."""
        self.length.fill_(length)
        self.position.fill_(position)
        self.step_i.zero_()
        self.token.fill_(first_token)
        self.rounds.zero_()
        self._summarize(0, length)
        self.stale_from = None

    @torch.inference_mode()
    def rewind_to(self, step, token):
        """Back to `step` generated tokens (drop the later ones) with pending input `token`."""
        r = int(self.step_i) - step
        if r < 0:
            raise ValueError("cannot rewind forward")
        self.length.sub_(r)
        self.position.sub_(r)
        self.step_i.fill_(step)
        self.token.fill_(token)
        n = int(self.length)
        self._summarize(n - 1, n)              # the open chunk may hold dropped tokens
        if self.stale_from is not None and self.stale_from >= n:
            self.stale_from = None

    @torch.inference_mode()
    def feed(self, token):
        """Replace the pending input token (it is not in the cache yet; nothing else changes)."""
        self.token.fill_(token)

    @torch.inference_mode()
    def extend(self, ids, graph=True):
        """Append tokens to the cache, e.g. the next user turn of a chat. The pending token is dropped (pass it as
        ids[0] to keep it). Teacher-forced: each id in turn becomes the pending input of one "plain_tree" step, which
        writes its quantized k / v at the next slot exactly as the plain step (and hence, on CUDA, a verify row) at
        that position does, so the cache equals the one a generation that produced these ids would have committed.
        That is also what HF's eager TurboKVCache path computes for a multi-token append (TurboLayer.update: the
        block's own k / v quantized, causal mask), up to floating-point order. Landmark summaries: as for any plain
        steps, the run marks the appended chunks stale (`stale_from`) and the next speculative round re-summarizes
        them from the committed codes first. Generated-token slots `out[step_i]` advance by len(ids) (they hold the
        per-position predictions, unused). Returns the prediction after the last id, now the pending token."""
        ids = [int(x) for x in ids]
        if not ids:
            return int(self.token)
        if int(self.length) + len(ids) + max(self.gammas, default=0) + 1 > self.capacity:
            raise ValueError("TurboSelfSpec capacity exceeded")
        for x in ids:
            self.token.fill_(x)
            self.run(1, PLAIN_TREE, graph)
        return int(self.token)

    def _summarize(self, lo, hi):
        """Rebuild the summaries of the chunks holding tokens [lo, hi), over their tokens < hi (eager)."""
        lo = max(lo, 0)
        if hi <= lo:
            return
        for i in range(len(self.layers)):
            if self.backend == "triton":
                landmark_summarize(self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.mk[i], self.mv[i],
                                   self.quant.c_list, self.C, lo=lo, hi=hi)
            else:
                landmark_summarize_ref(self.quant, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.mk[i],
                                       self.mv[i], self.C, lo, hi)

    def _summarize_at(self, n):
        """Graph-safe: rebuild the chunk holding token n - 1 (n a 1-element GPU tensor), over tokens < n."""
        if self.backend == "triton":
            for i in range(len(self.layers)):
                landmark_summarize(self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.mk[i], self.mv[i],
                                   self.quant.c_list, self.C, n=n)
        else:
            m = int(n)
            self._summarize(m - 1, m)

    # ------------------------------------------------------------------------------------------------ model passes
    def _attend_one(self, i, q, draft):
        """q [H, d]; the step's own codes already written; attends over [0, length). -> [H, d]"""
        kc, kn, vc, vn, scale = self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.scaling[i]
        if self.backend == "triton":
            if draft:
                lm = self.lm
                return turbo_decode_landmark(q, kc, kn, vc, vn, self.mk[i], self.mv[i], self.quant.c_list, self.rot,
                                             scale=scale, C=lm["C"], budget=lm["budget"], sink=lm["sink"],
                                             window=lm["window"], tail=lm["tail"], n=self.length)
            return turbo_decode(q, kc, kn, vc, vn, self.quant.c_list, self.rot, scale=scale, n=self.length)
        n = int(self.length)
        if draft:
            return landmark_decode_ref(q, kc, kn, vc, vn, self.mk[i], self.mv[i], self.quant, scale, n, self.lm)
        return dense_ref(self.quant, q[None], kc, kn, vc, vn, n, scale)[0]

    def _verify_block(self, i, k, v, slots):
        """Quantize the verify rows' k / v [Hkv, T, d], write their codes at `slots`, return the rotated decode."""
        t = k.shape[1]
        if self.backend == "triton" and not (self.exact_codes and self.stock_encode):
            if t not in self.blk:
                hk, d = self.hk, self.d
                self.blk[t] = (torch.zeros(2, hk, t, d // 2, dtype=torch.uint8, device=self.dev),
                               torch.zeros(2, hk, t, dtype=torch.float16, device=self.dev),
                               torch.zeros(2, hk, t, d, dtype=torch.float32, device=self.dev))
            codes, norms, yr = self.blk[t]
            quant_tree(k.contiguous(), v.contiguous(), self.rot, self.edges, self.cb, codes, norms, yr)
            for j, (cc, nn) in enumerate(((self.kc[i], self.kn[i]), (self.vc[i], self.vn[i]))):
                cc.index_copy_(1, slots, codes[j])
                nn.index_copy_(1, slots, norms[j])
            return yr[0], yr[1]
        ys = []
        for x, cc, nn in ((k, self.kc[i], self.kn[i]), (v, self.vc[i], self.vn[i])):
            c, nrm = self.quant.encode(x)
            cc.index_copy_(1, slots, c)
            nn.index_copy_(1, slots, nrm)
            ys.append(rotated(self.quant, c, nrm))
        return ys[0], ys[1]

    def _forward(self, toks, kind, log_margin=False):
        """toks [T] at positions position .. + T - 1 -> greedy argmax per row [T]. kind: "plain" / "draft" (T = 1,
        write the token at slot `length` then length += 1) or "verify" (attend [0, length) + the quantized block,
        codes written at length .. length + T - 1, length unchanged)."""
        t = toks.shape[0]
        model = self.model.model
        inv = self.invariant and kind != "draft"          # the draft only has to be a good guess
        norm = (lambda m, x: rms_rows(m, x)) if inv else (lambda m, x: m(x))
        h = model.embed_tokens(toks.view(1, t))
        cos, sin = model.rotary_emb(h, (self.position + self.ar[:t]).view(1, t))
        slots = self.length + self.ar[:t]
        if kind != "verify":
            self.length.add_(1)
        for i, layer in enumerate(self.layers):
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            x = norm(layer.input_layernorm, h)
            q = _linear(base.q_proj, x, inv).view(1, t, self.h, self.d).transpose(1, 2)
            k = _linear(base.k_proj, x, inv).view(1, t, self.hk, self.d).transpose(1, 2)
            v = _linear(base.v_proj, x, inv).view(1, t, self.hk, self.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if kind == "verify":
                yk, yv = self._verify_block(i, k[0], v[0], slots)
                qt = q[0].transpose(0, 1)                                       # [T, H, d]
                if self.causal:
                    o = self._causal_read(qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.quant.c_list,
                                          self.rot, scale=self.scaling[i], length=self.length)
                elif self.backend == "triton":
                    o = turbo_tree_decode(qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], self.quant.c_list,
                                          self.rot, scale=self.scaling[i], n=self.length, tree_k=yk, tree_v=yv,
                                          anc=self.anc[:t], tree_rotated=True)
                else:
                    o = dense_ref(self.quant, qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], int(self.length),
                                  self.scaling[i], block=(yk, yv))
            else:
                self._write_one(i, k[0], v[0], slots)
                o = self._attend_one(i, q[0, :, 0], kind == "draft")[None]
            h = h + _linear(base.o_proj, o.reshape(1, t, -1), inv)
            h = h + _mlp(layer.mlp, norm(layer.post_attention_layernorm, h), inv)
        logits = _linear(self.model.lm_head, norm(model.norm, h), inv)[0]
        if self.keep_logits:                                          # diagnostics (eager calls only)
            self.last_logits = logits.float()
        if self.margins is not None and log_margin:                 # top1 - top2 logit (near-tie diagnostics)
            top = logits[-1].float().topk(2).values
            self.margins.index_copy_(0, self.step_i, (top[0] - top[1]).view(1))
        return logits.argmax(-1)

    def _write_one(self, i, k, v, slots):
        """A one-token step's quantize-and-store. Default on CUDA: exp 23's quant_tree (one kernel for k and v);
        stock_encode / torch: TurboQuantizer.encode (StaticDecoder's turbo step, ~12 small ops per vector)."""
        if self.backend == "triton" and not self.stock_encode:
            self._verify_block(i, k, v, slots)
            return
        for x, cc, nn in ((k, self.kc[i], self.kn[i]), (v, self.vc[i], self.vn[i])):
            c, nrm = self.quant.encode(x)
            cc.index_copy_(1, slots, c)
            nn.index_copy_(1, slots, nrm)

    def _step(self, kind):
        """One-token step (graph-capturable): consume `token`, emit the next into out[step_i]. kind "plain"
        (turbo_decode, StaticDecoder's step), "plain_tree" (the same step through exp 23's kernel with T = 1: the
        token's own quantized k / v as a one-node block; faster than turbo_decode at long context on an H100) or
        "draft" (landmark sparse attention)."""
        if kind == "plain_tree":
            nxt = self._forward(self.token.view(1), "verify", log_margin=True)
            self.length.add_(1)
        else:
            nxt = self._forward(self.token.view(1), kind, log_margin=kind == "plain")
        self.out.index_copy_(0, self.step_i, nxt)
        self.token.copy_(nxt.view(1, 1))
        self.position.add_(1)
        self.step_i.add_(1)

    def _drafts(self, gamma):
        """gamma landmark-sparse steps from the pending token -> d1 .. d_gamma [gamma]. Tests override this."""
        for _ in range(gamma):
            self._step("draft")
        return self.out.index_select(0, self.S0 + self.ar[:gamma])

    def _round(self, gamma):
        """One draft + verify + accept + commit round (graph-capturable; see the module doc)."""
        self.L0.copy_(self.length)
        self.P0.copy_(self.position)
        self.S0.copy_(self.step_i)
        self.root.copy_(self.token.view(1))
        drafts = self._drafts(gamma)
        self.length.copy_(self.L0)                    # rollback of the draft steps: their codes are past the end
        self.position.copy_(self.P0)
        self.step_i.copy_(self.S0)
        t = gamma + 1
        pred = self._forward(torch.cat([self.root, drafts]), "verify")       # [T]
        a = (drafts == pred[:gamma]).long().cumprod(0).sum().view(1)        # accepted drafts
        self.out.index_copy_(0, self.S0 + self.ar[:t], pred)                # rows > a are overwritten later
        self.token.copy_(pred.gather(0, a).view(1, 1))
        self.length.copy_(self.L0 + a + 1)
        self.position.copy_(self.P0 + a + 1)
        self.step_i.copy_(self.S0 + a + 1)
        self.acc_log.index_copy_(0, self.rounds, a)
        self.rounds.add_(1)
        # landmark rollback / commit: the chunk of L0 (over tokens < min(new length, its end)) and the chunk of the
        # new last token. Equal when the commit stays inside one chunk (then the second call is a no-op rebuild).
        self._summarize_at(torch.minimum(self.length, (self.L0 // self.C + 1) * self.C))
        self._summarize_at(self.length)

    # ------------------------------------------------------------------------------------------------ CUDA graphs
    def _fn(self, gamma):
        """gamma 0: plain step (turbo_decode); PLAIN_TREE (-1): plain step through exp 23's kernel; > 0: a round."""
        if gamma == PLAIN_TREE:
            return lambda: self._step("plain_tree")
        return (lambda: self._step("plain")) if gamma == 0 else (lambda: self._round(gamma))

    def _save(self):
        return [x.clone() for x in (self.length, self.position, self.step_i, self.token, self.rounds)]

    def _restore(self, saved):
        for x, y in zip((self.length, self.position, self.step_i, self.token, self.rounds), saved):
            x.copy_(y)
        n = int(self.length)
        self._summarize(n - 1, n)                     # warm-up rounds rebuilt the open chunk with garbage codes

    @torch.inference_mode()
    def capture(self, gamma):
        """Record one plain step (gamma 0) or one speculative round as a CUDA graph (warm-up runs restored)."""
        saved = self._save()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):                        # Triton autotune / compile and cuBLAS warm-up outside capture
                self._fn(gamma)()
                self._restore(saved)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._fn(gamma)()
        self._restore(saved)
        self.graphs[gamma] = g

    @torch.inference_mode()
    def run(self, n, gamma, graph=True):
        """n plain steps (gamma 0 or PLAIN_TREE) or n speculative rounds (gamma > 0)."""
        if gamma > 0 and self.stale_from is not None:
            self._summarize(self.stale_from, int(self.length))
            self.stale_from = None
        if gamma <= 0 and self.stale_from is None:
            self.stale_from = int(self.length)
        graph = graph and self.backend == "triton"
        if graph and gamma not in self.graphs:
            self.capture(gamma)
        for _ in range(n):
            self.graphs[gamma].replay() if graph else self._fn(gamma)()

    @torch.inference_mode()
    def generate(self, max_tokens, eos=(), gamma=0, block=None, graph=True):
        """Greedy tokens (after the pending one) until one is in `eos` (kept) or `max_tokens`; gamma 0 = plain
        one-token steps. Afterwards the cache ends right after the input that produced the last kept token, which
        is the pending input. Returns (tokens, info: verify rounds, accepted drafts per round, seconds)."""
        if gamma > 0 and gamma not in self.gammas:
            raise ValueError(f"gamma {gamma} not in {self.gammas}")
        eos = set(eos)
        start, r0 = int(self.step_i), int(self.rounds)
        per = max(gamma, 0) + 1
        block = block or (8 if gamma <= 0 else 4)
        room = lambda: self.capacity - int(self.length) - per
        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        toks = []
        while len(toks) < max_tokens:
            if room() < per:
                raise ValueError("TurboSelfSpec capacity exceeded")
            left = max_tokens - len(toks)
            b = max(1, min(block, -(-left // per) if gamma > 0 else left, room() // per))
            self.run(b, gamma, graph)
            toks = self.out[start:int(self.step_i)].tolist()
            if eos.intersection(toks):
                break
        sync()
        secs = time.perf_counter() - t0
        cut = next((j + 1 for j, x in enumerate(toks) if x in eos), min(len(toks), max_tokens))
        if len(toks) > cut:
            self.rewind_to(start + cut, toks[cut - 1])
        acc = self.acc_log[r0:int(self.rounds)].tolist() if gamma > 0 else []
        return toks[:cut], {"rounds": len(acc) if gamma > 0 else len(toks), "accepted": acc, "seconds": secs,
                            "emitted": len(toks)}

    # ------------------------------------------------------------------------------------------------ diagnostics
    @torch.inference_mode()
    def probe(self, s, history, first, nxt=(), kind="plain", backend=None, all_rows=False):
        """Logits at generated step s along `history` (tokens generated after `first`), without keeping any state
        change: kind "plain" -> the one-token step's logits [V]; "verify" -> row 0 of a verify forward whose block
        is [pending token] + nxt (all_rows: every row, [T, V]). backend "torch" uses FP32 reference attention. Codes [0, length) are as they are
        (the committed prefix must hold history[:s]); the probe rewrites the slots it decodes into."""
        saved = self._save()
        margins, self.margins = self.margins, None
        n0 = int(self.length) - int(self.step_i)
        old = self.backend
        try:
            self.length.fill_(n0 + s)
            self.position.add_(n0 + s - int(saved[0]))
            self.step_i.fill_(s)
            self.token.fill_(history[s - 1] if s else first)
            self.backend = backend or old
            self.keep_logits = True
            if kind == "plain":
                self._forward(self.token.view(1), "plain")
                return self.last_logits[-1]
            self._forward(torch.tensor([int(self.token)] + list(nxt), device=self.dev), "verify")
            return self.last_logits if all_rows else self.last_logits[0]
        finally:
            self.keep_logits, self.backend = False, old
            self.margins = margins
            for x, y in zip((self.length, self.position, self.step_i, self.token, self.rounds), saved):
                x.copy_(y)

    @torch.inference_mode()
    def time_parts(self, gammas, iters=20):
        """CUDA-graph ms of one plain step, one draft step and one verify forward of gamma + 1 rows (state restored).
        Separates where a round's time goes: round ~ gamma * draft + verify + commit."""
        saved = self._save()
        parts = {"plain": lambda: self._step("plain"), "draft": lambda: self._step("draft")}
        if self.backend == "triton":
            parts["plain_tree"] = lambda: self._step("plain_tree")
        for g in gammas:
            parts[f"verify{g + 1}"] = (lambda t: lambda: self._forward(self.token.view(1).repeat(t), "verify"))(g + 1)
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
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            ev[0].record()
            for _ in range(iters):
                g.replay()                         # plain / draft advance the length: room is checked by the caller
            ev[1].record()
            torch.cuda.synchronize()
            out[name] = ev[0].elapsed_time(ev[1]) / iters
            self._restore(saved)
            del g
        return out

    # ------------------------------------------------------------------------------------------------ test helpers
    def landmark_state(self):
        """(mk, mv) of every layer over the chunks holding committed tokens (what the rollback must keep exact)."""
        nc = -(-int(self.length) // self.C)
        return [(mk[:, :nc].clone(), mv[:, :nc].clone()) for mk, mv in zip(self.mk, self.mv)]

    def committed_codes(self):
        n = int(self.length)
        return [tuple(x[:, :n].clone() for x in (kc, kn, vc, vn))
                for kc, kn, vc, vn in zip(self.kc, self.kn, self.vc, self.vn)]
