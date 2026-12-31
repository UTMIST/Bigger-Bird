"""Exp 33: target forward with EAGLE-3 hidden-state taps, on exp 31's FastSpecDecoder state (imported, not modified).

`tapped_forward(dec, toks)` is FastSpecDecoder._forward_triton(is_draft=False, harvest=False) (the plain step / verify
forward: fused FP8 linears, 4-bit TurboKV quant-write, full-cache `fast_read` / `wg` / `multi_row_verify` read) that
also returns the hidden states entering the tapped layers. Same kernels, same order, so its argmax equals the plain
step's and the K / V it writes are the plain step's (checked by tests/test_exp33_taps.py and, per prompt, by the
token match against exp 31's own lossless speculative output in gen_data.py).

`TapSession` records (fed token, target argmax, taps) rows while teacher-forcing turns (`extend`, chunks of <= 16 rows,
as FastSpecDecoder.extend) and while decoding greedily (`decode`, one CUDA graph per step).
"""
import torch

TPAD = 16


def tap_layers_for(n_layers):
    """EAGLE-3 taps: hidden states entering layers (2, L // 2, L - 3)."""
    return (min(2, n_layers - 1), n_layers // 2, max(0, n_layers - 3))


def tapped_forward(dec, toks, tap_layers=None, topk=0, scorer=None):
    """toks [T] (T <= 16) at dec.length / dec.position -> (argmax [T], taps [T, 3, H]) and, with topk > 0, also the
    target's top-k logits (values [T, k] fp32, ids [T, k]) for soft-target distillation. Writes K / V like the plain
    step; does not advance any counter. scorer (far.FarScorer): the reads of scorer.layers also harvest exp 31's exact
    per-128-block max logits into scorer.buf (same kernel, same output) and scorer.add() accumulates them."""
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    from experiments.exp_31_fast_spec.fused_rows import (fused_gate_up_silu, fused_linear, fused_quant_write,
                                                         fused_rope_split)
    from experiments.exp_31_fast_spec.verify_kernel import multi_row_verify
    tap_layers = tap_layers or tap_layers_for(dec.L)
    t = toks.shape[0]
    model = dec.model.model
    h = model.embed_tokens(toks)
    cos, sin = dec._cos_sin(dec.position + dec.ar[:t], h.dtype)
    slots = dec.length + dec.ar[:t]
    taps = [None] * len(tap_layers)
    for i in range(dec.L):
        for j, li in enumerate(tap_layers):
            if li == i:
                taps[j] = h                  # fused kernels never write h in place
        fw = dec.fw[i]
        x = rms_rows(fw.in_norm, h)
        qkv = fused_linear(x, fw.w_qkv, fw.s_qkv)
        q, k, v = fused_rope_split(qkv, cos, sin, dec.h, dec.hk, dec.d)
        fused_quant_write(k, v, dec.rot, dec.edges, dec.kc[i], dec.kn[i], dec.vc[i], dec.vn[i], slots)
        hv = scorer is not None and i in scorer.layers
        bm = scorer.blk(t) if hv else None
        if dec._fast_read is not None:
            o = dec._fast_read(q, dec.kc[i], dec.kn[i], dec.vc[i], dec.vn[i], dec.quant.c_list, dec.rot,
                               scale=dec.scaling[i], length=dec.length, harvest=hv, blk_max=bm,
                               return_lse=False, tile_mode=dec.tile_mode)
        else:
            o = multi_row_verify(q, dec.kc[i], dec.kn[i], dec.vc[i], dec.vn[i], dec.quant.c_list, dec.rot,
                                 scale=dec.scaling[i], length=dec.length, rb=dec.rb, harvest=hv, blk_max=bm)
        if hv:
            scorer.add(t)
        h = fused_linear(o.reshape(t, -1), fw.w_o, fw.s_o, res=h)
        xm = rms_rows(fw.post_norm, h)
        mid = fused_gate_up_silu(xm, fw.w_g, fw.s_g, fw.w_u, fw.s_u)
        h = fused_linear(mid, fw.w_d, fw.s_d, res=h)
    xn = rms_rows(model.norm, h)
    logits = fused_linear(xn, dec.w_lm, dec.s_lm)
    if topk:
        tv, ti = logits.float().topk(topk, dim=-1)
        return logits.argmax(-1), torch.stack(taps, 1), (tv, ti)
    return logits.argmax(-1), torch.stack(taps, 1)


class TapSession:
    """Records rows (fed token, argmax, taps) for one conversation on a FastSpecDecoder (backend 'triton')."""

    def __init__(self, dec, max_rows, topk=0, extra_taps=(), scorer=None):
        """extra_taps: more layers to tap after EAGLE-3's three (e.g. DFlash's (9, 23, 30)); taps [:, :3] stay EAGLE's.
        scorer: far.FarScorer, per-row target attention share per prompt page (far-context oracle)."""
        self.dec, self.topk, self.scorer = dec, topk, scorer
        self.tap_layers = tuple(tap_layers_for(dec.L)) + tuple(int(x) for x in extra_taps)
        hdim = dec.model.config.hidden_size
        dev = dec.dev
        self.taps = torch.zeros(max_rows, len(self.tap_layers), hdim, dtype=torch.bfloat16, device=dev)
        self.fed = torch.zeros(max_rows, dtype=torch.long, device=dev)
        self.pred = torch.zeros(max_rows, dtype=torch.long, device=dev)
        self.cur = torch.zeros(1, dtype=torch.long, device=dev)
        if topk:
            self.topv = torch.zeros(max_rows, topk, dtype=torch.float16, device=dev)
            self.topi = torch.zeros(max_rows, topk, dtype=torch.long, device=dev)
        self.max_rows = max_rows
        self.graph = None
        self.segs = []

    def reset(self):
        self.cur.zero_()
        self.segs = []

    @property
    def n(self):
        return int(self.cur)

    def _fwd(self, toks):
        r = tapped_forward(self.dec, toks, tap_layers=self.tap_layers, topk=self.topk, scorer=self.scorer)
        if self.topk:
            pred, taps, (tv, ti) = r
            idx = self.cur + self.dec.ar[:toks.shape[0]]
            self.topv.index_copy_(0, idx, tv.half())
            self.topi.index_copy_(0, idx, ti)
            return pred, taps
        return r

    def _write(self, toks, pred, taps):
        idx = self.cur + self.dec.ar[:toks.shape[0]]
        if self.scorer is not None:
            self.scorer.commit(idx, toks.shape[0])
        self.taps.index_copy_(0, idx, taps)
        self.fed.index_copy_(0, idx, toks)
        self.pred.index_copy_(0, idx, pred)
        self.cur.add_(toks.shape[0])

    @torch.inference_mode()
    def extend(self, ids):
        """Teacher-force `ids` (python ints) as one turn, as FastSpecDecoder.extend (index_prompt, chunks <= 16).
        Returns the new pending token (the target's argmax after the last id)."""
        d = self.dec
        ids = [int(x) for x in ids]
        if not ids:
            return int(d.token)
        if self.n + len(ids) + 1 > self.max_rows or int(d.length) + len(ids) + d.gmax + 16 > d.capacity:
            raise ValueError("TapSession / decoder capacity exceeded in extend()")
        prev_p1 = int(d.recent[1])
        ids_t = torch.tensor(ids, dtype=torch.long, device=d.dev)
        if len(ids) >= 2:
            d.index_prompt(ids_t)
        for s in range(0, len(ids), TPAD):
            chunk = ids_t[s:s + TPAD]
            tc = chunk.shape[0]
            pred, taps = self._fwd(chunk)
            self._write(chunk, pred, taps)
            d.out.index_copy_(0, d.step_i + d.ar[:tc], pred)
            d.token.copy_(pred[-1].view(1, 1))
            d.length.add_(tc)
            d.position.add_(tc)
            d.step_i.add_(tc)
        d.recent[0].fill_(ids[-2] if len(ids) >= 2 else prev_p1)
        d.recent[1].fill_(ids[-1])
        d.recent[2].copy_(d.token.view(1)[0])
        return int(d.token)

    def _step(self):
        d = self.dec
        tok = d.token.view(1)
        pred, taps = self._fwd(tok)
        self._write(tok, pred, taps)
        d.out.index_copy_(0, d.step_i, pred)
        seq = torch.cat([d.recent, pred], dim=0)
        d.recent.copy_(seq.index_select(0, d.ar3))
        d.token.copy_(pred.view(1, 1))
        d.length.add_(1)
        d.position.add_(1)
        d.step_i.add_(1)

    def _capture(self):
        d = self.dec
        saved, cur = d._save(), self.cur.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step()
                d._restore(saved)
                self.cur.copy_(cur)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step()
        d._restore(saved)
        self.cur.copy_(cur)
        self.graph = g

    @torch.inference_mode()
    def decode(self, max_new, eos, block=1, graph=True):
        """Greedy decode from the pending token until EOS is predicted or `max_new` tokens. Each step feeds the pending
        token and records its row. Returns the generated tokens (EOS included) and records the segment (i0, i_last):
        row i0 fed the first generated token (the previous row's argmax), generated tokens = pred[i0 .. i_last]."""
        d = self.dec
        if graph and self.graph is None:
            self._capture()
        i0 = self.n
        step0 = int(d.step_i)
        out = []
        while len(out) < max_new:
            b = min(block, max_new - len(out), self.max_rows - self.n - 1)
            if b <= 0:
                break
            for _ in range(b):
                self.graph.replay() if graph else self._step()
            new = self.pred[i0 + len(out):self.n].tolist()
            hit = next((j for j, x in enumerate(new) if x in eos), None)
            if hit is not None:
                out += new[:hit + 1]
                extra = len(new) - hit - 1
                if extra:
                    j = i0 + len(out) - 1                       # row that predicted EOS
                    fed = self.fed[j - 1:j + 1].tolist() if j >= 1 else [0] + self.fed[j:j + 1].tolist()
                    d.rewind_to(step0 + len(out), out[-1], prev2=fed[0], prev1=fed[1])
                    self.cur.fill_(j + 1)
                break
            out += new
        self.segs.append((i0, i0 + len(out) - 1))
        return out

    def rows(self):
        """CPU copies of the recorded rows: fed [n], pred [n], taps [n, 3, H] (bf16)."""
        n = self.n
        return self.fed[:n].cpu().int(), self.pred[:n].cpu().int(), self.taps[:n].cpu()

    def top_rows(self):
        """CPU copies of the recorded top-k logits: values [n, k] fp16, ids [n, k] int32 (topk > 0 only)."""
        n = self.n
        return self.topv[:n].cpu(), self.topi[:n].cpu().int()
