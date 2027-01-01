"""Exp 33: graph-safe drafter runtime (static shapes): ring KV of `window` stable positions, advance over verified
rows, greedy chain drafting, EAGLE-3 dynamic tree drafting. Weights BF16 (torch linears) or FP8 per-row scaled through
exp 31's row-invariant fused kernels (fused_linear / fused_gate_up_silu, <= 16 rows); GPU only (Triton RMSNorm)."""
import torch
import torch.nn.functional as F

from experiments.exp_33_long_drafter.drafter import rope_cos_sin


class DraftRuntime:
    def __init__(self, m, window, fp8=False, max_rows=16):
        from experiments.exp_25_self_spec.fp8_rows import rms_rows
        from experiments.exp_31_fast_spec.fused_rows import fused_gate_up_silu, fused_linear
        from bigger_bird.runtime.fp8 import quantize_rows
        self.m, self.W, self.fp8 = m, window, fp8
        self.rms, self.lin_fp8, self.gu_fp8 = rms_rows, fused_linear, fused_gate_up_silu
        ml = m.midlayer
        at = ml.self_attn
        ws = {"qkv": torch.cat([at.q_proj.weight, at.k_proj.weight, at.v_proj.weight]), "o": at.o_proj.weight,
              "g": ml.mlp.gate_proj.weight, "u": ml.mlp.up_proj.weight, "d": ml.mlp.down_proj.weight,
              "fc": m.fc.weight, "lm": m.lm_head.weight}
        self.w = {}
        for n, w in ws.items():
            w = w.detach().to(torch.bfloat16).contiguous()
            if fp8:
                q, s = quantize_rows(w)
                self.w[n] = (q.view(torch.uint8).contiguous(), s.view(-1).float().contiguous())
            else:
                self.w[n] = (w, None)
        dev = m.fc.weight.device
        self.dev = dev
        self.Kc = torch.zeros(window, m.nkv, m.hd, dtype=torch.bfloat16, device=dev)
        self.Vc = torch.zeros_like(self.Kc)
        self.slot_pos = torch.full((window,), -1, dtype=torch.long, device=dev)
        self.n = torch.zeros(1, dtype=torch.long, device=dev)          # next stable position
        self.last = torch.zeros(1, m.cfg.hidden_size, dtype=torch.bfloat16, device=dev)
        self.ar = torch.arange(max(max_rows, 16), device=dev)

    def reset(self):
        self.slot_pos.fill_(-1)
        self.n.zero_()

    def lin(self, x, name, res=None):
        w, s = self.w[name]
        if self.fp8:
            return self.lin_fp8(x, w, s, res=res)
        y = F.linear(x, w)
        return y if res is None else y + res

    def layer(self, state, emb, pos, extra_k=None, extra_v=None, causal_new=False):
        """state / emb [r, H], pos [r].
        causal_new (advance): row j sees stable positions in (pos_j - W, pos_0) from the ring + new rows 0..j, i.e. the
          (pos_j - W, pos_j] band of training's step 0.
        otherwise (chain / tree step): every row sees the stable positions [n - W, n - 1] (the window of the root, as
          training's step k >= 1) + extra_k / extra_v (its ancestors) + itself.
        Returns (h [r, H], k [r, nkv, hd], v)."""
        m, ml = self.m, self.m.midlayer
        r = state.shape[0]
        x = torch.cat([self.rms(ml.input_layernorm, emb), self.rms(ml.hidden_norm, state)], -1)
        qkv = self.lin(x, "qkv")
        nh, nkv, hd = m.nh, m.nkv, m.hd
        q = qkv[:, :nh * hd].view(r, nh, hd)
        k = qkv[:, nh * hd:(nh + nkv) * hd].view(r, nkv, hd)
        v = qkv[:, (nh + nkv) * hd:].view(r, nkv, hd)
        cos, sin = rope_cos_sin(pos, hd, m.cfg.rope_theta, q.dtype)
        cos, sin = cos[:, None], sin[:, None]
        rot = lambda t: t * cos + torch.cat((-t[..., hd // 2:], t[..., :hd // 2]), -1) * sin
        q, k = rot(q), rot(k)
        g = nh // nkv
        qg = q.view(r, nkv, g, hd).float()
        s_ring = torch.einsum("rngd,wnd->rngw", qg, self.Kc.float()) * m.scale
        sp = self.slot_pos[None]
        if causal_new:
            ok = (sp >= 0) & (sp > pos[:, None] - self.W) & (sp < pos[:1, None])
        else:
            ok = (sp >= 0) & (sp >= self.n - self.W) & (sp < self.n)
            ok = ok.expand(r, -1)
        s_ring = s_ring.masked_fill(~ok[:, None, None], float("-inf"))
        if causal_new:
            kk, vv = k[None].expand(r, r, nkv, hd), v[None].expand(r, r, nkv, hd)
            s_new = torch.einsum("rngd,rjnd->rngj", qg, kk.float()) * m.scale
            s_new = s_new.masked_fill(~(self.ar[:r][None] <= self.ar[:r][:, None])[:, None, None], float("-inf"))
        else:
            kk = k[:, None] if extra_k is None else torch.cat([extra_k, k[:, None]], 1)
            vv = v[:, None] if extra_v is None else torch.cat([extra_v, v[:, None]], 1)
            s_new = torch.einsum("rngd,rjnd->rngj", qg, kk.float()) * m.scale
        p = torch.softmax(torch.cat([s_ring, s_new], -1), -1)
        o = torch.einsum("rngw,wnd->rngd", p[..., :self.W], self.Vc.float()) + \
            torch.einsum("rngj,rjnd->rngd", p[..., self.W:], vv.float())
        h = self.lin(o.to(state.dtype).reshape(r, -1), "o", res=state)
        xm = self.rms(ml.post_attention_layernorm, h)
        if self.fp8:
            (wg, sg), (wu, su) = self.w["g"], self.w["u"]
            mid = self.gu_fp8(xm, wg, sg, wu, su)
        else:
            mid = F.silu(self.lin(xm, "g")) * self.lin(xm, "u")
        return self.lin(mid, "d", res=h), k, v

    def logits(self, h):
        return self.lin(self.rms(self.m.norm, h), "lm")

    def advance(self, taps, ids_next, valid):
        """Append verified rows: taps [r, 3, H] (or [r, 3H]), ids_next [r] (the token fed after each row), valid [1]
        = number of real rows (rows >= valid are computed but not kept). Sets `last` = hidden of row valid - 1."""
        r = ids_next.shape[0]
        state = self.lin(taps.reshape(r, -1).to(torch.bfloat16), "fc")
        pos = self.n + self.ar[:r]
        h, k, v = self.layer(state, self.m.embed(ids_next), pos, causal_new=True)
        keep = self.ar[:r] < valid
        slots = pos % self.W
        self.Kc.index_copy_(0, slots, torch.where(keep[:, None, None], k, self.Kc.index_select(0, slots)))
        self.Vc.index_copy_(0, slots, torch.where(keep[:, None, None], v, self.Vc.index_select(0, slots)))
        self.slot_pos.index_copy_(0, slots, torch.where(keep, pos, self.slot_pos.index_select(0, slots)))
        self.last.copy_(h.index_select(0, valid - 1))
        self.n.add_(valid)

    def chain(self, gamma):
        """Greedy draft chain of `gamma` target-vocabulary tokens after the pending root (uses `last`)."""
        m = self.m
        tok = m.to_target(self.logits(self.last).argmax(-1))              # [1]
        out = [tok]
        hid, ks, vs = self.last, None, None
        for s in range(gamma - 1):
            hn, k, v = self.layer(hid, m.embed(tok), self.n + s, ks, vs)
            ks = k[:, None] if ks is None else torch.cat([ks, k[:, None]], 1)
            vs = v[:, None] if vs is None else torch.cat([vs, v[:, None]], 1)
            tok = m.to_target(self.logits(hn).argmax(-1))
            out.append(tok)
            hid = hn
        return torch.cat(out)

    def tree(self, k, depth, total):
        """EAGLE-3 dynamic tree, same selection as the simulator (drafter._tree_chunk): top-k beams, depth - 1
        expansions, the `total` best candidates by clamped cumulative log-prob (- 1e-6 * depth, so a child always
        ranks below its parent and the selection is ancestor-closed). Returns, for nodes 1..total (node 0 = the
        pending root token): tokens [total], parents [total] (node index, 0 = root, always < own index), depth
        [total] (1-based). Static shapes, graph-safe. Feed to exp 31 as toks = [root] + tokens,
        depth = [0] + depth, wg_read.paths_from_parents([-1] + parents)."""
        m = self.m
        lp = torch.log_softmax(self.logits(self.last).float(), -1)[0]
        sc, ix = lp.topk(k)
        sc = sc.clamp(max=0.0)
        tok = m.to_target(ix)
        all_s, all_t, all_p, all_l = [sc], [tok], [torch.full_like(ix, -1)], [torch.ones_like(sc)]
        # contiguous copy: the fused FP8 linears read `res` (and x) as dense rows; a stride-0 expand made the first
        # expansion read past `last` (NaN scores on H100, which then won the top-k selection)
        hid, ancK, ancV, base, beam_id = self.last.expand(k, -1).contiguous(), None, None, 0, self.ar[:k]
        for s in range(depth - 1):
            hn, kk, vv = self.layer(hid, m.embed(tok), (self.n + s).expand(k), ancK, ancV)
            ancK = kk[:, None] if ancK is None else torch.cat([ancK, kk[:, None]], 1)
            ancV = vv[:, None] if ancV is None else torch.cat([ancV, vv[:, None]], 1)
            cv, ci = torch.log_softmax(self.logits(hn).float(), -1).topk(k, -1)
            cs = (sc[:, None] + cv.clamp(max=0.0)).reshape(-1)
            ct = m.to_target(ci).reshape(-1)
            all_s.append(cs)
            all_t.append(ct)
            all_p.append(beam_id[:, None].expand(k, k).reshape(-1))
            all_l.append(torch.full_like(cs, float(s + 2)))
            base += k if s == 0 else k * k
            if s < depth - 2:
                sc, si = cs.topk(k)
                par = si // k
                hid, tok, ancK, ancV, beam_id = hn[par], ct[si], ancK[par], ancV[par], base + si
        S, L = torch.cat(all_s), torch.cat(all_l)
        sel = (S - 1e-6 * L).topk(total).indices.sort().values
        pc = torch.cat(all_p)[sel]                                      # parent candidate id (-1 = root)
        inv = torch.zeros(S.shape[0] + 1, dtype=torch.long, device=S.device)
        inv[sel + 1] = self.ar[:total] + 1
        return torch.cat(all_t)[sel], inv[pc + 1], L[sel].long()
