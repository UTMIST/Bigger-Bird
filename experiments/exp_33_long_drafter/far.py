"""Exp 33: far-context oracle for the window-capped drafter (offline, training-free).

Question: would the drafter accept more tokens if, besides its own W-token window, it could attend to the pages of the
prompt that the *target* attends to (HiDraft-style), re-selected every verify? If the oracle gain is < 10% at 128K-1M
the drafter-quality line of work stops.

Pieces:
  FarScorer      - per trajectory row, the target's attention share per 128-token prompt page, from exp 31's exact
                   per-block max-logit harvest (fast_read harvest=True) at every layer: mean over layers and KV heads
                   of softmax over blocks. Hooked into taps.tapped_forward / TapSession (graph-safe, static buffers).
  FarCollector   - forward pre-hooks on the target's tapped layers during the one-shot prefill: the drafter's own
                   (unrotated) K and V for every prompt row, x_j = [ln(emb(tok_{j+1})), hidden_norm(fc(taps_j))],
                   exactly as the drafter would compute them had the rows been in its window.
  select_pages   - per root p the top-P pages: 'prev' (scores of rows p-back..p-1 = already verified: realizable),
                   'fut' (rows p..p+D-1 = the rows being drafted: an upper bound), 'frozen' (the last rows before
                   generation, fixed), 'rand' (control).
  far_accept     - the tree-acceptance sim (drafter.tree_accept) with the selected pages appended to every query's keys
                   (root logits too: step 0 is recomputed with the same far keys). Slot positions: the F far tokens sit,
                   in document order, immediately below the window (positions base - W - F + 1 .. base - W, base =
                   newest window key), so the drafter sees them at distances W .. W + F (RoPE is relative).
"""
import math

import torch
import torch.nn.functional as F

from experiments.exp_33_long_drafter.drafter import _band, _rot, rope_cos_sin

BLK = 128          # exp 31 harvest block (HARVEST_BLK)


class FarScorer:
    """Static buffers for the harvest of one TapSession: scores[row, b] for far blocks b < n_far."""

    def __init__(self, n_layers, n_kv, capacity, n_far, max_rows, device, layers=None, tpad=16):
        self.layers = set(range(n_layers) if layers is None else layers)
        self.n_far = n_far
        self.buf = torch.full((tpad, n_kv, math.ceil(capacity / BLK)), -1e20, dtype=torch.float32, device=device)
        self.acc = torch.zeros(tpad, max(n_far, 1), dtype=torch.float32, device=device)
        self.scores = torch.zeros(max_rows, max(n_far, 1), dtype=torch.float32, device=device)

    def blk(self, t):
        return self.buf[:t]

    def add(self, t):
        """After a harvesting read of t rows: accumulate their per-block attention share (mean over KV heads)."""
        bm = self.buf[:t] * math.log(2.0)                      # log2 -> natural logits; empty blocks stay ~ -inf
        p = torch.softmax(bm, dim=-1).mean(1)                  # [t, nblk]
        self.acc[:t] += p[:, :self.acc.shape[1]] if self.n_far else 0.0

    def commit(self, idx, t):
        """Rows idx [t] of the session get the accumulated scores (divided by the number of layers)."""
        self.scores.index_copy_(0, idx, self.acc[:t] / len(self.layers))
        self.acc.zero_()

    def rows(self, n):
        return self.scores[:n, :self.n_far].cpu()


class FarCollector:
    """Pre-hooks on target layers tap_layers (EAGLE-3: 2, 16, 29) during FastSpecDecoder.from_prefill. After the
    prefill: k [n, nkv, hd] (unrotated) and v [n, nkv, hd] bf16 on `store` for every prompt row j, built from the
    taps entering the three layers and tok_{j+1} (ids_next, the prompt shifted by one + the first token after it)."""

    def __init__(self, model, drafter, tap_layers, ids_next, chunk=32768, store="cpu"):
        self.m, self.taps_l, self.chunk, self.store = drafter, tuple(tap_layers), chunk, store
        self.ids_next = ids_next
        self.held = {}
        self.k = self.v = None
        self.handles = [model.model.layers[li].register_forward_pre_hook(self._hook(j), with_kwargs=True)
                        for j, li in enumerate(self.taps_l)]

    def _hook(self, j):
        def f(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            h = h.reshape(-1, h.shape[-1])
            if j < len(self.taps_l) - 1:
                self.held[j] = torch.empty(h.shape, dtype=h.dtype, device=self.store)
                for a in range(0, h.shape[0], self.chunk):
                    self.held[j][a:a + self.chunk].copy_(h[a:a + self.chunk])
            else:
                self._finish(h)
        return f

    @torch.inference_mode()
    def _finish(self, h_last):
        m = self.m
        ml = m.midlayer
        n = h_last.shape[0]
        dev = m.fc.weight.device
        self.k = torch.empty(n, m.nkv, m.hd, dtype=torch.bfloat16, device=self.store)
        self.v = torch.empty_like(self.k)
        for a in range(0, n, self.chunk):
            b = min(n, a + self.chunk)
            taps = torch.stack([self.held[j][a:b].to(dev) for j in range(len(self.taps_l) - 1)] +
                               [h_last[a:b].to(dev)], 1)
            state = m.project(taps)
            x = torch.cat((ml.input_layernorm(m.embed(self.ids_next[a:b].to(dev))), ml.hidden_norm(state)), -1)
            self.k[a:b] = ml.self_attn.k_proj(x).view(b - a, m.nkv, m.hd).to(self.store)
            self.v[a:b] = ml.self_attn.v_proj(x).view(b - a, m.nkv, m.hd).to(self.store)
        self.held.clear()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ------------------------------------------------------------------------------------------------ selection
def select_pages(scores, roots, n_pages, mode, *, back=4, depth=6, i0=None, frozen_rows=16, seed=0):
    """scores [n_rows, n_far] (FarScorer.rows); roots [R] (root p predicts rows p..). -> page ids [R, P] ascending.
    prev: rows max(0, p - back) .. p - 1 (verified before the round); fut: rows p .. p + depth - 1 (being drafted);
    frozen: rows i0 - frozen_rows .. i0 - 1 for every root; rand: uniform pages (fixed seed)."""
    n_rows, n_far = scores.shape
    P = min(n_pages, n_far)
    R = roots.numel()
    if P == 0 or R == 0:
        return torch.zeros(R, 0, dtype=torch.long)
    if mode == "rand":
        g = torch.Generator().manual_seed(seed)
        sel = torch.stack([torch.randperm(n_far, generator=g)[:P] for _ in range(R)])
        return sel.sort(-1).values
    cs = torch.cat([torch.zeros(1, n_far), scores.float().cumsum(0)])            # prefix sums over rows
    if mode == "prev":
        lo, hi = (roots - back).clamp(min=0), roots
    elif mode == "fut":
        lo, hi = roots, (roots + depth).clamp(max=n_rows)
    elif mode == "frozen":
        lo = torch.full_like(roots, max(0, i0 - frozen_rows))
        hi = torch.full_like(roots, i0)
    else:
        raise ValueError(mode)
    s = cs[hi] - cs[lo]
    return s.topk(P, dim=-1).indices.sort(-1).values


def page_tokens(pages):
    """[R, P] page ids -> [R, P * 128] token rows."""
    return (pages[..., None] * BLK + torch.arange(BLK)).flatten(-2)


def far_kv(m, k_far, v_far, toks, base, window):
    """Gather far K / V for token rows toks [R, F] (k_far unrotated [n, nkv, hd]); rotate each key at its slot
    position base - W - F + 1 + i (i = slot index, document order). -> (Kf, Vf) [R, F, nkv, hd] on m's device."""
    dev = m.fc.weight.device
    Fn = toks.shape[1]
    kf = k_far[toks.reshape(-1).to(k_far.device)].to(dev).view(*toks.shape, m.nkv, m.hd)
    vf = v_far[toks.reshape(-1).to(v_far.device)].to(dev).view(*toks.shape, m.nkv, m.hd)
    pos = base.to(dev)[:, None] - window - Fn + 1 + torch.arange(Fn, device=dev)[None]
    cos, sin = rope_cos_sin(pos, m.hd, m.cfg.rope_theta, kf.dtype)
    return _rot(kf, cos.unsqueeze(-2), sin.unsqueeze(-2)), vf


@torch.no_grad()
def stable_far(m, taps, ids_next, window, rows, far_rows=None, chunk=64, mem=None):
    """Step 0 (teacher-forced) for rows `rows` [n] with extra keys: far_rows(rows_chunk) -> (Kf, Vf) for those rows
    (slot base = the row itself) and / or mem (FoldMemory: merged by log-sum-exp, base = the row). Returns
    (h0_rows [n, H], (K, V) of every row = m.stable's: they do not depend on attention). Float32 attention as
    _tree_chunk; with no extra keys it equals m.stable up to rounding."""
    dev = m.fc.weight.device
    S = ids_next.shape[0]
    state = m.project(taps.to(dev))
    q_all, k_all, v_all = m.qkv(state, m.embed(ids_next.to(dev)), torch.arange(S, device=dev))
    g = m.nh // m.nkv
    out = []
    for a in range(0, rows.numel(), chunk):
        r = rows[a:a + chunk].to(dev)
        lo, hi = max(0, int(r.min()) - window + 1), int(r.max()) + 1
        jj = torch.arange(lo, hi, device=dev)
        mask = (jj[None] > r[:, None] - window) & (jj[None] <= r[:, None])                # [c, nS]
        Ks, Vs = k_all[lo:hi].float(), v_all[lo:hi].float()
        qg = q_all[r].view(-1, m.nkv, g, m.hd).float()
        s_st = torch.einsum("rngd,snd->rngs", qg, Ks) * m.scale
        s_st = s_st.masked_fill(~mask[:, None, None, :], float("-inf"))
        parts, vals = [s_st], [("rngs,snd->rngd", Vs)]
        if far_rows is not None:
            Kf, Vf = far_rows(r)
            parts.append(torch.einsum("rngd,rfnd->rngf", qg, Kf.float()) * m.scale)
            vals.append(("rngf,rfnd->rngd", Vf.float()))
        S_ = torch.cat(parts, -1)
        if mem is None:
            w = torch.softmax(S_, -1)
            extra, den = 0.0, 1.0
        else:
            lse_g, o_g = mem.attend(qg, r)
            M = torch.maximum(S_.amax(-1), lse_g)
            w = torch.exp(S_ - M[..., None])
            wg = torch.exp(lse_g - M)
            extra, den = wg[..., None] * o_g, (w.sum(-1) + wg)[..., None]
        o, c0 = 0.0, 0
        for eq, Vx in vals:
            n_ = Vx.shape[-3]
            o = o + torch.einsum(eq, w[..., c0:c0 + n_], Vx)
            c0 += n_
        o = (o + extra) / den
        out.append(m.post(state[r], o.to(state.dtype).reshape(r.numel(), -1)))
    return torch.cat(out), (k_all, v_all)


class FoldMemory:
    """FOLD-style far memory (training-free): every key older than the window - the prompt rows before the
    trajectory (k_far unrotated, all of them, no selection) and the trajectory's own rows that left the window - sits
    at ONE virtual position pv = base - W (just below the window; base = newest window key). With RoPE,
    rot(q, P) . rot(k, pv) = rot(q, P) rotated by -pv . k_unrot, so per query this is plain attention of
    q' = rot(q, -pv) over a fixed key set: streamed in key chunks, returned as (log-sum-exp, normalised output) for
    the caller's log-sum-exp merge with the window."""

    def __init__(self, m, k_far, v_far, k_own, v_own, window, use_prompt=True, use_own=True, chunk=16384):
        self.m, self.W, self.chunk = m, window, chunk
        self.kp = k_far.transpose(0, 1).contiguous() if use_prompt and k_far is not None and k_far.shape[0] else None
        self.vp = v_far.transpose(0, 1).contiguous() if self.kp is not None else None        # [nkv, n, hd]
        self.ko, self.vo = (k_own.float(), v_own.float()) if use_own else (None, None)       # [S, nkv, hd]

    def attend(self, qg, base):
        """qg [R, ..., nkv, g, hd] fp32, RoPE'd at the queries' positions; base [R] -> (lse [R, ..., nkv, g],
        o [R, ..., nkv, g, hd]) fp32; lse = -inf where no key is visible."""
        m = self.m
        R, nkv, g, hd = qg.shape[0], qg.shape[-3], qg.shape[-2], qg.shape[-1]
        lead = qg.shape[:-3]
        q = qg.reshape(R, -1, nkv, g, hd)
        X = q.shape[1]
        pv = base.to(q.device) - self.W
        cos, sin = rope_cos_sin(-pv, hd, m.cfg.rope_theta, torch.float32)
        q = _rot(q, cos[:, None, None, None], sin[:, None, None, None])
        mx = torch.full((R, X, nkv, g), float("-inf"), device=q.device)
        l = torch.zeros(R, X, nkv, g, device=q.device)
        acc = torch.zeros(R, X, nkv, g, hd, device=q.device)

        def merge(s, v_fn):
            nonlocal mx, l, acc
            mc = torch.maximum(mx, s.amax(-1))
            ms = torch.where(torch.isinf(mc), torch.zeros_like(mc), mc)
            p_ = torch.exp(s - ms[..., None])
            a_ = torch.exp(mx - ms)
            l = l * a_ + p_.sum(-1)
            acc = acc * a_[..., None] + v_fn(p_)
            mx = mc

        if self.ko is not None:                                      # own rows j <= base - W, at pv
            hi = int(pv.max()) + 1
            if hi > 0:
                Ko, Vo = self.ko[:hi], self.vo[:hi]
                s = torch.einsum("rxngd,jnd->rxngj", q, Ko) * m.scale
                ok = torch.arange(hi, device=q.device)[None] <= pv[:, None]
                s = s.masked_fill(~ok[:, None, None, None, :], float("-inf"))
                merge(s, lambda p_: torch.einsum("rxngj,jnd->rxngd", p_, Vo))
        if self.kp is not None:                                      # all prompt rows, at pv
            qh = q.permute(2, 0, 1, 3, 4).reshape(nkv, R * X * g, hd).to(self.kp.dtype)
            for a in range(0, self.kp.shape[1], self.chunk):
                Kc, Vc = self.kp[:, a:a + self.chunk], self.vp[:, a:a + self.chunk]
                s = torch.bmm(qh, Kc.transpose(1, 2)).float() * m.scale                     # [nkv, RXg, C]
                s = s.view(nkv, R, X, g, -1).permute(1, 2, 0, 3, 4)
                merge(s, lambda p_: torch.bmm(p_.permute(2, 0, 1, 3, 4).reshape(nkv, R * X * g, -1).to(Vc.dtype),
                                              Vc).float().view(nkv, R, X, g, hd).permute(1, 2, 0, 3, 4))
        lse = torch.where(l > 0, mx + torch.log(l.clamp(min=1e-30)), torch.full_like(l, float("-inf")))
        o = torch.where((l > 0)[..., None], acc / l.clamp(min=1e-30)[..., None], torch.zeros_like(acc))
        return lse.view(*lead, nkv, g), o.view(*lead, nkv, g, hd)


@torch.no_grad()
def fold_accept(m, traj, seg, k_far, v_far, *, window, top_k, depth, total, use_prompt=True, use_own=True,
                chunk=32):
    """A[p] for roots in seg with FOLD far memory (FoldMemory) in step 0 and every tree query."""
    from experiments.exp_33_long_drafter.sim import truth_matrix
    fed, pred, taps = traj["fed"], traj["pred"], traj["taps"][:, :3]
    dev = m.fc.weight.device
    i0, i_last = seg
    ids_next = torch.cat([fed[1:], pred[-1:]]).long()
    state = m.project(taps.to(dev))
    S = ids_next.shape[0]
    _, k_un, v_un = m.qkv(state, m.embed(ids_next.to(dev)), torch.zeros(S, dtype=torch.long, device=dev))
    mem = FoldMemory(m, k_far, v_far, k_un, v_un, window, use_prompt=use_prompt, use_own=use_own)
    roots = torch.arange(max(i0, 1), i_last + 1)
    rows = roots - 1
    h0_rows, (K0, V0) = stable_far(m, taps, ids_next, window, rows, None, chunk=chunk, mem=mem)
    h0 = torch.zeros(S, h0_rows.shape[-1], dtype=h0_rows.dtype, device=dev)
    h0[rows.to(dev)] = h0_rows
    truth = truth_matrix(pred, roots, i_last, depth)
    A = m.tree_accept(h0, K0, V0, roots.to(dev), truth.to(dev), window=window, top_k=top_k, depth=depth,
                      total=total, chunk=chunk, mem=mem).cpu()
    if i0 < 1:
        A = torch.cat([torch.zeros(1, dtype=torch.long), A])
    return A.tolist()


@torch.no_grad()
def far_accept(m, traj, seg, scores, k_far, v_far, *, window, top_k, depth, total, n_pages, mode, back=4,
               chunk=32, seed=0):
    """A[p] for roots in seg with the far-context oracle (n_pages pages per root, `mode` as select_pages).
    n_pages = 0 gives the same drafter through the same float32 path with no far keys (the like-for-like baseline).
    traj: fed / pred / taps [n, >=3, H] rows of the drafter's own trajectory; k_far / v_far: FarCollector output for
    the prompt rows before row 0; scores: FarScorer rows [n, n_far]."""
    from experiments.exp_33_long_drafter.sim import truth_matrix
    fed, pred, taps = traj["fed"], traj["pred"], traj["taps"][:, :3]
    dev = m.fc.weight.device
    i0, i_last = seg
    ids_next = torch.cat([fed[1:], pred[-1:]]).long()
    roots = torch.arange(max(i0, 1), i_last + 1)
    pages = select_pages(scores, roots, n_pages, mode, back=back, depth=depth, i0=i0, seed=seed)
    toks = page_tokens(pages)                                                           # [R, F]
    sel_of = {int(p): i for i, p in enumerate(roots)}

    def far_for(rows, base):
        idx = torch.tensor([sel_of[int(x)] for x in (rows + (base == "row")).tolist()])
        b = rows if base == "row" else rows - 1
        return far_kv(m, k_far, v_far, toks[idx], b.cpu(), window)

    rows = roots - 1                                         # step-0 rows whose h0 feeds the root logits
    h0_rows, (K0, V0) = stable_far(m, taps, ids_next, window, rows,
                                   lambda r: far_for(r.cpu(), "row"), chunk=chunk)
    h0 = torch.zeros(ids_next.shape[0], h0_rows.shape[-1], dtype=h0_rows.dtype, device=dev)
    h0[rows.to(dev)] = h0_rows
    truth = truth_matrix(pred, roots, i_last, depth)
    A = m.tree_accept(h0, K0, V0, roots.to(dev), truth.to(dev), window=window, top_k=top_k, depth=depth,
                      total=total, chunk=chunk, far_fn=lambda p: far_for(p.cpu(), "root")).cpu()
    if i0 < 1:
        A = torch.cat([torch.zeros(1, dtype=torch.long), A])
    return A.tolist()
