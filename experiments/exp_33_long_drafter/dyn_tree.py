"""Exp 33: offline evaluation of dynamic draft trees vs fixed-schedule trees (T <= 15 draft nodes, <= 16 verify rows).

Tests whether dynamic draft trees raise tokens/verify (tpv) per unit cost on the recorded evalv2 trajectories without
modifying any existing exp 33 files:
  1. Static fixed-topology trees (no cumulative-probability reranking; control).
  2. Fixed-schedule EAGLE-3 beam trees (k, D, T), including the current baseline k8_D6_T15 and deeper/narrower grids.
  3. Global best-first confidence-ranked expansion (EAGLE-2 / priority-queue frontier across all depths, batched B=1,2,4,8)
     with both fixed step budgets and adaptive early stopping.
  4. Adaptive depth per round on beam trees:
     - Exact branch-and-bound (BnB) stopping: stop when max(frontier_score) <= S_T (mathematically identical top-T tree).
     - Max-frontier cumulative probability threshold (maxp_tau).
     - Frontier probability mass threshold (mass_tau).
     - Cost-aware marginal expected-gain stopping (cost_aware), adapting to both round confidence and context length L.
  5. Adaptive width / per-round router:
     - Root-confidence router (switches among 2-3 CUDA-graph-friendly (k, D) schedules using only step-0 root probs).
     - Per-level adaptive width (exact BnB active beam count k_eff and explicit beam-pruning threshold).
  6. Tree + prompt-lookup hybrids (fixed split and adaptive hit-gated lookup slot allocation).

Split discipline (no tuning on test docs):
  Within each context length L (6 docs: pg19, arxiv, govreport, wiki, code, pg19), even slots {0, 2, 4}
  (pg19#1, govreport, code) form the dev half and odd slots {1, 3, 5} (arxiv, wiki, pg19#2) form the held-out test half.
  Hyperparameters are selected on the dev half only and reported unchanged on the held-out half.

Usage:
  # Stage 1 (H100 GPU, ~3 min): collect per-root expansion traces on evalv2
  python -m experiments.exp_33_long_drafter.dyn_tree collect \
      --eval /scratch/dwjj/results/exp_33/evalv2 \
      --drafter /scratch/dwjj/results/exp_33/ckpt/final \
      --out /scratch/dwjj/results/exp_33/dyn_tree/traces.pt

  # Stage 2 (CPU, < 2s): tune on dev half, score on held-out half with cost.py
  python -m experiments.exp_33_long_drafter.dyn_tree eval \
      --traces /scratch/dwjj/results/exp_33/dyn_tree/traces.pt \
      --bench experiments/exp_33_long_drafter/results/v2/bench_zs.json,experiments/exp_33_long_drafter/results/v3/bench_fused.json \
      --out /scratch/dwjj/results/exp_33/dyn_tree/summary.json
"""
import argparse
import glob
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.exp_33_long_drafter.cost import Cost
from experiments.exp_33_long_drafter.drafter import LongDrafter, _attend, load_target_embedding
from experiments.exp_33_long_drafter.eval_accept import TARGET, group_of, load_trajs
from experiments.exp_33_long_drafter.sim import Lookup, lookup_accept, matched, rounds_tpv, truth_matrix

T_BUDGETS = (10, 11, 12, 15)
REPORT_LENGTHS = (131072, 524288, 1048576)
ALL_LENGTHS = (8192, 32768, 131072, 524288, 1048576)


# ---------------------------------------------------------------------------------------- lookup with hit indicator
def lookup_accept_and_hits(prompt_ids, fed, pred, seg, n):
    """Like sim.lookup_accept, plus per-root hit level: 3=trigram, 2=bigram, 1=unigram, 0=miss."""
    i0, i_last = seg
    lk = Lookup()
    lk.index(prompt_ids)
    fed_l = fed.tolist()
    pred_l = pred.tolist()
    acc, hits = [], []
    for p in range(i0, i_last + 1):
        j = p - 1
        if j >= i0:
            lk.add(fed_l[j - 2] if j >= 2 else 0, fed_l[j - 1] if j >= 1 else 0, fed_l[j], pred_l[j])
        a = fed_l[p - 2] if p >= 2 else 0
        b = fed_l[p - 1]
        c = fed_l[p]
        if lk.tri[((a * 1000003) ^ (b * 9176) ^ (c * 1009)) & ((1 << 18) - 1)] >= 0:
            h = 3
        elif lk.bi[((b * 1000003) ^ (c * 1009)) & ((1 << 18) - 1)] >= 0:
            h = 2
        elif lk.tr[c] >= 0:
            h = 1
        else:
            h = 0
        hits.append(h)
        ch = lk.chain(a, b, c, n)
        acc.append(matched(ch, [pred_l[p + d] if p + d <= i_last else -1 for d in range(n)]))
    return acc, hits


# ---------------------------------------------------------------------------------------- step summary helper
def _summarize_pool(cand_s, cand_m, cand_l, frontier_scores, t_budgets):
    """From candidate pool tensors [R, N] and active frontier scores [R, F] (-inf for invalid),
    compute per-T top-T stats at the current step."""
    R = cand_s.shape[0]
    rank_s = cand_s - 1e-6 * cand_l
    out = {}
    f_probs = torch.where(torch.isfinite(frontier_scores), frontier_scores.exp(), torch.zeros_like(frontier_scores))
    max_f = frontier_scores.amax(dim=-1)
    mass_f = f_probs.sum(dim=-1)
    for T in t_budgets:
        k_sel = min(T, cand_s.shape[1])
        topv, topi = rank_s.topk(k_sel, dim=-1)
        sel_m = cand_m.gather(1, topi)
        sel_l = cand_l.gather(1, topi)
        sel_s = cand_s.gather(1, topi)
        acc = (sel_l * sel_m).amax(dim=-1).to(torch.int8)
        exp_acc = sel_s.exp().sum(dim=-1)
        if cand_s.shape[1] >= T:
            s_t = sel_s[:, -1]
            # Strict BnB criterion: frontier node must beat the T-th ranked score (accounting for depth tie-break)
            s_t_rank = topv[:, -1]
        else:
            s_t = torch.full((R,), float("-inf"), device=cand_s.device)
            s_t_rank = s_t
        p_t = torch.where(torch.isfinite(s_t), s_t.exp(), torch.zeros_like(s_t))
        gain_ub = (f_probs - p_t[:, None]).clamp(min=0.0).sum(dim=-1)
        active = (frontier_scores > s_t_rank[:, None]).sum(dim=-1).to(torch.int8)
        max_d = sel_l.amax(dim=-1).to(torch.int8)
        out[T] = {
            "acc": acc,
            "exp_acc": exp_acc,
            "s_t": s_t,
            "gain_ub": gain_ub,
            "active": active,
            "max_d": max_d,
        }
    return out, max_f, mass_f


# ---------------------------------------------------------------------------------------- 1. Beam trace (level-by-level)
@torch.no_grad()
def beam_trace(m, h0, K0, V0, roots, truth, *, window, top_k, max_depth=15, t_budgets=T_BUDGETS, chunk=48):
    """Run EAGLE-3 level-by-level beam expansion up to `max_depth` and record exact top-T stats after EVERY depth
    d = 1..max_depth (step s = 0..max_depth-1, where depth d uses d-1 drafter layer expansions).
    At depth D, `acc[T][:, D - 1]` matches `LongDrafter.tree_accept(..., top_k=top_k, depth=D, total=T)` identically.
    """
    R_tot = roots.numel()
    t_budgets = tuple(t_budgets)
    acc = {T: torch.zeros((R_tot, max_depth), dtype=torch.int8) for T in t_budgets}
    exp_acc = {T: torch.zeros((R_tot, max_depth), dtype=torch.float16) for T in t_budgets}
    s_t = {T: torch.zeros((R_tot, max_depth), dtype=torch.float16) for T in t_budgets}
    gain_ub = {T: torch.zeros((R_tot, max_depth), dtype=torch.float16) for T in t_budgets}
    active = {T: torch.zeros((R_tot, max_depth), dtype=torch.int8) for T in t_budgets}
    max_d = {T: torch.zeros((R_tot, max_depth), dtype=torch.int8) for T in t_budgets}
    max_f = torch.zeros((R_tot, max_depth), dtype=torch.float16)
    mass_f = torch.zeros((R_tot, max_depth), dtype=torch.float16)
    root_p1 = torch.zeros(R_tot, dtype=torch.float16)
    root_p12 = torch.zeros(R_tot, dtype=torch.float16)
    root_ent = torch.zeros(R_tot, dtype=torch.float16)

    for i0 in range(0, R_tot, chunk):
        i1 = min(R_tot, i0 + chunk)
        p = roots[i0:i1]
        tr = truth[i0:i1]
        dev = h0.device
        R = p.numel()
        g = m.nh // m.nkv
        lo, hi = max(0, int(p.min()) - window), int(p.max())
        Ks, Vs = K0[lo:hi].float(), V0[lo:hi].float()
        jj = torch.arange(lo, hi, device=dev)
        smask = (jj[None] >= (p[:, None] - window)) & (jj[None] <= p[:, None] - 1)
        lh = h0[p - 1]
        lp = F.log_softmax(m.logits(lh).float(), -1)
        pr0 = lp.exp()
        top2 = pr0.topk(2, dim=-1).values
        root_p1[i0:i1] = top2[:, 0].to(torch.float16).cpu()
        root_p12[i0:i1] = top2.sum(dim=-1).to(torch.float16).cpu()
        root_ent[i0:i1] = (-(pr0 * lp.clamp(min=-100.0)).sum(dim=-1)).to(torch.float16).cpu()

        v, ix = lp.topk(top_k, dim=-1)
        tok, score = m.to_target(ix), v.clamp(max=0.0)
        match = tok == tr[:, :1]
        cand_s, cand_m, cand_l = [score], [match], [torch.ones_like(score)]

        # Depth 1 summary (0 expansion steps)
        st, mf, msf = _summarize_pool(cand_s[0], cand_m[0], cand_l[0], score, t_budgets)
        max_f[i0:i1, 0] = mf.clamp(min=-65000.0).to(torch.float16).cpu()
        mass_f[i0:i1, 0] = msf.to(torch.float16).cpu()
        for T in t_budgets:
            acc[T][i0:i1, 0] = st[T]["acc"].cpu()
            exp_acc[T][i0:i1, 0] = st[T]["exp_acc"].to(torch.float16).cpu()
            s_t[T][i0:i1, 0] = st[T]["s_t"].clamp(min=-65000.0).to(torch.float16).cpu()
            gain_ub[T][i0:i1, 0] = st[T]["gain_ub"].to(torch.float16).cpu()
            active[T][i0:i1, 0] = st[T]["active"].cpu()
            max_d[T][i0:i1, 0] = st[T]["max_d"].cpu()

        hid = lh[:, None].expand(R, top_k, lh.shape[-1])
        ancK, ancV = [], []
        for s in range(max_depth - 1):
            d = s + 2
            q, kk, vv = m.qkv(hid, m.embed(tok), (p[:, None] + s).expand(R, top_k))
            ancK.append(kk)
            ancV.append(vv)
            Kt, Vt = torch.stack(ancK, 2).float(), torch.stack(ancV, 2).float()
            qg = q.view(R, top_k, m.nkv, g, m.hd).float()
            s_st = torch.einsum("rkngd,snd->rkngs", qg, Ks) * m.scale
            s_st = s_st.masked_fill(~smask[:, None, None, None, :], float("-inf"))
            s_tr = torch.einsum("rkngd,rkand->rknga", qg, Kt) * m.scale
            nS = Ks.shape[0]
            pr = torch.softmax(torch.cat([s_st, s_tr], -1), -1)
            o = torch.einsum("rkngs,snd->rkngd", pr[..., :nS], Vs) + \
                torch.einsum("rknga,rkand->rkngd", pr[..., nS:], Vt)
            hn = m.post(hid, o.to(hid.dtype).reshape(R, top_k, -1))
            clp = F.log_softmax(m.logits(hn).float(), -1)
            cv, ci = clp.topk(top_k, dim=-1)
            ctok = m.to_target(ci)
            cs = score[:, :, None] + cv.clamp(max=0.0)
            cm = match[:, :, None] & (ctok == tr[:, d - 1, None, None])
            cand_s.append(cs.reshape(R, -1))
            cand_m.append(cm.reshape(R, -1))
            cand_l.append(torch.full_like(cand_s[-1], float(d)))

            score, si = cs.reshape(R, -1).topk(top_k, dim=-1)
            # Frontier after depth d is `score` (unless d == max_depth, where no further expansion happens)
            f_sc = score if d < max_depth else torch.full_like(score, float("-inf"))
            S_all, M_all, L_all = torch.cat(cand_s, 1), torch.cat(cand_m, 1), torch.cat(cand_l, 1)
            st, mf, msf = _summarize_pool(S_all, M_all, L_all, f_sc, t_budgets)
            max_f[i0:i1, d - 1] = mf.clamp(min=-65000.0).to(torch.float16).cpu()
            mass_f[i0:i1, d - 1] = msf.to(torch.float16).cpu()
            for T in t_budgets:
                acc[T][i0:i1, d - 1] = st[T]["acc"].cpu()
                exp_acc[T][i0:i1, d - 1] = st[T]["exp_acc"].to(torch.float16).cpu()
                s_t[T][i0:i1, d - 1] = st[T]["s_t"].clamp(min=-65000.0).to(torch.float16).cpu()
                gain_ub[T][i0:i1, d - 1] = st[T]["gain_ub"].to(torch.float16).cpu()
                active[T][i0:i1, d - 1] = st[T]["active"].cpu()
                max_d[T][i0:i1, d - 1] = st[T]["max_d"].cpu()

            if s < max_depth - 2:
                par = si // top_k
                gat = lambda x: torch.gather(x, 1, par.view(R, top_k, *([1] * (x.dim() - 2))).expand(
                    -1, -1, *x.shape[2:]))
                hid = gat(hn)
                tok = torch.gather(ctok.reshape(R, -1), 1, si)
                match = torch.gather(cm.reshape(R, -1), 1, si)
                ancK = [gat(a) for a in ancK]
                ancV = [gat(a) for a in ancV]

    return {
        "kind": "beam",
        "k": top_k,
        "max_steps": max_depth - 1,
        "acc": acc,
        "exp_acc": exp_acc,
        "s_t": s_t,
        "gain_ub": gain_ub,
        "active": active,
        "max_d": max_d,
        "max_f": max_f,
        "mass_f": mass_f,
        "root_p1": root_p1,
        "root_p12": root_p12,
        "root_ent": root_ent,
    }


# ---------------------------------------------------------------------------------------- 2. Global Best-First (EAGLE-2)
@torch.no_grad()
def best_first_trace(m, h0, K0, V0, roots, truth, *, window, batch_b=4, max_steps=14, max_depth=15,
                     init_k=15, child_k=8, t_budgets=T_BUDGETS, chunk=32):
    """Global confidence-ranked (best-first / priority-queue) tree expansion across ALL depths.
    Step 0 (0 drafter expansions): top `init_k` depth-1 candidates from root logits.
    Each expansion step s = 1..max_steps:
      - Pops the `batch_b` highest-scoring unexpanded frontier nodes (with depth < max_depth) across ALL depths
        by `score - 1e-6 * depth`.
      - Runs ONE batched drafter forward pass on those `batch_b` nodes, where each node attends to the stable window
        [p - window, p - 1] plus ONLY its own tree-KV ancestors and itself, at its own RoPE position `p + depth - 1`.
      - Adds each expanded node's top `child_k` children to the global candidate pool and frontier.
    Records exact top-T stats after EVERY step s = 0..max_steps (so s=0..max_steps corresponds to D_equiv = s + 1).
    """
    R_tot = roots.numel()
    t_budgets = tuple(t_budgets)
    n_pts = max_steps + 1
    acc = {T: torch.zeros((R_tot, n_pts), dtype=torch.int8) for T in t_budgets}
    exp_acc = {T: torch.zeros((R_tot, n_pts), dtype=torch.float16) for T in t_budgets}
    s_t = {T: torch.zeros((R_tot, n_pts), dtype=torch.float16) for T in t_budgets}
    gain_ub = {T: torch.zeros((R_tot, n_pts), dtype=torch.float16) for T in t_budgets}
    active = {T: torch.zeros((R_tot, n_pts), dtype=torch.int8) for T in t_budgets}
    max_d = {T: torch.zeros((R_tot, n_pts), dtype=torch.int8) for T in t_budgets}
    max_f = torch.zeros((R_tot, n_pts), dtype=torch.float16)
    mass_f = torch.zeros((R_tot, n_pts), dtype=torch.float16)

    max_exp = max_steps * batch_b
    max_nodes = init_k + max_exp * child_k

    for i0 in range(0, R_tot, chunk):
        i1 = min(R_tot, i0 + chunk)
        p = roots[i0:i1]
        tr = truth[i0:i1]
        dev = h0.device
        R = p.numel()
        g = m.nh // m.nkv
        lo, hi = max(0, int(p.min()) - window), int(p.max())
        Ks, Vs = K0[lo:hi].float(), V0[lo:hi].float()
        jj = torch.arange(lo, hi, device=dev)
        smask = (jj[None] >= (p[:, None] - window)) & (jj[None] <= p[:, None] - 1)
        lh = h0[p - 1]
        lp = F.log_softmax(m.logits(lh).float(), -1)
        v0, ix0 = lp.topk(init_k, dim=-1)
        tok0, sc0 = m.to_target(ix0), v0.clamp(max=0.0)
        m0 = tok0 == tr[:, :1]

        # Expansion-level buffers: slot 0 = root (no tree KV ancestors, hidden = lh);
        # slots 1..max_exp = expanded nodes (KV stored at slot_idx - 1 in Kt/Vt).
        H_exp = torch.zeros((R, 1 + max_exp, lh.shape[-1]), dtype=lh.dtype, device=dev)
        H_exp[:, 0] = lh
        anc_exp = torch.zeros((R, 1 + max_exp, max_exp), dtype=torch.bool, device=dev)
        Kt = torch.zeros((R, max_exp, m.nkv, m.hd), dtype=torch.float32, device=dev)
        Vt = torch.zeros((R, max_exp, m.nkv, m.hd), dtype=torch.float32, device=dev)

        # Candidate pool buffers
        pool_tok = torch.zeros((R, max_nodes), dtype=torch.long, device=dev)
        pool_sc = torch.full((R, max_nodes), float("-inf"), dtype=torch.float32, device=dev)
        pool_m = torch.zeros((R, max_nodes), dtype=torch.bool, device=dev)
        pool_l = torch.zeros((R, max_nodes), dtype=torch.float32, device=dev)
        pool_par = torch.zeros((R, max_nodes), dtype=torch.long, device=dev)
        pool_exp = torch.zeros((R, max_nodes), dtype=torch.bool, device=dev)

        pool_tok[:, :init_k] = tok0
        pool_sc[:, :init_k] = sc0
        pool_m[:, :init_k] = m0
        pool_l[:, :init_k] = 1.0
        pool_par[:, :init_k] = 0
        n_cand = init_k
        n_exp = 0
        r_idx = torch.arange(R, device=dev)[:, None]

        def frontier_top_scores(n_c):
            avail = (~pool_exp[:, :n_c]) & (pool_l[:, :n_c] < float(max_depth))
            f_rank = torch.where(avail, pool_sc[:, :n_c] - 1e-6 * pool_l[:, :n_c],
                                 torch.full((R, n_c), float("-inf"), device=dev))
            kb = min(batch_b, n_c)
            _, fi = f_rank.topk(kb, dim=-1)
            f_sc = torch.where(avail.gather(1, fi), pool_sc[:, :n_c].gather(1, fi),
                               torch.full((R, kb), float("-inf"), device=dev))
            return fi, f_sc

        # Step 0 summary (0 expansions)
        fi, f_sc = frontier_top_scores(n_cand)
        st, mf, msf = _summarize_pool(pool_sc[:, :n_cand], pool_m[:, :n_cand], pool_l[:, :n_cand], f_sc, t_budgets)
        max_f[i0:i1, 0] = mf.clamp(min=-65000.0).to(torch.float16).cpu()
        mass_f[i0:i1, 0] = msf.to(torch.float16).cpu()
        for T in t_budgets:
            acc[T][i0:i1, 0] = st[T]["acc"].cpu()
            exp_acc[T][i0:i1, 0] = st[T]["exp_acc"].to(torch.float16).cpu()
            s_t[T][i0:i1, 0] = st[T]["s_t"].clamp(min=-65000.0).to(torch.float16).cpu()
            gain_ub[T][i0:i1, 0] = st[T]["gain_ub"].to(torch.float16).cpu()
            active[T][i0:i1, 0] = st[T]["active"].cpu()
            max_d[T][i0:i1, 0] = st[T]["max_d"].cpu()

        for s in range(max_steps):
            # Pop top batch_b unexpanded frontier nodes
            sel_idx = fi                                                                    # [R, B]
            sel_valid = torch.isfinite(f_sc)                                                # [R, B]
            pool_exp.scatter_(1, sel_idx, pool_exp.gather(1, sel_idx) | sel_valid)

            sel_tok = pool_tok.gather(1, sel_idx)                                           # [R, B]
            sel_sc = pool_sc.gather(1, sel_idx)                                             # [R, B]
            sel_m = pool_m.gather(1, sel_idx)                                               # [R, B]
            sel_l = pool_l.gather(1, sel_idx).long()                                        # [R, B] (1..max_depth-1)
            sel_par = pool_par.gather(1, sel_idx)                                           # [R, B]

            hid = H_exp[r_idx, sel_par]                                                     # [R, B, H]
            pos = p[:, None] + sel_l.clamp(min=1) - 1                                       # [R, B]
            q, kk, vv = m.qkv(hid, m.embed(sel_tok), pos)

            # Write new KV slots [n_exp .. n_exp + batch_b - 1]
            s_lo, s_hi = n_exp, n_exp + batch_b
            Kt[:, s_lo:s_hi] = kk.float()
            Vt[:, s_lo:s_hi] = vv.float()

            # Build ancestor mask for these batch_b nodes: parent's ancestors + self slot
            cur_anc = anc_exp[r_idx, sel_par, :s_hi].clone()                                # [R, B, s_hi]
            b_ar = torch.arange(batch_b, device=dev)
            cur_anc[:, b_ar, s_lo + b_ar] = True
            anc_exp[:, 1 + s_lo:1 + s_hi, :s_hi] = cur_anc

            qg = q.view(R, batch_b, m.nkv, g, m.hd).float()
            s_st = torch.einsum("rbngd,snd->rbngs", qg, Ks) * m.scale
            s_st = s_st.masked_fill(~smask[:, None, None, None, :], float("-inf"))
            s_tr = torch.einsum("rbngd,rand->rbnga", qg, Kt[:, :s_hi]) * m.scale
            s_tr = s_tr.masked_fill(~cur_anc[:, :, None, None, :], float("-inf"))
            nS = Ks.shape[0]
            pr = torch.softmax(torch.cat([s_st, s_tr], -1), -1)
            o = torch.einsum("rbngs,snd->rbngd", pr[..., :nS], Vs) + \
                torch.einsum("rbnga,rand->rbngd", pr[..., nS:], Vt[:, :s_hi])
            hn = m.post(hid, o.to(hid.dtype).reshape(R, batch_b, -1))
            H_exp[:, 1 + s_lo:1 + s_hi] = hn

            clp = F.log_softmax(m.logits(hn).float(), -1)
            cv, ci = clp.topk(child_k, dim=-1)                                              # [R, B, child_k]
            ctok = m.to_target(ci)
            cs = sel_sc[:, :, None] + cv.clamp(max=0.0)
            cs = torch.where(sel_valid[:, :, None], cs, torch.full_like(cs, float("-inf")))
            cd = (sel_l + 1).clamp(max=max_depth)                                           # [R, B]
            # Truth token at depth cd (1-based -> index cd - 1)
            tr_d = tr.gather(1, (cd - 1).clamp(min=0, max=tr.shape[1] - 1))                 # [R, B]
            cm = sel_m[:, :, None] & sel_valid[:, :, None] & (ctok == tr_d[:, :, None])
            c_par = (1 + s_lo + b_ar)[None, :, None].expand(R, batch_b, child_k)
            c_l = cd[:, :, None].expand(R, batch_b, child_k).float()

            c_lo, c_hi = n_cand, n_cand + batch_b * child_k
            pool_tok[:, c_lo:c_hi] = ctok.reshape(R, -1)
            pool_sc[:, c_lo:c_hi] = cs.reshape(R, -1)
            pool_m[:, c_lo:c_hi] = cm.reshape(R, -1)
            pool_l[:, c_lo:c_hi] = c_l.reshape(R, -1)
            pool_par[:, c_lo:c_hi] = c_par.reshape(R, -1)
            n_cand = c_hi
            n_exp = s_hi

            fi, f_sc = frontier_top_scores(n_cand)
            f_sc_rec = f_sc if s < max_steps - 1 else torch.full_like(f_sc, float("-inf"))
            st, mf, msf = _summarize_pool(pool_sc[:, :n_cand], pool_m[:, :n_cand], pool_l[:, :n_cand],
                                          f_sc_rec, t_budgets)
            max_f[i0:i1, s + 1] = mf.clamp(min=-65000.0).to(torch.float16).cpu()
            mass_f[i0:i1, s + 1] = msf.to(torch.float16).cpu()
            for T in t_budgets:
                acc[T][i0:i1, s + 1] = st[T]["acc"].cpu()
                exp_acc[T][i0:i1, s + 1] = st[T]["exp_acc"].to(torch.float16).cpu()
                s_t[T][i0:i1, s + 1] = st[T]["s_t"].clamp(min=-65000.0).to(torch.float16).cpu()
                gain_ub[T][i0:i1, s + 1] = st[T]["gain_ub"].to(torch.float16).cpu()
                active[T][i0:i1, s + 1] = st[T]["active"].cpu()
                max_d[T][i0:i1, s + 1] = st[T]["max_d"].cpu()

    return {
        "kind": "best_first",
        "k": batch_b,
        "max_steps": max_steps,
        "acc": acc,
        "exp_acc": exp_acc,
        "s_t": s_t,
        "gain_ub": gain_ub,
        "active": active,
        "max_d": max_d,
        "max_f": max_f,
        "mass_f": mass_f,
    }


# ---------------------------------------------------------------------------------------- 2b. Per-node best-first ref
@torch.no_grad()
def best_first_ref(m, taps, ids, p, window, batch_b, steps, max_depth, total, init_k=15, child_k=8):
    """Plain per-root reference for `best_first_trace` (explicit KV lists, one node at a time) for unit testing.
    Returns (tokens, parents, levels, sel_ids)."""
    S = p
    state = m.project(taps[:S])
    pos = torch.arange(S)
    q, k, v = m.qkv(state, m.embed(ids[1:S + 1]), pos)
    keys, vals = [], []
    h_last = None
    for t in range(S):
        keys.append(k[t])
        vals.append(v[t])
        lo = max(0, t - window + 1)
        o = _attend(m, q[t], torch.stack(keys[lo:t + 1]), torch.stack(vals[lo:t + 1]))
        h_last = m.post(state[t], o)
    stk, stv = torch.stack(keys[max(0, S - window):S]), torch.stack(vals[max(0, S - window):S])
    nodes = []
    lp = F.log_softmax(m.logits(h_last).float(), -1)
    vv, ii = lp.topk(init_k)
    for j in range(init_k):
        nodes.append({"tok": int(m.to_target(ii[j])), "score": float(min(vv[j], 0.0)), "level": 1, "parent": -1,
                      "hid": h_last, "expanded": False})
    for _ in range(steps):
        avail = [i for i, nd in enumerate(nodes) if (not nd["expanded"]) and nd["level"] < max_depth]
        avail.sort(key=lambda i: -(nodes[i]["score"] - 1e-6 * nodes[i]["level"]))
        picked = avail[:batch_b]
        for idx in picked:
            nd = nodes[idx]
            nd["expanded"] = True
            qq, kk, vvv = m.qkv(nd["hid"], m.embed(torch.tensor(nd["tok"])), torch.tensor(S + nd["level"] - 1))
            nd["k"], nd["v"] = kk, vvv
            chain, c = [], idx
            while c != -1:
                if "k" in nodes[c]:
                    chain.append(c)
                c = nodes[c]["parent"]
            ks = torch.cat([stk, torch.stack([nodes[c]["k"] for c in reversed(chain)])])
            vs = torch.cat([stv, torch.stack([nodes[c]["v"] for c in reversed(chain)])])
            hn = m.post(nd["hid"], _attend(m, qq, ks, vs))
            clp = F.log_softmax(m.logits(hn).float(), -1)
            cv, ci = clp.topk(child_k)
            for j in range(child_k):
                nodes.append({"tok": int(m.to_target(ci[j])), "score": nd["score"] + float(min(cv[j], 0.0)),
                              "level": nd["level"] + 1, "parent": idx, "hid": hn, "expanded": False})
    rank = sorted(range(len(nodes)), key=lambda i: -(nodes[i]["score"] - 1e-6 * nodes[i]["level"]))[:total]
    sel = sorted(rank)
    return [nodes[i]["tok"] for i in sel], [nodes[i]["parent"] for i in sel], [nodes[i]["level"] for i in sel], sel


# ---------------------------------------------------------------------------------------- 3. Static fixed-topology tree
# Spec format: list of levels; level 0 = [root_children]; level d >= 1 = list of child counts for each node of level d-1.
STATIC_TOPOLOGIES = {
    # 3 + (2+1+1) + (2+1+0+0) + (2+0+0) + (2+0) + (1+0) = 15 nodes, depth 6, max width 4
    "static_deep_D6_T15": ([3], [2, 1, 1], [2, 1, 0, 0], [2, 0, 0], [2, 0], [1, 0]),
    # 4 + (2+2+2+1) + (1+1+1+0+0+0+0) + (1+0+0) = 15 nodes, depth 4, max width 4
    "static_wide_D4_T15": ([4], [2, 2, 2, 1], [1, 1, 1, 0, 0, 0, 0], [1, 0, 0]),
    # 2 + (2+1) + (2+1+0) + (2+0+0) + (1+1) + (1+0) + (1,) + (1,) = 15 nodes, depth 8, max width 3
    "static_narrow_D8_T15": ([2], [2, 1], [2, 1, 0], [2, 0, 0], [1, 1], [1, 0], [1], [1]),
}


@torch.no_grad()
def static_tree_accept(m, h0, K0, V0, roots, truth, *, window, spec, chunk=64):
    """Evaluate a truly static fixed-topology tree (NO cumulative-probability reranking).
    Every node at depth d takes its fixed top-c_i children by local conditional probability only.
    Returns accepted [R] (0..len(spec)) and (max_width, depth, total_nodes).
    """
    R_tot = roots.numel()
    depth = len(spec)
    total_nodes = sum(sum(lvl) for lvl in spec)
    max_width = max(sum(1 for c in lvl if c > 0) for lvl in spec[1:]) if depth > 1 else 1
    out = torch.zeros(R_tot, dtype=torch.int8)

    for i0 in range(0, R_tot, chunk):
        i1 = min(R_tot, i0 + chunk)
        p = roots[i0:i1]
        tr = truth[i0:i1]
        dev = h0.device
        R = p.numel()
        g = m.nh // m.nkv
        lo, hi = max(0, int(p.min()) - window), int(p.max())
        Ks, Vs = K0[lo:hi].float(), V0[lo:hi].float()
        jj = torch.arange(lo, hi, device=dev)
        smask = (jj[None] >= (p[:, None] - window)) & (jj[None] <= p[:, None] - 1)
        lh = h0[p - 1]
        lp = F.log_softmax(m.logits(lh).float(), -1)
        c0 = spec[0][0]
        _, ix = lp.topk(c0, dim=-1)
        tok = m.to_target(ix)
        match = tok == tr[:, :1]
        best = match.any(dim=-1).long()
        hid = lh[:, None].expand(R, c0, lh.shape[-1])
        ancK, ancV = [], []

        for s, counts in enumerate(spec[1:]):
            d = s + 2
            active_parents = [idx for idx, c in enumerate(counts) if c > 0]
            if not active_parents:
                break
            ap = torch.tensor(active_parents, device=dev)
            k_cur = len(active_parents)
            tok_p = tok[:, ap]
            hid_p = hid[:, ap]
            match_p = match[:, ap]
            ancK_p = [a[:, ap] for a in ancK]
            ancV_p = [a[:, ap] for a in ancV]

            q, kk, vv = m.qkv(hid_p, m.embed(tok_p), (p[:, None] + s).expand(R, k_cur))
            ancK_p.append(kk)
            ancV_p.append(vv)
            Kt, Vt = torch.stack(ancK_p, 2).float(), torch.stack(ancV_p, 2).float()
            qg = q.view(R, k_cur, m.nkv, g, m.hd).float()
            s_st = torch.einsum("rkngd,snd->rkngs", qg, Ks) * m.scale
            s_st = s_st.masked_fill(~smask[:, None, None, None, :], float("-inf"))
            s_tr = torch.einsum("rkngd,rkand->rknga", qg, Kt) * m.scale
            nS = Ks.shape[0]
            pr = torch.softmax(torch.cat([s_st, s_tr], -1), -1)
            o = torch.einsum("rkngs,snd->rkngd", pr[..., :nS], Vs) + \
                torch.einsum("rknga,rkand->rkngd", pr[..., nS:], Vt)
            hn = m.post(hid_p, o.to(hid_p.dtype).reshape(R, k_cur, -1))
            max_c = max(counts[j] for j in active_parents)
            clp = F.log_softmax(m.logits(hn).float(), -1)
            _, ci = clp.topk(max_c, dim=-1)
            ctok = m.to_target(ci)

            next_tok, next_hid, next_match = [], [], []
            next_ancK = [[] for _ in range(len(ancK_p))]
            next_ancV = [[] for _ in range(len(ancV_p))]
            for bi, pidx in enumerate(active_parents):
                c = counts[pidx]
                tk = ctok[:, bi, :c]
                mt = match_p[:, bi:bi + 1] & (tk == tr[:, d - 1:d])
                next_tok.append(tk)
                next_match.append(mt)
                next_hid.append(hn[:, bi:bi + 1].expand(R, c, -1))
                for ai in range(len(ancK_p)):
                    next_ancK[ai].append(ancK_p[ai][:, bi:bi + 1].expand(R, c, -1, -1))
                    next_ancV[ai].append(ancV_p[ai][:, bi:bi + 1].expand(R, c, -1, -1))
            tok = torch.cat(next_tok, dim=1)
            match = torch.cat(next_match, dim=1)
            hid = torch.cat(next_hid, dim=1)
            ancK = [torch.cat(x, dim=1) for x in next_ancK]
            ancV = [torch.cat(x, dim=1) for x in next_ancV]
            best = torch.where(match.any(dim=-1), torch.full_like(best, d), best)
        out[i0:i1] = best.to(torch.int8).cpu()
    return out, (max_width, depth, total_nodes)


# ---------------------------------------------------------------------------------------- 4. Policy simulation & Cost
def _draft_step_ms(c: Cost, k: int, steps: int, *, lookup_used: bool = False):
    """Exact cost.py draft time for a round using width k and `steps` expansion steps (depth D = steps + 1)."""
    D = steps + 1
    if k == 1 and D >= 2:
        t_d = c.draft_ms(0, D)
    else:
        t_d = c.draft_ms(k, D)
    return t_d + (c.lookup_ms if lookup_used else 0.0)


def _draft_var_width_ms(c: Cost, widths, *, lookup_used: bool = False):
    """Cost.py draft time when step s uses active width k_s (widths = list of active widths for expansion steps)."""
    if not widths:
        return c.draft_ms(1, 1) + (c.lookup_ms if lookup_used else 0.0)
    # Use cost.py's per-level slope `c.step[kk]` plus `c.adv` and one root-logits step
    def step_cost(k):
        if k <= 1:
            kk = 0 if 0 in c.step else min(c.step, key=lambda x: abs(x - 1))
        else:
            kk = k if k in c.step else min(c.step, key=lambda x: abs(x - k))
        return c.step[kk]
    t_d = c.adv + step_cost(widths[0]) + sum(step_cost(k) for k in widths)
    return t_d + (c.lookup_ms if lookup_used else 0.0)


def simulate_rounds(acc_per_root, draft_ms_per_root, verify_ms_per_root, overhead_ms, i0, i_last,
                    steps_per_root=None, width_per_root=None, max_d_per_root=None):
    """Replay lossless greedy verification rounds from i0 to i_last using per-root decisions.
    Only VISITED rounds contribute to cost and round statistics (exact online equivalence).
    """
    p = i0
    rounds = 0
    tot_draft = 0.0
    tot_verify = 0.0
    tot_steps = 0.0
    tot_width = 0.0
    tot_maxd = 0.0
    while p <= i_last:
        idx = p - i0
        a = int(acc_per_root[idx])
        tot_draft += float(draft_ms_per_root[idx])
        tot_verify += float(verify_ms_per_root[idx])
        if steps_per_root is not None:
            tot_steps += float(steps_per_root[idx])
        if width_per_root is not None:
            tot_width += float(width_per_root[idx])
        if max_d_per_root is not None:
            tot_maxd += float(max_d_per_root[idx])
        p += min(a, i_last - p) + 1
        rounds += 1
    gen = i_last - i0 + 1
    tot_ms = tot_draft + tot_verify + rounds * overhead_ms
    return {
        "gen": gen,
        "rounds": rounds,
        "tot_ms": tot_ms,
        "tot_draft_ms": tot_draft,
        "tot_verify_ms": tot_verify,
        "tot_steps": tot_steps,
        "tot_width": tot_width,
        "tot_maxd": tot_maxd,
    }


def _choose_stop_step(trace, T, policy, c: Cost, L: int, *,
                      d_min=2, d_max=15, tau=0.1, alpha=1.0, use_var_width=False, lookup_used=False):
    """For every root r, choose stopping index s in [d_min - 1, min(d_max - 1, max_steps)].
    Returns (acc [R], draft_ms [R], steps [R], mean_width [R], max_d [R]).
    """
    acc_m = trace["acc"][T]                                     # [R, S+1]
    exp_m = trace["exp_acc"][T].float()                         # [R, S+1]
    st_m = trace["s_t"][T].float()                              # [R, S+1]
    gub_m = trace["gain_ub"][T].float()                         # [R, S+1]
    act_m = trace["active"][T]                                  # [R, S+1]
    md_m = trace["max_d"][T]                                    # [R, S+1]
    mf_m = trace["max_f"].float()                               # [R, S+1]
    msf_m = trace["mass_f"].float()                             # [R, S+1]
    R, n_pts = acc_m.shape
    s_lo = max(0, d_min - 1)
    s_hi = min(n_pts - 1, d_max - 1)
    k = int(trace["k"])
    t_ver = c.verify_ms(L, 16)
    kk = 0 if (k == 1 and 0 in c.step) else (k if k in c.step else min(c.step, key=lambda x: abs(x - k)))
    t_step = c.step[kk]

    if policy == "fixed":
        chosen = torch.full((R,), s_hi, dtype=torch.long)
    else:
        chosen = torch.full((R,), s_hi, dtype=torch.long)
        stopped = torch.zeros(R, dtype=torch.bool)
        for s in range(s_lo, s_hi):
            if policy == "bnb":
                # Exact branch-and-bound: no unexpanded frontier node beats the T-th candidate
                cond = act_m[:, s] <= 0
            elif policy == "maxp":
                cond = (act_m[:, s] <= 0) | (mf_m[:, s].exp() < tau)
            elif policy == "mass":
                cond = (act_m[:, s] <= 0) | (msf_m[:, s] < tau)
            elif policy == "gain":
                cond = (act_m[:, s] <= 0) | (gub_m[:, s] < tau)
            elif policy == "cost_aware":
                t_d_now = _draft_step_ms(c, k, s, lookup_used=lookup_used)
                t_round = t_d_now + t_ver + c.overhead
                cur_rate = (1.0 + exp_m[:, s]) / t_round        # expected tokens per ms
                cond = (act_m[:, s] <= 0) | ((gub_m[:, s] / t_step) < (alpha * cur_rate))
            elif policy == "cost_maxp":
                t_d_now = _draft_step_ms(c, k, s, lookup_used=lookup_used)
                t_round = t_d_now + t_ver + c.overhead
                cur_rate = (1.0 + exp_m[:, s]) / t_round
                cond = (act_m[:, s] <= 0) | ((mf_m[:, s].exp() / t_step) < (alpha * cur_rate))
            else:
                raise ValueError(f"Unknown policy: {policy}")
            newly = (~stopped) & cond
            chosen = torch.where(newly, torch.full_like(chosen, s), chosen)
            stopped = stopped | newly

    r_ar = torch.arange(R)
    acc = acc_m[r_ar, chosen].tolist()
    md = md_m[r_ar, chosen].tolist()
    steps = chosen.tolist()
    if not use_var_width:
        d_ms = [_draft_step_ms(c, k, s, lookup_used=lookup_used) for s in steps]
        mw = [float(k) for _ in steps]
    else:
        d_ms, mw = [], []
        act_l = act_m.tolist()
        for r, s in enumerate(steps):
            # Step j (0..s-1) expanded frontier from state j (clamped to [1, k])
            ws = [max(1, min(k, act_l[r][j])) for j in range(s)]
            d_ms.append(_draft_var_width_ms(c, ws, lookup_used=lookup_used))
            mw.append(sum(ws) / len(ws) if ws else float(k))
    return acc, d_ms, steps, mw, md


def _eval_router(traj_rec, c: Cost, L: int, *, low_cfg, mid_cfg, high_cfg, th_lo, th_hi, T=15):
    """Root-confidence per-round router: picks (k, D) from root top-1 prob p1 alone (CUDA-graph friendly!).
    `low_cfg / mid_cfg / high_cfg` are (trace_key, D) tuples."""
    p1 = traj_rec["beam_k8"]["root_p1"].float()
    R = p1.numel()
    acc, d_ms, steps, mw, md = [], [], [], [], []
    cfgs = (low_cfg, mid_cfg, high_cfg)
    pre = {}
    for tk, D in set(cfgs):
        tr = traj_rec[tk]
        s = D - 1
        k = int(tr["k"])
        pre[(tk, D)] = (
            tr["acc"][T][:, s].tolist(),
            _draft_step_ms(c, k, s),
            s,
            float(k),
            tr["max_d"][T][:, s].tolist(),
        )
    p1_l = p1.tolist()
    for r in range(R):
        cfg = high_cfg if p1_l[r] >= th_hi else (mid_cfg if p1_l[r] >= th_lo else low_cfg)
        a_l, ms, s, w, md_l = pre[cfg]
        acc.append(a_l[r])
        d_ms.append(ms)
        steps.append(s)
        mw.append(w)
        md.append(md_l[r])
    return acc, d_ms, steps, mw, md


# ---------------------------------------------------------------------------------------- 5. Split & Candidate Grid
def split_trajs(trajs, mode="even_dev"):
    """Split evalv2 trajectories 50/50 stratified by context length L (3 dev / 3 test per length).
    `even_dev`: slots {0, 2, 4} (pg19#1, govreport, code) = dev; {1, 3, 5} (arxiv, wiki, pg19#2) = test.
    `odd_dev`:  swapped (sanity check only; never used to pick reported hyperparams).
    """
    by_L = defaultdict(list)
    for idx, t in enumerate(trajs):
        by_L[int(t["L"])].append(idx)
    dev_idx, test_idx = [], []
    for L in sorted(by_L):
        for slot, idx in enumerate(by_L[L]):
            is_even = (slot % 2 == 0)
            if (is_even and mode == "even_dev") or ((not is_even) and mode == "odd_dev"):
                dev_idx.append(idx)
            else:
                test_idx.append(idx)
    return dev_idx, test_idx


def build_candidate_specs():
    """All fixed baselines and dynamic tree families to evaluate (hyperparameters selected strictly on dev half)."""
    specs = []
    # --- Control: truly static fixed-topology trees (no cum-prob rerank) ---
    for name in STATIC_TOPOLOGIES:
        specs.append({"family": "static_topo", "name": name, "kind": "static_topo", "topo": name})

    # --- Fixed-schedule EAGLE-3 beam trees (current baseline = fixed_k8_D6_T15) ---
    for k, Ds in ((8, (4, 6, 8, 10, 12, 15)), (4, (6, 8, 10, 12, 15)), (2, (8, 10, 12, 15)), (1, (7, 10, 15))):
        for D in Ds:
            specs.append({"family": "fixed_beam", "name": f"fixed_k{k}_D{D}_T15",
                          "kind": "trace", "trace": f"beam_k{k}", "policy": "fixed", "d_max": D, "T": 15})

    # --- Dynamic Family A: Global Best-First (EAGLE-2 priority queue across all depths) ---
    # Fixed step budgets (apples-to-apples draft cost vs level-by-level beam search)
    for b, Ss in ((8, (5, 7, 9, 11)), (4, (5, 7, 9, 11, 14)), (2, (7, 9, 11, 14)), (1, (7, 10, 14))):
        for S in Ss:
            specs.append({"family": "best_first_fixed", "name": f"bf_B{b}_S{S}_T15",
                          "kind": "trace", "trace": f"bf_B{b}", "policy": "fixed", "d_max": S + 1, "T": 15})
    # Adaptive stopping on Global Best-First
    for b in (4, 8, 2):
        for dm in (8, 10, 12, 15):
            specs.append({"family": "best_first_dyn", "name": f"bf_B{b}_bnb_D{dm}_T15",
                          "kind": "trace", "trace": f"bf_B{b}", "policy": "bnb", "d_min": 2, "d_max": dm, "T": 15})
        for dm in (10, 15):
            for tau in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
                specs.append({"family": "best_first_dyn", "name": f"bf_B{b}_maxp{tau:.2f}_D{dm}_T15",
                              "kind": "trace", "trace": f"bf_B{b}", "policy": "maxp", "d_min": 2, "d_max": dm,
                              "tau": tau, "T": 15})
        for alpha in (0.25, 0.50, 0.75, 1.00, 1.50, 2.00):
            specs.append({"family": "best_first_dyn", "name": f"bf_B{b}_cost{alpha:.2f}_T15",
                          "kind": "trace", "trace": f"bf_B{b}", "policy": "cost_aware", "d_min": 2, "d_max": 15,
                          "alpha": alpha, "T": 15})
            specs.append({"family": "best_first_dyn", "name": f"bf_B{b}_cmaxp{alpha:.2f}_T15",
                          "kind": "trace", "trace": f"bf_B{b}", "policy": "cost_maxp", "d_min": 2, "d_max": 15,
                          "alpha": alpha, "T": 15})

    # --- Dynamic Family B: Adaptive Depth on Beam Tree ---
    for k in (8, 4, 2):
        for dm in (8, 10, 12, 15):
            specs.append({"family": "dyn_depth", "name": f"beam_k{k}_bnb_D{dm}_T15",
                          "kind": "trace", "trace": f"beam_k{k}", "policy": "bnb", "d_min": 2, "d_max": dm, "T": 15})
        for dm in (10, 15):
            for tau in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
                specs.append({"family": "dyn_depth", "name": f"beam_k{k}_maxp{tau:.2f}_D{dm}_T15",
                              "kind": "trace", "trace": f"beam_k{k}", "policy": "maxp", "d_min": 2, "d_max": dm,
                              "tau": tau, "T": 15})
        for tau in (0.05, 0.10, 0.20, 0.35, 0.50):
            specs.append({"family": "dyn_depth", "name": f"beam_k{k}_mass{tau:.2f}_T15",
                          "kind": "trace", "trace": f"beam_k{k}", "policy": "mass", "d_min": 2, "d_max": 15,
                          "tau": tau, "T": 15})
        for alpha in (0.25, 0.50, 0.75, 1.00, 1.50, 2.00):
            specs.append({"family": "dyn_depth", "name": f"beam_k{k}_cost{alpha:.2f}_T15",
                          "kind": "trace", "trace": f"beam_k{k}", "policy": "cost_aware", "d_min": 2, "d_max": 15,
                          "alpha": alpha, "T": 15})
            specs.append({"family": "dyn_depth", "name": f"beam_k{k}_cmaxp{alpha:.2f}_T15",
                          "kind": "trace", "trace": f"beam_k{k}", "policy": "cost_maxp", "d_min": 2, "d_max": 15,
                          "alpha": alpha, "T": 15})

    # --- Dynamic Family C: Adaptive Width (exact BnB active beam width) ---
    for k in (8, 4):
        for pol, extra in (("bnb", {}), ("maxp", {"tau": 0.10}), ("cost_aware", {"alpha": 1.0}),
                           ("cost_maxp", {"alpha": 1.0})):
            tag = f"{pol}" + (f"{extra['tau']:.2f}" if "tau" in extra else
                              f"{extra['alpha']:.2f}" if "alpha" in extra else "")
            specs.append({"family": "dyn_width", "name": f"varw_k{k}_{tag}_T15",
                          "kind": "trace", "trace": f"beam_k{k}", "policy": pol, "d_min": 2, "d_max": 15,
                          "T": 15, "use_var_width": True, **extra})

    # --- Dynamic Family D: Root-Confidence Per-Round Router (2-3 static CUDA graphs) ---
    router_triples = [
        ("r_k8d4_k8d6_k2d12", ("beam_k8", 4), ("beam_k8", 6), ("beam_k2", 12)),
        ("r_k8d4_k4d8_k2d12", ("beam_k8", 4), ("beam_k4", 8), ("beam_k2", 12)),
        ("r_k8d4_k4d8_k4d12", ("beam_k8", 4), ("beam_k4", 8), ("beam_k4", 12)),
        ("r_k8d4_k4d8_k1d15", ("beam_k8", 4), ("beam_k4", 8), ("beam_k1", 15)),
        ("r_k8d5_k8d8_k2d15", ("beam_k8", 5), ("beam_k8", 8), ("beam_k2", 15)),
        ("r_k8d6_k8d8_k4d12", ("beam_k8", 6), ("beam_k8", 8), ("beam_k4", 12)),
    ]
    for rname, lo, mid, hi in router_triples:
        for th_lo, th_hi in ((0.40, 0.80), (0.50, 0.85), (0.50, 0.90), (0.60, 0.90), (0.60, 0.95)):
            specs.append({"family": "root_router", "name": f"{rname}_{th_lo:.2f}_{th_hi:.2f}",
                          "kind": "router", "low_cfg": lo, "mid_cfg": mid, "high_cfg": hi,
                          "th_lo": th_lo, "th_hi": th_hi, "T": 15})

    # --- Hybrid Family E: Tree + Prompt Lookup (fixed vs dynamic tree + hit-gated lookup) ---
    # Baseline offline best from exp 33 README: k4_D8_T12 + lookup_n3
    specs.append({"family": "fixed_lookup", "name": "fixed_k4_D8_T12+lookup_n3",
                  "kind": "lookup_hybrid", "trace": "beam_k4", "policy": "fixed", "d_max": 8,
                  "n_lk": 3, "min_hit": 0})
    specs.append({"family": "fixed_lookup", "name": "fixed_k8_D6_T12+lookup_n3",
                  "kind": "lookup_hybrid", "trace": "beam_k8", "policy": "fixed", "d_max": 6,
                  "n_lk": 3, "min_hit": 0})
    for trace_k in ("beam_k4", "beam_k8", "bf_B4"):
        for n_lk in (3, 4, 5):
            for min_hit in (0, 2, 3):  # 0=always reserve n_lk; 2=bigram+; 3=trigram only
                for pol, kw in (("bnb", {}), ("maxp", {"tau": 0.10}), ("cost_aware", {"alpha": 1.0}),
                                ("cost_maxp", {"alpha": 1.0})):
                    tag = pol + (f"{kw['tau']:.2f}" if "tau" in kw else f"{kw['alpha']:.2f}" if "alpha" in kw else "")
                    specs.append({"family": "dyn_lookup",
                                  "name": f"{trace_k}_{tag}+lk{n_lk}_h{min_hit}",
                                  "kind": "lookup_hybrid", "trace": trace_k, "policy": pol,
                                  "d_min": 2, "d_max": 15, "n_lk": n_lk, "min_hit": min_hit, **kw})
    return specs


def score_spec_on_traj(spec, traj_rec, c: Cost, gen_limit=0):
    """Score one arm spec on one trajectory record. Returns simulate_rounds dict."""
    L = int(traj_rec["L"])
    i0, i_last_full = traj_rec["seg"]
    i_last = i_last_full if gen_limit == 0 else min(i_last_full, i0 + gen_limit - 1)
    n_roots = i_last - i0 + 1
    t_ver16 = c.verify_ms(L, 16)
    kind = spec["kind"]

    if kind == "static_topo":
        info = traj_rec["static"][spec["topo"]]
        acc = info["acc"][:n_roots].tolist()
        w, d, _ = info["shape"]
        d_ms = [_draft_step_ms(c, w, d - 1)] * n_roots
        v_ms = [t_ver16] * n_roots
        return simulate_rounds(acc, d_ms, v_ms, c.overhead, i0, i_last,
                               steps_per_root=[d - 1] * n_roots,
                               width_per_root=[float(w)] * n_roots,
                               max_d_per_root=[d] * n_roots)

    if kind == "trace":
        tr = traj_rec[spec["trace"]]
        acc, d_ms, steps, mw, md = _choose_stop_step(
            tr, spec["T"], spec["policy"], c, L,
            d_min=spec.get("d_min", 2), d_max=spec.get("d_max", 15),
            tau=spec.get("tau", 0.1), alpha=spec.get("alpha", 1.0),
            use_var_width=spec.get("use_var_width", False), lookup_used=False)
        v_ms = [t_ver16] * n_roots
        return simulate_rounds(acc[:n_roots], d_ms[:n_roots], v_ms, c.overhead, i0, i_last,
                               steps_per_root=steps[:n_roots], width_per_root=mw[:n_roots],
                               max_d_per_root=md[:n_roots])

    if kind == "router":
        acc, d_ms, steps, mw, md = _eval_router(
            traj_rec, c, L,
            low_cfg=spec["low_cfg"], mid_cfg=spec["mid_cfg"], high_cfg=spec["high_cfg"],
            th_lo=spec["th_lo"], th_hi=spec["th_hi"], T=spec["T"])
        v_ms = [t_ver16] * n_roots
        return simulate_rounds(acc[:n_roots], d_ms[:n_roots], v_ms, c.overhead, i0, i_last,
                               steps_per_root=steps[:n_roots], width_per_root=mw[:n_roots],
                               max_d_per_root=md[:n_roots])

    if kind == "lookup_hybrid":
        n_lk = int(spec["n_lk"])
        min_hit = int(spec["min_hit"])
        T_sub = 15 - n_lk
        tr = traj_rec[spec["trace"]]
        acc_sub, d_sub, st_sub, mw_sub, md_sub = _choose_stop_step(
            tr, T_sub, spec["policy"], c, L,
            d_min=spec.get("d_min", 2), d_max=spec.get("d_max", 15),
            tau=spec.get("tau", 0.1), alpha=spec.get("alpha", 1.0), lookup_used=True)
        lk_acc = traj_rec["lookup"][n_lk]["acc"]
        lk_hits = traj_rec["lookup"][n_lk]["hits"]
        if min_hit == 0:
            acc = [max(a, b) for a, b in zip(acc_sub[:n_roots], lk_acc[:n_roots])]
            d_ms, steps, mw, md = d_sub[:n_roots], st_sub[:n_roots], mw_sub[:n_roots], md_sub[:n_roots]
        else:
            acc_full, d_full, st_full, mw_full, md_full = _choose_stop_step(
                tr, 15, spec["policy"], c, L,
                d_min=spec.get("d_min", 2), d_max=spec.get("d_max", 15),
                tau=spec.get("tau", 0.1), alpha=spec.get("alpha", 1.0), lookup_used=True)
            acc, d_ms, steps, mw, md = [], [], [], [], []
            for r in range(n_roots):
                if lk_hits[r] >= min_hit:
                    acc.append(max(acc_sub[r], lk_acc[r]))
                    d_ms.append(d_sub[r])
                    steps.append(st_sub[r])
                    mw.append(mw_sub[r])
                    md.append(md_sub[r])
                else:
                    acc.append(acc_full[r])
                    d_ms.append(d_full[r])
                    steps.append(st_full[r])
                    mw.append(mw_full[r])
                    md.append(md_full[r])
        v_ms = [t_ver16] * n_roots
        return simulate_rounds(acc, d_ms, v_ms, c.overhead, i0, i_last,
                               steps_per_root=steps, width_per_root=mw, max_d_per_root=md)

    raise ValueError(f"Unknown spec kind: {kind}")


def pool_metrics(records):
    """Pool simulate_rounds dicts across a set of trajectories."""
    gen = sum(r["gen"] for r in records)
    rds = sum(r["rounds"] for r in records)
    ms = sum(r["tot_ms"] for r in records)
    dms = sum(r["tot_draft_ms"] for r in records)
    vms = sum(r["tot_verify_ms"] for r in records)
    stp = sum(r["tot_steps"] for r in records)
    wdt = sum(r["tot_width"] for r in records)
    mxd = sum(r["tot_maxd"] for r in records)
    return {
        "n_traj": len(records),
        "gen": gen,
        "rounds": rds,
        "tpv": round(gen / max(rds, 1), 3),
        "ms_per_token": round(ms / max(gen, 1), 3),
        "draft_ms_per_round": round(dms / max(rds, 1), 3),
        "verify_ms_per_round": round(vms / max(rds, 1), 3),
        "avg_steps": round(stp / max(rds, 1), 2),
        "avg_width": round(wdt / max(rds, 1), 2),
        "avg_max_depth": round(mxd / max(rds, 1), 2),
    }


def _make_cost(bench, *, fused=False, overhead_ms=0.15):
    """Build cost.Cost compatible with both older and fused-aware cost.py versions."""
    filtered = dict(bench)
    if "draft" in bench:
        filtered["draft"] = [r for r in bench["draft"] if bool(r.get("fused", False)) == fused]
    return Cost(filtered, kernel="wg", fp8=True, window=1024, overhead_ms=overhead_ms)


def evaluate_split(traj_recs, bench, *, split_mode="even_dev", fused=False, gen_limit=0,
                   select_lengths=REPORT_LENGTHS, overhead_ms=0.15):
    """Select best arm per family on the dev half (by mean ms/token across `select_lengths`),
    then evaluate all selected arms + baselines unchanged on the held-out test half.
    """
    c = _make_cost(bench, fused=fused, overhead_ms=overhead_ms)
    dev_idx, test_idx = split_trajs(traj_recs, mode=split_mode)
    specs = build_candidate_specs()

    def run_subset(indices, spec_list):
        by_L_arm = defaultdict(lambda: defaultdict(list))
        for idx in indices:
            rec = traj_recs[idx]
            L = int(rec["L"])
            for sp in spec_list:
                by_L_arm[L][sp["name"]].append(score_spec_on_traj(sp, rec, c, gen_limit=gen_limit))
        return {L: {arm: pool_metrics(rs) for arm, rs in arms.items()} for L, arms in by_L_arm.items()}

    dev_res = run_subset(dev_idx, specs)

    # Select best arm per family strictly on dev_res (lowest mean ms/token across select_lengths)
    by_fam = defaultdict(list)
    for sp in specs:
        by_fam[sp["family"]].append(sp)

    selected = {}
    selected_per_L = {}
    for fam, fspecs in by_fam.items():
        def dev_obj(sp):
            vals = [dev_res[L][sp["name"]]["ms_per_token"] for L in select_lengths if L in dev_res]
            return sum(vals) / max(len(vals), 1)
        best = min(fspecs, key=dev_obj)
        selected[fam] = best["name"]
        selected_per_L[fam] = {
            str(L): min(fspecs, key=lambda sp: dev_res[L][sp["name"]]["ms_per_token"])["name"]
            for L in select_lengths if L in dev_res
        }

    # Always include key reference fixed baselines alongside selected arms
    must_keep = {
        "static_deep_D6_T15", "static_wide_D4_T15", "static_narrow_D8_T15",
        "fixed_k8_D6_T15", "fixed_k8_D8_T15", "fixed_k4_D8_T15", "fixed_k4_D10_T15",
        "fixed_k2_D12_T15", "fixed_k1_D15_T15", "fixed_k4_D8_T12+lookup_n3",
        "bf_B8_S5_T15", "bf_B4_S5_T15", "bf_B4_S7_T15", "bf_B1_S14_T15",
        "beam_k8_bnb_D15_T15", "beam_k4_bnb_D15_T15", "beam_k8_bnb_D10_T15",
    } | set(selected.values()) | {nm for d in selected_per_L.values() for nm in d.values()}
    eval_specs = [sp for sp in specs if sp["name"] in must_keep]
    test_res = run_subset(test_idx, eval_specs)

    # Also evaluate full pool for reference parity check against accept_v2.json (never used for selection!)
    ref_fixed_names = {"fixed_k8_D6_T15", "fixed_k8_D8_T15", "fixed_k4_D8_T15", "fixed_k4_D10_T15",
                       "fixed_k4_D8_T12+lookup_n3"}
    full_ref = run_subset(list(range(len(traj_recs))), [sp for sp in specs if sp["name"] in ref_fixed_names])

    return {
        "split_mode": split_mode,
        "fused": fused,
        "gen_limit": gen_limit,
        "dev_docs": [(traj_recs[i]["L"], traj_recs[i]["source"]) for i in dev_idx],
        "test_docs": [(traj_recs[i]["L"], traj_recs[i]["source"]) for i in test_idx],
        "selected": selected,
        "selected_per_L": selected_per_L,
        "dev": {str(L): {k: v for k, v in arms.items() if k in must_keep} for L, arms in dev_res.items()},
        "test": {str(L): arms for L, arms in test_res.items()},
        "full_ref_parity": {str(L): arms for L, arms in full_ref.items()},
    }


# ---------------------------------------------------------------------------------------- 6. GPU trace collection
@torch.no_grad()
def collect_traces(trajs, m, *, window=1024, max_depth=15, chunk_beam=48, chunk_bf=32):
    """Run all expansion traces once on GPU for every trajectory in `trajs`."""
    dev = m.fc.weight.device
    records = []
    t0 = time.time()
    for ti, t in enumerate(trajs):
        seg = t["segs"][0]
        i0, i_last = seg
        fed, pred, taps = t["fed"], t["pred"], t["taps"][:, :3]
        ids_next = torch.cat([fed[1:], pred[-1:]]).long().to(dev)
        h0, K0, V0 = m.stable(taps.to(dev), ids_next, window)
        roots = torch.arange(max(i0, 1), i_last + 1, device=dev)
        truth = truth_matrix(pred, roots.cpu(), i_last, max_depth).to(dev)

        rec = {
            "L": int(t["meta"]["L"]),
            "source": t["meta"]["source"],
            "group": group_of(t),
            "seg": (int(i0), int(i_last)),
            "gen": int(i_last - i0 + 1),
            "lookup": {},
            "static": {},
        }
        # Lookup traces (CPU, fast)
        p_ids = t["prompt_ids"].tolist()
        for n in (3, 4, 5):
            la, lh = lookup_accept_and_hits(p_ids, fed, pred, seg, n)
            rec["lookup"][n] = {"acc": la, "hits": lh}

        # Beam traces for k in (1, 2, 4, 8), max_depth=15
        for k in (1, 2, 4, 8):
            tr = beam_trace(m, h0, K0, V0, roots, truth, window=window, top_k=k, max_depth=max_depth,
                            t_budgets=T_BUDGETS, chunk=chunk_beam)
            if i0 < 1:
                raise ValueError("Expected i0 >= 1 in eval trajectories")
            rec[f"beam_k{k}"] = tr

        # Global best-first traces for B in (1, 2, 4, 8), max_steps=14, max_depth=15
        for b in (1, 2, 4, 8):
            tr = best_first_trace(m, h0, K0, V0, roots, truth, window=window, batch_b=b, max_steps=max_depth - 1,
                                  max_depth=max_depth, init_k=15, child_k=8, t_budgets=T_BUDGETS, chunk=chunk_bf)
            rec[f"bf_B{b}"] = tr

        # Static fixed-topology controls
        for sname, sspec in STATIC_TOPOLOGIES.items():
            sa, shp = static_tree_accept(m, h0, K0, V0, roots, truth, window=window, spec=sspec, chunk=chunk_beam)
            rec["static"][sname] = {"acc": sa, "shape": shp}

        records.append(rec)
        # Quick progress print (fixed k8 D6 T15 vs k4 D10 T15 vs bf B4 S14)
        g_k8d6, r_k8d6 = rounds_tpv(rec["beam_k8"]["acc"][15][:, 5].tolist(), i0, i_last)
        g_bf4, r_bf4 = rounds_tpv(rec["bf_B4"]["acc"][15][:, 14].tolist(), i0, i_last)
        print(f"[{ti + 1:2d}/{len(trajs)} {time.time() - t0:5.1f}s] L={rec['L']:7d} {rec['source']:9s} "
              f"gen={rec['gen']:4d}  k8_D6={g_k8d6 / r_k8d6:.2f}  bf_B4_S14={g_bf4 / r_bf4:.2f}", flush=True)
    return records


def _load_bench(paths_csv):
    bench = {}
    for f in paths_csv.split(","):
        if not f:
            continue
        for key, v in json.loads(Path(f).read_text()).items():
            bench[key] = bench.get(key, []) + v if isinstance(v, list) else v
    return bench


def _print_table(res, title):
    print(f"\n=== {title} (split={res['split_mode']}, fused={res['fused']}, limit={res['gen_limit']}) ===")
    print("Selected on dev:", json.dumps(res["selected"], indent=2))
    arms_order = [
        "static_deep_D6_T15",
        "fixed_k8_D6_T15",
        "fixed_k8_D8_T15",
        "fixed_k4_D10_T15",
        "fixed_k4_D8_T12+lookup_n3",
        "bf_B8_S5_T15",
        "bf_B4_S5_T15",
        "bf_B1_S14_T15",
        "beam_k8_bnb_D15_T15",
        "beam_k8_bnb_D10_T15",
    ]
    for fam in ("fixed_beam", "best_first_fixed", "best_first_dyn", "dyn_depth", "dyn_width",
                "root_router", "dyn_lookup"):
        nm = res["selected"].get(fam)
        if nm and nm not in arms_order:
            arms_order.append(nm)
    for L in REPORT_LENGTHS:
        tab = res["test"].get(str(L), {})
        if not tab:
            continue
        print(f"\n-- Held-out Test L={L} (n={tab['fixed_k8_D6_T15']['n_traj']}) --")
        print(f"{'arm':42s} {'tpv':>6s} {'ms/tok':>7s} {'draft':>6s} {'ver':>6s} {'steps':>6s} {'maxD':>5s}")
        for arm in arms_order:
            if arm not in tab:
                continue
            v = tab[arm]
            print(f"{arm:42s} {v['tpv']:6.3f} {v['ms_per_token']:7.3f} {v['draft_ms_per_round']:6.3f} "
                  f"{v['verify_ms_per_round']:6.3f} {v['avg_steps']:6.2f} {v['avg_max_depth']:5.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c_ap = sub.add_parser("collect", help="Run drafter once on GPU/CPU and save per-root expansion traces")
    c_ap.add_argument("--eval", required=True, help="dir with eval*.pt (or a glob)")
    c_ap.add_argument("--drafter", required=True, help="EAGLE-3 drafter checkpoint dir")
    c_ap.add_argument("--target", default=TARGET)
    c_ap.add_argument("--window", type=int, default=1024)
    c_ap.add_argument("--max-depth", type=int, default=15)
    c_ap.add_argument("--device", default="cuda")
    c_ap.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp32"))
    c_ap.add_argument("--part", type=int, default=0, help="shard index (0..nparts-1)")
    c_ap.add_argument("--nparts", type=int, default=1, help="split trajectories across nparts workers")
    c_ap.add_argument("--chunk-beam", type=int, default=48)
    c_ap.add_argument("--chunk-bf", type=int, default=32)
    c_ap.add_argument("--limit", type=int, default=0)
    c_ap.add_argument("--out", required=True)

    m_ap = sub.add_parser("merge", help="Merge sharded trace .pt files in trajectory order")
    m_ap.add_argument("--parts", required=True, help="comma-separated .pt files")
    m_ap.add_argument("--out", required=True)

    e_ap = sub.add_parser("eval", help="CPU dev-tuning and held-out test evaluation from saved traces")
    e_ap.add_argument("--traces", required=True)
    e_ap.add_argument("--bench", required=True, help="comma-separated bench JSONs")
    e_ap.add_argument("--overhead-ms", type=float, default=0.15)
    e_ap.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "collect":
        pat = a.eval if any(ch in a.eval for ch in "*?") else str(Path(a.eval) / "eval*.pt")
        trajs = load_trajs(pat)
        if a.limit:
            trajs = trajs[:a.limit]
        indexed = [(i, t) for i, t in enumerate(trajs) if i % a.nparts == a.part]
        if a.dtype == "bf16" or (a.dtype == "auto" and a.device == "cuda"):
            dt = torch.bfloat16
        else:
            dt = torch.float32
        embed = load_target_embedding(a.target, device=a.device, dtype=dt)
        m = LongDrafter.from_eagle(a.drafter, embed=embed, device=a.device, dtype=dt)
        records = collect_traces([t for _, t in indexed], m, window=a.window, max_depth=a.max_depth,
                                 chunk_beam=a.chunk_beam, chunk_bf=a.chunk_bf)
        for (orig_idx, _), rec in zip(indexed, records):
            rec["orig_idx"] = orig_idx
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"args": vars(a), "records": records}, a.out)
        print(f"Saved {len(records)} trajectory traces (part {a.part}/{a.nparts}) to {a.out}", flush=True)
    elif a.cmd == "merge":
        all_recs = []
        for f in a.parts.split(","):
            if not f:
                continue
            all_recs += torch.load(f, map_location="cpu", weights_only=False)["records"]
        all_recs.sort(key=lambda r: r.get("orig_idx", 0))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"merged_from": a.parts.split(","), "records": all_recs}, a.out)
        print(f"Merged {len(all_recs)} trajectory traces to {a.out}", flush=True)
    elif a.cmd == "eval":
        blob = torch.load(a.traces, map_location="cpu", weights_only=False)
        records = blob["records"]
        bench = _load_bench(a.bench)
        out = {}
        for fused in (False, True):
            for split_mode in ("even_dev", "odd_dev"):
                for glim in (0, 256):
                    key = f"{'fused' if fused else 'unfused'}_{split_mode}_lim{glim}"
                    out[key] = evaluate_split(records, bench, split_mode=split_mode, fused=fused,
                                              gen_limit=glim, overhead_ms=a.overhead_ms)
        _print_table(out["unfused_even_dev_lim0"], "PRIMARY: Unfused FP8 (2.6ms baseline), full gen")
        _print_table(out["fused_even_dev_lim0"], "Fused FP8 (1.3ms baseline), full gen")
        _print_table(out["unfused_odd_dev_lim0"], "SANITY SWAP: Unfused FP8, odd=dev / even=test")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
