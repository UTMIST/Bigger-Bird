"""Lossless greedy self-speculative decoding with a sparse-KV self-draft, hierarchical with Token Recycling / prompt lookup.

One round (TriForce / MagicDec / QuantSpec shape, the drafter is the target model itself):

  1. Draft (`SelfSpecAttention` in draft mode: same weights, attention over sink + window + landmark-selected chunks
     [+ landmark tail]). Produces a chain of `gamma` tokens from the current root.
       - `draft_tree=0`: one token per draft forward (plain chain self-speculation, gamma forwards).
       - `draft_tree=T`: hierarchical. Each draft forward verifies a T-node Token Recycling + prompt-lookup tree
         against the *sparse* model's greedy predictions and appends every accepted token, so the free drafters
         feed the sparse draft and a gamma-token chain needs fewer than gamma sparse forwards.
     The draft's k/v are thrown away at the end of the round (cache cropped back).
  2. Verify (mode "full", whole cache): one forward over a deduplicated tree = the self-draft chain (+ optional
     draft top-k siblings) merged with the Token Recycling template and the prompt-lookup chain
     (exp 22 `build_hybrid_tree`, the chain in the slot EAGLE uses). Accept the longest root path that matches
     the full model's greedy predictions (`verify_accept_greedy`), emit it + one bonus token, compact the cache.
     Token Recycling's table is updated from the verify pass only.

Output equals plain greedy decoding of the full model (up to batched-vs-sequential float rounding on near-ties).

`accept_profile` measures chain acceptance offline and cheaply: with one exact cache of a greedy trace, drafting
from position t is a single teacher-forced sparse forward over trace[t : t + gmax] with the future hidden; the
length of the leading run of draft argmax == trace tokens is exactly what the chain drafter would get accepted
from t with selection refreshed per round. `simulate_chain` turns those runs into tokens per verify for any gamma.
"""
from typing import Dict, List, Optional, Sequence

import torch
from transformers import DynamicCache

from experiments.exp_22_decode_speed.eagle3 import (build_hybrid_tree, default_tr_template, tree_metadata,
                                                    verify_accept_greedy)
from experiments.exp_22_decode_speed.spec_sim import Index, draft_pld


def pld_lookup(ix, extra, length):
    """Prompt lookup on history `ix` (exp 22 Index) extended by `extra` draft tokens that are not in the index:
    longest suffix (<= ix.max_n) with an earlier occurrence, latest one, and the `length` tokens after it."""
    if not extra:
        return draft_pld(ix, length)
    seq, L = ix.toks, len(ix.toks)
    tail = seq[-ix.max_n:] + list(extra)
    for nn in range(min(ix.max_n, len(tail)), 0, -1):
        occ = ix.pos.get(tuple(tail[-nn:]))
        if occ:
            e = occ[-1]
            return seq[e:e + length]
    return []


def crop(cache, n):
    """Truncate the cache to n tokens (negative crop: the positive form is deprecated in transformers 5.x)."""
    cur = cache.get_seq_length()
    if n < cur:
        cache.crop(n - cur)


def _compact(cache, base, path):
    """Keep cache [0, base) + the tree slots base + path (moved to base .. base + len(path)), drop the rest."""
    if list(path) != list(range(len(path))):
        src = torch.tensor([base + c for c in path], device=cache.layers[0].keys.device)
        for layer in cache.layers:
            layer.keys[:, :, base:base + len(path)] = layer.keys.index_select(2, src)
            layer.values[:, :, base:base + len(path)] = layer.values.index_select(2, src)
    crop(cache, base + len(path))


def _prefill(model, ids, cache, chunk):
    n = ids.shape[1]
    chunk = chunk or n
    out = None
    for s in range(0, n, chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1].float()


@torch.inference_mode()
def plain_greedy(model, input_ids, max_new, eos=(), prefill_chunk=None, keep_cache=False):
    """Reference: one token per forward through the model's current attention (use mode "full")."""
    dev = next(model.parameters()).device
    ids = input_ids.to(dev).view(1, -1)
    cache = DynamicCache(config=model.config)
    logits = _prefill(model, ids, cache, prefill_chunk)
    out = [int(logits.argmax())]
    eos = set(int(e) for e in eos)
    while len(out) < max_new and out[-1] not in eos:
        o = model(input_ids=torch.tensor([[out[-1]]], device=dev), past_key_values=cache, use_cache=True)
        out.append(int(o.logits[0, -1].argmax()))
    return (out, cache) if keep_cache else out


def _draft_round(model, attn, cache, cache_len, pos_len, root, gamma, *, A, ix, draft_tree, dtmpl, draft_pld_len,
                 siblings, eos):
    """Sparse self-draft of up to `gamma` tokens from `root`. -> (chain, alternatives per chain token, forwards)."""
    dev = cache.layers[0].keys.device
    attn.begin_draft(cache_len)
    chain: List[int] = []
    alts: List[List[int]] = []
    cur, dlen, nfwd = root, 0, 0
    try:
        while len(chain) < gamma:
            if draft_tree:
                pchain = pld_lookup(ix, chain, draft_pld_len) if draft_pld_len else []
                toks, parents, _ = build_hybrid_tree(cur, tr_table=A, tr_tmpl=dtmpl, pld_chain=pchain,
                                                     max_nodes=draft_tree)
            else:
                toks, parents = [cur], [-1]
            T = len(toks)
            depths, _, anc = tree_metadata(parents)
            base = cache_len + dlen
            mask = torch.cat((torch.ones(T, base, dtype=torch.bool), anc), 1)[None, None].to(dev)
            pos = torch.tensor([[pos_len + dlen + x for x in depths]], device=dev)
            out = model(input_ids=torch.tensor([toks], device=dev), position_ids=pos, attention_mask=mask,
                        past_key_values=cache, use_cache=True)
            nfwd += 1
            top = out.logits[0].float().topk(1 + siblings, -1).indices.tolist()
            pred = [r[0] for r in top]
            path = verify_accept_greedy(toks, parents, pred)
            new = [toks[c] for c in path[1:]] + [pred[path[-1]]]
            alts += [top[c][1:] for c in path]
            _compact(cache, base, path)
            dlen += len(path)
            chain += new
            cur = new[-1]
            if eos.intersection(new):
                break
    finally:
        crop(cache, cache_len)
        attn.end_draft()
    return chain[:gamma], alts[:gamma], nfwd


@torch.inference_mode()
def self_spec_generate(model, attn, input_ids, max_new, *, gamma=4, draft_tree=0, draft_tr_size=7,
                       draft_pld_len=8, siblings=0, tr_size=15, pld_len=8, max_nodes=40, eos: Sequence[int] = (),
                       tr_table: Optional[Dict[int, List[int]]] = None, ktop=8, prefill_chunk=None) -> dict:
    """Greedy self-speculative decoding (see module docstring). `attn` must be installed on `model`.

    gamma 0 disables the self-draft (pure Token Recycling + prompt lookup tree, exp 22's baseline); tr_size 0 and
    pld_len 0 make the verify tree the self-draft chain alone.
    """
    dev = next(model.parameters()).device
    ids = input_ids.to(dev).view(1, -1)
    prompt_len = ids.shape[1]
    eos_set = set(int(x) for x in eos)
    attn.reset()
    A: Dict[int, List[int]] = tr_table if tr_table is not None else {}
    tmpl = default_tr_template(tr_size) if tr_size > 0 else []
    dtmpl = default_tr_template(draft_tr_size) if draft_tree and draft_tr_size > 0 else []
    ix = Index(8)
    for t in ids[0].tolist():
        ix.append(t)

    cache = DynamicCache(config=model.config)
    logits0 = _prefill(model, ids, cache, prefill_chunk)
    top0 = logits0.topk(min(ktop, logits0.shape[-1])).indices.tolist()
    A[int(ids[0, -1])] = top0
    root = top0[0]
    ix.append(root)
    emitted = [root]
    stats = {"steps": 0, "draft_forwards": 0, "draft_proposed": 0, "draft_accepted": 0, "nodes": 0,
             "accepted_by_source": {"self": 0, "tr": 0, "pld": 0}}
    cache_len = pos_len = prompt_len
    while len(emitted) < max_new and root not in eos_set:
        chain, alts, nfwd = [], [], 0
        if gamma > 0:
            chain, alts, nfwd = _draft_round(model, attn, cache, cache_len, pos_len, root, gamma, A=A, ix=ix,
                                             draft_tree=draft_tree, dtmpl=dtmpl, draft_pld_len=draft_pld_len,
                                             siblings=siblings, eos=eos_set)
        e_tree = None
        if chain:
            e_toks, e_pars = [root] + chain, [-1] + list(range(len(chain)))
            for j, alt in enumerate(alts):
                for t in alt[:siblings]:
                    e_toks.append(t)
                    e_pars.append(j)
            e_tree = (e_toks, e_pars)
        toks, parents, sources = build_hybrid_tree(
            root, eagle_tree=e_tree, tr_table=A if tr_size > 0 else None, tr_tmpl=tmpl,
            pld_chain=draft_pld(ix, pld_len) if pld_len > 0 else [], max_nodes=max_nodes,
            eagle_budget=len(e_tree[0]) - 1 if e_tree else None)
        T = len(toks)
        depths, _, anc = tree_metadata(parents)
        mask = torch.cat((torch.ones(T, cache_len, dtype=torch.bool), anc), 1)[None, None].to(dev)
        pos = torch.tensor([[pos_len + x for x in depths]], device=dev)
        out = model(input_ids=torch.tensor([toks], device=dev), position_ids=pos, attention_mask=mask,
                    past_key_values=cache, use_cache=True)
        top = out.logits[0].float().topk(min(ktop, out.logits.shape[-1]), -1).indices.tolist()
        pred = [r[0] for r in top]
        for i in range(T):
            A[toks[i]] = top[i]
        path = verify_accept_greedy(toks, parents, pred)
        new = [toks[c] for c in path[1:]] + [pred[path[-1]]]
        for c in path[1:]:
            src = "self" if sources[c] == "eagle" else sources[c]
            stats["accepted_by_source"][src] = stats["accepted_by_source"].get(src, 0) + 1
        # chain tokens that the full model confirmed (prefix of the chain on the accepted path)
        k = 0
        while k < len(chain) and k + 1 < len(path) and toks[path[k + 1]] == chain[k]:
            k += 1
        stats["draft_accepted"] += k
        stats["draft_proposed"] += len(chain)
        stats["draft_forwards"] += nfwd
        stats["steps"] += 1
        stats["nodes"] += T
        _compact(cache, cache_len, path)
        cache_len += len(path)
        pos_len += len(path)
        for t in new:
            ix.append(t)
        emitted.extend(new)
        root = new[-1]
        if eos_set.intersection(new):
            emitted = emitted[:next(i for i, t in enumerate(emitted) if t in eos_set) + 1]
            break
    emitted = emitted[:max_new]
    s = stats["steps"]
    stats.update(tokens=emitted, tokens_per_step=(len(emitted) - 1) / s if s else 0.0,
                 draft_forwards_per_step=stats["draft_forwards"] / s if s else 0.0,
                 avg_nodes=stats["nodes"] / s if s else 0.0, tr_table=A)
    return stats


# ------------------------------------------------------------------------------------------------ offline acceptance
@torch.inference_mode()
def accept_profile(model, attn, prompt_len, trace, cache, gmax=8, positions=None):
    """Chain acceptance from every position of a greedy trace, with one exact cache.

    `cache` holds the prompt + trace[:-1] (from `plain_greedy(..., keep_cache=True)`), all exact. For position t the
    committed cache is [0, prompt_len + t), the root is trace[t]; one sparse forward over trace[t : t + gmax] (the
    future of the cache hidden) gives the draft's greedy prediction for each of the next tokens given the true prefix.
    -> {"L": leading-match run per position (<= gmax), "agree": per-row agreement, "kept": mean selected tokens}."""
    dev = cache.layers[0].keys.device
    n_tot = cache.get_seq_length()
    attn.reset()
    L, agree, kept = [], [], []
    for t in (positions if positions is not None else range(len(trace) - 1)):
        nc = prompt_len + t
        inp = trace[t:t + gmax]
        tgt = trace[t + 1:t + 1 + gmax]
        m = len(inp)
        attn.begin_draft(nc, hide=(nc, n_tot))
        try:
            out = model(input_ids=torch.tensor([inp], device=dev),
                        position_ids=torch.arange(nc, nc + m, device=dev)[None], past_key_values=cache,
                        use_cache=True)
            kept.append(torch.stack(attn.kept).float().mean().item() if attn.kept else 0.0)
        finally:
            crop(cache, n_tot)
            attn.end_draft()
        pred = out.logits[0].argmax(-1).tolist()
        ok = [int(p == y) for p, y in zip(pred, tgt)]
        run = 0
        while run < len(ok) and ok[run]:
            run += 1
        L.append(run)
        agree.append(ok)
    return {"L": L, "agree": agree, "kept": sum(kept) / max(len(kept), 1)}


def simulate_chain(L, gamma):
    """Chain self-speculation (no tree) from per-position leading runs L: each round at t accepts min(L[t], gamma)
    draft tokens + 1 bonus. -> (tokens per verify step, draft forwards per verify step)."""
    t = steps = toks = fwd = 0
    while t < len(L):
        a = min(L[t], gamma) + 1
        fwd += gamma
        t += a
        toks += a
        steps += 1
    return toks / max(steps, 1), fwd / max(steps, 1)
