"""Exp 31 honest end-to-end benchmark (after the state-leak fixes).

* Default drafting (David, 2026-12-19): exp 33's trained drafter at every length (--drafter defaults to its
  checkpoint, 'none' = self-draft only). Default round since 2026-12-20: drafter + gated suffix lookup
  (drafter_glue.DEFAULT_EXT + DEFAULT_LSFX, arm ext_k4_D8_T15_lsfx6_5_2_3; --no-lsfx drops it). The --ext-arms
  (the drafter-only tree + lookup 3 that was the default before, and the pure tree) run next to it, and each length
  also reports the self-draft arm below on the same prompts, so any length where the default loses shows up.
* Self-draft arm: ONE fixed lossless config, chosen before the run (fast_spec.default_view + DEFAULT_ARM): evicted draft view (8192
  prompt tokens by Bigger Bird's eviction score, plus every generated token; up to 512K also 16 verify-harvested
  blocks refreshed every round), no residual tail, read_kernel "wg2" (exact build; jobs before 2026-12-19 used
  "wg"), tree verify (gamma 12, 4 hierarchical draft forwards of 4, 3 siblings). No per-length best-of. Jobs
  11683601-03 / 11706808 ran the frozen view at every length. The 512K refresh cutoff is post hoc: re-check it with
  --extra-views ev8k_gen ev8k_gen_dyn16.
* 8 prompts per length: the 6 exp 33 held-out documents (pg19 x2, arxiv, govreport, wiki, code; one task each,
  data.eval_plan_v2) plus the 2 NIAH-document prompts every earlier exp 31 table used.
* 256- and 1024-token generations, each checked token-for-token against the plain step (match).
* prefill and index_evict reported separately (neither is in ms/token).
* Offline-acceptance data per prompt (--dump): the prompt ids, the plain greedy trajectory, and per draft view the
  draft's top-1 / top-2 / margin at every trajectory position (FastSpecDecoder.dump_draft, chunk as DUMP_VIEWS), plus graph-timed round
  parts (time_parts) for the cost model. sim_accept.py scores arms from these on a CPU.
* The 2 NIAH prompts also rerun each length's earlier best arm exactly as job 11660230 ran it (static evicted view,
  256 tokens), so the earlier numbers can be compared with leak-free ones prompt for prompt.

Graphs are captured before rewind_to(..., reset_lookup=True), so no capture run can feed the timed arms.

python -m experiments.exp_31_fast_spec.bench_honest --tokens 131072 524288 --out x.json
"""
import argparse
import gc
import hashlib
import json

from experiments.exp_31_fast_spec.drafter_glue import DEFAULT_EXT, DEFAULT_LSFX, DRAFTER_CKPT, LOOKUP_EXT, TREE_EXT
import time
from pathlib import Path

import torch

STOCK_MS = {131072: 11.7, 524288: 23.8, 1048576: 40.6}
FIXED = dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3)
# earlier (job 11660230) best arm per length: static evicted view (no generated-token blocks), 256 tokens
OLD_BEST = {131072: (8192, dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3)),
            524288: (16384, dict(gamma=11, n_dfwd=3, hier_k=4, tree_sib=4)),
            1048576: (8192, dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3))}
WIN = 256


def fixed_view(n_ctx):
    """The fixed (default) draft view for an n_ctx-token prompt: fast_spec.default_view."""
    from experiments.exp_31_fast_spec.fast_spec import default_view
    return default_view(n_ctx)


# draft views dumped for the offline simulator: name -> (configure_view kwargs, refresh the view once per chunk,
# dump chunk). The draft inside a dump chunk reads draft K/V for the chunk's earlier rows (as a round's draft reads
# draft K/V from the round's start), so the chunk sets that exposure: 4 is close to a round's mean (tpv ~5); the fixed
# view is also dumped at 1 (none) and 16 (more than any round) to bracket it.
EV8K_GEN = dict(draft_view="evict", ev_keep=8192, residual_tail=False, ev_gen=True, ev_dyn=0)
DUMP_VIEWS = {
    "ev8k_gen": (EV8K_GEN, False, 4),
    "ev8k_gen@1": (EV8K_GEN, False, 1),
    "ev8k_gen@16": (EV8K_GEN, False, 16),
    "ev8k_static": (dict(EV8K_GEN, ev_gen=False), False, 4),
    "ev64k_gen": (dict(EV8K_GEN, ev_keep=65536), False, 4),
    "ev8k_gen_dyn16": (dict(EV8K_GEN, ev_dyn=16), True, 4),
    # HiDraft-style test (PRIOR_ART.md): the whole ~8K budget re-selected from the verify's attention every chunk
    # (64 harvested 128-token blocks, EMA top-k) instead of frozen at prefill; 32 static tokens is the minimum.
    "ev0_dyn64": (dict(EV8K_GEN, ev_keep=32, ev_dyn=64), True, 4),
    "ws16_tail": (dict(draft_view="ws", residual_tail=True), True, 4),
}


def windows(acc):
    out, pos, cur = [], 0, []
    for a in acc:
        cur.append(a + 1)
        pos += a + 1
        if pos >= (len(out) + 1) * WIN:
            out.append(round(sum(cur) / len(cur), 2))
            cur = []
    if cur:
        out.append(round(sum(cur) / len(cur), 2))
    return out


def exp33_prompts(tok, lengths, cache):
    """{length: [(source, ids)]}: exp 33 eval_plan_v2 documents rendered as exp 33 renders them (chat prefix +
    document + blank line + question + chat suffix). Cached."""
    path = Path(cache) / "honest_exp33_evalv2.pt"
    if path.exists():
        allp = torch.load(path)
    else:
        from experiments.exp_33_long_drafter import data as D
        ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        pre_t, suf_t, _, _ = D.chat_template_parts(tok)
        pre, suf, sep = ids_of(pre_t), ids_of(suf_t), ids_of("\n\n")
        allp = {}
        for t in D.eval_plan_v2(tok, max_new=1024):
            q = t.convs[0].turns[0][0]
            ids = pre + list(t.doc_ids) + sep + ids_of(q) + suf
            allp.setdefault(t.target_len, []).append({"source": t.source, "question": q,
                                                      "ids": torch.tensor(ids, dtype=torch.int32)})
            if tok.decode(ids_of(q)) != q:
                raise RuntimeError("tokenizer round trip failed: build prompts with common.load_tok()")
            print(f"built exp33 prompt {t.source} L={t.target_len}: {len(ids)} tokens", flush=True)
        check_six_docs({L: len(v) for L, v in allp.items()}, "exp33 prompts")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(allp, path)
    return {L: allp.get(L, []) for L in lengths}


def check_six_docs(counts, what, lengths=None):
    """eval_plan_v2 builds six documents per length but silently skips a source whose dataset does not load (an
    node with no copy of the exp 33 source documents in EXP33_DATA). Refuse to cache a short prompt set."""
    from experiments.exp_33_long_drafter.data import EVAL2_LENGTHS
    short = {L: counts.get(L, 0) for L in (lengths or EVAL2_LENGTHS) if counts.get(L, 0) < 6}
    if short:
        raise RuntimeError(f"{what}: documents per length {short}, expected 6. Copy the exp 33 source documents "
                           "(EXP33_DATA) or the built prompt file from a cluster that has them.")


# Question templates outside exp 33's training pools (data.GENERIC / SPECIFIC / FOLLOW): the review found six of the
# eight bench prompts per length use the templates the drafter was fine-tuned on (documents are held out, the
# question shapes are not). ood_prompts puts these on the SAME held-out documents, so only the template changes.
OOD_TASKS = [
    "Translate the first few sentences of the {kind} above into French, then list five hard words from it with "
    "English definitions.",
    "Write a poem of about twelve lines inspired by the {kind} above.",
    "List the people, places and organisations named in the {kind} above, one per line, each with a one-line note.",
    "Write a dialogue in which two experts argue about the strengths and weaknesses of the {kind} above.",
    "Write a numbered timeline of the events, steps or sections of the {kind} above.",
    "Write a letter to a friend saying whether you would recommend the {kind} above, and why.",
]


def ood_check(tasks=OOD_TASKS):
    """No OOD template shares its wording with a training template (first 5 words, any pool)."""
    from experiments.exp_33_long_drafter import data as D
    train = [t for t, _ in D.GENERIC + D.FOLLOW] + [t for v in D.SPECIFIC.values() for t, _ in v]
    head = lambda t: " ".join(t.split()[:5]).lower()
    bad = [t for t in tasks if any(head(t) == head(u) or t == u for u in train)]
    if bad:
        raise ValueError(f"OOD templates overlap the drafter's training templates: {bad}")


def ood_prompts(tok, lengths, cache):
    """{length: [(source, ids)]}: exp33_prompts' held-out documents with OOD_TASKS questions (rotating per length so
    every source meets several templates across lengths). Cached."""
    ood_check()
    path = Path(cache) / "honest_ood_evalv2.pt"
    if path.exists():
        allp = torch.load(path)
    else:
        from experiments.exp_33_long_drafter import data as D
        ids_of = lambda x: tok(x, add_special_tokens=False)["input_ids"]
        pre_t, suf_t, _, _ = D.chat_template_parts(tok)
        pre, suf, sep = ids_of(pre_t), ids_of(suf_t), ids_of("\n\n")
        allp = {}
        ref = Path(cache) / "honest_exp33_evalv2.pt"
        ref = torch.load(ref) if ref.exists() else None
        seen = {}
        for i, t in enumerate(D.eval_plan_v2(tok, max_new=1024)):      # same documents as exp33_prompts
            li = D.EVAL2_LENGTHS.index(t.target_len)
            q = OOD_TASKS[(i + li) % len(OOD_TASKS)].replace("{kind}", t.kind)
            ids = pre + list(t.doc_ids) + sep + ids_of(q) + suf
            j = seen[t.target_len] = seen.get(t.target_len, -1) + 1
            if ref is not None:                                         # the documents must be exp33_prompts' own
                r = ref[t.target_len][j]
                k = len(pre) + len(t.doc_ids) + len(sep)
                if r["source"] != t.source or r["ids"][:k].tolist() != ids[:k]:
                    raise RuntimeError(f"OOD document {t.target_len}/{j} differs from exp33_prompts'")
            allp.setdefault(t.target_len, []).append({"source": t.source, "question": q,
                                                      "ids": torch.tensor(ids, dtype=torch.int32)})
            print(f"built OOD prompt {t.source} L={t.target_len}: {len(ids)} tokens: {q[:60]}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(allp, path)
    return {L: allp.get(L, []) for L in lengths}


def gen(dec, first, p2, p1, eos, n, kw, s0=0):
    dec.rewind_to(s0, first, prev2=p2, prev1=p1, reset_lookup=True, reset_drafter=dec._rt0 is not None)
    toks, info = dec.generate(n, eos=eos, graph=True, **kw)
    return toks, info


def best_plain(dec, first, p2, p1, eos, n, s0, plain):
    """The fastest plain (no drafting) decoder on the same prefilled state: exp 25's tile-aligned CUDA read
    (read_kernel "cuda", tile mode v8, T = 1; exp 32's dense_direct reads with the same kernel) with this run's
    linears, CUDA graph. Its text can differ from the wg2 plain step at near-ties (another reduction order), so
    'match_wg2_plain' is reported, not required. The decoder's own read kernel and graph are restored after."""
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    saved = (dec.read_kernel, dec.tile_mode, dec._fast_read), dec.graphs.pop(0, None)
    dec.read_kernel, dec.tile_mode, dec._fast_read = "cuda", "v8", fast_causal_decode
    try:
        dec.capture(0)
        toks, info = gen(dec, first, p2, p1, eos, n, dict(gamma=0), s0)
    finally:
        dec.graphs.pop(0, None)
        dec.read_kernel, dec.tile_mode, dec._fast_read = saved[0]
        if saved[1] is not None:
            dec.graphs[0] = saved[1]
    ms = 1000.0 * info["seconds"] / max(len(toks), 1)
    return {"tokens": len(toks), "ms_per_token": round(ms, 3), "read_kernel": "cuda/v8",
            "match_wg2_plain": toks == plain[:len(toks)], "rounds": len(toks), "accepted": []}


@torch.inference_mode()
def run_prompt(model, eos, ids_cpu, length, label, old, a, rt=None):
    """rt: exp 33 DraftRuntime. Then the prompt is prefilled except its last --prime-tail tokens, which are appended
    tapped (priming the drafter), and every arm (plain, self-draft, drafter) starts from that same state."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    ids = ids_cpu.long()[None].cuda()
    n = ids.shape[1]
    view = fixed_view(n)
    p2, p1 = int(ids[0, -2]), int(ids[0, -1])
    gc.collect()
    torch.cuda.empty_cache()
    kw = dict(gammas=(11, 12), k_ws=16, sink=128, window=256, ema_decay=0.85, rb=64, fp8_draft_head=True,
              read_kernel=a.read_kernel, capture_evict_q=True, linears=a.linears,
              suffix_lookup=bool(a.lsfx) and rt is not None, **view)
    pc = None
    if a.prefill_cache != "off":
        from experiments.exp_31_fast_spec.prefill_cache import PrefillCache
        pc = PrefillCache("bench", attn_tag=a._attn_tag, tokenizer=a._tok_name, save=a.prefill_cache == "on")
        kw["prefill_cache"] = pc
    prime_s = None
    if rt is not None:
        from experiments.exp_31_fast_spec.drafter_glue import prefill_with_drafter
        dec, prefill_s, prime_s, first = prefill_with_drafter(model, ids, rt, max(a.lens) + 64, tail=a.prime_tail,
                                                              **kw)
    else:
        dec, prefill_s = FastSpecDecoder.from_prefill(model, ids, max(a.lens) + 64, **kw)
        first = int(dec.token)
    s0 = int(dec.step_i)                                             # every arm starts here
    fp = lambda x: hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16] \
        if x is not None else None
    view_sha = {"ev_blocks": fp(getattr(dec, "ev_blocks", None)), "ws_blocks": fp(dec.ws_blocks),
                "kv_last_layer": fp(dec.kc[-1][:, :int(dec.length)])}    # self-draft state fingerprints
    row = {"label": label, "length": length, "prompt_tokens": n, "prefill_s": round(prefill_s, 2),
           "index_evict_s": round(dec.ev_index_s, 2), "view": view, "arms": {},
           "prime_tail": a.prime_tail if rt is not None else 0,
           "prime_s": round(prime_s, 2) if prime_s is not None else None,
           "prime_tail_agrees": getattr(dec, "prime_tail_agrees", None),   # decode-path tail re-derived `first`
           "prefill_cache": dict(pc.last) if pc is not None else None, "state_sha": view_sha}
    key = ("tree", FIXED["gamma"], FIXED["n_dfwd"], FIXED["hier_k"], FIXED["tree_sib"])
    for k in ((0,) if a.plain_only else (0, key)):                  # capture first, then reset the tables
        dec.capture(k)
    plain, pinfo = gen(dec, first, p2, p1, eos, max(a.lens), dict(gamma=0), s0)
    plain_ms = 1000.0 * pinfo["seconds"] / max(len(plain), 1)
    row.update(plain_tokens=len(plain), plain_ms_per_token=round(plain_ms, 3), first_token=first,
               plain_sha256={str(m): hashlib.sha256(str(plain[:m]).encode()).hexdigest()[:16]
                             for m in sorted({*a.lens, 256})})          # prefix up to m (or to EOS)
    print(f"\n[{label} n={n}] prefill={prefill_s:.1f}s index_evict={dec.ev_index_s:.2f}s "
          f"plain={plain_ms:.2f} ms/tok over {len(plain)}", flush=True)
    if a.best_plain:
        bp = row["arms"][f"bestplain_{max(a.lens)}"] = best_plain(dec, first, p2, p1, eos, max(a.lens), s0, plain)
        print(f"  best plain (cuda/v8) {bp['ms_per_token']:.2f} ms/tok over {bp['tokens']} "
              f"match_wg2_plain={bp['match_wg2_plain']}", flush=True)
    if a.plain_only:
        return row

    def arm(name, n_new, kw):
        toks, info = gen(dec, first, p2, p1, eos, n_new, kw, s0)
        want = plain[:min(n_new, len(plain))]
        acc = info["accepted"]
        ms = 1000.0 * info["seconds"] / max(len(toks), 1)
        r = {"tokens": len(toks), "ms_per_token": round(ms, 3), "match": toks == want, "accepted": acc,
             "tokens_per_verify": round(sum(x + 1 for x in acc) / max(len(acc), 1), 3), "rounds": len(acc),
             "sib_hits": info["sib_hits"], "speedup_vs_plain": round(plain_ms / ms, 3),
             "speedup_vs_stock": round(STOCK_MS[length] / ms, 3), "tpv_windows": windows(acc)}
        row["arms"][name] = r
        print(f"  {name:22s} {ms:6.2f} ms/tok ({r['speedup_vs_stock']:.2f}x stock) tpv={r['tokens_per_verify']:.2f} "
              f"tokens={len(toks)} match={r['match']} windows={r['tpv_windows']}", flush=True)

    for n_new in a.lens:
        arm(f"fixed_{n_new}", n_new, FIXED)
    if a.host_check_ab:                             # plain + self-draft with the old blocking host reads
        FastSpecDecoder.FAST_HOST_CHECK = False
        try:
            arm(f"plain_{max(a.lens)}_oldhost", max(a.lens), dict(gamma=0))
            arm(f"fixed_{max(a.lens)}_oldhost", max(a.lens), FIXED)
        finally:
            FastSpecDecoder.FAST_HOST_CHECK = True
        arm(f"plain_{max(a.lens)}_newhost", max(a.lens), dict(gamma=0))
    for vname in a.extra_views:                                     # same arm, other draft view, same prefill
        dec.configure_view(**DUMP_VIEWS[vname][0])
        dec.capture(key)
        for n_new in a.lens:
            arm(f"fixed_{n_new}@{vname}", n_new, FIXED)
        r = row["arms"][f"fixed_{max(a.lens)}@{vname}"]
        r["index_evict_s"] = round(dec.ev_index_s, 2)
        dec.configure_view(**view)
        dec.capture(key)
    if rt is not None:                                              # drafter arms, same state
        row["ext_parts"] = {}
        for ext in a.ext_list:
            name = "ext_k{}_D{}_T{}_l{}".format(*ext)
            for n_new in a.lens:
                arm(f"{name}_{n_new}", n_new, dict(ext=ext))
            if a.host_check_ab:                     # same arm, old blocking host reads (generate's loop A/B)
                FastSpecDecoder.FAST_HOST_CHECK = False
                try:
                    arm(f"{name}_{max(a.lens)}_oldhost", max(a.lens), dict(ext=ext))
                finally:
                    FastSpecDecoder.FAST_HOST_CHECK = True
            dec.rewind_to(s0, first, prev2=p2, prev1=p1, reset_lookup=True, reset_drafter=True)
            row["ext_parts"][name] = dec.time_ext_parts(ext, iters=10)
            print(f"  ext parts {name} {row['ext_parts'][name]}", flush=True)
        if a.lsfx:                                  # hit-gated suffix round (HANDOFF 0000L), same state
            lz = tuple(int(x) for x in a.lsfx.split(","))
            name = "ext_k{}_D{}_T15_lsfx{}".format(a.lsfx_tree[0], a.lsfx_tree[1], "_".join(map(str, lz)))
            for n_new in a.lens:
                try:                                # new path: a failure must not cost the rest of the bench
                    arm(f"{name}_{n_new}", n_new, dict(ext=(a.lsfx_tree[0], a.lsfx_tree[1], 15, 0), lsfx=lz))
                except Exception as e:
                    row["arms"][f"{name}_{n_new}"] = {"error": repr(e)[:500]}
                    print(f"  {name}_{n_new} FAILED: {e!r}", flush=True)
                    break
    dec.rewind_to(s0, first, prev2=p2, prev1=p1, reset_lookup=True, reset_drafter=rt is not None)
    row["parts"] = dec.time_parts([FIXED["gamma"]], iters=10, rounds=[key])
    print(f"  parts {row['parts']}", flush=True)
    if a.dump:
        seq = [first] + plain
        dump = {"label": label, "length": length, "prompt_ids": ids_cpu.to(torch.int32), "seq": seq, "views": {}}
        for vname, (vkw, refresh, chunk) in DUMP_VIEWS.items():
            dec.configure_view(**vkw)
            dec.rewind_to(s0, first, prev2=p2, prev1=p1, reset_lookup=True)
            t1 = time.perf_counter()
            dump["views"][vname] = dec.dump_draft(seq, first_step=s0, chunk=chunk, refresh=refresh)
            dump["views"][vname]["chunk"] = chunk
            dump["views"][vname]["seconds"] = time.perf_counter() - t1
            if "@" not in vname:                                    # per-view draft / round cost for the cost model
                dec.rewind_to(s0, first, prev2=p2, prev1=p1, reset_lookup=True)
                try:
                    dump["views"][vname]["parts"] = dec.time_parts([], iters=10, rounds=[key])
                except Exception as e:                              # timing is optional; keep the dump
                    print(f"  time_parts {vname} failed: {e!r}", flush=True)
            print(f"  dump {vname}: top1==truth {dump['views'][vname]['top1'].eq(torch.tensor(seq[1:])).float().mean():.3f}"
                  f" target_ok {bool(dump['views'][vname]['target_ok'].all())}", flush=True)
        Path(a.dump).mkdir(parents=True, exist_ok=True)
        torch.save(dump, Path(a.dump) / f"dump_{length}_{label}.pt")
        dec.configure_view(**view)
    if old is not None:
        keep, okw = old
        dec.configure_view("evict", keep, residual_tail=False, ev_gen=False, ev_dyn=0)
        okey = ("tree", okw["gamma"], okw["n_dfwd"], okw["hier_k"], okw["tree_sib"])
        dec.capture(okey)
        arm(f"oldbest_ev{keep}_static_256", 256, okw)
    dec.graphs.clear()
    del dec, ids
    gc.collect()
    torch.cuda.empty_cache()
    return row


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--lens", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--max-exp33", type=int, default=6)
    ap.add_argument("--no-niah", action="store_true")
    ap.add_argument("--prompt-set", default="exp33", choices=["exp33", "ood", "both"],
                    help="exp33: exp 33 eval_plan_v2 prompts (drafter training templates, held-out documents); ood: "
                         "the same documents with OOD_TASKS questions (labels ood_*); both")
    ap.add_argument("--linears", default="exp31", choices=["exp31", "splitk"])
    ap.add_argument("--read-kernel", default="wg2", choices=["wg", "wg2"],
                    help="wg2 (default, = fast_spec.DEFAULT_READ_KERNEL): wg_read_v2; env WG_V2_FAST=1: its FAST build")
    ap.add_argument("--dump", default=None, help="dir for offline-acceptance dumps (sim_accept.py)")
    ap.add_argument("--slice", default=None, help="a:b, run only these prompt indices per length (job splitting)")
    ap.add_argument("--extra-views", nargs="*", default=[], help="also run the fixed arm on these DUMP_VIEWS views")
    ap.add_argument("--labels", default=None, help="comma list: run only these prompt labels (e.g. a report half)")
    ap.add_argument("--drafter", default=DRAFTER_CKPT,
                    help="exp 33 EAGLE-3 checkpoint dir (the default drafting at every length); 'none' = self-draft "
                         "arms only")
    ap.add_argument("--ext-arms", default=",".join(map(str, LOOKUP_EXT)) + ";" + ",".join(map(str, TREE_EXT)),
                    help="k,D,T,n_lookup;... drafter-only arms next to the default (first = drafter_glue.LOOKUP_EXT, "
                         "the --no-lsfx default)")
    ap.add_argument("--prime-tail", type=int, default=1024, help="--drafter: prompt tokens appended tapped")
    ap.add_argument("--prefill-cache", default="on", choices=["on", "read", "off"],
                    help="prefill_cache.PrefillCache('bench'): on = reload or compute + save; read = never save")
    ap.add_argument("--lsfx", default=",".join(map(str, DEFAULT_LSFX)),
                    help="g_long,n_long,g_short,n_short of the hit-gated suffix drafter round, the default arm (needs "
                         "--drafter; default drafter_glue.DEFAULT_LSFX = lookup_gate_sim's dev pick)")
    ap.add_argument("--no-lsfx", dest="lsfx", action="store_const", const="", default=",".join(map(str, DEFAULT_LSFX)),
                    help="no suffix round: the drafter arms are --ext-arms only")
    ap.add_argument("--lsfx-tree", type=int, nargs=2, default=list(DEFAULT_EXT[:2]),
                    help="drafter k, depth of the lsfx round")
    ap.add_argument("--host-check-ab", action="store_true",
                    help="also time plain / self-draft / drafter arms with generate's old blocking host reads")
    ap.add_argument("--best-plain", action="store_true",
                    help="also time the fastest plain decoder (exp 25 cuda/v8 read, T = 1) on the same state")
    ap.add_argument("--plain-only", action="store_true",
                    help="plain arms only (with --best-plain: the best-plain baseline run); use with --drafter none")
    ap.add_argument("--build-only", action="store_true", help="build and cache the prompt sets (CPU job), then exit")
    ap.add_argument("--out", default=None)
    return ap


@torch.inference_mode()
def main():
    a = build_parser().parse_args()
    if str(a.drafter).lower() in ("", "none"):
        a.drafter = None
    a.ext_list = [tuple(int(x) for x in c.split(",")) for c in a.ext_arms.split(";") if c]
    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN, build_prompts
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8
    tok = load_tok()
    a._tok_name, a._attn_tag = getattr(tok, "name_or_path", None), None
    ex33 = exp33_prompts(tok, a.tokens, "experiments/exp_31_fast_spec/results/prompts") if a.prompt_set != "ood" else {}
    exood = ood_prompts(tok, a.tokens, "experiments/exp_31_fast_spec/results/prompts") if a.prompt_set != "exp33" else {}
    if a.build_only:
        print({L: (len(ex33.get(L, [])), len(exood.get(L, []))) for L in a.tokens}, flush=True)
        return
    if not a.out:
        raise SystemExit("--out is required")
    model = load_model()
    install_fp8(model)
    rt = None
    if a.drafter:
        from experiments.exp_31_fast_spec.drafter_glue import load_drafter
        rt = load_drafter(model, a.drafter)
    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    report = {"gpu": torch.cuda.get_device_name(0), "args": {k: v for k, v in vars(a).items() if k != "ext_list" and not k.startswith("_")},
              "fixed_view": "fast_spec.default_view(prompt_tokens), per row: view", "fixed": FIXED,
              "old_best": {str(k): v for k, v in OLD_BEST.items()}, "rows": []}
    rd_on = False
    t0 = time.time()
    for L in a.tokens:
        jobs = [(f"{p['source']}{i}", p["ids"], None) for i, p in enumerate(ex33.get(L, [])[:a.max_exp33])]
        jobs += [(f"ood_{p['source']}{i}", p["ids"], None) for i, p in enumerate(exood.get(L, [])[:a.max_exp33])]
        if not a.no_niah:
            jobs += [(f"niahdoc{i}", ids, OLD_BEST[L]) for i, ids in
                     enumerate(build_prompts(tok, L, 2, 4.0, "experiments/exp_25_self_spec/results/prompts"))]
        if a.slice:
            lo, hi = (int(x) if x else None for x in a.slice.split(":"))
            jobs = jobs[lo:hi]
        if a.labels:
            jobs = [j for j in jobs if j[0] in a.labels.split(",")]
        for label, ids, old in jobs:
            if ids.numel() > 140000 and not rd_on:
                rd.install(model, "vs", **PREFILL_ATTN)
                rd_on = True
            a._attn_tag = {"rd": "vs", **PREFILL_ATTN} if rd_on else None
            report["rows"].append(run_prompt(model, eos, ids, L, label, old, a, rt))
            Path(a.out).write_text(json.dumps(report, indent=1))
    report["elapsed_s"] = round(time.time() - t0, 1)
    print("\n=== HONEST SUMMARY (fixed config; mean over prompts; total = sum time / sum tokens) ===", flush=True)
    for L in a.tokens:
        rows = [r for r in report["rows"] if r["length"] == L]
        if not rows:
            continue
        pm = sum(r["plain_ms_per_token"] for r in rows) / len(rows)
        print(f"{L}: {len(rows)} prompts, plain {pm:.2f} ms/tok, prefill {sum(r['prefill_s'] for r in rows) / len(rows):.1f}s,"
              f" index_evict {sum(r['index_evict_s'] for r in rows) / len(rows):.2f}s (stock {STOCK_MS[L]} ms)", flush=True)
        bps = [r["arms"][k] for r in rows for k in r["arms"] if k.startswith("bestplain")]
        if bps:
            print(f"  best plain (cuda/v8): mean {sum(x['ms_per_token'] for x in bps) / len(bps):.2f} ms/tok over "
                  f"{len(bps)} prompts, same text as the wg2 plain on {sum(x['match_wg2_plain'] for x in bps)}", flush=True)
        pcs = [r["prefill_cache"] for r in rows if r.get("prefill_cache")]
        if pcs:
            ld = [p["load_s"] for p in pcs if p.get("hit")]
            cp = [p["compute_s"] for p in pcs if not p.get("hit")]
            print(f"  prefill cache: {len(ld)}/{len(pcs)} hits"
                  + (f", reload {sum(ld) / len(ld):.1f}s" if ld else "")
                  + (f", compute {sum(cp) / len(cp):.1f}s + save {sum(p.get('save_s', 0) for p in pcs if not p.get('hit')) / len(cp):.1f}s" if cp else ""),
                  flush=True)
        for name in [k for k in rows[0]["arms"] if k.startswith(("fixed", "ext"))]:
            rs = [r["arms"][name] for r in rows]
            ms = sum(x["ms_per_token"] for x in rs) / len(rs)
            tot = sum(x["ms_per_token"] * x["tokens"] for x in rs) / sum(x["tokens"] for x in rs)
            tpv = sum(x["tokens_per_verify"] for x in rs) / len(rs)
            print(f"  {name:12s} mean {ms:6.2f} ms/tok (total {tot:6.2f}) | {STOCK_MS[L] / ms:4.2f}x stock | "
                  f"tpv {tpv:5.2f} (min {min(x['tokens_per_verify'] for x in rs):.2f}) | "
                  f"match {all(x['match'] for x in rs)} | per prompt "
                  f"{[(r['label'], x['ms_per_token'], x['tokens']) for r, x in zip(rows, rs)]}", flush=True)
        for r in rows:
            for name, x in r["arms"].items():
                if name.startswith("oldbest"):
                    print(f"  {r['label']} {name}: {x['ms_per_token']:.2f} ms/tok tpv {x['tokens_per_verify']:.2f} "
                          f"match {x['match']}", flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
