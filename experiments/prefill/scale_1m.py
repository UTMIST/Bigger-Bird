"""Stage B of BUDGET_RD.md: dense vs Bigger Bird v3 from 128K to ~1M tokens, with CUDA-graph decode timing.

Arms (one model, switched in place, same prompts):
  dense     exact prefill in `--prefill-chunk`-token forwards (bottom-right causal SDPA over the growing cache)
            written straight into the graph decoder's full BF16 KV cache, then greedy CUDA-graph decode over
            the full cache. Chunking keeps activations small so a 1M full cache fits on one B200; the FLOPs
            are those of one dense causal pass.
  v3        sink 64 + window 16,384 + 512 routed + exact tail 256, single-pass sparse prefill into the same
            full cache and the same decode kernel (decode is exact). Skipped when the full cache plus the
            single-pass prefill activations would not fit (1M on a B200).
  v3_evict  v3 plus the paper's KV eviction (pool 8, keep 16K): each layer's cache is cut to sink + window +
            kept keys after its prefill, so decode reads ~33K keys per layer whatever n is.

Per prompt and arm: RULER string-match answer, KL(dense || arm) of the first answer token, prefill seconds,
steady decode ms/token (64 graph replays after the answer), peak GPU memory.

  BB_MODEL=nemotron BB_GPU=B200 modal run --detach bigger_bird/runtime/app.py --module experiments.prefill.scale_1m \
      --args "--plan 648000:6,2592000:6,4900000:4 --tag b1_scale"

Stage C (`--lean`, 2M-4M tokens with the 4M checkpoint, BB_MODEL=nemotron4m): every arm prefills through
bigger_bird.attention.lean_prefill (one residual stream + one layer's Q/K/V live), dense is a single-pass no-cache prefill
(first-token logits: the KL reference), and only eviction arms decode. `--lean-check-bytes` first compares the lean
path with the HF path (dense logits; v3_evict and v3sqrt_evict logits, kept keys and 16 greedy tokens).
"""
import argparse
import inspect
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bigger_bird.attention import attention as rd
from bigger_bird.attention import graph_decode as gd

RESULTS = Path(os.environ.get("BB_RESULTS", "/vol/results")) / "budget"   # Trillium: $SCRATCH/bb-results
V3 = {"dense": False, "sink": 64, "window": 16384, "vertical": 512, "vertical_sqrt": 0.0, "n_route": 64,
      "route_pool": "mean", "route_queries": "last", "exact_tail": 256, "vertical_scope": 0,
      "route_mode": "shared", "kv_evict": False}
ARMS = {
    "dense": {**V3, "dense": True},
    "v3": V3,
    "v3_evict": {**V3, "kv_evict": True, "evict_pool": 8, "evict_keep": 16384},
    # v5t: window 2K + 2K tokens per 64-query tile from the linear coarse-to-fine router (bigger_bird/attention/routing_v5.py).
    "v5t": {**V3, "window": 2048, "vertical": 2048, "route_mode": "tile2"},
}
# Length-dependent v3 (the budget schedule question): window and routed keys grow like sqrt(n), equal to v3 at 128K.
ARMS["v3sqrt_evict"] = {**ARMS["v3_evict"], "window_pow": 0.5, "budget_ref": 131072, "vertical_sqrt": 512 / 131072 ** 0.5}
ARMS["v3w32k_evict"] = {**ARMS["v3_evict"], "window": 32768}
# 4M diagnosis (stage C): keep more keys, pool further after each high-scoring key, or score keys by the max (not mean)
# exact attention of the last 64 queries.
ARMS["v3_evict_k64k"] = {**ARMS["v3_evict"], "evict_keep": 65536}
ARMS["v3_evict_p16"] = {**ARMS["v3_evict"], "evict_pool": 16}
ARMS["v3_evict_obsmax"] = {**ARMS["v3_evict"], "evict_obs": 64, "evict_obs_max": True}
# Routed keys only for the final `vertical_scope` queries (the question region): needle tokens no longer attend to the
# other needles through the question's routed set (shared-route contamination hypothesis, stage C).
ARMS["v3_scope"] = {**ARMS["v3_evict"], "vertical_scope": 4096}
ARMS["v3sqrt_scope"] = {**ARMS["v3sqrt_evict"], "vertical_scope": 4096}
# Factorial split of the sqrt(n) budget (window x routed keys): only the routed keys grow, or only the window grows.
ARMS["v3route_evict"] = {**ARMS["v3_evict"], "vertical_sqrt": 512 / 131072 ** 0.5}
ARMS["v3win_evict"] = {**ARMS["v3_evict"], "window_pow": 0.5, "budget_ref": 131072}
# Stage D (multi-fact reasoning, BABILong): per-64-query-tile token routes (v5t router) added to the shared question
# routes, so each haystack tile also reaches the far tokens it attends to itself; eviction is unchanged. Controls at
# the same +512 keys per query: twice the shared routes; and a 256-token sink that covers the task instruction.
ARMS["v3tile_evict"] = {**ARMS["v3_evict"], "route_extra": "tile2", "route_extra_k": 512, "block_m": 64}
ARMS["v3v1k_evict"] = {**ARMS["v3_evict"], "vertical": 1024}
ARMS["v3s256_evict"] = {**ARMS["v3_evict"], "sink": 256}
# Stage E (training-free looping, BUDGET_RD.md): layers 14-17 of 32 (block centre at 0.48 depth, Chen et al. 2026's
# "mid 4 layers") run K times as damped Euler steps; `loop` = (first layer, last layer, K, beta). Run with --looped.
LOOP_MID = (14, 17)
for _k in (2, 3):
    ARMS[f"dense_loop{_k}"] = {**ARMS["dense"], "loop": (*LOOP_MID, _k, 0.0)}
    ARMS[f"v3_evict_loop{_k}"] = {**ARMS["v3_evict"], "loop": (*LOOP_MID, _k, 0.0)}
# Stage E.3 (routing loop, BUDGET_RD.md): pass 1 is fixed; each later pass prefills the prompt again with every earlier
# reply appended and routes half of each layer's 512 keys by the reply tokens' queries (`run_reroute`, at most
# `reroute` passes, stopping when a reply repeats). Oracle (diagnostic ceiling for any routing): every BABILong fact
# token is routed on top of the 512. Run with --looped.
ARMS["v3_evict_reroute"] = {**ARMS["v3_evict"], "reroute": 3}
ARMS["v3_evict_oracle"] = {**ARMS["v3_evict"], "oracle": True}
# Stage F (BUDGET_RD.md): RoPE position ids stretched by `stretch` (contiguous inside 64K-token blocks, each block
# starting at block_index * 64K * stretch), so a ~1M-token prompt has the relative distances of a ~stretch-M prompt
# beyond 64K: separates positional extrapolation (distances near the trained maximum) from the number of tokens.
STRETCH_BLOCK = 65536
for _s in (2, 4):
    ARMS[f"dense_s{_s}"] = {**ARMS["dense"], "stretch": _s}
    ARMS[f"v3_evict_s{_s}"] = {**ARMS["v3_evict"], "stretch": _s}
# Dilution emulation (stage F.2): dense where every key more than 16K behind its query, other than the sink (first 64
# tokens) and the needles, weighs `factor` times as much: exactly factor x more far filler around the same needles.
# Rows: all, the question tail only (last 256 prompt rows + answer), or the context only.
DILUTE_WINDOW, DILUTE_TAIL = 16384, 256
for _d in (2, 4, 8):
    ARMS[f"dense_dil{_d}"] = {**ARMS["dense"], "dilute": (_d, "all")}
ARMS["dense_dil4_q"] = {**ARMS["dense"], "dilute": (4, "q")}
ARMS["dense_dil4_ctx"] = {**ARMS["dense"], "dilute": (4, "ctx")}
ARMS["dense_dil8_q"] = {**ARMS["dense"], "dilute": (8, "q")}
ARMS["dense_dil8_ctx"] = {**ARMS["dense"], "dilute": (8, "ctx")}
# Both at once (stage F.3): 4M-scale distances and 4M-scale filler mass on a 1M prompt.
for _d in (4, 8):
    ARMS[f"dense_s4_dil{_d}"] = {**ARMS["dense"], "stretch": 4, "dilute": (_d, "all")}
# Stage G (re-read loop, BUDGET_RD.md): pass 1 is fixed (sparse skim of the whole prompt, which also records how much
# attention the last 64 prompt queries put on every key, per layer); each later pass re-reads only the selected tokens
# with dense attention as a short prompt (`run_zoom`). One job runs every variant of its ZOOM_SETS entry on one pass 1.
ZOOM_R = 64                                       # question rows whose attention picks what to re-read (= n_route)
# A variant is (name, steps, original positions): each step (budget, block) re-reads the best `block`-token blocks of
# the previous read (the whole prompt for the first step) up to `budget` middle tokens, scored by that read's own
# question attention; the last step's reply is the variant's answer. One step = skim + re-read; more = the loop.
_S16, _S2, _S512 = (16384, 32), (2048, 32), (512, 16)
ZOOM_SETS = {
    "g1": (("z4k", ((4096, 32),), False), ("z16k", (_S16,), False), ("z16k_pos", (_S16,), True),
           ("z16k_2k", (_S16, _S2), False)),
    "g2": (("z16k", (_S16,), False), ("z16k_pos", (_S16,), True), ("z16k_2k", (_S16, _S2), False),
           ("z16k_pos_2k", (_S16, _S2), True), ("z16k_2k_512", (_S16, _S2, _S512), False),
           ("z16k_pos_2k_512", (_S16, _S2, _S512), True)),
    # G.4 fairness controls: the same re-reads with the first selection made by something other than Bigger Bird's skim
    # (4th field): "dense" = a dense pass's own question attention, "bm25" = keyword search (`bm25_scores`).
    "g4": (("z16k", (_S16,), False), ("z16k_2k", (_S16, _S2), False), ("z16k_2k_512", (_S16, _S2, _S512), False),
           ("d16k_2k", (_S16, _S2), False, "dense"), ("b16k_2k", (_S16, _S2), False, "bm25"),
           ("b2k", (_S2,), False, "bm25")),
}
ZOOM_SETS["g3"] = ZOOM_SETS["g2"] + (("b16k_2k", (_S16, _S2), False, "bm25"), ("b2k", (_S2,), False, "bm25"))
ZOOM_MAIN = {"g1": "z16k", "g2": "z16k_2k", "g3": "z16k_2k", "g4": "z16k_2k"}   # reported answer (G.3 / G.4: the 3-pass loop, declared first)
ARMS["zoom"] = {**ARMS["v3_evict"], "zoom": "g1"}
ARMS["zoom2"] = {**ARMS["v3_evict"], "zoom": "g2"}
ARMS["zoom3"] = {**ARMS["v3_evict"], "zoom": "g3"}
ARMS["zoom4"] = {**ARMS["v3_evict"], "zoom": "g4"}
MODEL_KEYS = ("loop", "reroute", "oracle", "stretch", "dilute", "zoom")   # run-level settings, not RDAttention attributes
FULL_CACHE_SPARSE = ("v3", "v5t")      # single-pass sparse prefill into the full cache
TIMING_STEPS = 64
KERNEL = {}                            # --kernel block_m,block_n,num_warps,num_stages for every sparse arm
GiB = 1024 ** 3


# Every RDAttention constructor default: set_arm starts from these so no setting leaks from the previous arm
# (e.g. window_pow from v3sqrt_evict into v3_evict, which only lists the V3 keys).
ATTN_DEFAULTS = {k: p.default for k, p in inspect.signature(rd.RDAttention.__init__).parameters.items()
                 if p.default is not inspect.Parameter.empty}


def set_arm(model, cfg):
    for layer in model.model.layers:
        for k, v in {**ATTN_DEFAULTS, **KERNEL, **{k: v for k, v in cfg.items() if k not in MODEL_KEYS}}.items():
            # an arm's own block_m (tile routes) wins; MODEL_KEYS are run-level settings (run_looped, run_reroute)
            setattr(layer.self_attn, k, v)


def free_decoders():
    gd._DECODERS.clear()
    torch.cuda.empty_cache()


def no_mask(*args, **kwargs):
    """RDAttention ignores the HF mask; skipping it avoids a [t, n] boolean mask per chunk."""
    return None


def install_no_mask():
    import transformers.models.llama.modeling_llama as ml
    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        if hasattr(ml, name):
            setattr(ml, name, no_mask)


def kv_bytes(model, n):
    c = model.config
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * c.num_key_value_heads * d * 2 * n


@torch.inference_mode()
def chunked_prefill(model, ids, capacity_extra, chunk):
    """Dense prefill `chunk` tokens at a time into a fresh full-cache graph decoder."""
    n = ids.shape[1]
    dec = gd.decoder_for(model, n + capacity_extra)
    cache = dec.buffer_cache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pos = torch.arange(s, e, device=ids.device)[None]
        out = model(input_ids=ids[:, s:e], position_ids=pos, past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    dec.load(cache, n, out.logits[0, -1].argmax().item())
    del cache
    return dec, out, prefill_s


@torch.inference_mode()
def run_arm(model, ids, arm, max_new, eos, chunk):
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    extra = max_new + TIMING_STEPS + 8
    if arm == "dense":
        dec, out, prefill_s = chunked_prefill(model, ids, extra, chunk)
    else:
        dec, out, prefill_s = gd.graph_prefill(model, ids, extra)
    logp = out.logits[0, -1].float().log_softmax(-1)
    del out
    return decode_timed(dec, logp, prefill_s, max_new, eos)


@torch.inference_mode()
def decode_timed(dec, logp, prefill_s, max_new, eos):
    """Greedy answer from a loaded decoder, then TIMING_STEPS graph replays for the steady decode speed."""
    first = int(logp.argmax())
    toks, steps, gen_s = [first], 0, 0.0
    if first not in eos and max_new > 1:
        if dec.graph is None:
            dec.capture()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        more, steps = dec.generate(max_new - 1, eos, 8)
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t0
        toks += more
    # Steady-state decode speed: TIMING_STEPS more graph replays (content irrelevant, cache keeps growing).
    if dec.graph is None:
        dec.capture()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dec.run(TIMING_STEPS)
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t0) / TIMING_STEPS * 1000
    cache_len = int(dec.length)
    peak = torch.cuda.max_memory_allocated() / 1e9
    free_decoders()
    return {"ids": toks, "logp": logp, "prefill_s": prefill_s, "gen_steps": steps, "gen_s": gen_s,
            "decode_ms_per_token": decode_ms, "decode_cache_len": cache_len, "peak_gb": peak}


@torch.inference_mode()
def run_lean(model, ids, arm, max_new, eos, chunk):
    """Stage C: lean prefill (bigger_bird.attention.lean_prefill); dense is prefill-only, eviction arms decode."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    pos = stretch_positions(ids.shape[1], ARMS[arm].get("stretch"))
    cache, logits, prefill_s = lean_prefill(model, ids, chunk=chunk, dense=ARMS[arm].get("dense", False), positions=pos)
    logp = logits.log_softmax(-1)
    del logits
    if cache is None:
        return {"ids": [int(logp.argmax())], "logp": logp, "prefill_s": prefill_s, "gen_steps": 0, "gen_s": 0.0,
                "decode_ms_per_token": float("nan"), "decode_cache_len": 0, "prefill_only": True,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    m = cache.layers[0].keys.shape[-2]
    dec = gd.decoder_for(model, m + max_new + TIMING_STEPS + 16)
    dec.load(cache, ids.shape[1] if pos is None else int(pos[-1]) + 1, int(logp.argmax()))   # next RoPE position
    del cache
    return decode_timed(dec, logp, prefill_s, max_new, eos)


@torch.inference_mode()
def run_looped(model, ids, cfg, max_new, eos, chunk):
    """Stage E: lean prefill with the arm's `loop` (or none), the full dense cache kept for dense arms (short prompts
    only), then greedy decode with the looped graph decoder (every arm, so all arms share one code path)."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    from experiments.prefill.looped_decode import LoopDecoder
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    loop = tuple(cfg["loop"]) if cfg.get("loop") else None
    dense = cfg.get("dense", False)
    cache, logits, prefill_s = lean_prefill(model, ids, chunk=chunk, dense=dense, loop=loop, keep_dense=dense)
    logp = logits.log_softmax(-1)
    del logits
    m = cache.layers[0].keys.shape[-2]
    dec = LoopDecoder(model, m + max_new + TIMING_STEPS + 16, loop)
    dec.load(cache, ids.shape[1], int(logp.argmax()))
    del cache
    r = decode_timed(dec, logp, prefill_s, max_new, eos)
    del dec
    torch.cuda.empty_cache()
    return r


def stretch_positions(n, stretch, extra=0, block=STRETCH_BLOCK):
    """Position ids for an n-token prompt stretched by `stretch` (see STRETCH_BLOCK), then `extra` continuation
    positions right after the last one (decode / teacher-forced tokens stay contiguous). None when stretch <= 1."""
    if not stretch or stretch <= 1:
        return None
    t = torch.arange(n)
    pos = (t // block) * block * stretch + t % block
    return torch.cat([pos, pos[-1] + 1 + torch.arange(extra)]) if extra else pos


def needle_spans(tokenizer, text):
    """RULER needles ("The special magic <key> is: <value>.") in document order: key, value, depth (character
    fraction), token positions (as `tokenize_prompt` numbers them), and whether it is the queried key."""
    from bigger_bird.runtime.model_config import tokenize_prompt
    cue = re.search(r"What (?:is|are all values for) the special magic (?:[\w-]+ for )?(?P<k>[\w-]+)\?", text)
    q = cue["k"] if cue else None
    found = [(m.start(), m.end(), m.group(1), m.group(2))
             for m in re.finditer(r"The special magic ([\w-]+) is: ([\w-]+)\.", text)]
    enc = tokenize_prompt(tokenizer, text, truncation=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    out, i = [], 0
    for a, b, key, val in found:
        while i < len(offs) and offs[i][1] <= a:
            i += 1
        j, toks = i, []
        while j < len(offs) and offs[j][0] < b:
            if offs[j][1] > a:
                toks.append(j)
            j += 1
        out.append({"key": key, "value": val, "depth": round(a / len(text), 4), "tokens": toks, "query": key == q})
    return out


def set_attn(model, **kw):
    for layer in model.model.layers:
        for k, v in kw.items():
            setattr(layer.self_attn, k, v)


def route_tracks(model):
    """Per layer (mean over heads, any head) share of the tracked positions in the routes, or None (no routing)."""
    t = [layer.self_attn.track for layer in model.model.layers]
    return [x[:2] for x in t] if all(x is not None for x in t) else None


def drop_tail(cache, model, n, m):
    """Cut the last m cached keys (an appended reply at positions n..n+m-1, which the window always keeps) from every
    layer of an evicted cache, so decoding continues from the prompt's n tokens."""
    want = torch.arange(n, n + m)
    for layer, attn in zip(cache.layers, (l.self_attn for l in model.model.layers)):
        if not torch.equal(attn.kept[:, -m:].cpu(), want[None].expand(attn.kept.shape[0], -1)):
            raise RuntimeError("the appended reply is not at the end of the evicted cache")
        layer.keys, layer.values = layer.keys[..., :-m, :], layer.values[..., :-m, :]
        attn.kept = attn.kept[:, :-m]


@torch.inference_mode()
def run_reroute(model, ids, cfg, max_new, eos, chunk):
    """Stage E.3 routing loop. Pass 1 is the fixed model (lean prefill + greedy decode). Pass p > 1 prefills prompt +
    every earlier reply (`route_bridge` = their length): half of each layer's routed keys follow the prompt's last
    queries, half the reply tokens' queries, and the answer is read at the last prompt position, which cannot attend
    to the reply (causal): the replies change only which far keys are routed (for every query) and kept. The replies'
    K/V are cut from the cache before decoding. Stops after `reroute` passes or when a reply repeats (a fixed point).
    Returns the last pass's result with every pass in "passes"."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    from experiments.prefill.looped_decode import LoopDecoder
    n = ids.shape[1]
    passes, bridge, seen = [], [], set()
    for _ in range(cfg["reroute"]):
        m = len(bridge)
        if m + 1 > cfg["exact_tail"]:
            break                                   # the answer position must stay in the exact tail
        free_decoders()
        torch.cuda.reset_peak_memory_stats()
        seq = torch.cat([ids, torch.tensor([bridge], device=ids.device)], 1) if m else ids
        set_attn(model, route_bridge=m)
        try:
            cache, logits, prefill_s = lean_prefill(model, seq, chunk=chunk, last=m + 1)
        finally:
            set_attn(model, route_bridge=0)
        track = route_tracks(model)
        if m:
            logits = logits[0]
            drop_tail(cache, model, n, m)
        logp = logits.log_softmax(-1)
        del logits
        size = cache.layers[0].keys.shape[-2]
        dec = LoopDecoder(model, size + max_new + TIMING_STEPS + 16, None)
        dec.load(cache, n, int(logp.argmax()))
        del cache
        r = decode_timed(dec, logp, prefill_s, max_new, eos)
        del dec
        r["route_track"], r["bridge_tokens"] = track, m
        passes.append(r)
        reply = tuple(t for t in r["ids"] if t not in eos)
        if not reply or reply in seen:
            break
        seen.add(reply)
        bridge += list(reply)
    torch.cuda.empty_cache()
    last = dict(passes[-1])
    last["prefill_s"] = sum(x["prefill_s"] for x in passes)
    last["passes"] = passes
    return last


@torch.inference_mode()
def _prefill_decode(model, ids, max_new, eos, chunk, dense, positions=None, zoom=None):
    """Lean prefill (dense keeps its full cache; sparse = the armed eviction model) + greedy decode, as run_looped."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    from experiments.prefill.looped_decode import LoopDecoder
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    cache, logits, prefill_s = lean_prefill(model, ids, chunk=chunk, dense=dense, keep_dense=dense,
                                            positions=positions, zoom=zoom)
    logp = logits.log_softmax(-1)
    del logits
    m = cache.layers[0].keys.shape[-2]
    dec = LoopDecoder(model, m + max_new + TIMING_STEPS + 16, None)
    dec.load(cache, ids.shape[1] if positions is None else int(positions[-1]) + 1, int(logp.argmax()))
    del cache
    r = decode_timed(dec, logp, prefill_s, max_new, eos)
    del dec
    torch.cuda.empty_cache()
    return r


def _coverage(sel, facts, needles):
    """What a re-read keeps: share of the BABILong fact tokens, or which multikey needles are kept whole."""
    keep = set(sel.tolist())
    out = {"tokens": len(keep)}
    if facts:
        out["fact_recall"] = sum(t in keep for t in facts) / len(facts)
    if needles:
        whole = [all(t in keep for t in nd["tokens"]) for nd in needles]
        out["needles_kept"] = sum(whole)
        out["query_needle_kept"] = any(w for w, nd in zip(whole, needles) if nd["query"])
    return out


_STOP = set("a an and are at did do does for from give gave in is of on or that the to was were what where which who "
            "with before after".split())


def bm25_scores(tokenizer, ids, query, block=32, head=256, tail=256, k1=1.2, b=0.75):
    """[n] keyword-search score of every token (G.4 control): BM25 of `query` (stopwords dropped) over the same
    `block`-token blocks of the middle that `zoom_select` ranks; every token of a block carries its block's score."""
    words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    n = len(ids)
    out = torch.zeros(n)
    terms = sorted({w for w in words(query) if w not in _STOP})
    docs = [(s, words(tokenizer.decode(ids[s:min(s + block, n - tail)]))) for s in range(head, n - tail, block)]
    if not docs or not terms:
        return out
    avg = sum(len(d) for _, d in docs) / len(docs) or 1.0
    df = {t: sum(t in d for _, d in docs) for t in terms}
    for s, d in docs:
        v = 0.0
        for t in terms:
            tf = d.count(t)
            if tf:
                idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                v += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
        out[s:min(s + block, n - tail)] = v
    return out


@torch.inference_mode()
def run_zoom(model, ids, cfg, max_new, eos, chunk, facts=None, needles=None, lexical=None):
    """Stage G re-read loop. Pass 1: the fixed model over the whole prompt (its reply is the "fixed" pass), recording
    each layer's `query_mass` of the last ZOOM_R prompt queries; a key's score is the sum over layers. Each later pass
    (a step of a ZOOM_SETS variant) keeps, via `zoom_select`, the first and last 256 tokens and the best-scoring blocks
    (+1 block each side) of the previous read up to the step's budget, and the model reads just those tokens with dense
    attention (compact positions 0..m-1, or their original positions), recording its own question attention for the
    next step. Variants sharing a prefix of steps share its passes. "oracle" re-reads head + tail + exactly the fact /
    needle tokens (the ceiling of any selection). Returns ZOOM_MAIN's result with every final pass in "passes" (each
    with its "name", coverage and the summed prefill seconds of its whole chain)."""
    from bigger_bird.attention.lean_prefill import zoom_select
    n = ids.shape[1]
    set_arm(model, cfg)
    zoom = {"r": ZOOM_R}
    first = _prefill_decode(model, ids, max_new, eos, chunk, dense=False, zoom=zoom)
    score = zoom.pop("scores").sum(0).cpu()
    del zoom
    first.update(name="fixed", coverage={"tokens": n})
    passes, total_s = [first], first["prefill_s"]
    set_arm(model, ARMS["dense"])
    try:
        done = {}                       # (steps prefix, original positions, skim) -> (sel, score, result, chain s)
        skims = {"sparse": score}
        for name, steps, orig_pos, *src in ZOOM_SETS[cfg["zoom"]]:
            src = src[0] if src else "sparse"
            if src == "dense" and src not in skims:
                z = {"r": ZOOM_R}
                _prefill_decode(model, ids, 1, eos, chunk, dense=True, zoom=z)
                skims[src] = z["scores"].sum(0).cpu()
                del z
            elif src == "bm25":
                if lexical is None:
                    continue
                skims[src] = lexical
            sel, sc, chain_s = torch.arange(n), skims[src], 0.0
            for i in range(len(steps)):
                key = (steps[:i + 1], orig_pos, src)
                if key not in done:
                    budget, block = steps[i]
                    nsel = sel[zoom_select(sc, budget, block=block)]
                    z = {"r": ZOOM_R}
                    t0 = time.perf_counter()
                    r = _prefill_decode(model, ids[:, nsel.to(ids.device)], max_new, eos, chunk, dense=True,
                                        positions=nsel.to(ids.device) if orig_pos else None, zoom=z)
                    r["wall_s"] = time.perf_counter() - t0
                    total_s += r["prefill_s"]
                    done[key] = (nsel, z["scores"].sum(0).cpu(), r, chain_s + r["prefill_s"])
                sel, sc, r, chain_s = done[key]
            passes.append({**r, "name": name, "coverage": _coverage(sel, facts, needles), "chain_prefill_s": chain_s,
                           "ids": list(r["ids"])})
        extra = sorted(set(facts or []) | {t for nd in needles or [] for t in nd["tokens"]})
        if extra:
            keep = torch.zeros(n, dtype=torch.bool)
            keep[:256], keep[-256:] = True, True
            keep[torch.tensor(extra)] = True
            sel = keep.nonzero()[:, 0]
            r = _prefill_decode(model, ids[:, sel.to(ids.device)], max_new, eos, chunk, dense=True)
            r.update(name="oracle", coverage=_coverage(sel, facts, needles))
            passes.append(r)
    finally:
        set_arm(model, cfg)
    main = next(p for p in passes if p["name"] == ZOOM_MAIN[cfg["zoom"]])
    out = {k: v for k, v in main.items() if k not in ("ids", "logp")}
    out.update(ids=list(main["ids"]), logp=main["logp"], prefill_s=first["prefill_s"] + main["chain_prefill_s"],
               zoom_total_prefill_s=total_s, passes=passes)
    return out


@torch.inference_mode()
def run_e3(model, ids, cfg, max_new, eos, chunk, facts=None, needles=None, lexical=None):
    """--looped dispatch: the routing loop, or run_looped with the oracle's forced fact routes; with `facts` (token
    positions, BABILong) every sparse arm records how many fact tokens each layer routes. Stage G: `run_zoom`."""
    if cfg.get("zoom"):
        return run_zoom(model, ids, cfg, max_new, eos, chunk, facts, needles, lexical)
    sparse = not cfg.get("dense")
    pos = torch.tensor(facts, device=ids.device) if facts is not None else None
    set_attn(model, route_track=pos if sparse else None, route_force=pos if cfg.get("oracle") else None)
    try:
        if cfg.get("reroute"):
            return run_reroute(model, ids, cfg, max_new, eos, chunk)
        r = run_looped(model, ids, cfg, max_new, eos, chunk)
        r["route_track"] = route_tracks(model) if sparse else None
        return r
    finally:
        set_attn(model, route_track=None, route_force=None, track=None)


@torch.inference_mode()
def dense_forced(model, tokenizer, ids, chunk, gens, gold, dense=True, prefix=None, stretch=0, needles=None,
                 dilute=None):
    """Dense answer without a KV cache: one single-pass dense prefill over prompt + forced continuation, reading the
    argmax at every forced position (teacher forcing). If every argmax equals the forced token, greedy dense decoding
    produces exactly that continuation. The continuation is the first sparse arm's answer prefix (text before its first
    digit, e.g. " " or " The answer is: "; " " when that is empty, as dense opens with a space) followed by the gold
    value and ".". At the value's first token the log-probs
    of the gold value and of each sparse arm's (different) value show which needle dense retrieves.
    With dense=False the current (eviction) arm prefills instead: the forced positions lie in its exact tail, so they
    attend over every sparse-prefilled key without eviction; that separates prefill errors from eviction errors.
    `prefix` overrides the answer prefix. "value_correct": the argmax at every value position equals the gold value's
    tokens given the forced prefix (the needle is retrieved even if dense would word the prefix differently).
    `stretch`: stage F position ids (prompt stretched, continuation contiguous). `needles` (`needle_spans`): also
    records each needle value's first-token log p at the value position ("needle_logp", document order) and the
    per-layer `attention_probe` of the row that predicts the value ("probe": per layer, per needle mean / max mass
    over heads, then the effective number of keys). `dilute` = (factor, rows "all" / "q" / "ctx"): the dense pass
    uses `lean_prefill.diluted_attention` with the sink and every needle token protected.
    Returns (first-position log-probs for KL, report)."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    import re as _re
    first = next((g for g in gens.values() if _re.search(r"\d", g)), " ")
    if prefix is None:
        prefix = (first[:_re.search(r"\d", first).start()] if _re.search(r"\d", first) else " ") or " "
    forced = tokenizer(prefix + gold + ".", add_special_tokens=False)["input_ids"]
    vpos = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    full = torch.cat([ids, torch.tensor([forced[:-1]], device=ids.device)], 1)
    pos = stretch_positions(ids.shape[1], stretch, extra=len(forced) - 1)
    probe = None
    if needles:
        row = ids.shape[1] - 1 + min(vpos, len(forced) - 1)          # predicts the first value token
        probe = {"rows": [row], "out": [],
                 "spans": [torch.tensor(nd["tokens"], device=ids.device) for nd in needles]}
    dil = None
    if dilute:
        n, L = ids.shape[1], full.shape[1]
        protect = torch.zeros(L, dtype=torch.bool, device=ids.device)
        protect[:64] = True
        for nd in needles or ():
            protect[torch.tensor(nd["tokens"], device=ids.device)] = True
        rows = {"all": (0, L), "q": (n - DILUTE_TAIL, L), "ctx": (0, n - DILUTE_TAIL)}[dilute[1]]
        dil = {"factor": float(dilute[0]), "window": DILUTE_WINDOW, "protect": protect, "rows": rows}
    torch.cuda.reset_peak_memory_stats()
    cache, logits, prefill_s = lean_prefill(model, full, chunk=chunk, dense=dense, last=len(forced), positions=pos,
                                            probe=probe, dilute=dil)
    del cache
    logp = logits.log_softmax(-1)
    argmax = logp.argmax(-1).tolist()
    rep = {"forced_text": prefix + gold + ".", "forced": forced, "argmax": argmax,
           "argmax_text": tokenizer.decode(argmax), "generates_forced": argmax == forced,
           "first_mismatch": next((i for i, (a, b) in enumerate(zip(argmax, forced)) if a != b), None),
           "value_pos": vpos, "value_correct": argmax[vpos:len(forced) - 1] == forced[vpos:len(forced) - 1],
           "prefill_s": prefill_s, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    if probe is not None:
        rep["probe"] = [x[0].tolist() for x in probe["out"]]
    if needles and vpos < len(forced):
        lp = logp[vpos]
        rep["needle_logp"] = [float(lp[tokenizer(prefix + nd["value"], add_special_tokens=False)["input_ids"][vpos]])
                              for nd in needles]
    if vpos < len(forced):
        lp = logp[vpos]
        rep["gold_value_logp"] = float(lp[forced[vpos]])
        rep["alt_value_logp"] = {}
        for arm, g in gens.items():
            m = _re.search(r"\d[\w-]*", g)
            if m and m.group(0) != gold:
                tok = tokenizer(prefix + m.group(0), add_special_tokens=False)["input_ids"][vpos]
                rep["alt_value_logp"][arm] = {"value": m.group(0), "logp": float(lp[tok])}
    return logp[0], rep


@torch.inference_mode()
def lean_check(model, ids, chunk):
    """The lean path must reproduce the HF path: dense logits, and for the eviction arms the logits, the kept keys
    of every layer and 16 greedy tokens."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    n = ids.shape[1]
    rep = {"tokens": n}
    set_arm(model, ARMS["dense"])
    ref = prefill_only(model, ids)["logp"]
    _, got, _ = lean_prefill(model, ids, chunk=chunk, dense=True)
    got = got.log_softmax(-1)
    rep["dense"] = {"max_abs_logp_diff": float((ref - got).abs().max()), "same_argmax": bool(ref.argmax() == got.argmax()),
                    "kl": float((ref.exp() * (ref - got)).sum())}
    for arm in ("v3_evict", "v3sqrt_evict"):
        set_arm(model, ARMS[arm])
        free_decoders()
        dec, out, _ = gd.graph_prefill(model, ids, 40)
        ref = out.logits[0, -1].float().log_softmax(-1)
        del out
        kept_ref = [layer.self_attn.kept.clone() for layer in model.model.layers]
        toks_ref = dec.generate(16, ())[0]
        free_decoders()
        cache, got, _ = lean_prefill(model, ids, chunk=chunk)
        got = got.log_softmax(-1)
        same_kept = all(torch.equal(a, layer.self_attn.kept) for a, layer in zip(kept_ref, model.model.layers))
        dec = gd.decoder_for(model, cache.layers[0].keys.shape[-2] + 48 + 4096)    # graph_prefill's capacity
        dec.load(cache, n, int(got.argmax()))
        del cache
        toks = dec.generate(16, ())[0]
        free_decoders()
        rep[arm] = {"max_abs_logp_diff": float((ref - got).abs().max()), "same_argmax": bool(ref.argmax() == got.argmax()),
                    "kl": float((ref.exp() * (ref - got)).sum()), "same_kept": same_kept, "same_tokens_16": toks == toks_ref,
                    "tokens_ref": toks_ref, "tokens_lean": toks,
                    "window": model.model.layers[0].self_attn.scaled_window(n) if ARMS[arm].get("window_pow") else
                    ARMS[arm]["window"]}
    return rep


@torch.inference_mode()
def loop_check(model, ids, chunk, eos):
    """Stage E gate on the warm-up prompt: (1) a one-pass loop (K = 1) reproduces the unlooped lean prefill exactly
    (logits and kept keys) for dense and v3_evict; (2) dense_loop2: each looped decode step's distribution matches a
    looped prefill over prompt + the decoded tokens (teacher forcing), so decode attends as prefill does."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    from experiments.prefill.looped_decode import LoopDecoder
    rep = {"tokens": ids.shape[1]}
    for arm in ("dense", "v3_evict"):
        set_arm(model, ARMS[arm])
        dense = arm == "dense"
        _, ref, _ = lean_prefill(model, ids, chunk=chunk, dense=dense)
        kept = None if dense else [l.self_attn.kept.clone() for l in model.model.layers]
        _, got, _ = lean_prefill(model, ids, chunk=chunk, dense=dense, loop=(*LOOP_MID, 1, 0.0))
        same_kept = dense or all(torch.equal(x, l.self_attn.kept) for x, l in zip(kept, model.model.layers))
        rep[f"ok_k1_{arm}"] = bool(torch.equal(ref, got)) and same_kept
    # Host-offloaded block input (used from 1M tokens) gives the same output as the on-GPU copy.
    cfg = ARMS["v3_evict_loop2"]
    set_arm(model, cfg)
    _, on_gpu, _ = lean_prefill(model, ids, chunk=chunk, loop=tuple(cfg["loop"]), loop_offload=False)
    _, on_host, _ = lean_prefill(model, ids, chunk=chunk, loop=tuple(cfg["loop"]), loop_offload=True)
    rep["ok_offload_v3_evict_loop2"] = bool(torch.equal(on_gpu, on_host))
    # Decode vs teacher-forced looped prefill, dense only: a sparse prefill over prompt + tokens re-routes (different
    # keys), so it is not a reference for decoding from the evicted cache. Same slot mapping and update code either way.
    cfg = ARMS["dense_loop2"]
    set_arm(model, cfg)
    free_decoders()
    loop = tuple(cfg["loop"])
    cache, logits, _ = lean_prefill(model, ids, chunk=chunk, dense=True, loop=loop, keep_dense=True)
    dec = LoopDecoder(model, cache.layers[0].keys.shape[-2] + 64, loop)
    toks, dec_lp = [int(logits.argmax())], []
    dec.load(cache, ids.shape[1], toks[0])
    del cache
    for _ in range(8):
        dec.run(1, graph=False)                        # eager step + host-side embedding feed (cpu_embed)
        dec_lp.append(dec.last_logits.float().log_softmax(-1))
        toks.append(int(dec.token))
    del dec
    full = torch.cat([ids, torch.tensor([toks[:-1]], device=ids.device)], 1)
    _, lg, _ = lean_prefill(model, full, chunk=chunk, dense=True, loop=loop, last=len(toks))
    ref_lp = lg[1:].log_softmax(-1)
    kl = [float((r.exp() * (r - d)).sum()) for r, d in zip(ref_lp, dec_lp)]
    agree = sum(int(r.argmax()) == t for r, t in zip(ref_lp, toks[1:]))
    rep["dense_loop2"] = {"tokens": toks, "kl_decode_vs_prefill": kl, "agree": agree}
    # BF16 decode (flash-decoding) vs prefill (SDPA): small KL; a wrong slot or update rule gives KL ~ 0.1-10.
    rep["ok_decode_dense_loop2"] = max(kl) < 0.02 and agree >= len(kl) - 1
    free_decoders()
    return rep


@torch.inference_mode()
def dilute_check(model, ids, chunk):
    """Stage F.2 gate on the warm-up prompt: `diluted_attention` (near / far run decomposition merged by log-sum-exp)
    with factor 1 reproduces dense SDPA (first-token KL < 1e-3, same argmax), and factor 4 changes it; with timings."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    set_arm(model, ARMS["dense"])
    n = ids.shape[1]
    _, ref, t_ref = lean_prefill(model, ids, chunk=chunk, dense=True)
    protect = torch.zeros(n, dtype=torch.bool, device=ids.device)
    protect[:64] = True
    dil = {"factor": 1.0, "window": DILUTE_WINDOW, "protect": protect, "rows": (0, n)}
    _, one, t_one = lean_prefill(model, ids, chunk=chunk, dense=True, dilute=dil)
    dil["factor"] = 4.0
    _, four, t_four = lean_prefill(model, ids, chunk=chunk, dense=True, dilute=dil)
    lr, lo, lf = ref.log_softmax(-1), one.log_softmax(-1), four.log_softmax(-1)
    kl1 = float((lr.exp() * (lr - lo)).sum())
    kl4 = float((lr.exp() * (lr - lf)).sum())
    return {"tokens": n, "kl_factor1": kl1, "kl_factor4": kl4, "same_argmax": bool(ref.argmax() == one.argmax()),
            "sdpa_s": t_ref, "dilute1_s": t_one, "dilute4_s": t_four,
            "ok": kl1 < 1e-3 and bool(ref.argmax() == one.argmax()) and kl4 > kl1}


@torch.inference_mode()
def prefill_only(model, ids):
    """No-cache single forward: first-token distribution and prefill time only (no generation, no decode)."""
    free_decoders()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    logp = out.logits[0, -1].float().log_softmax(-1)
    return {"ids": [int(logp.argmax())], "logp": logp, "prefill_s": prefill_s, "gen_steps": 0, "gen_s": 0.0,
            "decode_ms_per_token": float("nan"), "decode_cache_len": 0, "prefill_only": True,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9}


def kl_vs_dense(dense_logp, logp):
    return {"kl_first": float((dense_logp.exp() * (dense_logp - logp)).sum()),
            "top1_agree": bool(dense_logp.argmax() == logp.argmax())}


def prepare_rows(tokenizer, a, size, count, start=0):
    """RULER-style rows (size = haystack bytes) or BABILong rows (task babilong_qaN; size = target tokens)."""
    if a.task.startswith("babilong_"):
        from bigger_bird.eval.babilong import prepare_babilong
        return prepare_babilong(tokenizer, a.task, size, count, start=start), 0
    from bigger_bird.eval.niah import prepare_task
    return prepare_task(tokenizer, a.task, size, count, depth=a.depth, start=start)


def score(gen, answers):
    if len(answers) == 1 and re.fullmatch(r"\d", answers[0]):     # vt: one digit; substring matching is too lenient
        m = re.search(r"(?<![\w.])\d(?![\w])", gen)
        hit = bool(m) and m.group(0) == answers[0]
        return hit, float(hit)
    flat = re.sub(r"\s", "", gen)
    hits = [a in flat for a in answers]
    return all(hits), sum(hits) / len(hits)


@torch.inference_mode()
def check_chunked(model, tokenizer, prompt_ids, chunk):
    """Chunked dense prefill must match single-pass dense prefill (last logits, greedy tokens)."""
    set_arm(model, ARMS["dense"])
    free_decoders()
    dec, out, _ = gd.graph_prefill(model, prompt_ids, 32)
    ref = out.logits[0, -1].float()
    ref_toks = dec.generate(16, ())[0]
    free_decoders()
    dec, out, _ = chunked_prefill(model, prompt_ids, 32, chunk)
    got = out.logits[0, -1].float()
    got_toks = dec.generate(16, ())[0]
    free_decoders()
    return {"tokens": prompt_ids.shape[1], "chunk": chunk, "max_abs_logit_diff": float((ref - got).abs().max()),
            "same_argmax": bool(ref.argmax() == got.argmax()), "same_tokens_16": ref_toks == got_toks}


def main():
    from transformers import AutoModelForCausalLM

    from bigger_bird.runtime.cpu_embed import install_cpu_embedding
    from bigger_bird.eval.eval_niah import eos_ids
    from bigger_bird.runtime.inplace_residual import install_inplace_residual
    from bigger_bird.runtime.mlp_chunk import install_chunked_mlp
    from bigger_bird.runtime.model_config import MAX_CONTEXT, model_metadata, tokenize_prompt
    from bigger_bird.eval.niah import MODEL_PATH, load_tokenizer, prepare_task

    p = argparse.ArgumentParser()
    p.add_argument("--task", default="niah_multikey_1")
    p.add_argument("--plan", default="648000:6,2592000:6,4900000:4", help="bytes:count,...")
    p.add_argument("--arms", default="dense,v3,v3_evict")
    p.add_argument("--depth", type=float, default=0.5)
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--prefill-chunk", type=int, default=65536)
    p.add_argument("--dense-mode", default="chunked", choices=["chunked", "single"],
                   help="single: dense is one no-cache forward (fair prefill time, first-token logits only)")
    p.add_argument("--mlp-chunk", type=int, default=8192)
    p.add_argument("--check-bytes", type=int, default=160000, help="chunked-vs-single dense check + warm-up prompt")
    p.add_argument("--mem-gib", type=float, default=0, help="usable GPU GiB (0 = device total)")
    p.add_argument("--lean", action="store_true", help="stage C: lean layer-by-layer prefill for every arm")
    p.add_argument("--looped", action="store_true",
                   help="stage E: every arm through run_looped (lean prefill + looped decoder; dense keeps its cache)")
    p.add_argument("--lean-chunk", type=int, default=65536)
    p.add_argument("--lean-check-bytes", type=int, default=1296000, help="lean-vs-HF check prompt (0 = skip)")
    p.add_argument("--start", type=int, default=0, help="first prompt index of every plan length")
    p.add_argument("--dense-prompts", type=int, default=1 << 30, help="dense runs on the first k prompts per length")
    p.add_argument("--kernel", default="", help="block_m,block_n,num_warps,num_stages for the sparse kernel")
    p.add_argument("--kernel-impl", default="v8", choices=["v3", "v6", "v6tma", "v7", "v7tma", "v8"],
                   help="sparse prefill kernel (H100: v8 (FA3 band) or v7 with --kernel 64,64,4,2; B200: v6tma/v7tma with 128,64,4,2)")
    p.add_argument("--sparse-forced", default="",
                   help="arms (comma list) followed by a teacher-forced pass of that arm (prefill vs eviction diagnosis)")
    p.add_argument("--forced-prefix", default=None, help="answer prefix for --dense-forced (default: the sparse arm's)")
    p.add_argument("--forced-like", default=None,
                   help="results tag (on the volume) whose dense forced prefix and sparse replies each prompt reuses, "
                        "so dense-only runs force exactly what an earlier run forced")
    p.add_argument("--dense-forced", action="store_true",
                   help="lean dense = teacher-forced pass over the sparse answer prefix + gold value (dense answer check)")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    if a.kernel:
        KERNEL.update(zip(("block_m", "block_n", "num_warps", "num_stages"), map(int, a.kernel.split(","))))
    KERNEL["kernel_impl"], KERNEL["kernel_tma"] = a.kernel_impl[:2], a.kernel_impl.endswith("tma")

    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True).cuda().eval()
    rd.install(model, "vs", **{k: v for k, v in V3.items() if k != "dense"})
    install_chunked_mlp(model, a.mlp_chunk)
    install_cpu_embedding(model)
    install_inplace_residual(model)
    install_no_mask()
    eos = eos_ids(model)
    arms = a.arms.split(",")
    total = a.mem_gib * GiB if a.mem_gib else torch.cuda.get_device_properties(0).total_memory
    weights = torch.cuda.memory_allocated()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{a.tag}.json"
    like = {}
    if a.forced_like:
        for row in json.loads((RESULTS / f"{a.forced_like}.json").read_text())["rows"]:
            fo = next((v["forced"] for k, v in row["results"].items() if k == "dense" and "forced" in v), None)
            if fo:
                like[row["idx"]] = {"prefix": fo["forced_text"][:len(fo["forced_text"]) - len(row["answers"][0]) - 1],
                                    "gens": {k: v["generated"] for k, v in row["results"].items() if "generated" in v}}
    report = {**model_metadata(), "stage": "B", "task": a.task, "depth": a.depth, "arms": {k: ARMS[k] for k in arms},
              "prefill_chunk": a.prefill_chunk, "dense_mode": a.dense_mode, "max_new": a.max_new,
              "timing_steps": TIMING_STEPS, "lean": a.lean, "kernel": KERNEL, "start": a.start,
              "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": total / GiB, "torch": torch.__version__,
              "rows": [], "skipped": []}

    def save():
        out_path.write_text(json.dumps(report))

    if a.lean and a.lean_check_bytes:
        rows, _ = prepare_task(tokenizer, a.task, a.lean_check_bytes, 1, depth=a.depth)
        ids = tokenize_prompt(tokenizer, rows[0]["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
        report["lean_check"] = lean_check(model, ids, a.lean_chunk)
        print("LEAN_CHECK", json.dumps(report["lean_check"]), flush=True)
        save()
        bad = [k for k, v in report["lean_check"].items() if isinstance(v, dict) and not v["same_argmax"]]
        if bad:
            raise RuntimeError(f"lean prefill disagrees with the HF path: {bad}")
    # Correctness gate + warm-up (Triton compiles, cuBLAS heuristics) on a short prompt, untimed.
    rows, _ = prepare_rows(tokenizer, a, a.check_bytes // 5 if a.task.startswith("babilong_") else a.check_bytes, 1)
    ids = tokenize_prompt(tokenizer, rows[0]["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
    if any(ARMS[x].get("dilute") for x in arms):
        report["dilute_check"] = dilute_check(model, ids, a.lean_chunk)
        print("DILUTE_CHECK", json.dumps(report["dilute_check"]), flush=True)
        save()
        if not report["dilute_check"]["ok"]:
            raise RuntimeError("diluted attention (factor 1) disagrees with dense SDPA")
    if a.looped:
        report["loop_check"] = loop_check(model, ids, a.lean_chunk, eos)
        print("LOOP_CHECK", json.dumps(report["loop_check"]), flush=True)
        save()
        if not all(v for k, v in report["loop_check"].items() if k.startswith("ok_")):
            raise RuntimeError("looped path failed its checks")
    elif not a.lean:
        report["chunk_check"] = check_chunked(model, tokenizer, ids, max(4096, ids.shape[1] // 4))
        report["chunk_backend"] = rd.CHUNK_BACKEND
        print("CHUNK_CHECK", report["chunk_check"], "backend", rd.CHUNK_BACKEND, flush=True)
        if not report["chunk_check"]["same_argmax"]:
            save()
            raise RuntimeError("chunked dense prefill disagrees with single-pass dense prefill")
    warm_facts = None
    if rows[0].get("facts"):
        from bigger_bird.eval.babilong import fact_positions
        warm_facts = fact_positions(tokenizer, rows[0]["text"], rows[0]["facts"])
    for arm in arms:
        set_arm(model, ARMS[arm])
        if a.looped:
            run_e3(model, ids, ARMS[arm], 8, eos, a.lean_chunk, warm_facts)
        elif a.lean:
            run_lean(model, ids, arm, 8, eos, a.lean_chunk)
        else:
            run_arm(model, ids, arm, 8, eos, a.prefill_chunk)
            prefill_only(model, ids)
    save()

    for part in a.plan.split(","):
        nbytes, count = map(int, part.split(":"))
        rows, skipped = prepare_rows(tokenizer, a, nbytes, count, a.start)
        for j, row in enumerate(rows):
            ids = tokenize_prompt(tokenizer, row["text"], return_tensors="pt", truncation=False)["input_ids"].cuda()
            n = ids.shape[1]
            rec = {"bytes": nbytes, "idx": row["idx"], "tokens": n, "answers": row["answers"],
                   "skipped_ambiguous": skipped, "results": {}}
            if n + a.max_new + TIMING_STEPS + 8 > MAX_CONTEXT:
                report["skipped"].append({**{k: rec[k] for k in ("bytes", "idx", "tokens")}, "why": "context"})
                continue
            dense_logp, pending = None, {}
            facts = None
            if row.get("facts"):
                from bigger_bird.eval.babilong import fact_positions
                facts = fact_positions(tokenizer, row["text"], row["facts"])
                if max(facts) >= n:
                    raise RuntimeError(f"fact positions beyond the prompt (idx {row['idx']})")
                rec["fact_tokens"] = len(facts)
            # Dense first (KL reference); in lean mode dense last, so the sparse results land before the slow dense
            # pass, and their KL is filled in from the kept first-token distributions afterwards.
            needles = needle_spans(tokenizer, row["text"]) if a.task.startswith("niah_multikey") else None
            if needles:
                rec["needles"] = [{k: v for k, v in nd.items() if k != "tokens"} | {"n_tokens": len(nd["tokens"])}
                                  for nd in needles]
            for arm in sorted(arms, key=lambda x: bool(ARMS[x].get("dense")) == a.lean):
                if ARMS[arm].get("dense") and j >= a.dense_prompts:
                    continue
                if a.lean and not ARMS[arm].get("dense") and not ARMS[arm].get("kv_evict"):
                    rec["results"][arm] = {"skipped": "lean mode keeps no full sparse cache"}
                    continue
                # Full-cache sparse arms need the whole cache plus single-pass prefill activations (~56 GB per 1M
                # tokens). When that does not fit, v5t runs prefill only (first-token KL / top-1 vs dense); v3 is
                # skipped (v3_evict covers it).
                too_big = weights + kv_bytes(model, n) + 60e9 * n / 1e6 > 0.97 * total
                if arm == "v3" and too_big and not a.lean:
                    rec["results"][arm] = {"skipped": "full cache + single-pass prefill does not fit"}
                    continue
                set_arm(model, ARMS[arm])
                try:
                    if a.lean and ARMS[arm].get("dense") and a.dense_forced:
                        gens = {k: v["generated"] for k, v in rec["results"].items() if "generated" in v}
                        prefix = a.forced_prefix
                        if a.forced_like:
                            gens = {**like[rec["idx"]]["gens"], **gens}
                            prefix = like[rec["idx"]]["prefix"]
                        logp_first, forced_rep = dense_forced(model, tokenizer, ids, a.lean_chunk, gens, row["answers"][0],
                                                              prefix=prefix, stretch=ARMS[arm].get("stretch"),
                                                              needles=needles, dilute=ARMS[arm].get("dilute"))
                        r = {"ids": [int(logp_first.argmax())], "logp": logp_first, "prefill_s": forced_rep["prefill_s"],
                             "gen_steps": 0, "gen_s": 0.0, "decode_ms_per_token": float("nan"), "decode_cache_len": 0,
                             "prefill_only": True, "peak_gb": forced_rep["peak_gb"], "forced": forced_rep}
                        print("FORCED", json.dumps({k: v for k, v in forced_rep.items() if k not in ("forced", "argmax")}),
                              flush=True)
                    elif a.looped:
                        lexical = None
                        if ARMS[arm].get("zoom") in ("g3", "g4"):
                            if needles:                     # multikey: the queried key's words
                                query = next(nd["key"] for nd in needles if nd["query"])
                            else:
                                query = re.findall(r"\nQuestion: (.*)\n", row["text"])[-1]
                            lexical = bm25_scores(tokenizer, ids[0].tolist(), query)
                        r = run_e3(model, ids, ARMS[arm], a.max_new, eos, a.lean_chunk, facts, needles, lexical)
                    elif a.lean:
                        r = run_lean(model, ids, arm, a.max_new, eos, a.lean_chunk)
                    elif (arm in FULL_CACHE_SPARSE and too_big) or (arm == "dense" and a.dense_mode == "single"):
                        r = prefill_only(model, ids)
                    else:
                        r = run_arm(model, ids, arm, a.max_new, eos, a.prefill_chunk)
                except torch.cuda.OutOfMemoryError as exc:
                    free_decoders()
                    rec["results"][arm] = {"oom": str(exc)[:200]}
                    print(f"OOM tok={n} arm={arm}", flush=True)
                    continue
                gen = tokenizer.decode(r.pop("ids"), skip_special_tokens=True)
                logp = r.pop("logp")
                for ps in r.get("passes", []):              # routing loop: every pass's reply, score and KL
                    ps.pop("passes", None)
                    ps["generated"] = tokenizer.decode(ps.pop("ids"), skip_special_tokens=True)
                    plp = ps.pop("logp")
                    if row.get("vocab"):
                        from bigger_bird.eval.babilong import score_vocab
                        ps["exact"] = score_vocab(ps["generated"], row["answers"][0], row["vocab"])
                    else:
                        ps["exact"] = score(ps["generated"], row["answers"])[0]
                    if dense_logp is not None:
                        ps.update(kl_vs_dense(dense_logp, plp))
                if row.get("vocab"):                          # BABILong: first answer-vocabulary word in the reply
                    from bigger_bird.eval.babilong import score_vocab
                    exact = score_vocab(gen, row["answers"][0], row["vocab"])
                    partial = float(exact)
                else:
                    exact, partial = score(gen, row["answers"])
                if arm == "dense":
                    dense_logp = logp
                    for other, lp in pending.items():
                        rec["results"][other].update(kl_vs_dense(dense_logp, lp))
                        print(f"B tok={n} idx={row['idx']} arm={other} kl={rec['results'][other]['kl_first']:.4f} "
                              f"top1_agree={rec['results'][other]['top1_agree']}", flush=True)
                if dense_logp is not None:
                    r.update(kl_vs_dense(dense_logp, logp))
                else:
                    pending[arm] = logp
                rec["results"][arm] = {"exact": exact, "partial": partial, "generated": gen, **r}
                if a.lean and arm in a.sparse_forced.split(","):
                    _, frep = dense_forced(model, tokenizer, ids, a.lean_chunk, {arm: gen}, row["answers"][0], dense=False,
                                           stretch=ARMS[arm].get("stretch"), needles=needles)
                    rec["results"][arm]["forced"] = frep
                    print("SFORCED", arm, json.dumps({k: v for k, v in frep.items() if k not in ("forced", "argmax")}),
                          flush=True)
                print(f"B tok={n} idx={row['idx']} arm={arm} exact={exact} kl={r.get('kl_first', 0):.4f} "
                      f"prefill={r['prefill_s']:.1f}s decode={r['decode_ms_per_token']:.2f}ms/tok "
                      f"cache={r['decode_cache_len']} peak={r['peak_gb']:.1f}GB gen={gen[:40]!r}", flush=True)
                save()
            report["rows"].append(rec)
            save()
    print("DONE", out_path, flush=True)


if __name__ == "__main__":
    main()
