"""Exp 31 + exp 33: build a FastSpecDecoder with exp 33's trained EAGLE-3 drafter attached (imported, not modified).

    rt = load_drafter(model)                                   # DraftRuntime, FP8, window 1024
    dec, prefill_s, prime_s, first = prefill_with_drafter(model, ids, rt, max_new, **from_prefill_kwargs)
    toks, info = dec.generate(n, eos, ext=default_ext(n_ctx))

The prompt is prefilled except its last `tail` tokens. Those are appended with extend(): tapped target rows (the
plain step's kernels, row-invariant) that also advance the drafter's ring, so the drafter starts with the last
`tail` rows of context, as exp 33's e2e primed it. The drafter state is snapshot after priming:
rewind_to(step0, ..., reset_lookup=True, reset_drafter=True) puts every benchmark arm back at the same state.

Default (David, 2026-12-19): the drafter at EVERY length (128K included); self-drafting (fast_spec.DEFAULT_ARM, no
drafter attached) stays available as an option but is no longer the default anywhere, until a better method beats
the drafter. Its arm is exp 33's dev-selected tree + lookup arm (tree k4 D8 T12 + lookup 3, picked on 8K + 32K
only). bench_honest still runs the self-draft arm next to it at every length, so a length where the drafter loses
shows up.
"""
import time

import torch

DRAFTER_CKPT = "/scratch/dwjj/results/exp_33/ckpt/final"   # also fir:~/keep/exp33_ckpt/final
DEFAULT_EXT = (4, 8, 12, 3)                                 # tree k4 D8 T12 + lookup 3 (exp 33, dev-selected)
TREE_EXT = (8, 6, 15, 0)                                    # exp 33's dev-selected pure tree (measured e2e)
PRIME_TAIL = 1024                                           # = the drafter's attention window


def default_ext(n_ctx):
    """External-drafter arm for an n_ctx-token prompt: DEFAULT_EXT at every length. Self-draft (no drafter,
    generate(**fast_spec.DEFAULT_ARM)) is the opt-out, not a length-gated default."""
    return DEFAULT_EXT


def load_drafter(model, ckpt=DRAFTER_CKPT, window=1024, fp8=True, fused=True):
    """exp 33 drafter runtime. fused (default): FusedDraftRuntime (same interface and state as DraftRuntime, ~11
    kernels per tree level instead of ~100: k4 D8 ~3.4 -> ~1.7 ms per draft); fused=False: the reference DraftRuntime.
    Draft side only: tokens can differ from the reference at near-ties, never the decoder's output."""
    from experiments.exp_33_long_drafter.drafter import LongDrafter
    m = LongDrafter.from_eagle(ckpt, embed=model.model.embed_tokens, device="cuda", dtype=torch.bfloat16)
    if fused:
        from experiments.exp_33_long_drafter.fused_round import FusedDraftRuntime
        return FusedDraftRuntime(m, window, fp8=fp8)
    from experiments.exp_33_long_drafter.runtime import DraftRuntime
    return DraftRuntime(m, window, fp8=fp8)


def tap_layers(n_layers):
    from experiments.exp_33_long_drafter.taps import tap_layers_for
    return tuple(tap_layers_for(n_layers))


@torch.inference_mode()
def prefill_with_drafter(model, ids, rt, max_new, tail=PRIME_TAIL, **kw):
    """FastSpecDecoder.from_prefill(ids[:, :-tail]) + attach_drafter(rt) + extend(tail) (tapped; primes the drafter;
    re-indexes the evicted draft view from the prompt's true last rows, so the self-draft arm on this decoder sees the
    view a full-prompt prefill gives) + snapshot_drafter(). Returns (dec, prefill_s, prime_s, pending token). kw: from_prefill's keyword arguments."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    tail = max(2, min(int(tail), ids.shape[1] - 2))
    dec, prefill_s = FastSpecDecoder.from_prefill(model, ids[:, :-tail], max_new + tail, **kw)
    rt.reset()
    dec.attach_drafter(rt, tap_layers(dec.L))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first = dec.extend(ids[0, -tail:].tolist(), reindex_evict=True)   # evicted view scored by the true last rows
    torch.cuda.synchronize()
    dec.snapshot_drafter()
    return dec, prefill_s, time.perf_counter() - t0, first
