"""Exp 31 + exp 33: build a FastSpecDecoder with exp 33's trained EAGLE-3 drafter attached (imported, not modified).

    rt = load_drafter(model)                                   # DraftRuntime, FP8, window 1024
    dec, prefill_s, prime_s, first = prefill_with_drafter(model, ids, rt, max_new, **from_prefill_kwargs)
    toks, info = dec.generate(n, eos, ext=default_ext(n_ctx))

The whole prompt is prefilled (the plain path's target state). The drafter is primed on the last `tail` prompt tokens by
FastSpecDecoder.prime_drafter: tapped decode-path rows advance its ring, then the target is restored bit for bit. The
drafter state is snapshot after priming:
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
    """FastSpecDecoder.from_prefill(ids) (the WHOLE prompt: the target state is exactly the plain prefill's, the
    gated path) + attach_drafter(rt) + prime_drafter(the last `tail` prompt tokens: tapped rows advance the
    drafter's ring, then the target is restored bit for bit) + snapshot_drafter(). Returns (dec, prefill_s,
    prime_s, pending token). kw: from_prefill's keyword arguments.

    Jobs before 2026-12-19 evening prefilled ids[:, :-tail] and extend()ed the tail, which encoded the question with
    the decode kernels instead of the prefill: lossless against its own plain, but not the gated target state (the
    full-stack gate 11837099 / 11838676 failed on it)."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    tail = max(2, min(int(tail), ids.shape[1] - 2))
    dec, prefill_s = FastSpecDecoder.from_prefill(model, ids, max_new, **kw)
    rt.reset()
    dec.attach_drafter(rt, tap_layers(dec.L))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dec.prime_tail_agrees = dec.prime_drafter(ids[0, -tail:].tolist())
    torch.cuda.synchronize()
    dec.snapshot_drafter()
    return dec, prefill_s, time.perf_counter() - t0, int(dec.token)
