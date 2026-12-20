"""Exp 31 + exp 33: build a FastSpecDecoder with exp 33's trained EAGLE-3 drafter attached (imported, not modified).

    rt = load_drafter(model)                                   # DraftRuntime, FP8, window 1024
    dec, prefill_s, prime_s, first = prefill_with_drafter(model, ids, rt, max_new, **from_prefill_kwargs)
    toks, info = dec.generate(n, eos, **default_arm(n_ctx))    # from_prefill(..., suffix_lookup=True) for lsfx

The whole prompt is prefilled (the plain path's target state). The drafter is primed on the last `tail` prompt tokens by
FastSpecDecoder.prime_drafter: tapped decode-path rows advance its ring, then the target is restored bit for bit. The
drafter state is snapshot after priming:
rewind_to(step0, ..., reset_lookup=True, reset_drafter=True) puts every benchmark arm back at the same state.

Default (David, 2026-12-19): the drafter at EVERY length (128K included); self-drafting (fast_spec.DEFAULT_ARM, no
drafter attached) stays available as an option but is no longer the default anywhere, until a better method beats
the drafter. bench_honest still runs the self-draft arm next to it at every length, so a length where the drafter
loses shows up.

Default round (David, 2026-12-20, after the lsfx facts gate, Rorqual jobs 29864960 / 29864961 / 29865969 /
29865971): drafter + gated suffix lookup, ext=DEFAULT_EXT (k4 D8, 15 tree nodes) with lsfx=DEFAULT_LSFX (6, 5, 2, 3:
exp 31 HANDOFF 0000L, lookup_gate_sim's dev pick). It needs from_prefill(..., suffix_lookup=True). The opt-out
(lsfx=False, the scripts' --no-lsfx) is the previous default LOOKUP_EXT: exp 33's dev-selected tree k4 D8 T12 +
lookup 3 (picked on 8K + 32K only).
"""
import time

import torch

DRAFTER_CKPT = "/scratch/dwjj/results/exp_33/ckpt/final"   # also fir:~/keep/exp33_ckpt/final
DEFAULT_EXT = (4, 8, 15, 0)                                 # the default round's drafter tree: k4 D8, 15 nodes ...
DEFAULT_LSFX = (6, 5, 2, 3)                                 # ... + the hit-gated suffix copy rows (HANDOFF 0000L)
LOOKUP_EXT = (4, 8, 12, 3)                                  # --no-lsfx: tree k4 D8 T12 + lookup 3 (exp 33, dev-selected)
TREE_EXT = (8, 6, 15, 0)                                    # exp 33's dev-selected pure tree (measured e2e)
PRIME_TAIL = 1024                                           # = the drafter's attention window


def default_arm(n_ctx, lsfx=True):
    """generate() keywords of the external-drafter round for an n_ctx-token prompt, the same at every length:
    drafter + gated suffix lookup (needs from_prefill(..., suffix_lookup=True)); lsfx=False: LOOKUP_EXT. Self-draft
    (no drafter, generate(**fast_spec.DEFAULT_ARM)) is the other opt-out, not a length-gated default."""
    return dict(ext=DEFAULT_EXT, lsfx=DEFAULT_LSFX) if lsfx else dict(ext=LOOKUP_EXT, lsfx=None)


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
