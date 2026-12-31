# Exp 24: chunk landmarks for sublinear sparse decode over the 4-bit TurboKV cache

Exp 21 dropped sparse decode at 1M (SUMMARY finding 6): v3's top-512 selection scores every 4-bit key each step, so
it reads only about half the bytes of dense 4-bit decode (our model: 2.0x; the SUMMARY's estimate was ~1.3x).
This experiment selects at chunk granularity from small per-chunk summaries, so a step reads the summaries plus the
chosen tokens. All work ran on CPU / Apple MPS with a small Llama at 32K tokens. Nothing here ran at 1M or on a GPU.

**Result at 32K (Llama-3.2-1B).** fp8 mean-key landmarks, chunk size C=32, top chunks for 4x the budget, then exact
attention over the kept tokens plus a landmark term for the unselected chunks. This got 37/40 answers vs 38/40 for
dense attention over the same 4-bit cache (paired, p = 1). The bytes model projects it at **15.7x fewer bytes than
dense 4-bit at 1M** (~2.4 vs ~31 ms/token of attention on an H100, 32 layers; assumptions below). Without the landmark
tail it reads 30x less but drops to 32/40. Upper-bound summaries (Quest-like) and the low-rank summaries did not
beat plain means at equal bytes. The two-level hierarchy failed its 32K proxy test.

## Files

| File | What |
|---|---|
| `landmark.py` | Chunk summaries (mean / bound / low-rank), selection (`select`), attention with the landmark tail (`attend_tail`), metrics, bytes model (`step_bytes`) |
| `quant.py` | Loads `bigger_bird/attention/turbo_kv.TurboQuantizer` without Triton (stubs the kernel import), dequantizes to the rotated space |
| `capture.py` | Prefills a needle prompt on MPS and records post-RoPE queries + the KV cache through a registered attention function; saves 4-bit codes |
| `eval_fidelity.py` | Attention-fidelity grid on the captures; `--extra` runs the second pass |
| `eval_e2e.py` | Greedy answers with sparse decode inside the model (needle + 3 follow-up facts per prompt); a CPU stand-in for `exp_21_kascade/eval_facts.py` |
| `graph.py` | CUDA-graph decoder with landmark decode (`LandmarkDecoder`, `landmark_prefill`) for `eval_facts.py --landmark` |
| `bench_decode.py` / `profile_decode.py` | Per-layer kernel timing, dense vs landmark (CUDA graphs) / torch.profiler breakdown |
| `sanity_3080.py` | eval_facts turbo arm dense vs landmark on one model load (3080, NF4) |
| `tests/test_exp24_integration.py` | Integration tests: reference, kernels, graphs, tiny model (CPU + CUDA) |
| `bytes_model.py` | Bytes per step and projected H100 attention time at 32K / 128K / 1M |
| `tests/test_exp24_landmark_sparse.py` | 49 unit tests (CPU) |
| `experiments/exp_24_landmark_sparse/results/` | `fidelity.json` (234 configs), `fidelity_extra.json` (64), `e2e.json` + `e2e_run.log`, `bytes_model.json` |

## Method

Everything is computed in TurboKV's rotated space. Keys are y = c[code]·|y|/√d and the query is rotated once, so
q·x̂ = (qR)·ŷ. Summaries are built from the dequantized 4-bit keys, the same vectors attention uses.

Per layer and KV head, tokens are split into chunks of C (the last one is partial). Summary variants:

- **mean**: the mean key (ShadowKV-style landmark), fp16 or fp8 (e4m3). The chunk is scored by q·m.
- **bound**: q·m + |q|·max_i |k_i − m|. This is a true upper bound on max_i q·k_i (Cauchy-Schwarz). The radius is
  measured against the stored mean and rounded up, so the bound also holds with fp8 means. It is Quest's idea, but
  rotation-friendly: per-channel min/max boxes are useless after a random rotation.
- **lowrank-r**: a rank-r basis of the chunk's centered keys (LOCKS-style), per-direction coefficient ranges, and a
  residual radius. Also a true upper bound, and tighter than `bound` when keys are anisotropic.

Each decode step:

1. Always keep 64 sink tokens and a 256-token window.
2. For each query head, turn chunk scores into estimated log-mass: log len + scale·score − logsumexp(all estimates +
   exact sink/window logits). Aggregate the 4 heads of the GQA group by max. This is `agg="lse"`; `agg="max"` uses raw
   logits instead and was slightly worse.
3. Keep the top ⌊rescore·B / C⌋ chunks, or stop early by Twilight top-p.
4. With rescore > 1, score those chunks' tokens exactly from the codes and keep the top B tokens.
5. Run exact softmax over the kept tokens.

**Tail** (`attend_tail`): every chunk with no kept token adds len·exp(scale·q·m_k) to the denominator, and that
weight times its mean value m_v to the numerator. This costs one more fp8 vector per chunk. It is exact when C=1
(tested).

## Setup and limits

- **Model.** DeepSeek-R1-Distill-Llama-8B is not on this machine, so the model is **Llama-3.2-1B-Instruct** (unsloth
  copy): 16 layers, 32 query / 8 KV heads (GQA 4, as in the 8B), **head_dim 64** (the 8B has 128), 128K RoPE. The
  bytes model uses the 8B's shapes (d=128, 8 KV heads, 32 layers).
- **Prompts.** Synthetic haystacks (templated sentences) of ~32K tokens. Each has one needle ("special magic number for
  <city>", 7 digits) at 10–90% depth and three distractor facts with 6-digit codes. The prefill is exact and the cache
  is TurboKV 4-bit (evenly spaced codebook, seed 0), as in the 1M compressed-cache arm.
- **Fidelity eval.** 4 captures (3 × 32K, 1 × 16K), each with 6–7 decode-like queries: the last 4 prompt positions
  plus the answer tokens. That gives ~27 queries × 16 layers × 32 query heads per config. The reference is dense
  attention over the same 4-bit cache. For scale, dense 4-bit vs the fp16 cache already has a median output rel-L2 of
  0.16. On the 16K prompt the 1B model answers with a distractor's code even with fp16 attention; it is kept for
  attention statistics only.
- **End-to-end eval.** 10 prompts of 32K tokens, 4 questions each (the needle, then each distractor fact as a
  follow-up turn fed token by token through the sparse path), 40 questions per arm, exact-match on the digits. 40
  questions only rule out large losses: 37 vs 38 says nothing about a 2–3 point drop.
- **Not 1M.** B is fixed while N grows 32x, so B=1024 is 3% of the context here and 0.1% at 1M. Attention at 1M is
  more diffuse and has more distractors. The 32K numbers do not settle the 1M question; that needs `eval_facts.py` at
  1M on an H100 (command below).

## Results

### Attention fidelity (B=1024 beyond sink + window, all captures pooled)

"needle mass kept" is the fraction of dense attention mass on the needle's digits that the selection keeps, over
heads that put at least 5% of their mass there (739 head-queries). Bytes are per step vs dense 4-bit at N=1M with
d=128.

| config | out cos (mean / p1) | rel-L2 (median / p90) | mass kept (mean / p10) | top-32 recall | needle mass kept | bytes vs dense at 1M |
|---|---|---|---|---|---|---|
| oracle: exact top-1024 tokens | 0.976 / 0.72 | 0.107 / 0.39 | 0.900 / 0.74 | 0.999 | 1.00 | full scan |
| oracle: chunks by true mass, C=32 | 0.957 / 0.59 | 0.168 / 0.53 | 0.866 / 0.64 | 0.942 | 1.00 | full scan |
| mean C=64 | 0.929 / 0.18 | 0.211 / 0.64 | 0.836 / 0.58 | 0.815 | 0.39 | 31x |
| mean C=64 agg=max | 0.928 / 0.17 | 0.211 / 0.64 | 0.837 / 0.57 | 0.815 | 0.42 | 31x |
| bound C=64 | 0.921 / 0.18 | 0.219 / 0.69 | 0.831 / 0.55 | 0.801 | 0.51 | 31x |
| mean C=128 rescore x4 | 0.951 / 0.34 | 0.166 / 0.52 | 0.862 / 0.65 | 0.880 | 0.43 | 56x |
| mean C=64 rescore x4 | 0.962 / 0.57 | 0.149 / 0.48 | 0.875 / 0.68 | 0.917 | 0.72 | 30x |
| mean C=32 rescore x4 (fp16) | 0.970 / 0.72 | 0.135 / 0.44 | 0.885 / 0.70 | 0.950 | 0.96 | 16x |
| **mean-fp8 C=32 rescore x4** | 0.970 / 0.71 | 0.135 / 0.44 | 0.885 / 0.70 | 0.950 | 0.96 | **30x** |
| **mean-fp8 C=32 rescore x4 +tail** | 0.982 / 0.79 | 0.106 / 0.31 | 0.885 / 0.70 | 0.950 | 0.96 | **16x** |
| mean-fp8 C=32 rescore x8 +tail | 0.985 / 0.85 | 0.099 / 0.29 | 0.893 / 0.72 | 0.979 | 0.98 | 15x |
| mean-fp8 C=32 rescore x16 +tail | 0.986 / 0.86 | 0.095 / 0.29 | 0.898 / 0.74 | 0.994 | 1.00 | 14x |
| mean C=32, 4096 chunk tokens, no rescore (fp16 eval) | — | 0.106 / 0.33 | 0.907 | — | 0.96 | 29x (fp8) |
| bound C=64 rescore x4 | 0.955 / 0.53 | 0.161 / 0.53 | 0.867 / 0.65 | 0.902 | 0.82 | 30x |
| bound-fp8 C=32 rescore x4 | 0.962 / 0.63 | 0.149 / 0.50 | 0.875 / 0.67 | 0.929 | 0.98 | 30x |
| lowrank-r2 C=64 rescore x4 (fp16) | 0.961 / 0.64 | 0.156 / 0.51 | 0.872 / 0.66 | 0.916 | 0.99 | 11x |
| lowrank-r2-fp8 C=64 rescore x4 | 0.961 / 0.64 | 0.157 / 0.51 | 0.872 / 0.66 | 0.916 | 0.99 | 20x |
| lowrank-r4 C=128 rescore x4 | 0.956 / 0.58 | 0.167 / 0.53 | 0.867 / 0.65 | 0.891 | 0.96 | 13x |
| lowrank-r2 C=64 rescore x4 +tail | 0.977 / 0.73 | 0.119 / 0.36 | 0.872 / 0.66 | 0.916 | 0.99 | 8x |
| mean C=64, top-p 0.95 (cap 4096) | 0.944 / 0.04 | 0.174 / 0.52 | 0.869 / 0.70 | 0.815 | 0.43 | 29x |
| bound C=64, top-p 0.95 (cap 4096) | 0.968 / 0.63 | 0.131 / 0.43 | 0.886 / 0.70 | 0.908 | 0.82 | 29x |
| mean-fp8 C=32 rescore x4, 2 levels (groups of 4 chunks, keep 64) | 0.962 / 0.55 | 0.148 / 0.48 | 0.874 / 0.67 | 0.920 | 0.66 | 94x* |
| same, keep 32 groups | 0.951 / 0.31 | 0.166 / 0.52 | 0.862 / 0.64 | 0.879 | 0.43 | 95x* |

\* Projected with the 32K proxy's group sizes. 32K has only 32 groups of 16 chunks, so the hierarchy was tested with
groups of 4 chunks (128 tokens) keeping 25% / 12.5% of the context.

Budget sweep (all chunks C=32 fp8 means, rescore x4 unless noted):

| B | config | rel-L2 median / p90 | mass kept | needle mass kept | bytes vs dense at 1M |
|---|---|---|---|---|---|
| 512 | oracle top-B tokens | 0.136 / 0.48 | 0.880 | 1.00 | full scan |
| 512 | mean-fp8 C=32 | 0.173 / 0.55 | 0.862 | 0.92 | 31x |
| 512 | mean-fp8 C=32 +tail | 0.130 / 0.38 | 0.862 | 0.92 | 16x |
| 1024 | oracle top-B tokens | 0.107 / 0.39 | 0.900 | 1.00 | full scan |
| 1024 | mean-fp8 C=32 | 0.135 / 0.44 | 0.885 | 0.96 | 30x |
| 1024 | mean-fp8 C=32 +tail | 0.106 / 0.31 | 0.885 | 0.96 | 16x |
| 1024 | mean-fp8 C=64 rescore x16 +tail | 0.102 / 0.32 | 0.897 | 0.97 | 26x |
| 2048 | oracle top-B tokens | 0.075 / 0.29 | 0.923 | 1.00 | full scan |
| 2048 | mean-fp8 C=32 +tail | 0.077 / 0.23 | 0.913 | 0.98 | 15x |
| 2048 | mean-fp8 C=64 rescore x16 +tail | 0.071 / 0.26 | 0.923 | 1.00 | 21x |
| 4096 | oracle top-B tokens | 0.044 / 0.18 | 0.949 | 1.00 | full scan |
| 4096 | mean-fp8 C=32 +tail | 0.045 / 0.16 | 0.945 | 1.00 | 14x |

What this shows:

- **Chunk size matters most.** Averaging a 3-token needle into a 64- or 128-token mean dilutes it: mean landmarks keep
  only 39% / 14% of the needle mass at C=64 / 128 without rescoring, against 87% at C=32. The bound and low-rank
  summaries recover the needle at C=64, but they cost more bytes per token than a C=32 fp8 mean (lowrank-r2 fp8 at
  C=64 is 6.2 B/token; mean fp8 at C=32 is 4.1 B/token) and are not better on output error.
- **Rescoring is cheap and large.** Chunk selection for 4x B, then exact top-B tokens, lifts every variant. Chunk
  selection plus rescoring beats the chunk oracle that knows the true mass: tokens are picked exactly inside the
  chosen chunks.
- **At 1M, reading all the chosen tokens beats rescoring them.** The scan dominates the bytes, so attending to all
  4B chosen tokens costs about the same as rescoring (15.3x vs 15.7x with the tail). It is more accurate (rel-L2 0.106
  vs 0.135) and needs no token-level top-k kernel.
- **The tail fixes diffuse heads.** Many heads in this model spread attention widely: even the exact top-1024 keeps only
  90% of the mass, and the p10 head keeps 74%. The landmark tail cuts the p90 rel-L2 by about 30% (0.44 → 0.31) for
  2x the summary bytes.
- **fp8 summaries equal fp16** on every metric. Store fp8.
- **Upper bounds rank chunks worse than means.** Ranking by an upper bound favors chunks with one outlier key over
  chunks with mass. The bounds are valid (property-tested), but as selection scores they lose to means at C=32.
- **Twilight top-p does not help with either estimate.** Mean estimates underestimate a chunk's mass (Jensen), so
  top-p stops too early. Bound estimates overestimate it, so top-p never stops before the cap.
- **The two-level hierarchy failed its proxy.** Group summaries that are coarse means lost the needle (0.66 / 0.43
  needle mass at 25% / 12.5% of groups kept). Its 1M projection (178x) is not supported.

### End to end (10 prompts × 4 questions at 32K, greedy, Llama-3.2-1B)

| arm | correct (of 40) | vs 4-bit dense: lost / gained, exact McNemar p | bytes vs dense at 1M |
|---|---|---|---|
| fp16 dense (exact) | 38 | 0 / 0 | — |
| 4-bit dense | 38 | — | 1x |
| oracle: exact top-1024 tokens (full scan) | 37 | 2 / 1, p = 1 | ~2x |
| **mean-fp8 C=32 B=1024 rescore x4 +tail** | **37** | 2 / 1, p = 1 | **15.7x** |
| mean-fp8 C=32 B=1024 rescore x4 | 32 | 7 / 1, p = 0.07 | 29.8x |
| mean-fp8 C=32 B=512 rescore x4 +tail | 32 | 7 / 1, p = 0.07 | 16x |
| lowrank-r2 C=64 B=1024 rescore x4 +tail (fp16) | 37 | 1 / 0, p = 1 | 8x (15x in fp8) |
| lowrank-r2 C=64 B=1024 rescore x4 (fp16) | 32 | 7 / 1, p = 0.07 | 10.5x |
| mean C=64 B=1024 rescore x4 (fp16) | 25 | 14 / 1, p = 0.001 | 30x |
| bound C=64 B=1024 rescore x4 (fp16) | 17 | 22 / 1, p = 6e-6 | 30x |
| mean C=64 B=1024, no rescore | 5 | 33 / 0 | 31x |
| control: sink + window only | 0 | 38 / 0 | — |

The tail is the largest single factor: same selection with vs without it, 5 / 0 discordant answers (p = 0.06).
Typical failures are truncated numbers ("205875" for 2058756, "701" for 7015227) or another fact's code. That is
what dropping diffuse attention mass would produce. The negative controls fail completely, so this eval discriminates.

### Bytes per step and projected attention time (Llama-8B shapes: d=128, 8 KV heads, 32 layers)

KB read per layer and KV head per step, and the projected attention time per token on an H100. Assumptions: 3.35
TB/s at 34% efficiency (what the dense 4-bit kernel reaches at 1M: 0.98 ms/layer measured vs 0.33 ms at peak), and 3
extra kernels per layer at 4 µs each. The dense row reproduces the measured ~31 ms/token. These are projections, not
measurements; at these small sizes the sparse kernels will be latency-bound, so launch and occupancy matter more than
bytes.

| config | 32K | 128K | 1M KB / head / layer | 1M vs dense | 1M ms/token (attention) |
|---|---|---|---|---|---|
| dense 4-bit | 4224 | 16896 | 135168 | 1x | 31.1 |
| full-scan top-512 (finding 6) | 2186 | 8522 | 67658 | 2.0x | 15.6 |
| mean-fp8 C=32 B=1024 rescore x4 | 501 | 891 | 4531 | 29.8x | 1.4 |
| **mean-fp8 C=32 B=1024 rescore x4 +tail** (e2e 37/40) | 629 | 1403 | 8627 | **15.7x** | **2.4** |
| mean-fp8 C=64 B=1024 rescore x16 +tail | 1292 | 1679 | 5291 | 25.5x | 1.6 |
| **mean-fp8 C=32, 8192 chunk tokens, no rescore, +tail, window 4096** (proposed for 1M) | 1850 | 2624 | 9848 | **13.7x** | **2.7** |
| mean-fp8 C=64 B=2048 rescore x16 +tail, window 4096 | 2909 | 3296 | 6908 | 19.6x | 2.0 |
| lowrank-r2 fp8 C=64 B=1024 rescore x4 +tail | 633 | 1419 | 8755 | 15.4x | 2.4 |
| 2 levels, S=16, keep 64 (failed proxy) | 509 | 534 | 761 | 178x | 0.6 |

The scan is still linear in N, just with a ~30x smaller constant (fp8 C=32: 4.1 B/token, +4 B/token for the tail,
vs 132 B/token dense). Summaries add ~6% memory (8 B/token on 132), about 3 GB on the 54 GB 1M cache. At ~2.4 ms of
attention plus ~3–5 ms of FP8 weights, 1M decode would come to ~6–8 ms/token. That matches 64K eviction (~8 ms)
while keeping the whole cache, if accuracy holds at 1M.

## Recommendation

- **What to run at 1M:** mean landmarks in fp8, **C = 32**, lse aggregation over the GQA group, **8192 chunk tokens**
  (256 chunks; the 32K e2e winner used 4096 chunk tokens rescored to 1024, but B/N is 32x smaller at 1M), sink 64 +
  a larger window (4096), and the **landmark tail** with fp8 value means. Attend exactly over every token of the
  chosen chunks, with no token-level rescoring (`budget=8192, rescore=1` in `landmark.select`). Projected **13.7x
  fewer bytes than dense 4-bit at 1M, ~2.7 ms/token of attention** (vs 31 ms).
- **Cheaper second arm:** C = 64 with 16·B chunk tokens, plus the tail. It matched C=32 on fidelity at 26x / 20x,
  but has no end-to-end test yet.
- **Do not use:** bound or low-rank summaries (valid bounds, worse ranking or more bytes), top-p, C ≥ 64 without
  rescoring, or the two-level hierarchy with mean group summaries.

## Integration into the TurboKV decode path (done; opt-in)

Landmark decode is wired into the real compressed-cache decode, off by default. With no `landmark` config, every
code path and kernel is unchanged.

| Piece | Where |
|---|---|
| Config (`LANDMARK` defaults = the 1M recipe: mean, fp8, C=32, budget 8192, rescore 1, tail, sink 64, window 4096; anything else raises) | `bigger_bird/attention/turbo_kv.py` `landmark_config` |
| fp8 chunk summaries (uint8 e4m3 bits, mean rotated key / value of the dequantized codes) in `TurboLayer.mk / mv`: built after prefill (after `after_prefill` when codes are staged on the CPU), refreshed for the chunk(s) a decode step writes | `TurboLayer.summarize`, kernel `landmark_summarize` |
| Decode step: `TurboHandle.attend` → `turbo_decode_landmark` (CUDA) or `landmark_decode_ref` (PyTorch reference, any device) | `bigger_bird/attention/turbo_kv.py` |
| Kernels: sink + window partials (`_gather_partial`, ALWAYS), chunk scan with estimates + tail partial (`_scan`), lse aggregation (`_lse_score`), fixed-k two-level exact top-k, chosen-chunk partials (`_gather_partial` over top-k indices), merge + tail minus the chosen chunks' own terms (`_finish`) | `bigger_bird/kernels/turbo_decode.py` |
| CUDA-graph decoder for eval_facts (`StaticDecoder` + summaries; one summary-refresh kernel per layer per step) | `graph.py` |
| `--landmark '<json>'` on the turbo arm | `experiments/exp_21_kascade/eval_facts.py` |
| HF attention hook for TurboHandle outside `bigger_bird.attention.attention` (tests) | `turbo_kv.register_attention` |

Differences from the exp 24 study code (`landmark.py`): the window starts at a chunk boundary, floor((n − window) / C)·C,
so it holds window to window + C − 1 tokens. The sink is rounded up to whole chunks. Every candidate chunk is
complete, so log len = log C. fp8 values are clamped to ±448 before the cast. Multi-token appends in eager decode
(t > 1) still attend densely. The kernels read fp8 as integer bit patterns, so sm80/86 work too.

Tests: `tests/test_exp24_integration.py`, 21 CPU + 45 CUDA (the CUDA ones ran on the RTX 3080; 66 passed).
- The reference equals dense attention when the budget covers everything, tail on and off.
- At chunk-aligned sizes the reference makes exactly `landmark.select` + `attend_tail`'s selection and output.
- Incremental summaries equal a full rebuild.
- The fp8 encoder kernel is bit-exact with torch, ties and subnormals included.
- Triton vs reference, dot / fma, uniform and Lloyd-Max 3/4-bit, n given as a host int or a GPU tensor:
  - selection overlap > 97%;
  - on the same chunks the output agrees to the dense kernel's own rounding.
- Triton with the full budget equals `turbo_decode`.
- CUDA-graph replay over 80 growing steps matches the reference.
- Tiny Llama end to end through `TurboKVCache`, CPU and CUDA, staged and not:
  - the full budget equals dense;
  - a sparse budget stays close;
  - the summaries match a rebuild.
- The graph decoder (eval_facts path) with the full budget makes the same tokens as graph_decode's dense TurboKV decoder.

### Kernel timing (RTX 3080, one layer of Llama-8B shapes, random 4-bit codes, CUDA-graph replay)

`bench_decode.py` → `experiments/exp_24_landmark_sparse/results/bench_3080.json`. Window 4096, sink 64, C = 32, tail on, "dot"
variant (fma is slower everywhere). Times include the per-step summary refresh (7 µs).

| n | dense `turbo_decode` | landmark budget 4096 | landmark budget 8192 | MB read: dense / lm 8192 | floor: n = window (no scan) | one flat torch.topk instead of two-level |
|---|---|---|---|---|---|---|
| 128K | 331 µs | 148 µs (2.2x) | 179 µs (1.85x) | 138 / 21 | 99 µs | 161 µs |
| 512K | 1171 µs | 216 µs (5.4x) | 247 µs (4.7x) | 554 / 47 | 152 µs | 262 µs |

The first version, with PyTorch glue (merges, logaddexp, tail subtraction, one `torch.topk` over all chunks), took
231 / 334 µs at 128K / 512K (budget 8192). A kernel profile at 512K showed topk 88 µs, scan 59 µs and both gathers
46 µs, with ~150 µs of small PyTorch kernels. Fusing the glue into `_lse_score` / `_finish` and a two-level top-k gave
the table above.

The step is still well above its bytes: 47 MB is ~70 µs at the 3080's bandwidth. The floor grows with the buffer
capacity, not with n: the scan grid, the score row and the top-k all span the capacity. The tail costs ~45 µs at 128K
(no-tail 134 vs 179 µs): `_finish` runs one program per KV head over 256 chunks. Next steps:
- split `_finish` across d / chunks;
- a Triton radix top-k;
- bound the scan grid by n (at 1M the capacity is about n, so this matters less there).

H100 still needed: these are 3080 numbers. The 1M target from the bytes model is ~2.7 ms/token over 32 layers
(~85 µs/layer). It will be launch- and top-k-bound, not bandwidth-bound; measure with `bench_decode.py --n 1048576`.

### Real model on the 3080 (R1-Distill-Llama-8B NF4, ~32K tokens)

`sanity_3080.py`: eval_facts' turbo arm, 4 multikey prompts of ~30.3K tokens (`--bytes 150000 --start 5 --n 4`),
needle question then 4 planted follow-up facts. Llama-3.1-Nemotron-8B-UltraLong in NF4 (eval_facts' prompt planting
needs the Llama-3 chat template; R1-Distill's template fails it), CUDA-graph decode, peak 9.0 GB. JSONs:
`experiments/exp_24_landmark_sparse/results/sanity3080_150000_*.json`.

| arm | needle | follow-up facts |
|---|---|---|
| dense TurboKV 4-bit | 4/4 | 16/16 |
| landmark C=32, budget 2048, window 1024, sink 64, tail | 4/4 | 16/16 |
| landmark C=32, budget 1024, window 256, sink 64, tail | 4/4 | 14/16 |

At 30K tokens, budget 2048 is ~7% of the context, so this is a wiring check, not an accuracy result. The two misses
in the aggressive arm are a one-digit error (975631 for 975831) and a hallucinated 1234567. The 1M run below is the
real test.

## Running at 1M on an H100 (not run)

Paired against the stored compressed-cache result (91/100 follow-up facts, `facts_1m_turbo...`), same prompts:

```
BB_MODEL=nemotron python -m experiments.exp_21_kascade.eval_facts --arm turbo --kv-bits 4 \
    --landmark '{"variant": "mean", "store": "fp8", "C": 32, "budget": 8192, "rescore": 1, "tail": true, "sink": 64, "window": 4096}' \
    --bytes 4848732 --start 5 --n 25 --long-n 10 --fp8 --tag facts_1m_turbo_landmark_c32_8k
```

Then a second arm with `"budget": 4096` (`--tag facts_1m_turbo_landmark_c32_4k`) to find where it breaks. Compare per
fact (exact McNemar, as in phase 5). Decode speed at 1M:
`python -m experiments.exp_24_landmark_sparse.bench_decode --n 1048576 --budget 4096 8192 --tag bench_h100`. Memory:
summaries add 2·8·128 B per 32 tokens per layer (~2 GB at 1M), allocated on the GPU next to the decoder's codes.

## Reproduce (CPU / MPS, ~2.5 h total on an M-series Mac)

```
python -m pytest tests/test_exp24_landmark_sparse.py -q
python -m experiments.exp_24_landmark_sparse.capture --tokens 32768 --depth 0.15 --seed 1 --out <dir>   # also 0.5/2, 0.85/3; 16384 0.35/4
python -m experiments.exp_24_landmark_sparse.eval_fidelity --caps <dir>            # fidelity.json (~50 min)
python -m experiments.exp_24_landmark_sparse.eval_fidelity --caps <dir> --extra --tag fidelity_extra
python -m experiments.exp_24_landmark_sparse.eval_e2e                              # e2e.json (~45 min, MPS)
python -m experiments.exp_24_landmark_sparse.bytes_model
```

Notes: `eval_e2e.py` calls `torch.mps.empty_cache()` every step. Without it, the MPS allocator kept every freed,
slightly smaller KV buffer and reached 45 GB. With the cache emptied, fp16 SDPA on MPS gave NaNs at 32K, so the exact
arm computes attention on the CPU in fp32. The first `e2e.json` was rebuilt from `e2e_run.log` after a crash while
writing the summary (fixed). Its outputs keep only their first 12 characters, and the recomputed per-turn
correctness matches every logged count.
