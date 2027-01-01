# Exp 28: bit-plane 2-bit / 4-bit TurboKV cache (QuantSpec-style hierarchical codes)

Store each 4-bit TurboKV code as two 2-bit planes: the hi plane (top 2 bits) and the lo plane (bottom 2 bits). A
reader that wants 2 bits touches only the hi plane plus the FP16 norm (34 of 66 bytes per vector at d = 128). Use
that view as a cheap dense cache, or as the DRAFT cache for lossless self-speculation against the 4-bit target.

**Result.**
- **Design.** The hi plane of an evenly spaced 4-bit code is exactly an evenly spaced 2-bit quantizer with step
  4s. Fitting its reconstruction step (1.186 instead of 4s = 1.34) recovers almost all of the MSE-optimal gain.
- **Quality.** As a dense cache the 2-bit view is too lossy. Attention-output error vs FP16 is 0.82 median rel-L2,
  against 0.16 for 4-bit. In the 32K end-to-end eval it gets 1–14 of 36 facts vs 35 for 4-bit (table below).
- **Speculation.** As a draft it is lossless by construction: 44–45 of 45 turns were token-identical to the 4-bit
  target (the one exception is an FP near-tie). The acceptance length is 2.6–2.8 tokens per verify on these
  short-answer tasks.
- **Kernel.** The hi-plane kernel on the RTX 3080 is only 1.21x faster than exp 23's packed 4-bit kernel at 512K,
  although it reads 0.52x the bytes. It is bound by per-key compute (unpack, 4 small dots, softmax), not bandwidth.
- **H100 projection.** Self-speculation with this draft does not pay for itself at 1M (below). It adds nothing on
  top of landmark sparse decode, where per-token bytes are under 10% of the step.

All numbers below are from the 1B stand-in at 32K or from 3080 microbenchmarks. Nothing here ran on an H100 or at 1M.

## Files

| File | What |
|---|---|
| `bitplane.py` | Nested codebooks (uniform / Lloyd-Max / residual), coarse-view reconstructions (affine / centroid / mid / unbiased), plane pack / split / merge, `BitplaneQuantizer` (TurboKV's rotation and norm, same seed, same codes) |
| `kernel.py` | Triton decode over the planes: hi plane only (2-bit) or both (4-bit); FP16 magic-number 2-bit unpack and a biased no-subtract variant |
| `bench.py` | 3080 microbenchmark vs exp 23's packed 4-bit kernel and `bigger_bird/kernels/turbo_decode.py` |
| `capture_raw.py` | 32K captures of FP16 K / V + decode queries (exp 24's prompt and recorder; exp 24 kept only 4-bit codes) |
| `eval_quality.py` | MSE and attention-output error of every view vs FP16 on the captures |
| `eval_e2e.py` | 32K needle / facts eval with dense 2/3/4-bit views and draft-verify speculation |
| `projection.py` | H100 1M projection (dense, speculative, with landmark sparse) |
| `tests/test_exp28_bitplane.py`, `tests/test_exp28_e2e.py` | 12 CPU + 27 CUDA tests; 6 CPU tests of the eval harness on a tiny random Llama |
| `experiments/exp_28_kv_bitplane/results/` | `quality.json`, `e2e.json` (+ `e2e_run.log`), `bench_3080.json`, `projection.json` |

## 1. Design: 4-bit codes whose top 2 bits are a 2-bit quantizer

The codebook is sorted, so `code = bucketize(z, edges4)` is monotone in z. Grouping 4 consecutive cells is then a
4-cell partition with index `code >> 2`. Any sorted 4-bit scalar quantizer is therefore embedded. Only the 2-bit
*reconstruction* is a design choice.

**Evenly spaced** (TurboKV default): c4[i] = s (i − 7.5), s = 0.335, edges s (i − 7). Then
`hi = code >> 2 = clamp(floor(z/(4s) + 2), 0, 3)`. That is the evenly spaced 2-bit quantizer with step 4s and edges
{−4s, 0, 4s} (tested exactly). The mean of a group's 4 levels is 4s (hi − 1.5): midpoint reconstruction, offset 1.5.
The kernel only needs (step, offset), and choosing them is the reconstruction offset problem.

Gaussian MSE per coordinate (z ~ N(0,1); real K / V match within 1%):

| quantizer | MSE | kernel form |
|---|---|---|
| 4-bit uniform (TurboKV) | 0.01154 | s (c − 7.5) |
| nested 2-bit, midpoint 4s (hi − 1.5), step 1.340 | 0.1557 | step (hi − 1.5) |
| nested 2-bit, centroids ±0.577 / ±1.804 | 0.1409 | needs a select |
| **nested 2-bit, fitted step 1.186, offset 1.5** | **0.1413** | step (hi − 1.5) |
| nested 2-bit "unbiased" (step 1.381, see below) | 0.1645 | step (hi − 1.5) |
| standalone best uniform 2-bit (step 0.996), not nested | 0.1188 | — |
| Lloyd-Max 4-bit / its nested 2-bit (step 1.053) | 0.00950 / 0.1212 | 4-bit is not affine |
| residual a = 1.26, b = 0.325 (c4 = a (hi−1.5) + b (lo−1.5)) | 0.0118 / 0.1326 | affine per plane |

- **Nesting costs about 19% on 2-bit MSE.** The 4-bit-optimal step puts the 2-bit edges at ±1.34 instead of the
  2-bit optimum ±0.98.
- **The residual family trades the two.** It is a 4×4 grid of two evenly spaced planes, nested iff b < a/3.
  `codebook_tradeoff` gives the Pareto front: for example, +2% on 4-bit MSE for −6% on 2-bit, or +12% for −11%.
- **Lloyd-Max 4-bit nests almost for free**, at 0.1212 vs the standalone 0.1175. But its 4-bit decode is not
  evenly spaced: exp 21's kernel for it is ~3x slower.

**Unbiased key reconstruction.** An MSE-optimal reconstruction shrinks every logit. For a fixed query, q·k̂ regresses
on q·k with slope E[z ẑ] = 1 − MSE, which is 0.86 at 2 bits, so attention flattens. Scaling the key step by
1/E[z ẑ] makes the logits unbiased (1.186 → 1.381) at higher MSE. On real data it lowers attention error a lot (next
table). The kernel's per-view STEP absorbs it, separately for K and V, at no cost.

**Planes.** For each coordinate, hi = code >> 2 and lo = code & 3. Each plane is packed as d/4 bytes per vector.
Byte i holds coordinates i, i + d/4, i + d/2 and i + 3d/4, so a kernel works on 4 quarters with 4 dots and never
interleaves. `split_planes` / `merge_planes` round-trip exactly (exhaustive over all bytes). `BitplaneQuantizer` produces
bit-identical codes and norms to `bigger_bird.attention.turbo_kv.TurboQuantizer(bits=4)` (tested), so an existing 4-bit cache can
be converted in place.

## 2. Quality on real K / V (Llama-3.2-1B, 3 × 32K captures, 16 layers, 12 decode queries each)

Error is vs attention over the FP16 cache, over every (layer, query, head). "Needle" is the ratio of quantized to FP16
attention mass on the needle digits, over the 671 head-queries with ≥ 5% FP16 mass there. "vs 4-bit" is the output
rel-L2 against the 4-bit output: how far the draft is from the target.

| view | K rel MSE | V rel MSE | out rel-L2 med / p90 | cos mean / p1 | needle mean / p10 | vs 4-bit |
|---|---|---|---|---|---|---|
| 4-bit | 0.0109 | 0.0110 | 0.157 / 0.32 | 0.984 / 0.90 | 1.00 / 0.72 | 0 |
| 4-bit +W128 | 0.0109 | 0.0110 | 0.092 / 0.19 | 0.994 / 0.95 | 1.00 / 0.71 | 0.106 |
| 3-bit nested (code >> 1) | 0.0392 | 0.0394 | 0.340 / 0.72 | 0.930 / 0.59 | 0.98 / 0.45 | 0.276 |
| 3-bit standalone | 0.0358 | 0.0361 | 0.310 / 0.64 | 0.942 / 0.68 | 0.94 / 0.44 | 0.306 |
| 2.5-bit nested (3 bits on half the coords) | 0.0894 | 0.0896 | 0.597 / 1.42 | 0.799 / −0.02 | 0.92 / 0.30 | 0.544 |
| 2-bit nested, fitted step (kernel default) | 0.1391 | 0.1397 | 0.823 / 2.06 | 0.663 / −0.35 | 0.87 / 0.16 | 0.779 |
| 2-bit nested, centroids | 0.1391 | 0.1395 | 0.823 / 2.07 | 0.663 / −0.36 | 0.87 / 0.16 | 0.778 |
| 2-bit nested, midpoint 4s (hi−1.5) | 0.1543 | 0.1547 | 0.747 / 1.88 | 0.753 / −0.08 | 1.04 / 0.17 | 0.700 |
| **2-bit nested, K unbiased** | 0.1633 | 0.1397 | **0.658** / 1.58 | 0.769 / −0.02 | 1.07 / 0.18 | 0.616 |
| **2-bit nested, K unbiased +W128** | 0.1633 | 0.1397 | **0.439** / 1.10 | 0.850 / 0.01 | 1.10 / 0.19 | 0.432 |
| 2-bit nested +W128 / +W1024 | 0.1391 | 0.1397 | 0.686 / 0.665 med | 0.714 / 0.726 | 0.88 | 0.659 / 0.640 |
| 2-bit standalone (best uniform, not nested) | 0.1151 | 0.1160 | 0.700 / 1.63 | 0.736 / −0.17 | 0.85 / 0.20 | 0.651 |
| Lloyd-Max 2-bit nested / K unbiased | 0.1178 / 0.1356 | 0.1186 | 0.718 / 0.575 med | 0.728 / 0.815 | 0.84 / 0.98 | 0.686 / 0.550 |
| residual(1.26, 0.325) 4-bit / 2-bit | 0.0110 / 0.1300 | 0.0111 / 0.1306 | 0.160 / 0.783 med | 0.984 / 0.689 | 0.95 / 0.83 | 0.158 / 0.745 |

- **At 2 bits, MSE is the wrong target for keys.** The fitted and centroid reconstructions minimize MSE but give the
  worst attention error. Unbiased keys cut the median output error from 0.82 to 0.66, beating even the standalone
  best 2-bit quantizer (0.70) despite 40% more key MSE. The midpoint (step 4s) sits in between for the same reason.
- **A BF16 window of the last 128 tokens is the next biggest lever:** 0.66 → 0.44. W = 1024 adds little over W = 128.
- **Even the best 2-bit variant is ~3x the 4-bit error** (0.44 vs 0.16; p90 1.1, worst-case cosine ≈ 0). The 2.5-
  and 3-bit nested views are in between. 3-bit nested is within 10% of standalone 3-bit.

## 3. End to end at 32K (Llama-3.2-1B, needle + 3 follow-up facts + a list-all-four turn)

9 prompts of ~32K tokens (exp 24's prompt set, seeds 1–9; the 10th was stopped to free the shared GPU). Questions
per prompt: the needle, 3 follow-up facts fed token by token, then "list all four numbers" (up to 48 tokens; correct
only if all four appear). Prefill is exact. Every later token attends over the arm's view of the whole cache,
including generated tokens. The model runs in FP32 on the RTX 3080 and attention in FP32, so a block forward and
one-token forwards agree to ~1e-6.

| arm | facts (of 36) | needle (of 9) | list (of 9) | turns identical to 4-bit (of 45) | accept len | draft accept rate |
|---|---|---|---|---|---|---|
| FP16 exact | 34 | 8 | 9 | 37 | — | — |
| 4-bit | 35 | 8 | 4 | 45 | — | — |
| 3-bit nested | 29 | 7 | 1 | 29 | — | — |
| 2-bit nested (fitted step) | 2 | 2 | 0 | 2 | — | — |
| 2-bit nested, K unbiased | 1 | 1 | 0 | 1 | — | — |
| 2-bit nested, K unbiased +W128 | 14 | 4 | 0 | 13 | — | — |
| 2-bit standalone (not nested) | 5 | 4 | 0 | 4 | — | — |
| **spec γ=4: draft 2-bit K-unbiased +W128, target 4-bit** | 35 | 8 | 5 | 44 | **2.64** | 0.57 |
| spec γ=4: draft 2-bit fitted step, no window | 35 | 8 | 4 | **45** | 1.71 | 0.27 |
| spec γ=8: draft 2-bit K-unbiased +W128 | 35 | 8 | 5 | 44 | **2.84** | 0.46 |

- **Dense 2-bit is unusable here.** The best variant, unbiased keys plus a 128-token BF16 window, gets 14/36
  facts vs 35/36 for 4-bit. Without the window it is 1–2/36: outputs degrade to "The number is …" or truncated
  digits. The quality-table ordering holds end to end: the window matters most, then unbiased keys.
- **3-bit nested** (hi plane + one lo bit) loses 6 facts and most list turns. It is not a free lunch either.
- **Speculation is lossless.** 44–45 of 45 turns are token-identical to the sequential 4-bit arm. The one exception,
  in both K-unbiased arms, is prompt 6's list turn: it diverges at token 2 ("\n" vs " " after the first number),
  a near-tie between a 6-token block forward and one-token forwards. Both spec arms make the same choice there.
  Facts and needle scores equal the 4-bit arm.
- **Acceptance is low: 2.6–2.8 tokens per verify** (0.46–0.57 of drafts accepted). The answers are short (3–8
  tokens + EOS), which caps tau. The draft is wrong where it matters: it gets the retrieved digits wrong. Its
  quality settings matter: with the fitted step and no window, tau is 1.71.
- Tests (`tests/test_exp28_e2e.py`): exact view = SDPA, block = one-by-one, and speculation reproduces sequential
  greedy exactly on a tiny random Llama, with rejections repaired and the cache holding exactly the emitted tokens.

## 4. Kernel: reading only the hi plane (RTX 3080, Llama-8B shapes: 32 / 8 heads, d = 128, one layer)

`kernel.py` adapts exp 23's FP16 magic-number unpack to 2-bit fields. One inline-PTX instance per 4 bytes does
2 prmt to spread the bytes into 16-bit lanes, then lop3 (and shifts) to OR each field into the FP16 pattern of 1024.
The biased variant skips the shifts and subtractions: it ORs field k in place, getting 1024 + 4^k · field. That takes
10 instructions per 16 codes instead of 22. The bias and the 4^k scale are removed algebraically: q's quarter k is
pre-scaled by 4^−k, and 1024·Σq and 1024·Σp are subtracted per row. It is used for keys only by default. For values
the bias sits in the tensor-core accumulator across tiles, which costs ~1% output error (measured: max 3.2% vs 0.2%).
Partial-softmax merge and plan are exp 23's.

Kernel time (torch.profiler) and achieved bandwidth (760 GB/s peak). Bytes are codes + norms of K and V that the
call must read.

| n | T | hi plane, biased K | hi plane, plain | both planes (4-bit) | exp 23 packed 4-bit | turbo_decode packed 4-bit |
|---|---|---|---|---|---|---|
| 32K | 1 | 59.6 µs (299 GB/s) | 59.7 | 96.8 (358) | 69.0 (501) | 76.9 (450) |
| 128K | 1 | **212 µs (336 GB/s, 44%)** | 226 | 376 (368) | **249 µs (557 GB/s, 73%)** | 286 (484) |
| 512K | 1 | **796 µs (358 GB/s, 47%)** | 863 | 1441 (384) | **966 µs (573 GB/s, 75%)** | 1137 (487) |
| 128K | 5 | 705 | 718 | 796 | 443 | — |
| 512K | 5 | 2672 | 2745 | 3062 | 1693 | — |

- **The 2-bit read is 1.17x (128K) to 1.21x (512K) faster than exp 23's 4-bit kernel at T = 1, not ~1.9x.** The
  kernel does the same compute per key (unpack to an FP16 tile [BN, d], two MMAs padded to 16 rows, softmax) on half
  the bytes. Bandwidth falls to 47% of peak: it is compute/latency-bound.
- **The unpack is not the bottleneck.** The 2.2x cheaper biased unpack gains only 5–8%.
- **The planar layout is worse than packed nibbles otherwise.** Both planes (4-bit) are 1.5x slower than exp 23. At
  T = 5 the 4-dots-of-K=32 structure is 1.6x slower than exp 23 (multi-query verify should stay on exp 23's packed
  kernel). A planar cache would need both layouts, or a better planar 4-bit kernel.
- On the H100, exp 21 found even the 4-bit kernel latency-bound (27% of bandwidth at 1M). The compute-per-key floor
  will matter more there, so the 3080 ratio is, if anything, optimistic.

## 5. H100 projection at 1M (model, not measured)

`projection.py`. Dense 4-bit attention at 1M is 31.1 ms/token (exp 21), landmark 4-bit is 2.7 ms (exp 24's proposed
config), and weights etc. take 4 ms per step for both draft and target (same model). Verifying γ+1 tokens costs
1.72x one step's attention (exp 23, 3080). Two models for the 2-bit attention: bytes-bound (34/66 of the 4-bit time)
and the 3080-measured kernel ratio (0.82). τ comes from the e2e table.

| base | 2-bit model | attn 4-bit / 2-bit ms | step 4-bit / 2-bit ms | dense 2-bit (lossy) speedup | spec γ4 τ2.64 | γ8 τ2.84 | γ4, τ=5 (ideal) |
|---|---|---|---|---|---|---|---|
| dense 1M | bytes-bound | 31.1 / 16.0 | 35.1 / 20.0 | 1.75x | 0.67x | 0.46x | 1.28x |
| dense 1M | 3080 measured | 31.1 / 25.6 | 35.1 / 29.6 | 1.18x | 0.53x | 0.34x | 1.00x |
| landmark 1M | bytes-bound | 2.7 / 2.5 | 6.7 / 6.5 | 1.03x | 0.51x | 0.31x | 0.97x |
| landmark 1M | 3080 measured | 2.7 / 2.6 | 6.7 / 6.6 | 1.01x | 0.50x | 0.31x | 0.95x |

- **Self-speculation with the hi-plane draft is a slowdown at 1M** with the measured acceptance (0.34–0.67x). Even
  with perfect acceptance at γ = 4 it gains at most 1.28x, and only if the H100 kernel reaches the bytes bound. The
  draft is the same 8B model, so it pays the full weight cost per draft token, and its attention is at best half.
- **With landmark sparse decode, the per-token reads are only 16% of the 1M step's bytes.** That is 1.6 of 10.1 MB per
  head and layer; the fp8 chunk summaries are the rest. The hi plane therefore saves 8% of attention bytes and ~1% of
  the step.
- **Dense 2-bit as the only cache** would be 1.18–1.75x at 1M, but it fails the 32K facts eval.
- **What could change this:**
  - a hi-plane kernel that is actually bandwidth-bound;
  - a cheaper draft model (layer skipping, exp 25) combined with the 2-bit view;
  - hi-plane keys for the landmark/top-k *scan* (score 34 B/token instead of 66) rather than for the draft output.
  None of these was tested here.

## What needs an H100

- `bench.py` on the H100 at 1M: does the hi-plane kernel beat exp 23 by more or less than 1.2x there? The bytes
  model says up to 1.94x; the 3080 says 1.21x.
- The 1M facts eval (`exp_21_kascade/eval_facts.py`) with a 2-bit hi-plane arm (K unbiased + W128). Not worth it
  given the 32K result, unless the 8B model is much more robust than the 1B.
- Acceptance length on the 8B at 1M with long generations (exp 22's tasks). Here tau is measured on 3–7-token
  answers, which cap it.

## Reproduce

```
python -m pytest tests/test_exp28_bitplane.py tests/test_exp28_e2e.py -q          # CUDA tests skip without a GPU
python -m experiments.exp_28_kv_bitplane.capture_raw --depth 0.15 --seed 1 --out <dir>   # also 0.5/2, 0.85/3 (MPS, ~1 min each, 1 GB each)
python -m experiments.exp_28_kv_bitplane.eval_quality --caps <dir>                 # quality.json (~3 min CPU)
python -m experiments.exp_28_kv_bitplane.eval_e2e --device cuda --prompts 32768:0.15:1 --out p1.json   # per prompt; ran on the 3080 in FP32
python -m experiments.exp_28_kv_bitplane.bench --n 32768,131072,524288 --t 1,5 --out bench_3080.json   # CUDA
python -m experiments.exp_28_kv_bitplane.projection
```
