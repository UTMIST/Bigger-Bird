# Exp 26: INT4 (W4A16, g128) self-drafter

Goal: use a 4-bit copy of the target as a speculative drafter. Only the drafter is quantized, and the BF16/FP8 target
verifies every token, so the output stays exactly the target's greedy output. This builds on exp 22: its fused
one-token step, its tree verifier, and its Token Recycling tree.

Status: Dec 17 2026. Kernels and acceptance were measured locally (RTX 3080 10 GB). The H100 numbers are a
projection; nothing ran on an H100.

## Summary

| Piece | Result | Exact? |
|---|---|---|
| Quantizer (`quant.py`) | RTN g128 asymmetric, plus AWQ input scales and per-group clipping. 4.25 bits/weight | n/a (the drafter only) |
| Triton W4A16 kernel (`kernel.py`), M = 1 | **605-714 GB/s** on the 3080, as good as exp 22's BF16 (673-715) and software-FP8 (595-700) GEMVs. Linear layers of one layer: **172 us** vs 618 (BF16) and 321 (FP8) | matches dequantize + matmul (tests) |
| Kernel, M = 2 (CUDA cores, codes unpacked once) | 434-638 GB/s: the second row is nearly free | tests |
| Kernel, M >= 3 (tensor cores, swap-AB) | M = 4-16: 370-420 GB/s tuned (~55% of peak), so 4-16 rows cost ~1.7x one row; M = 32-64: 105-175 GB/s | tests |
| Acceptance, R1-Distill-Llama-8B, BF16 target | AWQ INT4 drafter: **top-1 agreement 94.0%**, top-4 99.9%. Chain gamma 4: 4.42 tokens/step. Depth-6 tree of 24 nodes: 6.53 | exact offline replay (see Method) |
| H100 projection | FP8 target, 32.8K BF16 cache: fused 5.1 -> **3.3 ms/token (1.55x)**. 131K cache: 9.9 -> **4.2 (2.4x)**. BF16 target: 2.0x / 2.7x. Best draft: chain of 4-6 | not measured |

Main finding: the drafter agrees with the target very often. Its cost is the problem. One INT4 draft forward on the
H100 reads about 4 GB of weights (3.7 GB of linears plus the INT4 lm_head) and makes the same ~190 launches as the
target. That is about 2.2 ms, or **~45% of an FP8 target step** (only 2x fewer weight bytes). So a good draft
costs 4-6 drafter forwards, and the net gain over plain fused decode is 1.3-1.6x with an FP8 target and a short
cache. The gain is larger when the target step is expensive: BF16 weights, or a long BF16 KV cache, where the drafter
reads only a 2K window. Against exp 22's projected Token Recycling tree (2.5-2.9 ms at 32.8K, from 2.16 tokens/step
measured), the INT4 drafter is **not clearly better at short cache**. It wins at 128K full cache (4.2 vs 4.4-5.3 ms).

## 1. Quantizer (`quant.py`)

- Format: uint8 codes [N, K/2] plus fp16 scale and zero [N, K/128]. Inside each 128-channel group, byte i holds
  channel i in the low nibble and channel 64+i in the high nibble. One byte tile therefore unpacks into two
  contiguous 64-channel halves, with no shuffles.
- RTN: min/max per group, step quantized with the stored fp16 scale.
- AWQ (Lin et al. 2023): per-input-channel scales s = mean|x|^alpha, with alpha grid-searched (20 points) to
  minimize the output error, for (q,k,v), (gate,up) and down. AutoAWQ's per-group clip search (10 ratios) runs on
  v, o, gate, up and down. Deployed, the 1/s folds into the RMSNorm weights and into up's rows, so it is free at run
  time. Calibration: 4 x 1024 tokens of NIAH haystack essays, in the same streamed pass (`accept.py`). The same
  essay corpus feeds exp 22's three doc prompts, so a small leak is possible for the doc numbers.
  AWQ helps the most on down_proj. Layer 1's down has the massive-activation channel, and AWQ cut its output error
  to 3% of RTN's.

## 2. Kernel (`kernel.py`, `bench.py`)

Per group: y += s * (sum code * x - z * sum x). The dot product runs on raw codes, which are exact in FP16. Unpack
uses exp 23's FP16 magic-number PTX: prmt, then lop3 to `0x6400 | code`, then sub.f16x2. That is 3 instructions per
pair of codes. Measured on the RTX 3080 (CUDA graph of 20 launches, min of 5, random weights, Llama-8B shapes,
GB/s = weight + scale bytes / time):

| Shape (N x K) | INT4 M=1 | BF16 GEMV (exp 22) | FP8 GEMV (exp 22) | INT4 M=2 | INT4 M=4 / 8 / 16 |
|---|---|---|---|---|---|
| qkv 6144 x 4096 | 21.1 us, 632 GB/s | 73.7 us, 683 | 38.9 us, 647 | 30.8 us, 434 | 33.1 / 31.9 / 35.8 us (404 / 418 / 373 GB/s) |
| o 4096 x 4096 | 14.7 us, 605 | 49.8 us, 673 | 28.2 us, 596 | 19.0 us, 468 | ~36 us (~245 GB/s, untuned) |
| gate_up 28672 x 4096 | 89.4 us, 698 | 328 us, 715 | 168 us, 700 | 102 us, 610 | 155 / 156 / 159 us (403 / 401 / 393) |
| down 4096 x 14336 | 46.3 us, 673 | 166 us, 709 | 86.3 us, 681 | 57.3 us, 544 | 82 / 77 / 88 us (379 / 403 / 354) |
| lm_head 128256 x 4096 | 391 us, 714 | | | 451 us, 619 | ~850 us (~330, untuned) |

M = 4-16 columns: the best config from `bench.py --tune` (`tune_3080.json`), now the default (BN 32, 2 warps, 4
stages). The projection below conservatively uses the untuned run (`bench_3080.json`: g(4-16) = 2.2x the M = 1
time). cuBLAS BF16 at M = 16-64 takes 56-390 us for the same shapes.

One drafter step (32 layers of linears plus the INT4 lm_head), linear layers only, on the 3080: **5.9 ms at M = 1**,
7.1 ms at M = 2. Exp 22's BF16 fused step is 31.5 ms in total at 32.8K, about 21 ms of which is linears.

M >= 3 is the weak spot (~55% of peak at 4-16 rows, ~20% at 32-64). The unpacked [BN, 64] code tile has to be re-laid-out for the MMA operand every group. Two
other versions measured worse: dequantizing to FP16 with one dot per 2-4 groups was 1.5-3x slower, and the
multi-row CUDA-core path is ALU-bound from M = 4 (180-320 GB/s). A Machete-style kernel would fix this: offline-shuffled codes in
the MMA operand layout, ldmatrix, and a wgmma on Hopper. Until then, trees should stay narrow (rows per drafter
forward <= 2), which suits this drafter anyway (rank-0 probability 0.94).

## 3. Acceptance (`accept.py`, `sim.py`, `project.py`)

Setup: option (a) of the task, with the real 8B rather than a smaller model, which a layer-streamed evaluation makes
possible. The BF16 8B does not fit the 10 GB 3080, so `accept.py` streams the checkpoint one decoder layer at a time.
For each layer it runs every sequence through the BF16 target and through every drafter variant (hidden states of
all streams stay on the GPU), then moves on. Every weight is read once, and a 32-layer run takes ~2-3 min. I rejected
option (b), an NF4 stand-in target: the quantity measured is agreement with the BF16 target, which an NF4 target
changes. NF4 already disagrees with BF16 at 6% of positions.

Method (exact for greedy): a draft token is accepted only if it equals the target's greedy token. So the drafter is
always conditioned on the target's own prefix, and one teacher-forced pass gives the drafter's rank r_j of the
target's token at every position j. A chain of gamma accepts the leading run of zeros among the r_j. A static tree
of (parent, rank) nodes accepts the longest rank prefix that is a template path. `tests/test_exp26_int4_draft.py`
checks that this replay reproduces the real speculative decoder's step count exactly on a tiny model. Text: exp 22's
traces (10 prompts: 4 math, 3 code, 3 ~6K-token documents; 6,864 generated positions). They were generated by the
NF4 8B, so the prefixes are near-BF16 text: trace token == BF16 token at 94.1% of positions. Ranks are always taken
against the BF16 target's token on that same prefix.

| Drafter | top-1 | top-4 | chain 2 | chain 4 | chain 6 | chain 8 | tree 16 (best-first, depth 12) |
|---|---|---|---|---|---|---|---|
| NF4 (bitsandbytes, 4.5 bit) for reference | 0.941 | | | | | | |
| INT4 RTN g128 | 0.926 | 0.998 | 2.77 | 4.29 | 5.56 | 6.59 | 8.64 |
| INT4 RTN, window 2048 + 64 sinks | 0.915 | 0.994 | 2.73 | 4.15 | 5.31 | 6.22 | 8.11 |
| **INT4 AWQ g128** | **0.940** | **0.999** | 2.81 | **4.42** | 5.77 | 6.99 | **9.25** |
| INT4 AWQ, window 2048 | 0.926 | 0.995 | 2.76 | 4.25 | 5.50 | 6.52 | 8.48 |
| INT4 AWQ, window 512 | 0.922 | 0.993 | 2.74 | 4.20 | 5.42 | 6.39 | 8.29 |

(Columns from chain 2 on are tokens per verify step.)

By kind (AWQ, full KV): math top-1 0.961 (chain 4: 4.64), code 0.931 (4.33), doc 0.911 (4.14). The sliding window
costs only on the 6K-token documents (top-1 0.911 -> 0.848 at 2048), because they copy from far back. Exp 22's
prompt-lookup chain covers exactly that case, so a hybrid tree should recover it. All variants use an INT4 lm_head.

Drafter KV: the drafter keeps its own KV, not the target's. Accepted drafts' KV was computed from the right tokens,
so nothing is recomputed. With a sliding window of 2048 the drafter's attention reads ~0.3 GB per forward at any
context length (BF16 KV), and its KV costs 128 KB/token x 2K = 256 MB of memory. At 1M tokens (Nemotron) a full
second cache is not an option, so the window is required there.

## 4. H100 projection (`project.py`; not measured)

Cost model, per decode step:
- Target one-token step: t_T = (weights + KV) / (0.8 x 3.35 TB/s) + 32 x 6 launches x 2.5 us. FP8 at 32.8K comes to
  5.1 ms, inside exp 22's 4.7-5.4 ms projection.
- Verify of n nodes: t_T x (1.05 / 1.15 / 1.25 at <= 8 / <= 16 / more nodes), as exp 22 assumes for the H100.
- One drafter forward at M rows: (4.0 GB x g(M) + window KV) / (0.7 x 3.35 TB/s) + the same launches. g(M) is the
  measured 3080 INT4 time at M rows over the time at 1 row.
- The best draft shape is chosen per setting, from chains 2-8 and best-first trees of 8-24 nodes with depth 2-6.

| Target, cache (KV) | fused 1-token | TR16 only* | best INT4 draft (tokens/step) | speedup |
|---|---|---|---|---|
| FP8, 32.8K (BF16 KV) | 5.08 ms | 3.72 | 3.28 (chain 4-5: 4.4-5.1) | 1.55x |
| FP8, 32.8K (4-bit KV) | 3.88 | 2.84 | 2.92 (chain 4) | 1.33x |
| FP8, 131K (BF16 KV) | 9.89 | 7.25 | 4.19 (chain 6: 5.8) | 2.36x |
| FP8, 131K (4-bit KV) | 5.08 | 3.72 | 3.20 (chain 5) | 1.59x |
| BF16, 32.8K (BF16 KV) | 7.69 | 5.63 | 3.79 (chain 6) | 2.03x |
| BF16, 131K (BF16 KV) | 12.49 | 9.15 | 4.66 (chain 6) | 2.68x |

With the measured g(M) (2.2x the one-row time for 4-16 rows), chains beat trees by 2-6%. With g = 1 (a perfect
M <= 16 kernel), depth-5/6 trees of 24 nodes win: 6.5 tokens/step, 3.08 ms (FP8, 32.8K) and 4.00 ms (FP8, 131K).
`experiments/exp_26_int4_draft/results/projection.json` has every candidate.

\*TR16 in this replay updates its table from emitted positions only and gets 1.57 tokens/step. Exp 22's HF
measurement, which recycles rejected nodes too, got 1.87 (16 nodes) and 2.16 (24 nodes). With 2.16, TR projects to
2.5-2.9 ms at FP8 / 32.8K, as good as the INT4 drafter. Adding a TR16 tree beside the INT4 tree (max of the two
paths per step) gained less than 0.05 tokens/step, because INT4 already covers what TR finds.

Draft cost dominates: a chain of 6 costs ~13.8 ms of drafter forwards against a 5-10 ms verify. Ways to cut it, all unmeasured:
1. Draft lm_head over the top 32K tokens only (EAGLE-style d2t): 0.28 -> 0.07 GB per forward (-5%).
2. Layer-skip the drafter (self-speculative à la Draft&Verify / LayerSkip): INT4 + half the layers gives ~2x cheaper
   drafts. Acceptance needs re-measuring; `accept.py` can do it with one more variant.
3. One persistent megakernel per drafter forward instead of ~190 launches. Launches are 0.48 ms of the 2.2 ms.
4. Fix M >= 3 in the kernel, so wider and shallower trees cost one forward per depth at ~M = 1 cost.

## Files

- `quant.py`: INT4 g128 format, RTN, AWQ scales, clip search.
- `kernel.py`: Triton W4A16, M = 1-2 CUDA-core path and M >= 3 tensor-core path, optional split-K.
- `bench.py`: kernel GB/s vs exp 22's BF16 / FP8 GEMVs. Output in `experiments/exp_26_int4_draft/results/bench_3080*.json`.
- `spec.py`: reference self-speculative decoder (HF models, chain or tree, own / windowed drafter KV) and
  `make_int4_drafter`.
- `accept.py`: layer-streamed BF16-target vs INT4-drafter ranks on one 10 GB GPU. Output in
  `experiments/exp_26_int4_draft/results/ranks.json`.
- `sim.py`: exact greedy chain and tree replay from ranks.
- `project.py`: acceptance tables and the H100 cost model.
- Tests: `tests/test_exp26_int4_kernel.py` (quantizer on CPU, kernel on CUDA: M = 1-64, odd N, K = 384 and 14336,
  split-K, strided input, both paths) and `tests/test_exp26_int4_draft.py` (lossless chain / tree / windowed /
  unrelated drafter on a tiny Llama; replay == real decoder steps).

Reproduce (3080, under `flock ~/scratch/gpu.lock`):

    python -m pytest tests/test_exp26_int4_kernel.py tests/test_exp26_int4_draft.py -q
    python -m experiments.exp_26_int4_draft.bench --out bench.json
    python -m experiments.exp_26_int4_draft.accept --variants rtn,rtn_w2048,awq,awq_w2048,awq_w512 --max-gen 768 --out ranks.json
    python -m experiments.exp_26_int4_draft.project --ranks ranks.json --bench bench.json   # CPU

Needs an H100: the INT4 GEMV at M = 1 (ALU per byte is ~2x tighter than on the 3080: 10 vs ~20 instructions/byte,
and the M = 1 path uses ~6), the drafter forward's real time, and the verify-cost factors.
