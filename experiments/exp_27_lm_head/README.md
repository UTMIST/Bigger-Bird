# Exp 27: cheaper lm_head per decode step (certified exact shortlist, FR-Spec)

The decode step reads the whole BF16 lm_head (128256 x 4096 = 1.05 GB) once, to take one argmax. That is 5-8% of
the fused step (exp 22). Two ideas:

1. **Certified exact shortlist**: scan a 4-bit copy instead, bound every row's true logit, and read BF16 rows only
   for the rows that can still win. The token is the argmax of the full BF16 logits, not an approximation.
2. **FR-Spec** (arXiv 2502.14856): restrict a drafter's logits to the top-K most frequent tokens.

All measurements are local: RTX 3080 (10 GB, sm86, shared), R1-Distill-Llama-8B, body in NF4, real BF16 lm_head.
Status: Dec 17 2026.

## 1. Certified shortlist

### Bound and proof (`shortlist.py`)

Row i: W_i (BF16), its quantized copy Q_i (int4 codes x fp16 group scales; code x scale is exact in FP32), and h
(BF16). Cauchy-Schwarz plus Higham's dot-product bound (any FP32 summation order, rounded products or FMA,
gamma = n u / (1 - n u) with u = 2^-22, 4x FP32's, so tensor-core accumulation is covered):

    |z~_i - q~_i| <= ||h|| c_i,   c_i = ||W_i - Q_i|| + gamma (||W_i|| + ||Q_i||)   (stored per row, rounded up)

||h|| is inflated by 2^-10 (an FP32 sum of 4096 squares is within 2.4e-4) and r_i once more for its own roundings.
L_i = q~_i - r_i <= z~_i <= U_i = q~_i + r_i.

Keep row i iff `bf16(U_i) >= bf16(T)`. Let M = max_i bf16(z~_i) be the reference value: the lowest index among
its maxima is what `_head_argmax` and `torch.argmax` return. T may be any value with bf16(T) <= M: max_j L_j, or
the exactly rescored logit of any row (the *probe*). Every row with bf16(z~_i) = M has
bf16(U_i) >= bf16(z~_i) = M >= bf16(T), so all tied maxima are kept, and the lowest index among the kept rows'
maxima equals the full argmax. The comparison has to use the BF16 rounding. A test
(`test_bf16_tie_with_tight_bounds`) builds a case where `U >= T` without rounding drops the true winner.
T_k = the k-th largest L certifies the top-k set in the same way.

The kernel's probe evaluates its row in a different order from the rescore. It subtracts 2 gamma ||W_j|| ||h||
(the most two FP32 evaluations can differ by) so the threshold stays a valid lower bound.

Tree verification: h is [N, K]. U, T and the shortlist are computed per row (`certified_argmax`, kernel grid (N, .)).

### How many rows survive on real hidden states (`capture.py`, `analyze.py`)

6,864 lm_head inputs: the final-norm hidden states at every generated position of the exp 22 traces (4 math,
3 code, 3 ~6K-token doc prompts), teacher-forced through the NF4 8B model. ||h|| ~ 130, ||W_i|| ~ 0.9,
top logit ~ 26, top1 - top2 gap: median 3.9. The shortlist argmax equals the full BF16 argmax on **6,864 / 6,864**
steps for every scheme (`exact: 1.0`).

| Copy (scan bytes) | threshold | kept rows: mean / p50 / p99 / max | bytes read vs BF16 |
|---|---|---|---|
| int4 g128 (271 MB) | max L | 91,067 / 115,663 / 128,256 / 128,256 | 0.97 (useless) |
| int4 g128 | **probe** (top-1 q row) | 3,045 / 304 / 43,760 / 107,124 | 0.282 |
| int4 g32 (296 MB) | max L | 33,396 / 9,811 / 128,235 / 128,256 | 0.54 |
| **int4 g32** | **probe** | **209 / 11 / 4,067 / 43,649** | **0.283** |
| int4 g128 + int4 residual plane for survivors | probe | stage 2: 2.1 / 1 / 10 / 27 | **0.264** |
| int8 g128 (534 MB) | max L | 1.8 / 1 / 8 / 21 | 0.508 |
| int4 g128 + rank-64 PCA correction | probe | 526 / 17 / 10,665 / 64,437 | 0.279 |
| int4 g32 + rank-256 PCA correction | probe | 11.6 / 3 / 112 / 4,343 | 0.345 |

The worst-case int4 radius is ~13% of ||W|| ||h|| (~15 logits). With T = max L that leaves most of the
vocabulary. Replacing T with the exact logit of the best-q row (the probe; probing 8 rows gives the same result)
cuts the mean shortlist 30-400x. The low-rank correction (stored E = (W - Q) P for a PCA basis P fit on half the
traces, bound on the residual) tightens the shortlist further but costs more scan bytes than it saves. Hidden-state
energy is spread out: the top 64 directions hold 51%, the top 256 hold 73%. Probing 8 rows instead of 1 changes nothing.

### Triton kernels (`kernels.py`) on the RTX 3080

`_scan` (int4 codes + fp16 scales, writes U and per-program max L / best q), `_probe` (one BF16 row),
`_rescore` (masked loads of only the kept BF16 rows; same BN / BK / warps as exp 22's `_head_argmax`, so a row's
reduction order is the same; result folded into one int64 key (value, lowest index) with atomic max). Same input
as `_head_argmax` (residual + norm weight, RMSNorm recomputed with the same helpers) or a pre-normed h.

`bench.py`: real lm_head, real hidden states (random rotation of the 6,864), CUDA graphs, CUDA events, int4 g32:

| rows N | full BF16 head | shortlist (scan + probe + rescore) | scan alone | no probe |
|---|---|---|---|---|
| 1 | 1462 us (`_head_argmax`) | **580 us (2.52x, -0.88 ms)** | 550 us | 890 us |
| 4 | 1516 us (torch mm + argmax) | 1286 us | 1200 us | 2451 us |
| 16 | 1539 us | 5300 us (slower) | 4889 us | 9104 us |

Token mismatches vs the torch reference: **0** of 600 steps (N=1), 600 rows (N=4) and 2,400 rows (N=16). Mean kept
rows on these steps: 201 (N=1), 266 (N=16).

The N=1 scan runs at ~540 GB/s (296 MB in 550 us, 71% of the 3080's 760 GB/s spec; the BF16 head runs at 720 GB/s).
Untuned: one config (BN 64, 128-byte chunks). For N > 1 the scan dequantizes and multiplies on CUDA cores once per
row of h, so it is compute-bound and loses from N ~ 8 on. Tree verification needs a tensor-core scan:
`tl.dot(h [N, 32], codes [32, BN])` per group (integer codes and BF16 h are exact in BF16/TF32 inputs, FP32
accumulation, then x scale), the Marlin pattern. Not built. The per-row shortlist logic is already in place and tested.

## 2. FR-Spec (`frspec.py`, CPU)

Frequencies: GSM8K train (Q + A) + NoLiMa haystack books (1.66M tokens), plus 70K tokens of the model's own greedy
generations on 192 GSM8K train questions (`capture.py gen`). 25,799 distinct tokens. Neither source overlaps the
traces. Evaluated on the 6,864 greedy tokens of the exp 22 traces (`results/frspec.json`; corpus-only frequencies
are within 1-4 points).

Share of greedy target tokens inside the top-K frequent set:

| K | math | code | doc | all |
|---|---|---|---|---|
| 8,192 | 0.950 | 0.855 | 0.846 | 0.896 |
| 16,384 | 0.972 | 0.894 | 0.912 | 0.933 |
| 32,064 (25%) | 0.988 | 0.976 | 0.949 | **0.975** |
| 65,536 | 0.999 | 0.994 | 0.979 | 0.993 |

Tokens per verify step (offline tree simulation on the traces, every draft node outside the set pruned with its subtree):

| drafter (all prompts) | full vocab | top 8K | top 16K | top 32K | top 64K |
|---|---|---|---|---|---|
| prompt lookup, chain 15 | 1.451 | 1.386 | 1.408 | 1.433 | 1.443 |
| Token Recycling, 15 nodes | 1.563 | 1.514 | 1.532 | 1.552 | 1.558 |
| TR + PLD, 31 nodes | 1.820 | 1.722 | 1.756 | 1.797 | 1.812 |

TR and PLD have no LM head, so FR-Spec saves them nothing. This only shows what the restriction costs: -1.3% at
25%, -5% at 8K.

EAGLE-3 depth-1 drafts (drafter `yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B`, teacher-forced on the same
sequences with the real tapped hidden states). The share of positions where the target token is the drafter's top-1 / in its top-8:

| draft vocabulary | target token in vocab | top-1 | top-8 |
|---|---|---|---|
| EAGLE-3's own d2t (32,000) | 0.986 | **0.707** | 0.871 |
| ∩ top 65,536 frequent | 0.983 | 0.706 | 0.870 |
| ∩ top 32,064 | 0.972 | 0.701 | 0.862 |
| ∩ top 16,384 | 0.930 | 0.676 | 0.826 |
| ∩ top 8,192 | 0.895 | 0.658 | 0.801 |

EAGLE-3 already is FR-Spec: its 32K draft vocabulary covers 98.6% of the greedy tokens. Cutting it to 16K saves
128 MB per draft forward (32000 -> 16384 rows x 8 KB). That is ~0.64 GB per 5-forward draft tree, ~0.22-0.26 ms on
an H100. The cost is 3.1 points of depth-1 top-1 acceptance, compounding with depth. Whether that nets out positive depends on the
tree acceptance measurement the exp 22 README asks for (EAGLE-3 at long context, not yet run). Unverified
alternative: an int4 copy of the draft head (drafts need no exactness), 262 -> 66 MB per forward with no vocabulary loss.

## 3. H100 projection (not measured; `projection.py`)

Bytes / effective bandwidth (2.5-2.9 TB/s, the exp 22 calibration) + 2 extra launches (2.5 us each) + the rescore's
early-exit programs reading the per-program maxima from L2. Measured mean kept rows.

| scheme | bytes vs BF16 | full head | shortlist | **saved per step** |
|---|---|---|---|---|
| int8 g128 | 0.51 | 0.37-0.42 ms | 0.20-0.23 ms | 0.17-0.20 ms |
| int4 g32 + probe | 0.28 | 0.37-0.42 ms | 0.12-0.13 ms | **0.25-0.29 ms** |
| int4 g128 + residual plane + probe (no kernel) | 0.26 | 0.37-0.42 ms | 0.11-0.12 ms | 0.26-0.30 ms |

Against the projected fused one-token step (v3 + eviction ~4.7-5.4 ms) that is ~5-6% per token. With tree
speculation, a verify step reads the head once for all N rows, so the saving per step is the same ~0.25-0.29 ms
(divided by ~2.16 tokens per step), but only once the tensor-core scan exists. On the 3080 (measured, N = 1) the
saving is 0.88 ms per step, 2.8% of the 31.5 ms fused BF16 step.

H100 caveats: the bound assumes FP32-like accumulation (u = 2^-22). It covers CUDA-core FMAs and BF16 / TF32 MMA.
It does **not** cover Hopper's FP8 MMA (~14-bit accumulation): keep FP8 out of the scan, or raise u.

## Files

| File | What |
|---|---|
| `shortlist.py` | quantization, certified per-row bound, probe threshold, reference `certified_argmax` (CPU/GPU), second residual plane |
| `kernels.py` | Triton `_scan` / `_probe` / `_rescore`, `Shortlist` wrapper (N rows), `full_argmax` (exp 22 head reference) |
| `capture.py` | `hidden`: real lm_head inputs + EAGLE-3 depth-1 drafts; `gen`: GSM8K generations for frequencies |
| `analyze.py` | survivors and bytes per scheme on real hidden states, exactness on every step |
| `bench.py` | kernel timing vs the full BF16 head, exactness on every timed step |
| `frspec.py` | FR-Spec coverage, pruned TR / PLD tree simulation, EAGLE-3 restricted rates |
| `projection.py` | H100 ms-per-step projection |
| `results/` | `survivors2.json` (analyze), `bench.json` (3080, int4 g32), `frspec.json` |

Tests: `tests/test_exp27_shortlist.py` (CPU property tests: random heads, int4/int8, blockwise, probe, exact
duplicates, 1-ulp neighbours, BF16-rounding ties with tight bounds, h aligned with the quantization error, outlier
channels, soundness of L <= z <= U for 4 summation orders, per-row tree batches, top-k), and
`tests/test_exp27_kernels.py` (CUDA: kernel tokens == exp 22 `_head_argmax` tokens, with and without probe,
int4 g32 / g128, N = 1 / 4 / 8, exact duplicate rows, bound validity).

Commands (PC, `SCRATCH=~/scratch`, under `flock ~/scratch/gpu.lock`):

```bash
python -m experiments.exp_27_lm_head.capture hidden --traces ~/scratch/logs/exp22/traces.json --eagle --out out/hidden.pt
python -m experiments.exp_27_lm_head.analyze --hidden out/hidden.pt --out out/survivors2.json \
    --schemes int4g128,int4g32,int8g128,int4g128+p2,int4g128_lr64,int4g128_lr256,int4g32_lr256
python -m experiments.exp_27_lm_head.bench --hidden out/hidden.pt --group 32 --out out/bench.json
python -m experiments.exp_27_lm_head.frspec --traces ~/scratch/logs/exp22/traces.json --hidden out/hidden.pt \
    [--gen out/gen_gsm8k.json] --out out/frspec.json
```
