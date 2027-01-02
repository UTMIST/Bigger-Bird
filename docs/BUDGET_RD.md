# Budget R&D: how small can Bigger Bird's budget be, and does it hold as context grows?

[Team report and next experiments](RESEARCH_STATUS.md) · [Stage S](../experiments/atlas/ATLAS.md) · [Stage T](../experiments/atlas/ATLAS_T.md) · [Stage U](../experiments/dual_memory/STAGE_U.md)

**Reading this log.** The entries preserve decisions at the time of each run.
Later controls changed several conclusions. Stage F revisits C.4, the correction
at the end of O uses equal task weights, and Stage R documents our custom
BABILong prompts. K–R studied retrieval without counting. U tests a separate
tool-assisted system. Use the team report for the current interpretation.

Early results through Stage I. Stages A, A2 (v5 R&D), B (1M scaling with decode) and C (Blackwell kernel; 4M tokens on one GPU, with dense on
the same prompts) done 2026-12-05; stage D (per-tile routing for multi-fact reasoning: not adopted) done 2026-12-06;
stage E (training-free looping: no effect, not adopted; E.3-E.4 routing loop: moves fixed toward dense, no accuracy gain at 32K-4M; not adopted) done 2026-12-08.
Stage F (what breaks dense attention at 4M: filler mass written into the context, not positions) done 2026-12-08.
Stage G (re-read loop: skim sparse, re-read the question's top tokens densely, narrow and re-read again; beats dense on
BABILong at 128K, 77 vs 58 of 160 fresh prompts; multikey at 4M 16/16 vs dense 3/16, fixed 9/16; keyword search
also solves the 4M task) 2026-12-09.
Stage H (LongMemEval, 115K real chat histories; 90 fresh questions): skim + check each piece + answer 64/90 vs full
attention 44/90 (p = 0.00004); embedding search also 64/90; 2026-12-10.
Stage I (official RULER at 4M, 37 prompts): Bigger Bird alone 32.5, with the loop 84.6; embedding + loop 83.3 at 6 s
against 130 s; 2026-12-11.
Code: `experiments/prefill/budget_probe.py`. Results: `bb-vol:/vol/results/budget/`.

## Why

Bigger Bird v3 keeps ~17K keys per query (64 sink + 16,384 window + 512 routed). SubQ reports
64.5x fewer attention FLOPs than dense at 1M and 575x at 4M, about 8K and 3.6K effective keys per
query. Matching that compute needs ~3–4K keys per query. Fixed budgets make the reduction grow
with n: (n/2) / keys. So the questions are whether a small budget keeps dense quality, and whether
the budget that works at 128K still works at 1M and 4M.

## Theory (what the experiments test)

Notation per head and layer: sink S, window W, routed R, routing queries Q_r, exact tail T.
For query i, A_i is the dense causal softmax row and K_i the kept set.
epsilon_i = sum of A_i over keys outside K_i (the mass the sparse pattern drops).

**P1 (cost).** Score entries per head and layer are n(S + W + R) + Q_r n + T n. Fixed budgets give
O(n). Q_r = O(log n) gives O(n log n). R = c sqrt(n) (`vertical_sqrt`) gives O(n^1.5).

**P2 (error).** From the paper: renormalizing over K_i gives ||A_i - A~_i||_1 = 2 epsilon_i and
||o_i - o~_i|| <= 2 epsilon_i max_j ||v_j||. If the final-logit perturbation is at most delta and
dense's margin between the top token and the runner-up exceeds 2 delta, the answer cannot change.

**P3 (locality).** If non-sink attention mass at distance d decays like C d^-beta with beta > 1,
the mass beyond the window is at most C W^(1-beta) / (beta - 1), independent of n, so a fixed
window keeps epsilon_base flat as n grows. beta <= 1 means the far mass grows with n (dilution).
Test: epsilon_base(W) vs n at fixed W, and the distance profile.

**P4 (routing retention).** Model the router score of a relevant key as Delta above background
keys with noise sigma; averaging r_eff independent routing queries scales the noise by 1/sqrt(r_eff).
The expected number of background keys outranking a needle is E <= n exp(-r_eff Delta^2 / 2 sigma^2),
and the needle is kept by a top-R router with probability >= 1 - E / R (Markov). So:
* with Q_r fixed, the needle's rank grows linearly in n, and a fixed R eventually fails;
* keeping E constant needs r_eff >= (2 sigma^2 / Delta^2) ln(n / E0), so Q_r ~ log n with R fixed.
Test: needle rank vs n for Q_r in {16, 64, 256}; routed vs oracle recovered mass.

**P5 (dilution).** Dense softmax spreads probability over all n keys, so a needle's weight falls
roughly like e^Delta / (e^Delta + n E[e^noise]) unless the model scales logits with log n. A kept set
of fixed size keeps the denominator O(S + W + R). Sparse can therefore match or beat dense at long
context *when routing keeps the needle* (paper: 30/30 vs 28/30 at 128K, LongCodeQA 1M 9/18 vs 7/18).
Test: dense needle mass at the last prompt token vs n.

**Limit.** If the relevant set grows with n (count every X, aggregate across the document), no
fixed-budget sparse method stays linear. Single-needle NIAH flatters every method.

## Experiments

Stage A (this file): RULER `niah_multikey_1` (4 keys, retrieve 1), Nemotron UltraLong 8B, H100.

| Run | What | Lengths | Prompts |
|---|---|---|---|
| S1 stats | epsilon (base / routed / oracle) for W in {1K, 2K, 4K, 16K}, R in {256..4096}, Q_r in {16, 64, 256}; distance profile; needle rank; dense needle mass | 32K, 64K, 128K, 256K | 6 |
| E1 e2e | dense vs v3 vs smaller budgets (ladder in `PRESETS["core"]`), with and without exact tail | 64K, 128K | 12 |
| E2 e2e | same ladder | 256K | 12 |

Decision rule for scaling to 1M: a budget of <= 4K keys per query whose exact match is within one
prompt of dense and whose KL / epsilon do not trend up from 64K to 256K. Then rerun that budget
against dense at 1M (LongCodeQA 50 + RULER), tracking prefill and decode, before 4M.

## Results (stage A, 2026-12-05, Nemotron UltraLong 8B, H100, depth 0.5)

Raw JSON: `bb-vol:/vol/results/budget/{s1_multikey,s2_outerr,e1_multikey,e2_multikey_256k,e3_v4_multivalue_128k,e3_v4_multikey_256k}.json`.
Tables: `python -m experiments.prefill.budget_report <json>`. "Keys/query" = sink + window + routed.

### End-to-end, RULER niah_multikey_1 (12 prompts per length; exact = all gold values in the answer)

| config | keys/query | exact 64K | 128K | 256K | first-token KL vs dense 64K | 128K | 256K | prefill 256K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | all | 11/12 | 12/12 | 11/12 | 0 | 0 | 0 | 41.8 s |
| v3 (W16K, R512, T256) | 16,960 | 11/12 | 12/12 | 11/12 | 0.003 | 0.013 | 0.043 | 17.1 s |
| W4K, R512, T256 | 4,672 | 11/12 | 12/12 | 11/12 | 0.004 | 0.043 | 0.097 | 10.8 s |
| W2K, R1K, T256 | 3,136 | 11/12 | 12/12 | 11/12 | 0.005 | 0.055 | 0.148 | 10.2 s |
| W1K, R512, T256 | 1,600 | 11/12 | 12/12 | 11/12 | 0.013 | 0.246 | 0.913 | 9.3 s |
| W2K, R1K, no tail | 3,136 | 12/12 | 12/12 | 12/12 | 0.047 | 0.226 | 0.308 | 9.8 s |

* Single-target retrieval survives Savant-class sparsity (~3K keys) through 256K: exact match equals dense.
* Output drift does not: at fixed small budgets KL grows ~3-10x per doubling of context.
* Harder task, `niah_multivalue` at 128K (all 4 values): dense 2/12 exact (0.375 of values), v3 1/12 (0.31),
  every ~3K-key config 0/12 (0.25, i.e. one value). Small budgets lose multi-item recall first.
* 64 routing queries beat 256 (KL 0.148 vs 0.419 at 256K): extra probes are less relevant tokens.

### Mechanism (stats at sampled mid-prompt queries, 32K-256K)

* **Locality (P3) fails for this model.** Non-sink attention mass decays with distance as d^-beta with
  beta ~ 0.65-0.76 (< 1). Mass dropped by sink + 2K window: 0.196 / 0.235 / 0.266 / 0.284 at 32K / 64K / 128K /
  256K. It grows, but the increments shrink (0.039, 0.031, 0.018), so it may saturate near ~0.3.
* **The shared router barely helps mid-prompt queries.** At 256K, R=4096 routed keys cut dropped mass from
  0.284 to 0.260; the oracle top-4096 reaches 0.074; per-64-query-block routing reaches 0.158.
* **Needle routing is easy where it matters.** Heads that attend to the needle rank it 1-2 through 256K.
* **No dilution (P5)** on this checkpoint: dense needle mass at the last token is flat (0.068 -> 0.062).

Relative attention-output error ||o~ - o|| / ||o|| (mean over layers, heads, positions):

| tokens | v3 | W2K | W2K + shared 1K | W2K + block 1K | W2K + oracle 1K | W2K + block 1K + 512 summary slots | W2K + oracle 1K + summaries |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | 0.056 | 0.319 | 0.240 | 0.160 | 0.077 | 0.117 | 0.037 |
| 64K | 0.155 | 0.382 | 0.325 | 0.229 | 0.123 | 0.174 | 0.067 |
| 128K | 0.264 | 0.448 | 0.414 | 0.303 | 0.173 | 0.240 | 0.102 |
| 256K | 0.324 | 0.478 | 0.458 | 0.343 | 0.205 | 0.282 | 0.129 |

Per-block routing plus a fixed number of block-mean summary slots (~3.6K entries per query, linear cost) beats v3
(~17K keys) from ~128K on. The oracle columns show ~2x headroom from better routing.

### v4 prototype (`route_mode="chunk"`, 256-query chunks, 64-key blocks, Quest min/max scoring)

Implemented in `bigger_bird/attention/attention.py` (uses the kernel's existing per-chunk route path). End to end it is mixed:
at 128K multivalue KL 0.050 vs 0.097 for the shared router at the same 3,136 keys. At 256K multikey (6 prompts,
same 3,136 keys): with the exact tail, Quest scoring 0.262 (5/6 exact) and mean-key scoring 0.143 (5/6) vs shared
0.167 (6/6); without the tail, chunk 0.199 (6/6) vs shared 0.397 (6/6). Chunk routing helps most where the tail
is absent, i.e. it fixes the haystack queries the shared router misses, but it is not a clear win with the tail.

### Verdict against the decision rule

Not confirmed for scaling the ~3-4K-key budget: exact match holds but KL trends up sharply from 64K to 256K and
multi-value recall drops. v3 stays near dense (KL 0.043 at 256K, exact = dense) and remains the config to scale.

### Revised theory

* Training-free sparse prefill inherits the checkpoint's attention geometry. With beta < 1 the dropped mass of
  a fixed window grows with n (roughly 1 - (W/n)^(1-beta) of the non-sink mass), so no fixed budget keeps the
  per-layer error constant; only W proportional to n does, which gives a constant (not growing) speedup.
* The exact tail is why answers survive: retrieval for the answer is exact at every layer, so sparsity only
  perturbs the haystack representations the tail reads. Errors show up as drift and multi-item recall first.
* Closing the gap at high sparsity needs one of: a branch for the diffuse far mass (summaries: measured gain),
  routing closer to the oracle (2x headroom), or adapting the model to sparsity (what SubQ does with ~1T tokens;
  the cheap version is router-only distillation or a short LoRA run). (Stage A2 below: summaries fail end to end.)

Approximate stage A spend: ~6.5 H100-hours. Decode times in the e2e table are not comparable across configs
(HF DynamicCache growth dominates); use the CUDA-graph decode probe (`eval_niah --graph`) for decode tracking.

## Stage B: v3 from 128K to ~1M with decode timing (B200, 2026-12-05)

`experiments/prefill/scale_1m.py`, tag `b1_scale`, RULER `niah_multikey_1`, depth 0.5, one B200 (178 GiB). Arms on the same
prompts: **dense** (exact prefill in 64K-token forwards straight into the full BF16 cache; checked against
single-pass dense: same 16 greedy tokens, max logit difference 0.125), **v3** (single-pass sparse prefill into the
full cache), **v3_evict** (the paper's memory config: cache cut to ~33K keys per layer after each layer's prefill).
Decode is greedy CUDA-graph replay (`graph_decode.py`), timed over 64 steps after the answer.

Prefill speedups use the fair single-pass dense baseline (`b2_scale_fair`, `b3_sqrt`); decode, exact match and
the full-cache dense decode come from `b1_scale` (dense generates from its chunk-prefilled full cache). KL is the
first-token KL(dense || arm) against single-pass dense. Prompts per length: 6 / 6 / 6 / 3 in b1, 2 per length in
b2 / b3 (the same first two prompts).

| tokens | dense prefill (single pass) | v3 prefill (speedup) | v3 KL | exact dense / v3 (b1) | decode ms/token: dense full cache | v3 + eviction (cache) |
|---|---:|---:|---:|---:|---:|---:|
| 128K | 5.9 s | 7.7 s (0.77x) | 0.007 | 6/6 / 6/6 | 11.7 | 8.1 (33K) |
| 256K | 18.3 s | 15.3 s (1.20x) | 0.088 | 6/6 / 6/6 | 16.3 | 8.1 (33K) |
| 512K | 66.8 s | 29.9 s (2.23x) | 0.054 | 6/6 / 6/6 | 25.1 | 8.1 (33K) |
| ~990K | 226.4 s | 54.3 s (4.17x) | 0.169 (1 prompt) | 3/3 / 3/3 | 41.2 | 8.1 (33K) |

The chunked-dense run (`b1_scale`) reports 664.8 s for dense at ~990K and 11.8x for v3; that ratio is an artefact of
the slow chunked baseline and must not be quoted.

* Decode over the full cache grows linearly with n (it is the same exact kernel for dense and v3: v3 only changes
  prefill). With eviction it is flat at ~8 ms/token from 128K to 1M, because every layer keeps ~33K keys.
* **Prefill baseline correction.** The chunked dense prefill above is *not* a fair speed baseline: after the first
  chunk it runs bottom-right-causal SDPA over the cache, which is much slower than one causal pass. The fair
  baseline is single-pass dense without a cache (the paper's protocol), run in `b2_scale_fair`. On the B200 it is
  very fast (cuDNN / FlashAttention on Blackwell), while our Triton kernel is untuned for Blackwell, so v3's B200
  prefill speedups are much smaller than on the H100 (paper: 10.2x near 1M on H100).

## Stage A2: v5 R&D at SubQ-class sparsity (~3-4K entries per query), 2026-12-05

Goal: keep quality near dense at a per-query budget that matches SubQ at 4M (~3.6K), with linear-time selection.

### A2.1 Block-pyramid summaries (far-field approximation): fails end to end

Design (`bigger_bird/kernels/bigger_bird_flash_v5.py`, new file so the v3 kernel and its hash gates are unchanged): for each
64-query tile the far region [sink, window start) is covered going back from the window edge by at most m + 1
aligned blocks of 64 tokens, then 128, 256, ... (a multipole-style cover: each block's length is ~1/m of its
distance, O(m log n) slots, 502 at 1M and 626 at 4M for m = 62). Each block enters the joint softmax as one key with
logit q . mean(K) * scale + ln|block| and value mean(V), from an fp32 block-sum pyramid; optional exclusion of
routed blocks. Kernel verified against brute force on random data and on real Nemotron q/k/v at 64K (max row error
0.4%, bit-identical to the v3 kernel with summaries off). Speed at 1M: 320 ms/layer (662 with exclusion) vs 995 for
the v3 kernel.

Theory behind it: with logits inside a block deviating by at most Delta from their mean, Hoeffding's lemma gives
|B| e^{mean} <= sum_j e^{s_j} <= |B| e^{mean + Delta^2/2}, so if a block's logit spread depends on its length
relative to its distance (scale smoothness), every level has the same relative error and the far-field error is
independent of n with O(m log n) slots.

Per layer it works: mean relative attention-output error at 256K drops from 0.402 (W2K + chunk-routed 1K) to 0.349
with summaries, and through the kernel on real q/k/v at 64K from 0.28-0.36 to 0.25-0.33 (summaries carry 1-5% of
the mass). **End to end it fails** (12 prompts per cell, same routing with and without summaries):

| niah_multikey_1 | 64K exact / KL | 128K exact / KL | 256K exact / KL (4 prompts) |
|---|---|---|---|
| W2K + chunk 1K (no summaries) | 10/12 / 0.008 | 11/12 / 0.073 | 3/4 / 0.166 |
| + pyramid m=62 (exclusion) | 10/12 / 0.014 | 9/12 / 0.314 | 0/4 / 1.52 |
| + pyramid m=62 (no exclusion) | 11/12 / 0.015 | 8/12 / 0.342 | 0/4 / 1.53 |
| W4K + chunk 2K + pyramid | 11/12 / 0.005 | 10/12 / 0.048 | 3/4 / 0.547 |

Exclusion does not matter on the real model (0.349 vs 0.354 per layer), and multi-value at 128K is unchanged
(0/12 either way). Lesson, which revises the theory: **lower per-layer L2 error is not the right target for
training-free sparsity.** Restricting a query to a subset of real keys (renormalized) produces a convex combination
of real values with the model's own weights, i.e. what the model computes on an edited, shorter context, which is
in distribution for the next layer. A mean-field summary adds synthetic key/value pairs whose error is coherent
across neighbouring tokens (they share the same far blocks) and compounds over 32 layers; the exact tail then reads
a consistently shifted haystack. Summaries probably need training (as in NSA's compression branch); we drop them.

### A2.2 Routing: from blocks to tokens, linear time

Output-error comparison at 256K (all with summaries, 3 prompts, `s4_outerr_v5r`): chunk-256 router 0.347,
per-64-query-tile mean 0.325, tile "mass" scan 0.324, **linear pyramid tree** 0.327, **block-level oracle 0.317**,
token-level oracle 0.133. Choosing whole 64-token blocks caps quality: even the best possible block choice barely
helps, because the far tokens that matter are scattered one per block. The linear tree router matches the full
scan, so selection can be linear.

v5t router (`bigger_bird/attention/routing_v5.py`, `route_mode="tile2"`): per 64-query tile and KV head, (1) best-first descent
of the block pyramid scoring ranges by the tile's estimated attention mass sum_i exp(q_i . mean(K) * scale + ln|r| -
M_i), keep 2x beam, split, until base blocks; take 4R/64 candidate blocks; (2) keep the R candidate tokens with the
largest estimated mass sum_i exp(q_i . k_j * scale - M_i). Cost per tile O((m + beam) log n * d + 4R d): O(n log n)
overall for fixed budgets, no n x n score matrix (unlike DeepSeek's DSA indexer). Exact keys only, so it stays
in distribution.

Output error (no summaries, 3 prompts, `s5_outerr_v5t`):

| tokens | v3 (17K) | W2K + shared 1K | W2K + chunk 1K | W2K + tree blocks 1K | **W2K + v5t 1K** | tile token oracle 1K | per-query oracle 1K | W2K + v5t 2K | W4K + v5t 2K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K | 0.160 | 0.334 | 0.294 | 0.275 | 0.215 | 0.196 | 0.127 | 0.158 | 0.136 |
| 128K | 0.267 | 0.415 | 0.360 | 0.339 | 0.281 | 0.257 | 0.173 | 0.223 | 0.204 |
| 256K | 0.324 | 0.457 | 0.399 | 0.376 | 0.320 | 0.295 | 0.205 | 0.264 | 0.247 |

The linear router gets within ~10% of the per-tile token oracle and, at 3.1K keys, matches v3's per-layer error at
17K keys; 4-6K keys beat v3 at every length.

End to end (`e5_*`, H100, 12 prompts; first-token KL, exact):

| config (keys/query) | multikey 64K | multikey 128K | multivalue 128K |
|---|---|---|---|
| dense | 11/12 | 11/11 | 2/12 |
| v3 (17K) | 0.0030, 11/12 | 0.0135, 11/11 | 0.0097, 1/12 |
| W2K + chunk 1K (3.1K) | 0.0082, 10/12 | 0.0765, 10/11 | 0.1333, 0/12 |
| W2K + v5t 1K (3.1K) | 0.0059, 11/12 | 0.0993, 10/11 | 0.0353, 0/12 |
| W2K + v5t 2K (4.2K) | 0.0032, 10/12 | 0.0934, 11/11 | 0.0217, 0/12 |
| W4K + v5t 2K (6.2K) | 0.0024, 11/12 | 0.0634, 11/11 | 0.0154, 0/12 |
| W1K + v5t 1K (2.1K) | 0.0106, 11/12 | 0.1600, 10/11 | 0.0604, 0/12 |

Multikey at 256K (`e5c_v5t_mk_256k`, H100, 8 prompts; mean KL, exact): v3 0.051, 8/8; W4K + v5t 2K 0.094, 8/8;
W2K + v5t 2K 0.126, 8/8; W2K + chunk 1K 0.127, 7/8; W2K + v5t 1K 0.158, 8/8 (0.129 without the exact tail);
W1K + v5t 1K 0.301, 8/8. At 256K the token router no longer beats chunk routing on KL at the same budget.

On the B200 (`b2_scale_fair`, 2 prompts): W2K + v5t 2K drifts as n grows (KL 0.034 / 0.114 / 0.731 at 128K / 256K /
512K; answers still exact), while v3 stays at 0.007 / 0.088 / 0.054.

So the token router fixes multi-value drift (4x lower KL than chunk routing at the same keys) and ties v3 at 64K,
but from 128K on no small budget holds: KL still grows several-fold per doubling, multi-value recall stays at 0/12,
and per-layer output error (where v5t matches v3) again fails to predict end-to-end drift. The router is also slow
in its current PyTorch form (30 s routing at 128K); a fused Triton router would be needed before any speed claim.

### A2.3 Length-dependent budget (the original "dynamic hyperparameters" question)

`window_pow` / `budget_ref` in `RDAttention`: W(n) = 16K (n / 128K)^0.5 and R(n) = 512 (n / 128K)^0.5 (equal to v3 at
128K; 23K / 33K / 45K / 93K window at 256K / 512K / 1M / 4M), with eviction (`b3_sqrt`, B200, same prompts as b2):

| tokens | keys/query | prefill (vs single-pass dense) | KL (v3 fixed: see stage B) | decode ms/token (cache) |
|---|---:|---:|---:|---:|
| 128K | 17.0K | 10.0 s (0.65x) | 0.007 (v3 0.007) | 8.2 (33K) |
| 256K | 24.1K | 20.1 s (0.95x) | 0.015 (v3 0.088) | 8.4 (40K) |
| 512K | 33.9K | 49.0 s (1.42x) | 0.014 (v3 0.054) | 8.8 (49K) |
| ~990K | 46.8K | 112.6 s (2.09x) | 0.067 (v3 0.169) | 9.2 (62K) |

A sqrt(n) budget cuts drift 2.5-6x against fixed v3 beyond 128K (all answers exact) while the attention reduction
still grows (n / 2 / keys = 10.7x at 1M, 21.9x at 4M), and decode stays ~9 ms/token. KL still rises at 1M, so the
exponent that keeps it flat is above 0.5 for this model. Cost model: O(n^1.5) prefill attention, O(sqrt n) decode
cache with eviction.

## Overall verdict after stage B (2026-12-05)

* **What holds:** v3 keeps every answer through ~1M (exact = dense, 21 prompts on the B200), with constant ~8 ms/token
  decode and a 33K-token cache (dense: 41 ms/token over a 990K cache), and a 4.2x prefill speedup over single-pass
  dense on the B200 at 1M (10.2x on the H100 in the paper). A sqrt(n) budget schedule holds drift much better.
* **What does not:** training-free sparsity at SubQ's budget (~3-4K keys per query) drifts more as context grows,
  with every router we tried (shared, chunk, tree blocks, token v5t) and with summaries (which make it worse).
* **Theory, revised:** (1) for this checkpoint attention decays as d^-0.7, so any fixed budget drops a growing mass;
  keeping it constant needs W proportional to n. (2) Restriction-type approximations (exact real keys, renormalized)
  stay in distribution; synthetic summaries do not, even with lower L2 error. (3) Selection can be O(n log n) (tree
  router) at no loss against a full scan. (4) Matching SubQ's sparsity therefore needs the model itself to adapt
  to sparse attention (SubQ trains on ~1T tokens); training-free Bigger Bird competes on budget-for-quality with a
  growing budget, plus decode memory and speed.
* **Next:** (a) Blackwell-tuned sparse kernel (the B200 prefill speedup is kernel-limited: dense uses cuDNN /
  FlashAttention while our Triton kernel is H100-tuned); (b) a short adaptation run (router distillation or LoRA on
  long documents with the v5t router at a 4K budget) to test whether a little training flattens the drift;
  (c) 4M needs a checkpoint that supports it (Nemotron UltraLong is trained to 1M) and a layer-by-layer prefill
  with activation offload (single-pass prefill activations at 4M exceed one B200).

Stage A2 + B spend: ~11 H100-hours and ~5 B200-hours on Modal.

## Stage C: Blackwell kernel and 4M tokens on one GPU (B200, 2026-12-05)

Goal: the 4M-token headline (SubQ's context length) on one GPU, training-free, with prefill and decode measured
against dense on the same GPU. Checkpoint: `nvidia/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct` (revision
02ae0431, same architecture as the 1M model, max position 4,292,608; `BB_MODEL=nemotron4m`).

### C.1 Kernel: v6 (`bigger_bird/kernels/bigger_bird_flash_v6.py`)

The stage-B prefill speedup was kernel-limited: on the B200 the original kernel ran the v3 layer at 1M in 1.006 s
(287 TFLOP/s), no faster than on the H100, while dense SDPA ran at 1,227 TFLOP/s. A 96-config launch sweep
(`kernel_sweep.py`, block sizes x warps x stages x Q/K/V layout) found nothing faster than the default, so the cost
was in the kernel body: every window tile evaluated the per-row causal and window masks, although for a 64-query
tile only ~3 of the ~257 window tiles touch a boundary. v6 splits the window into a masked lower ramp, an unmasked
interior (no mask, no bounds checks, optionally TMA tensor-descriptor loads) and a masked diagonal; sink and routed
keys are unchanged. Same keys and softmax, so outputs match the original to BF16 rounding (max row error 0.37% over
v3, exact-tail, window-longer-than-prompt, non-multiple window and per-tile-route cases; `kernel_v6_check.py`).

One v3 layer at 1M on the B200 (sink 64 + window 16,384 + 512 routed; 32 query / 8 KV heads):

| kernel | config (BM, BN, warps, stages) | seconds | TFLOP/s | vs original |
|---|---|---:|---:|---:|
| original | 64, 64, 4, 2 | 1.006 | 287 | 1.00x |
| v6 | 64, 64, 4, 2 | 0.526 | 550 | 1.91x |
| v6 | 128, 64, 4, 2 | 0.406 | 713 | 2.48x |
| **v6 + TMA** | **128, 64, 4, 2** | **0.391** | **740** | **2.57x** |
| dense SDPA (causal) | - | 7.338 | 1,227 | - |

Sparse vs dense attention per layer at 1M: 18.8x (was 7.3x). Warp-specialized variants fail to compile on this
Triton build.

### C.2 Lean layer-by-layer prefill (`bigger_bird/attention/lean_prefill.py`)

The HF-path prefill needs ~50 KB of activations per token (65.6 GB peak at 1M), so 4M (~210 GB) does not fit on a
B200. The lean path keeps one BF16 residual stream and one layer's Q/K/V and attention output (~29 KB per token),
runs norm/projections/RoPE, o_proj and the MLP in 64K-token slices, and evicts each layer's K/V right after its
attention. The same loop with causal SDPA is a single-pass dense prefill without a KV cache, which makes a measured
dense baseline possible at 4M.

Check against the HF path at 262K tokens (`c0_lean_check`): dense, v3 + eviction and sqrt(n) + eviction logits are
bit-identical (max |diff| 0.0) and every layer keeps the same keys. 1M peaks: dense 44.2 GB (HF path ~150 GB),
sqrt(n) + eviction 52.6 GB (HF path, fixed v3: 65.6 GB).

Bug found and fixed on the way: `set_arm` only set the keys an arm lists, so `window_pow` leaked from the sqrt(n) arm
into a later `v3_evict` (c0's "v3_evict" row ran the sqrt(n) window with 512 routed keys). It now starts every arm
from the `RDAttention` constructor defaults. Stage B is unaffected (b1 / b2 never ran a sqrt(n) arm; their
v3_evict caches are 32,911 keys as expected; b3 ran only dense and sqrt(n)).

### C.3 Results: 1M / 2M / 4M

All runs: B200, UltraLong-4M checkpoint, lean prefill, v6 + TMA kernel (128, 64, 4, 2), KV eviction (pool 8, keep
16K), RULER-style prompts at needle depth 0.5. Dense = single-pass causal SDPA (cuDNN) without a KV cache through the
same lean loop. Dense cannot decode at 2M+ on one GPU (its KV cache does not fit), so its answer is read by teacher
forcing (`--dense-forced`): one dense pass over prompt + answer prefix + gold value + ".", where the prefix is the
sparse arm's answer text before its first digit (" " if empty). "Dense answer" counts prompts where dense's argmax is
the gold token at every value position (`value_correct`); where the whole forced text also matches, greedy dense
provably produces it. Speedup = dense prefill / arm prefill on the same prompts. KL = first-token KL(dense || arm),
over the prompts with a dense pass. Tags: c5_short, c1_1m_2m, c3_4m_a/b, c4_4m_s2/s5, f3_mk_dense_2..7, g1_4m_8..15,
g2_1m, g3_2m_a/b (multikey); f1_single_a/b, f2_single_dense_a/b, f4_single_dense_a_sp (single needle).

**niah_multikey_1** (4 needles with distinct keys in an essay haystack, ask for one):

| length | prompts | dense prefill | dense answer | arm | exact | prefill (speedup) | KL | decode ms/tok (cache) | peak GB |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 128K | 2 | 6 s | 2/2 | fixed v3 | 2/2 | 4 s (1.4x) | 0.016 | 7.7 (32,906) | 25 |
| | | | | sqrt(n) | 2/2 | 6 s (1.1x) | 0.015 | 7.7 (32,938) | 25 |
| 256K | 2 | 18 s | 2/2 | fixed v3 | 2/2 | 8 s (2.3x) | 0.042 | 7.7 (32,906) | 28 |
| | | | | sqrt(n) | 2/2 | 11 s (1.7x) | 0.019 | 7.9 (39,690) | 29 |
| 512K | 2 | 66 s | 2/2 | fixed v3 | 2/2 | 16 s (4.2x) | 0.045 | 7.7 (32,902) | 35 |
| | | | | sqrt(n) | 2/2 | 23 s (2.9x) | 0.033 | 8.3 (49,286) | 37 |
| 1M | 8 | 229 s | 8/8 | fixed v3 | 7/8 | 31 s (7.5x) | 0.168 | 7.7 (32,904) | 49 |
| | | | | sqrt(n) | 8/8 | 50 s (4.6x) | 0.075 | 8.7 (61,578) | 53 |
| 2M | 8 | 932 s | 7/8 | fixed v3 | 8/8 | 60 s (15.4x) | 0.226 | 7.6 (32,909) | 79 |
| | | | | sqrt(n) | 8/8 | 125 s (7.4x) | 0.201 | 9.4 (80,856) | 86 |
| 4M | 16 | 3,630 s | **3/16** | fixed v3 | **9/16** | 123 s (29.6x) | 0.699 | 7.9 (32,909) | 139 |
| | | | | sqrt(n) | **8/16** | 326 s (11.1x) | 0.427 | 10.5 (107,494) | 148 |

(Token counts: 128K = 130,886 mean, 1M = 989,581, 2M = 2,019,503, 4M = 4,038,617. `python -m experiments.prefill.stage_c_report
<results> <tags>` regenerates this table; runs are merged per prompt.)

**niah_single_2** (one needle, essay haystack) at 4M (4,038,931 tokens): fixed v3 **4/4** (124 s prefill, 7.8 ms/token,
33K cache), sqrt(n) **4/4** (322 s, 10.4 ms/token, 107K cache). Dense (teacher-forced, idx 0-1): **2/2**, gold value
log p -0.05 on both (idx0 with the answer prefix " ", which dense opens with; the first pass forced the sparse arm's
empty prefix and read dense's leading space as a mismatch, `f4_single_dense_a_sp`). One needle at 4M is easy for every
method; the differences appear when several needles compete.

Decode: dense full-cache decode at 1M is 41 ms/token (stage B, same architecture); at 2M and 4M the dense KV cache
(262 GB, 537 GB) does not fit on one B200, so dense cannot decode there at all on one GPU. The evicted caches are
33K keys (fixed v3) or ~107K keys (sqrt(n)) at 4M: 4.3 GB and 14 GB.

### C.4 Why 4M multikey is hard, and dense fails it

Every 4M miss (both arms) answers with the value of *another* needle (e.g. idx0: asked golden-umbra = 8041937,
answered amber-lantern's 3067362). Diagnosis on the failing prompts (`d1_4m_idx0`, `d2_4m_idx5`, `--sparse-forced`:
the arm's own prefill with the gold answer teacher-forced, so the answer positions attend over every key with no
eviction):

* idx0: the sparse prefill itself prefers the distractor (fixed v3: log p 306... = -2.45 vs gold 804... = -4.57;
  sqrt(n): -1.12 vs -4.49). Eviction variants (keep 64K, pool 16, max-of-queries scoring) all still answer 3067362.
* idx5: without eviction the gold value narrowly wins (-1.04 vs -1.16), with eviction decode picks the distractor;
  again no eviction variant fixes it.
* Routing only the question region (`vertical_scope` 4096, so needle tokens never see the question's routed keys)
  does not fix it either (idx0 answers a third distractor, 2494667; stopped after 4 rows).

So at 4M the model sits near a tie between needles, and small perturbations flip it. Dense is not better: on these
two prompts dense's answer is wrong on both (idx0: "The answer magic golden-umbra is: 2491937", gold log p -5.98;
idx1: 1000892 where gold 6790892 has log p -8.79), while Bigger Bird answers idx1 correctly with both arms. C.5
extends this to 16 prompts.

The dense baseline was verified before this was believed (`sdpa_check.py`): with a planted strongly-matching key at
0.85 n, causal SDPA (default = cuDNN, and flash) matches the int64-addressed Triton kernel in exact mode on the last
256 query rows at 1M, 2M, 2.2M and 4.04M (mean |diff| 2e-5 at 4.04M, planted key at 3.43M). So the 4M dense numbers
are the model's own behaviour, not an overflow.

**Theory (attention dilution).** For a query whose relevant key has logit s and whose n - 1 other keys have logits
with E[exp] = mu (roughly length-independent for a fixed haystack type), the dense weight on the relevant key is
e^s / (e^s + (n - 1) mu), which falls like 1/n once (n - 1) mu >> e^s: at 4M every retrieval head's signal competes
with ~4x more background mass than at 1M. Bigger Bird's softmax runs over sink + window + routed keys only, a set
of size B(n) << n, so the background mass is (B - 1) mu and the routed relevant key keeps weight
e^s / (e^s + (B - 1) mu): bounded below independently of n as long as the key is routed. This is the same
restriction (renormalized real keys) that A2.1 found stays in distribution; past the length where dense dilution
dominates, it can be *more* faithful to the trained behaviour than full attention. It predicts (i) dense accuracy
falls at the longest lengths even for a model trained there, and (ii) the sparse arms' errors there are routing /
binding errors (wrong needle), not dilution, which is what C.4 shows.

**Refinement (C.5 data).** Background mass scales every needle's weight by the same factor, so dilution alone cannot
change *which* needle wins; it shrinks the content signal until something else decides. C.5 shows what decides for
dense at 4M: a positional prior toward the start of the context. Dense's log-prob of the gold value falls from a
median of -0.04 (1M) and -0.20 (2M) to -4.6 (4M), and 11 of its 13 wrong 4M answers are the value of the needle at
depth 0, which sits at tokens 30-44, right after the chat header and next to the attention sink. Bigger Bird attends
to that same needle exactly in every layer (it lies inside the 64-token sink), yet the fixed budget never answers with
it and sqrt(n) does in 4 of 8 misses: with the softmax restricted to B(n) keys, the content match to the gold needle
more often outweighs the positional prior. Whether the prior comes from sink proximity or from RoPE at near-maximal
distance (depth 0 is ~4.04M positions back, close to the 4.29M the checkpoint was trained to) is untested; moving the
first needle away from the start would separate the two.

### C.5 Accuracy vs context length: dense and Bigger Bird on the same prompts

Dense teacher-forced on every multikey prompt at 1M and 2M (8 each) and 4M (16), with both eviction arms on the same
prompts (tags f3_mk_dense_2..7, g1_4m_8..15, g2_1m, g3_2m_a/b; `python -m experiments.prefill.stage_c_errors <results> <work>`
regenerates the tests and the attribution below; `stage_c_accuracy.py` draws the figure).

| length | prompts | dense | fixed v3 | sqrt(n) | either arm | dense gold-value log p (median) |
|---|---:|---:|---:|---:|---:|---:|
| 1M | 8 | 8/8 | 7/8 | 8/8 | 8/8 | -0.04 |
| 2M | 8 | 7/8 | 8/8 | 8/8 | 8/8 | -0.20 |
| 4M | 16 | **3/16** | **9/16** | **8/16** | 12/16 | -4.57 |

Paired at 4M: fixed v3 is right where dense is wrong on 7 prompts and the reverse on 1 (exact McNemar, two-sided
p = 0.070); sqrt(n): 5 and 0 (p = 0.062). Suggestive, not significant at 0.05 with 16 prompts. The comparison with
fixed v3 scores like with like: dense is teacher-forced with v3's own answer prefix, so "v3 exact" and "dense value
correct" both ask whether the value after that same prefix is the gold one (sqrt(n)'s prefix can differ in wording).

Which needle each wrong answer names (prompts regenerated locally; needles at depth 0, 1/3, 1/2 = queried, 2/3; a
dense answer is attributed by its first value token):

| method (wrong answers) | depth 0 | depth 1/3 | depth 2/3 | no needle |
|---|---:|---:|---:|---:|
| dense, 4M (13) | 11 | 0 | 2 | 0 |
| fixed v3, 4M (7) | 0 | 0 | 7 | 0 |
| sqrt(n), 4M (8) | 4 | 2 | 2 | 0 |

(Shorter lengths: dense's one 2M miss names the 2/3 needle; fixed v3's one 1M miss the 1/3 needle.) No method invents a
number: every error is a binding error. They differ in direction. Dense at 4M falls back to the first needle in the
document (primacy; see the refinement in C.4). Fixed v3 always picks the competitor nearest the question (depth 2/3,
~1.35M tokens back and outside its 16K window, so it is reached by routing): with a small routed set the closer of two
routed needles wins (recency). sqrt(n), with ~6x the keys, errs in no single direction.

Takeaways: (1) dense attention on this 4M-trained checkpoint is reliable through 2M (15/16) and collapses at 4M
(3/16); (2) training-free Bigger Bird degrades far less at 4M (9/16 and 8/16; 12/16 answered by at least one arm)
while running prefill 11-30x faster and decoding from a 4.3-14 GB cache that fits where dense's 529 GB cannot; (3) all
errors at 4M are wrong-needle errors, with method-specific directions, which points at binding (which needle the
query attaches to) rather than recall as the thing to improve.

## Verdict after stage C (2026-12-05)

* **What holds, measured on one B200, training-free:** 4M-token prompts with prefill 29.6x (fixed v3, 2.0 min) and
  11.1x (sqrt(n), 5.4 min) faster than single-pass dense (60.5 min), decode at 7.9 / 10.5 ms per token from a 33K /
  107K-token cache (4.3 / 14 GB; dense would need 529 GB, which does not fit on one GPU at 2M or beyond). Single
  needle at 4M: 4/4 for both arms and 2/2 for dense. Multi-needle: on par with dense through 2M (fixed 15/16,
  sqrt(n) 16/16, dense 15/16 over 1M and 2M) and ahead of it at 4M (9/16 and 8/16 vs 3/16, p ~ 0.06-0.07).
* **What does not:** 4M multi-needle is far from solved by any method (best single arm 9/16). The 4M advantage over
  dense comes from dense failing (primacy), not from Bigger Bird being perfect. Samples are small (16 prompts at 4M,
  one task, one needle depth, one checkpoint).
* **Fixed vs sqrt(n): fixed is the final model** (C.6). Over 92 paired prompts on three tasks at 1M-4M, fixed
  scores 55 exact vs 51 for sqrt(n) (paired 9:5, p = 0.42), is 2.6x faster at 4M, and keeps a constant 33K cache and
  7.9 ms/token decode. Growing the budget does not recover details a fixed budget misses on these tasks: on 4-hop
  variable tracking fixed is best (15/17 vs 12/17), and growing only the routed keys is worse than fixed (8:0, p = 0.008).
* **Theory:** dilution (dense weight on the relevant key falls like 1/n, restricted softmax keeps it bounded) explains
  why the gold signal survives in Bigger Bird and collapses in dense; the direction of the errors (dense: primacy;
  fixed: recency) is set by positional priors once the content signal is weak.

**Next:** (a) separate sink proximity from RoPE distance as the source of dense's primacy (put filler before the first
needle) and test other needle depths and tasks (multi-value, multi-query) at 4M; (b) more 4M prompts to settle the
dense comparison (16 more would make a 7:1 split significant); (c) binding fixes for the sparse arms (C.6: a larger routed set
adds look-alike distractors and hurts, so the fix must rank routed keys better, not route more); (d) a short adaptation run (router
distillation or LoRA at a 4K budget) for SubQ-class sparsity; (e) a GQA-packed Blackwell kernel (the v6 kernel reads
each KV head 4x).

Stage C spend: ~40 B200-hours on Modal (kernel work, 1M-4M runs, dense baselines; ~24 of them for the dense answer
checks), about $250 at list price; stages A2 + B were ~11 H100-hours and ~5 B200-hours.

### C.6 Final-model study: does the budget need to grow with context? (window x routed keys)

Question: a fixed budget sees a shrinking share of a growing context (17K of 4M keys), so does it miss details that a
growing budget keeps? Factorial over the two parts of the sqrt(n) budget, every arm on the same prompts:
fixed (16K window, 512 routed), routes-sqrt (16K window, 512 x sqrt(n / 128K) routed, 2,880 at 4M; same 33K cache),
window-sqrt (window 16K x sqrt(n / 128K), 96K at 4M; 512 routed), sqrt(n) (both). Tasks: multikey (4 needles, ask for
one), multi-query (4 keys asked at once, all 4 values needed), 4-hop variable tracking (VAR_B = VAR_A ... the
question names only VAR_E, so the needed statements are never mentioned by it), multi-value (4 values for one key).
`python -m experiments.prefill.budget_factorial <results>`; tags h1_mk_*, h2_*. Exact count (mean partial credit):

| task | length | prompts | fixed | routes-sqrt | window-sqrt | sqrt(n) |
|---|---|---:|---:|---:|---:|---:|
| multikey | 1M | 8 | 7/8 | 6/8 | 8/8 | 8/8 |
| | 2M | 8 | 8/8 | 5/8 | 8/8 | 8/8 |
| | 4M | 16 | **9/16** | 7/16 | 5/16 | 8/16 |
| multi-query | 1M | 8 | 7/8 (0.97) | 7/8 (0.97) | 7/8 (0.97) | 5/8 (0.91) |
| | 2M | 6 | 5/6 | 5/6 | 5/6 | 5/6 |
| | 4M | 5 | 4/5 (0.95) | 4/5 (0.95) | 5/5 | 5/5 |
| variable tracking | 1M | 8 | 8/8 | 8/8 | 7/8 | 8/8 |
| | 2M | 2 | 2/2 | 2/2 | 1/2 | 1/2 |
| | 4M | 7 | **5/7** | 3/7 | 2/7 | 3/7 |
| **all three** | | 92 | **55** | 47 | 48 | 51 |

Multi-value is uninformative: every arm answers with a single value at every length (partial 0.25-0.44, exact 0), a
property of the model and prompt, not the budget. Paired over the 92 prompts, fixed vs routes-sqrt 8:0 (p = 0.008),
vs window-sqrt 11:4 (p = 0.12), vs sqrt(n) 9:5 (p = 0.42). Cost at 4M: fixed 123 s prefill, 7.9 ms/token, 33K cache;
routes-sqrt 140 s, 7.9 ms, 33K; window-sqrt 301 s, 10.4 ms, 107K; sqrt(n) 326 s, 10.5 ms, 107K.

Reading: (1) more routed keys alone hurts: routing pulls in more look-alike needles and the model binds to the wrong
one (C.5's binding errors); (2) a wider window alone helps through 2M and hurts at 4M; (3) together (sqrt(n)) they
roughly cancel to fixed's accuracy at 2.6x the prefill time and 3.3x the cache. On these tasks the "missing details"
risk does not materialize: what the answer needs is reached by routing, and extra budget adds distractors as well as
signal. Verdict: **fixed budget** (sink 64 + window 16K + 512 routed + exact tail 256, KV eviction to 33K) is the final
model. Limits: these synthetic tasks need a bounded amount of evidence; tasks whose needed evidence grows with the
context (summaries, counting over the whole document; this builder's cwe / fwe are fixed 210-word bags, so they do
not test it, and its niah_multikey_2 is ambiguous: 240 keys reused ~22 times each) are untested, and are where a
growing budget could still win. Some multi-query and variable-tracking prompts are missing because the Modal
workspace was disabled mid-run (2M variable tracking has 2 prompts).

Stage C.6 spend: ~16 B200-hours (~$100); stage C total ~56 B200-hours (~$350 at list price).


### C.7 BABILong (multi-fact reasoning in book text): at the floor beyond 128K, dense included

`bigger_bird/eval/babilong.py` builds BABILong-style prompts at any length: bAbI qa1-qa5 facts (RMT-team/babilong 0k,
pinned) inserted in order at random sentence slots of PG19 test books (pinned), question at the end; scored by the
first answer-vocabulary word in the reply. Run on the second Modal workspace (tags bl_qa*_short / 2m / 4m_*); 12 of 20 jobs
were cancelled mid-run (over the workspace's 10-GPU concurrency), so counts are partial. Exact answers:

| task | 128K: dense / fixed / sqrt(n) | 1M | 2M (fixed / sqrt(n)) | 4M (fixed / sqrt(n)) |
|---|---|---|---|---|
| qa1 latest location | 3/4 / 3/8 / 3/8 | 1/3 / 0/3 / 0/3 | 1/8 / 1/8 | 1/8 / 1/8 |
| qa2 two facts | 2/4 / 1/8 / 1/8 | 0/4 / 0/4 / 0/4 | 0/8 / 0/8 | 0/8 / 0/8 |
| qa3 three facts | 1/4 / 0/8 / 0/8 | 0/1 / 0/1 / 0/1 | 0/7 / 0/7 | 0/4 / 0/4 |
| qa4 room relations | 2/4 / 4/8 / 4/8 | 0/1 / 0/1 / 1/1 | 0/5 / 0/5 | 0/6 / 0/6 |
| qa5 who gave what | - | - | 6/8 / 7/8 | 0/1 / 0/1 |

On the same prompts, dense 8/16 vs 4/16 for both sparse settings at 128K (identical there by construction) and 1/9 vs
0/9 and 1/9 at 1M. Wrong answers name places from the novel ("orchard", "Perth", "the temple") rather than a bAbI room,
so the scorer is not the cause. Readings: (1) beyond 128K this 8B checkpoint fails BABILong with dense attention too,
so the benchmark cannot separate fixed from sqrt(n) there (paired over 1M-4M: fixed-only 1, sqrt(n)-only 3); (2) at
128K the 17K-key budget loses to dense on multi-fact reasoning in natural text (8 vs 4 of 16): facts that look like
ordinary narrative sentences are not routed as reliably as distinctive needles. This is a limitation of the budget
itself, not of how it scales. Stopped here rather than finishing the cancelled jobs, since the remaining cells are at
the floor. (D.1 reruns 128K with 80 prompts: the gap is smaller than these 16 prompts suggested, 34 vs 28 of 80, p = 0.15.)

## Stage D: per-tile routing for multi-fact reasoning (B200, 2026-12-06)

Question: can routing close the multi-fact gap C.7 found at 128K, and does it carry to 4M? Diagnosis first: in every
BABILong reply the answer word is the first generated token, which comes from the prefill logits of the last prompt
position. That position is in the exact tail (it attends to every key exactly), so KV eviction cannot cause the gap;
it comes from the sparse prefill of the haystack, i.e. how the fact sentences' keys and values are built. The fixed
model routes 512 keys chosen by the question and shares them with every query, so a fact deep in the book reaches
other far facts only if the question happened to route them.

Change (`RDAttention(route_extra="tile2", route_extra_k=512)`, arm `v3tile_evict`): every 64-query tile also gets 512
far tokens of its own, chosen by the v5t token router (A2.2: tree search over a key-block pyramid, then the tokens with
the most estimated attention mass summed over the tile's queries), on top of the 512 shared question routes
(deduplicated: a key routed twice would count twice in the softmax). Eviction still uses the shared routes, so the
decode cache and speed are unchanged. CPU check against brute-force attention over the same key set: max error 9e-7.
Controls at the same +512 keys per query: 1,024 shared routes (`v3v1k_evict`), and a 256-token sink that covers the
task instruction (`v3s256_evict`).

### D.1 BABILong qa1-qa5 at 128K (80 prompts, every arm on the same prompts)

`python -m experiments.prefill.stage_d_report <results> d1_`; tags d1_qa*_{0,8}. Exact answers per task (16 prompts each):

| arm | qa1 | qa2 | qa3 | qa4 | qa5 | all | agrees with dense (1st token) | mean / median KL vs dense | prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 5 | 4 | 3 | 6 | 16 | **34/80** | - | - | 11.7 s |
| fixed | 5 | 1 | 1 | 5 | 16 | 28/80 | 40/80 | 0.706 / 0.386 | 4.9 s |
| **fixed + tile routes** | 4 | 2 | 1 | 8 | 16 | **31/80** | **44/80** | **0.553 / 0.252** | 17.8 s |
| fixed, 1K shared routes | 5 | 1 | 3 | 5 | 16 | 30/80 | 42/80 | 0.591 / 0.364 | 4.9 s |
| fixed, sink 256 | 5 | 1 | 2 | 5 | 16 | 29/80 | 41/80 | 0.693 / 0.358 | 4.8 s |

Paired: dense vs fixed 9:3 prompts (p = 0.15); dense vs tile routes 7:4 (p = 0.55). Per prompt, tile routes are closer
to dense (lower first-token KL) than fixed on 55 of 80 (sign test p = 0.001) and than the budget-matched 1K-shared
control on 50 of 80 (p = 0.03); they have the lowest KL on four of five tasks. The 256-token sink does nothing (41:39).

Reading: (1) with 80 prompts the reasoning gap at 128K is small and not significant (34 vs 28; C.7's 8 vs 4 of 16
overstated it), and dense itself is near chance on qa1-qa3 (5, 4, 3 of 16; chance is ~1/6), so BABILong at this
length separates arms mostly through KL, not accuracy; (2) per-tile routing is a real fidelity gain beyond simply
adding keys (35% lower median KL, significant against the same-budget control) and recovers half the exact-answer gap,
but the accuracy gain (+3) is not significant; (3) the PyTorch router costs 13 s per 128K prompt (3.6x the fixed
prefill), launch-bound (128 tiles per step); D.2 batches 512 tiles per step and drops a padded copy of Q (34 GB at 4M).

### D.2 At 4M: per-tile routes hurt (stopped early)

Stage C prompts (`python -m experiments.prefill.stage_d_4m <results>`; tags d2_vt_4m_*, d2_mk_4m_*, paired with the stage C files):
4-hop variable tracking (~4.01M tokens) with fixed rerun in the same job, and multikey (~4.04M) against the stored
stage C fixed / sqrt(n) / dense answers on the identical seeded prompts. The rerun fixed arm reproduces stage C's
answers exactly on the two prompts both ran. Results when stopped (10 of 32 planned prompts):

| task | prompts | dense | fixed | fixed + tile routes | tile vs fixed |
|---|---:|---:|---:|---:|---|
| variable tracking | 6 | - | 4/6 | 1/6 | +0 / -3 |
| multikey | 4 | 1/3 | 3/4 | 2/4 | +0 / -1 |
| prefill (mean) | | 3,668 s | 120 s | 519 s | 4.3x slower |

Every prompt where the two differ goes against tile routes (0:4, p = 0.13). Peak memory 150 GB vs 138 GB; decode is
unchanged (7.8-8.0 ms/token from the same 33K cache). Stopped early: even neutral results on the remaining prompts would
not justify a 4.3x slower 4M prefill with no accuracy gain, so the sqrt(n) + tile-routes arm was not run either.

Reading: per-tile routing does what it was built to do: each haystack tile reaches the far keys it attends to,
so the model behaves more like dense (D.1: lower KL). But at 4M dense itself fails (C.3: multikey 3/16), and the far
keys a tile pulls in are mostly look-alikes (other VAR statements, other needles), the same distractor effect C.6 found
for more shared routes. Matching dense is the right target only at lengths where dense works; beyond that, the fixed
budget's restriction is what keeps the answer (C.4).

### Verdict after stage D

* Per-tile routing is not adopted: a small, non-significant gain at 128K (31 vs 28 of 80; significantly closer to
  dense), a loss at 4M (0:4), and 3.6-4.3x slower prefill with the PyTorch router. It stays in the code as an opt-in
  (`route_extra="tile2"`, default off).
* The multi-fact reasoning gap at 128K is smaller than C.7 suggested: 34 vs 28 of 80 (p = 0.15), with dense itself near
  chance on qa1-qa3, so BABILong cannot measure it well with this checkpoint.
* **Fixed stays the final model.** With tile routes failing at 4M, the dynamic (sqrt(n)) + tile combination was not
  tested.

Stage D spend: ~2.5 B200-hours (D.1) + ~4.7 B200-hours (D.2, stopped early), about $50 on the second Modal workspace.

## Stage E: training-free looping with Bigger Bird (B200, 2026-12-08)

Question: does re-running a block of middle layers (a "looped" transformer) add the reasoning depth the multi-fact
misses need, without training, and does it combine with Bigger Bird ("content-aware looped sparse"): every pass
re-routes from its own refined queries, so a second pass can reach keys the first pass's queries did not ask for?

Related work: LT2 (Deng et al., arXiv 2605.20670) trains looped models with linear / sparse (DSA) attention from scratch
at 0.6B-1.3B on 100B tokens, so a trained looped sparse transformer exists. Training-Free Looped Transformers (Chen et
al., arXiv 2605.23872) loops the middle 4 layers of released checkpoints K = 2-3 times with damped Euler steps and
reports +1 to +2.6 points on knowledge benchmarks (27 of 45 model-benchmark cells up, 6 down); plain repetition
collapses. Neither tests long context or combines a training-free loop with training-free sparse attention.

Method (`bigger_bird/attention/lean_prefill.py` `loop`, `experiments/prefill/looped_decode.py`; Chen et al.'s block mode): layers 14-17 of 32
(block centre at 0.48 depth) form B; x <- x + (B(x) - x) / K, K times, from the block input (their K-stage Runge-Kutta
with a_ij = b_i = 1/K; beta = 0). Every pass writes its own K/V (dense: full; Bigger Bird: its own routes and evicted
set), and the decoder runs the same passes per token over those caches, so decode attends as prefill did. Chen et al.
store one K/V per loop layer instead (cheaper, approximate). Checks: CPU FP32 tests against a plain HF-layer reference
(`tests/test_looped.py`, 11 tests); on the B200 before any prompt, K = 1 reproduces the unlooped prefill exactly
(logits and kept keys, dense and fixed) and dense K = 2 decode matches a looped teacher-forced prefill (8/8 tokens,
max KL 0.003).

### E.1 BABILong qa1-qa5 at 128K (the 80 D.1 prompts, every arm on the same prompts)

All arms run through one code path (lean prefill + looped graph decoder; `--looped`). Dense and fixed reproduce D.1's
correctness on all 80 prompts (77 / 78 identical replies) through this different path.

| arm | exact | vs its unlooped arm (+/-, sign test) | 1st token = dense | KL vs dense | prefill | decode |
|---|---:|---|---:|---:|---:|---:|
| dense | 34/80 | - | - | - | 5.8 s | 11.4 ms/tok |
| dense + loop K=2 | 32/80 | +1 / -3, p = 0.62 | 64/80 | 0.059 | 6.3 s | 12.8 |
| dense + loop K=3 | 32/80 | +1 / -3, p = 0.62 | 60/80 | 0.092 | 7.0 s | 14.2 |
| fixed | 28/80 | - | 41/80 | 0.703 | 4.7 s | 7.7 |
| fixed + loop K=2 | 28/80 | +0 / -0 | 43/80 | 0.814 | 4.6 s | 8.7 |
| fixed + loop K=3 | 28/80 | +0 / -0 | 44/80 | 0.870 | 5.1 s | 9.6 |

Per task (dense / fixed, each with and without K = 2): qa1 5, 5 / 5, 5; qa2 4, 3 / 1, 1; qa3 3, 3 / 1, 1; qa4 6, 5 /
5, 5; qa5 16, 16 / 16, 16 (of 16).

* Looping changes the reply on 11-23 of 80 prompts but not which prompts are right for fixed (0 changes at K = 2 and
  3), and costs dense 1 gain against 3 losses. It moves fixed further from dense (KL 0.70 -> 0.81 -> 0.87).
* Cost is small (+0-0.4 s prefill, +1 ms/token decode per extra pass for fixed), so efficiency is not the obstacle;
  the loop adds no usable computation to a model never trained to iterate. This matches Chen et al.'s small gains on
  short knowledge tasks and the looped-model literature's finding that deeper recurrence needs training.
* The 4M step was planned only if the loop helped fixed at 128K; it was run anyway as E.2 on request (the argument
  for looping is spending the compute sparse attention saves, which matters most at 4M).

### E.2 Fixed + loop at 4M against dense (multikey, the 16 C.5 prompts)

Only the new arm runs (`launch_stage_e2.sh`, tags e2_mk_4m_*); dense (teacher-forced, C.5) and fixed answers are the
stage C results on the same seeded prompts (`python -m experiments.prefill.stage_d_4m <results> v3_evict_loop2`). At 4M the loop's
block input waits in pinned host memory during each pass (`loop_offload`, bit-identical to the on-GPU copy in the
B200 check), so peak GPU memory stays at fixed's 139 GB instead of ~172 GB.

| arm | exact | vs fixed | vs dense | prefill | decode | peak |
|---|---:|---|---|---:|---:|---:|
| dense | 3/16 | | | 3,630 s | (cache does not fit) | |
| fixed | 9/16 | | +7 / -1, p = 0.07 | 123 s | 7.9 ms/tok | 139 GB |
| fixed + loop K=2 | 8/16 | +1 / -2, p = 1.0 | +5 / -0, p = 0.06 | 141 s | 8.9 ms/tok | 139 GB |

Per prompt the loop gains idx 5 (where dense is right and fixed is not) and loses idx 6 and 9: answer changes in both
directions with no net gain, as at 128K. It stays well ahead of dense at 4M (8 vs 3, 26x faster prefill), but that is
fixed's advantage (dense's 4M collapse, C.5), not the loop's. The first launch of these jobs was cancelled when the
local `modal run` clients lost their connection (laptop power event) about 4 minutes in; `app.py` now has `BB_SPAWN=1`
(start server-side and return) for long detached jobs.

### E.3 Loop the routing, not the layers (128K BABILong, 80 prompts)

Why E.1-E.2 could not work: x <- x + (B(x) - x) / K, K times, is Euler's method on the block's update f(x) = B(x) - x
over the same unit of time as one pass (K = 1 is the original model). K = 2-3 integrate the same block more finely,
not further: the output differs from one pass by about (1/2)(1 - 1/K) Df(x) f(x), a second-order term that grows with
K, which fits the small KL moves in E.1 (dense 0.01-0.09 at K = 2). Integrating further (more steps than K) is plain
repetition, which Chen et al. report collapses.

Where fixed loses on multi-hop: on qa2 / qa3 it often answers with the carrier ("Mary", "John": the first hop) instead
of the room (22 of 64 replies; dense 5). Stage D showed the answer token is computed in the exact tail, so the gap
comes from how the sparse prefill builds the facts' representations, which depends on the 512 shared routes the
question picks. A loop that matters must change those routes.

Method (`run_reroute` in `experiments/prefill/scale_1m.py`; `RDAttention(route_bridge=m)`; arm `v3_evict_reroute`): pass 1 is
fixed (prefill + greedy reply). Pass p > 1 prefills prompt + every earlier reply; in every layer half of the 512 routed
keys follow the prompt's last 64 queries and half the reply tokens' queries (`interleave_topk`: same budget), and the
answer is read at the last prompt position, which cannot attend to the reply (causal): the reply changes only which
far keys are routed for every query (and kept). The reply's K/V are cut from the cache before decoding. At most 3
passes, stopping when a reply repeats. Ceiling: `v3_evict_oracle` routes every fact token (BABILong builder positions,
`babilong.fact_positions`, checked to decode to exactly the facts) on top of the 512, i.e. perfect fact routing.
CPU tests (`tests/test_reroute.py`, 7): routes against a brute-force softmax reference; the answer with a reply
appended equals a prompt-only prefill given the same routes (the reply acts only through routing); the cache cut;
the runner end to end. On the B200: pass 1 equals fixed on 80 / 80 prompts (reply and KL), and fixed and dense repeat
E.1's replies on all 48 shared prompts.

`launch_stage_e3.sh`, tags e3_qa*; `python -m experiments.prefill.stage_e3_report <results>`. qa2 + qa3, 64 prompts (the 16 per
task of D.1 / E.1 plus 16 new):

| arm | exact | vs fixed | 1st token = dense | KL vs dense mean / median | KL below fixed's | fact tokens routed (per head) | replies naming a person | prefill |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense | 10/64 | | | | | | 5 | 5.9 s |
| fixed | 3/64 | | 24/64 | 0.906 / 0.510 | | 7% | 22 | 4.5 s |
| fixed + fact-route oracle | 6/64 | +4 / -1, p = 0.38 | 30/64 | 0.596 / 0.353 | 48/64, p = 0.0001 | 100% | 9 | (diagnostic) |
| routing loop, 2 passes | 4/64 | +1 / -0 | 29/64 | 0.726 / 0.438 | 40/64, p = 0.06 | 13% | 9 | 8.6 s |
| routing loop, until stable (2.4 passes) | 4/64 | +1 / -0 | 32/64 | 0.703 / 0.452 | 38/64, p = 0.17 | 13% | 9 | 10.7 s |

qa1 (16 prompts, single hop, no-harm check): 5/16 for every arm; KL vs dense 0.82 (fixed) -> 0.72 (loop), 10 of 16
lower (p = 0.45).

* The routing loop does what it was built to do: the reply's queries route twice the share of fact tokens (7% -> 13%
  per head), and replies that stop at the first hop drop from 22 to 9 (15 removed, 2 added, sign test p = 0.002),
  the same as the oracle. It moves fixed toward dense (mean KL -22%, about 60% of the oracle's gain), where the
  layer loop moved it away (E.1: 0.70 -> 0.81). A third pass adds nothing over two.
* It does not show up as accuracy (3 -> 4 of 64), and here nothing could: dense itself scores 10 / 64, which is chance
  for six rooms, so this 8B checkpoint cannot do two- and three-fact BABILong at 128K with full attention; and even
  perfect fact routing (oracle) reaches only 6 / 64. Routing is part of fixed's gap to dense, not the main limit.
* Cost: two passes is 1.9x fixed's prefill (8.6 vs 4.5 s, slower than dense at 128K); at 4M it would be ~250 s against
  dense's 3,630 s.
* An accuracy test needs a multi-hop task where dense is well above chance and fixed is not; variable tracking is not
  one below 4M (fixed already gets 8/8 at 1M, C.6). Not run.

E.3 spend: 5 B200 jobs, 59 GPU-minutes (about $7).

### E.4 Routing loop where accuracy could move: shorter BABILong, and 4M variable tracking

`launch_stage_e4.sh` (tags e4_32k_*, e4_64k_*, e4_vt_4m_*). (A) BABILong qa2 + qa3 at 32K and 64K, 64 prompts per
length, all four arms (`python -m experiments.prefill.stage_e3_report <results> e4_32k_`), to find a length where dense is above
chance. (B) The routing loop alone on the 11 seeded 4M variable-tracking prompts with stored fixed answers (C.6 / D.2;
4-hop chain, "what is the value of VAR_E?"); its pass 1 reproduces the stored fixed reply on 11 / 11.

(A) qa2 + qa3, exact answers of 64 and first-token KL vs dense (mean):

| length | dense | fixed | oracle | routing loop (2 passes / until stable) | KL fixed -> loop (oracle) | loop's share of the oracle's KL gain |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 10 | 8 | 6 | 7 / 8 | 0.098 -> 0.061 (0.032) | 56% |
| 64K | 10 | 10 | 11 | 10 / 11 | 0.331 -> 0.239 (0.162) | 54% |
| 128K (E.3) | 10 | 3 | 6 | 4 / 4 | 0.906 -> 0.703 (0.596) | 65% |

Dense scores 10 / 64 at every length from 32K to 128K: this checkpoint is at chance on two- and three-fact BABILong
whatever the length, so the benchmark cannot show a multi-hop accuracy gain for any arm. Fixed only falls behind dense
at 128K. The routing loop's effect is consistent: it recovers 54-65% of the oracle's KL gain at every length.

(B) 4M variable tracking, 11 prompts:

| arm | exact | vs fixed | prefill | decode | peak |
|---|---:|---|---:|---:|---:|
| fixed (pass 1, = stored) | 8/11 | | ~120 s | 7.9 ms/tok | 138 GB |
| routing loop (2.4 passes) | 7/11 | +1 / -2, p = 1.0 | 287 s | 7.9 ms/tok | 138 GB |

It fixes idx 0 (0 -> 7, the gold value) and breaks idx 4 and 13 (right -> "VAR_E = VAR_C.", a stop one link short);
idx 12 stays at "VAR_E = VAR_C." and idx 5 at a wrong value. Answers change in both directions with no net gain, as
the layer loop did at 4M (E.2). Possible causes (not tested): the equal split halves the question's own routes, and
the reply ("The value of VAR_E is 4.") mostly points at VAR_E statements already found, not at the missing link.
Adding the reply's routes on top of the 512 instead is not promising at 4M either: C.6 found more routed keys hurt
there (look-alike distractors).

E.4 spend: 8 B200 jobs, 159 GPU-minutes (about $17).

### Verdict after stage E

* Training-free looping is not adopted: no effect on Bigger Bird at 128K (28 = 28 of 80, no prompt changes) or at 4M
  (8 vs 9 of 16, +1 / -2), slightly worse on dense at 128K (32 vs 34), for +15% prefill and +1 ms/token decode. It
  stays in the code as an option (`loop=(a, b, K, beta)`, `--looped` arms in `scale_1m`).
* A layer loop that adds reasoning needs training (LT2-style pretraining, or upcycling / distillation of a looped
  model), which is outside this budget. The training-free loop that does move the model is the routing loop (E.3):
  a consistent shift toward dense on multi-hop prompts (hop-1 stops 22 -> 9 at 128K, p = 0.002; 54-65% of the
  oracle's KL gain at 32K-128K), but no accuracy gain anywhere it could be measured (BABILong 32K-128K, where dense
  itself is at chance; 4M variable tracking 8 -> 7 of 11), for 2-2.4x prefill. It stays as an option
  (`v3_evict_reroute`). **Fixed stays the final model.**

Stage E spend: ~1.4 B200-hours for E.1 (10 jobs, about $10) and ~2.5 B200-hours for E.2 (4 jobs, including the
cancelled first launch, about $15).

## Stage F: what breaks dense attention at 4M? (B200, 2026-12-08)

C.5: on this 4M-trained checkpoint dense is 8/8 at 1M and 3/16 at 4M (gold-value log p -0.04 -> -4.57), while fixed
Bigger Bird holds 9/16. C.4 left two candidate causes open: RoPE distances near the trained maximum, or the number of
tokens (attention dilution). Stage F separates them on the 8 F.1 multikey prompts at ~1M (idx 0-7, where dense is 8/8)
with two exact manipulations, each applied to dense alone:

* **Stretched positions** (F.1, `stretch`): position ids are contiguous inside 64K-token blocks and block b starts at
  b * 64K * S, so every distance beyond 64K is S x larger (4M-scale at S = 4) while tokens and attention are unchanged.
* **Diluted filler** (F.2, `dilute`): every key more than 16K behind its query, other than the sink (first 64 tokens)
  and the needle tokens, gets score + log D. D copies of a key (same k, same v) add D e^s v to the softmax numerator and
  D e^s to its denominator, which is exactly what + log D does. So each softmax sees the far-filler mass of a D x longer
  prompt around the same needles, with the near context and positions unchanged. Applied to all rows, to the
  question rows only (last 256 prompt rows + the answer), or to the context rows only (everything before).

Readout: dense teacher-forced with exactly the text F.1 forced (`--forced-like rope1_1m_*`): is the value right, the
gold value's log p, which needle's value the value position prefers, and the exact attention mass on each needle from
the row that predicts the value (`attention_probe`, with the weights as applied).

**Implementation** (`lean_prefill.diluted_attention`): exact and as fast as dense. Each row's keys are partitioned into
near keys in the same 16K chunk (batched causal attention), near keys in the previous chunk (causal after reversing
both chunks), and far keys split into maximal runs of protected / unprotected keys (each run is one shifted causal
square plus one rectangular block). Every piece is a fused cuDNN attention that returns its log-sum-exp; unprotected
runs add log D to theirs; the pieces are merged by log-sum-exp. They are positive sums over disjoint key sets, so the
merge has no cancellation. 7.6 s per layer at 1M on a B200 against 7.4 s for dense SDPA. `flex_attention` with a
`score_mod` needs 45 s, and on torch 2.13 its dynamic-shape compile fails when the closure captures Python scalars
(the first F.2 launch). A per-key bias through extra head dimensions is exact but costs 4.5 s per KV head at d = 136
against 0.9 s at d = 128. Checks: against brute-force FP32 softmax on GPU (max error 0.007, BF16 level) for every row
mode and protected runs of length 1 (`experiments/prefill/dilute_kernel_check.py`); factor 1 against SDPA on the 32K warm-up
prompt in every job (KL 1e-4, same argmax); CPU tests in `tests/test_stretch_probe.py`.

Results: `python -m experiments.prefill.stage_f_report <results> rope1_,rope2_,rope3_`. Figure:
`python -m experiments.prefill.stage_f_figure <results> experiments/prefill/figures/stage_f_dilution.png`. Needles at depth 0, 1/3, 1/2
(queried), 2/3. Gold-needle attention is the mean over heads and layers 16-31.

| dense, same 8 prompts | right | prefers needle at depth 0 / 1/3 / 1/2 / 2/3 | gold log p (median) | attention on gold needle |
|---|---:|---|---:|---:|
| as is | 8/8 | 0 / 0 / 8 / 0 | -0.04 | 0.041 |
| distances x2 | 8/8 | 0 / 0 / 8 / 0 | -0.21 | 0.034 |
| distances x4 | 8/8 | 0 / 0 / 8 / 0 | -0.19 | 0.034 |
| far filler x2 | 8/8 | 0 / 0 / 8 / 0 | -0.10 | 0.035 |
| far filler x4 | 7/8 | 0 / 0 / 7 / 1 | -0.78 | 0.026 |
| far filler x8 | **1/8** | 0 / 6 / 1 / 1 | **-4.25** | 0.015 |
| far filler x4, question rows only | 8/8 | 0 / 0 / 8 / 0 | -0.20 | 0.035 |
| distances x4 + far filler x4 | 5/8 | 1 / 0 / 5 / 2 | -1.04 | 0.020 |
| far filler x8, **context rows only** | **0/8** | 0 / 0 / 0 / 8 | **-5.24** | **0.012** |
| far filler x8, question rows only | 7/8 | 0 / 0 / 7 / 1 | -0.43 | 0.031 |

(Fixed Bigger Bird on the same prompts, F.1: 7/8 as is, 6/8 with distances x4.)

![Stage F](../experiments/prefill/figures/stage_f_dilution.png)

Findings:

1. **Position is not the cause.** 4M-scale distances on 1M tokens keep dense at 8/8. The gold log p drops on all 8
   prompts but stays near certain (median -0.04 -> -0.19).
2. **Filler mass is.** With positions unchanged, far filler x2 / x4 / x8 gives 8/8, 7/8, 1/8, and gold log p -0.10 /
   -0.78 / -4.25 (lower than as-is on 8 of 8 prompts at x4 and x8; as-is vs x8: 7 / 0 discordant, exact p = 0.016).
   At x8 the 1M prompt fails like the real 4M prompts (median -4.25 vs -4.57). Attention on the gold needle falls
   smoothly (0.041 -> 0.035 -> 0.026 -> 0.015) and the answers fall off a cliff once it is low enough.
3. **The damage is done while the context is written, not when the question reads it.** x8 on the context rows only:
   0/8 (-5.24). x8 on the question rows only: 7/8 (-0.43). That is 7 / 0 discordant, exact p = 0.016, and the gold log
   p is lower with context-only dilution on 8 of 8 prompts. With context-only dilution the question row's own softmax
   is untouched, yet its attention on the gold needle falls 3.4x (0.041 -> 0.012; 2.0-6.3x per prompt). Diluting the
   question row's own softmax 8x costs it only 24% (0.031). With a share f of that row's attention on far filler, D x
   filler scales the needle's weight by 1 / (1 + (D - 1) f), so 0.76 at D = 8 means f is about 5%: the question rows
   barely attend to far filler, and their own dilution is harmless. What degrades is the representation of the
   context the question reads: needles and filler written while every context token's softmax is flooded with far
   filler. This corrects C.4's theory, which put the dilution in the question row's denominator.
4. **Both at 4M scale reproduce part of the 4M failure, not all of it.** Distances x4 + filler x4 (what a real 4M
   prompt has) gives 5/8 and -1.04, lower than filler x4 alone on 6 of 8 prompts. The real 4M prompts are worse (3/16,
   -4.57). The direction of real 4M's errors is not reproduced by any arm: real 4M dense names the depth-0 needle (11 of
   13 misses), filler x8 names the depth-1/3 needle (6 of 7), and context-only x8 names the depth-2/3 needle, the one
   nearest the question (8 of 8). Untested reasons for the gap: different prompts (8 here, 16 there), real filler is new
   text rather than reweighted copies of the same keys, and the effect may grow faster than x4 between 1M and 4M.

**What it means for Bigger Bird.** Its context rows attend to the sink, a 16K window and the 512 routed keys, so the
far-filler mass any context token can see is capped whatever n is: the dilution that finding 3 shows destroys the
context cannot build up. Its question rows (the exact tail of 256) attend to every key, which is where dilution is
tolerable (7/8 at x8). The fixed budget is sparse exactly where dilution hurts and dense exactly where it does not.
This is a mechanism for C.5 (fixed 9/16 vs dense 3/16 at 4M) and for the "less attention is better at extreme length"
claim. It is not a direct test: the emulation reproduces only part of the 4M failure, and Bigger Bird differs from
dense in more than the far mass of the context rows.

Stage F spend: F.1 129 B200-minutes, F.2 140 (plus 16 for the failed first launch and the kernel checks), F.3 112:
6.6 B200-hours, about $42.

### Verdict after stage F

* Dense attention on this checkpoint fails at extreme length because of how much filler its context tokens attend
  to, not because of position extrapolation and not because the question's softmax is diluted. On 1M prompts, 8 x
  filler mass in the context rows alone takes dense from 8/8 to 0/8; the same dilution in the question rows alone
  leaves 7/8.
* This is the strongest evidence so far for the fixed-budget design: a constant-size key set for the context rows,
  with exact attention only in the question tail. **Fixed stays the final model.**
* Next steps, if wanted (none run): dilute the filler rows only vs the needle rows only, to locate which
  representations break; repeat on real 2M / 4M prompts with dilution *removed* (D = 1/2, 1/4), to see whether dense
  recovers there (about 1 B200-hour per 4M prompt).

## Stage G: the re-read loop (B200, 2026-12-09)

Question: is there a training-free loop that raises accuracy? Stages D-F located the losses: dense fails at length
because filler mass is written into the context (F), and better routing for the haystack does not help (E.3: even
perfect fact routing gives no accuracy gain). So instead of changing how the long prompt is read, re-read less of it:

* **Pass 1 (skim):** the fixed model over the whole prompt. Each layer also records `query_mass`: for every key, the
  max over heads of the mean softmax probability the last 64 prompt queries (the question) put on it. This is the
  router's own score (`tests/test_zoom.py` checks equality outside the sink / window), unmasked; a key's score is the
  sum over layers. Cost: one extra [64 x n] score per KV head per layer.
* **Pass 2 (re-read):** `zoom_select` keeps the first and last 256 tokens (instruction, question) and the best-scoring
  32-token blocks with one neighbouring block each side, in document order, up to a budget (16K). The model reads only
  those tokens with dense attention, as a short prompt (positions 0..m-1), and answers.
* **Pass 3+ (narrow):** the previous read's own question attention picks the next, smaller set (2K, then 512 with
  16-token blocks), read densely again. Each step is the model choosing, from a shorter and cleaner text, what matters.

Why it can work: a short read removes most filler from every row, the quantity F showed breaks dense; the model is
near-perfect on short prompts; and the selection uses the exact attention of the question rows, which see every key.
Cost: pass 2 + 3 together take about 0.6-0.7 s at 128K (pass 1: 4.4 s); the same short reads follow a 4M skim.
Code: `lean_prefill.query_mass / zoom_select`, `scale_1m.run_zoom` (arms `zoom` = G.1 variants, `zoom2` = G.2);
CPU tests `tests/test_zoom.py` (8). Report: `python -m experiments.prefill.stage_g_report <results> [g1_bl_|g2_bl_]`.

### G.1 BABILong qa1-qa5 at 128K (the 80 D.1 prompts; dense and fixed stored from D.1)

| arm | exact | vs dense (+/-, p) | vs fixed (+/-, p) | tokens read | fact tokens kept |
|---|---:|---|---|---:|---:|
| dense | 34/80 | | | 130K | |
| fixed (pass 1; = stored fixed on 80/80) | 28/80 | +3 / -9, p = 0.15 | | 130K | |
| re-read 4K | 38/80 | +12 / -8, p = 0.50 | +12 / -2, p = 0.013 | 4.7K | 57% |
| re-read 16K (declared main) | 40/80 | +14 / -8, p = 0.29 | +15 / -3, p = 0.008 | 16.9K | 80% |
| re-read 16K, original positions | 44/80 | +13 / -3, p = 0.02 | +17 / -1, p = 0.0001 | 16.9K | 80% |
| loop 16K -> 2K (3 passes) | 44/80 | +17 / -7, p = 0.06 | +18 / -2, p = 0.0004 | 2.6K | 48% |
| oracle: exactly the fact tokens | 50/80 | +22 / -6, p = 0.004 | +26 / -4, p < 0.001 | 0.6K | 100% |

Per task (dense / loop 16K -> 2K / oracle): qa1 5 / 12 / 12, qa2 4 / 2 / 6, qa3 3 / 6 / 4, qa4 6 / 9 / 13, qa5
16 / 15 / 15 of 16.

### G.2 Fresh prompts (BABILong idx 16-47, dense in the same job): stopped at 78 of 160 by the spend limit

Declared before these prompts ran: re-read 16K with original positions (G.1's best single re-read). Also the 3-pass
loop and a 4-pass loop (16K -> 2K -> 512), each with compact and original positions.

| arm | exact | vs dense (+/-, p) | vs fixed (+/-, p) | tokens read | fact tokens kept |
|---|---:|---|---|---:|---:|
| dense | 25/78 | | | 130K | |
| fixed (pass 1) | 18/78 | +3 / -10, p = 0.09 | | 130K | |
| re-read 16K | 30/78 | +13 / -8, p = 0.38 | +15 / -3, p = 0.008 | 16.9K | 80% |
| re-read 16K, original positions (declared) | 28/78 | +7 / -4, p = 0.55 | +14 / -4, p = 0.03 | 16.9K | 80% |
| **loop 16K -> 2K (3 passes)** | **40/78** | **+18 / -3, p = 0.0015** | +23 / -1, p < 0.001 | 2.6K | 47% |
| loop 16K -> 2K, original positions | 35/78 | +15 / -5, p = 0.04 | +21 / -4, p < 0.001 | 2.6K | 47% |
| **loop 16K -> 2K -> 512 (4 passes)** | **41/78** | **+20 / -4, p = 0.0015** | +24 / -1, p < 0.001 | 1.0K | 39% |
| loop 16K -> 2K -> 512, original positions | 30/78 | +13 / -8, p = 0.38 | +16 / -4, p = 0.01 | 1.0K | 38% |
| oracle: exactly the fact tokens | 52/78 | +30 / -3, p < 0.001 | +36 / -2, p < 0.001 | 0.6K | 100% |

Prompts per task in G.2: qa1 17, qa2 15, qa3 15, qa4 17, qa5 14 (unequal: jobs stopped at different points).

**Pooled G.1 + G.2 (158 prompts, two independent prompt sets):** loop 16K -> 2K 84/158 vs dense 59/158 (+35 / -10,
p = 0.0003) and fixed 46/158; single 16K re-read 70/158 (p = 0.13 vs dense); oracle 102/158.

Reading:
* **The loop works, and deeper is better up to a point:** on the fresh prompts 16K -> 2K -> 512 reads 30, 40, 41 of
  78 at passes 2, 3, 4, against dense 25 and fixed 18. Each narrowing step keeps fewer fact tokens (80% -> 47% -> 39%)
  yet answers more: the distractors it drops matter more than the facts it loses.
* **The declared main variant did not replicate** (original positions: 44 in G.1, 28 in G.2): its G.1 lead was noise.
  Compact positions (the re-read as a genuinely short prompt) are the robust choice. The 3-pass loop was a G.1 variant
  and replicated on fresh prompts, so it is the result to cite, with the caveat that it was not the declared one.
* qa2 stays at the floor for every arm except the oracle (6/15): the needed facts are not found by question attention
  (the item's carrier moves in sentences that never mention the item). Both selection and the model limit qa2 (the
  oracle itself gets only 6/15).
* This checkpoint is weak at BABILong even at 128K (dense 37%), so the gain is large in relative terms (+42%) but the
  absolute level stays modest; the oracle (65%) bounds what any selection can reach with this model.

### G.3 Multikey at 4M: first attempt stopped (spend limit)

The 4 jobs on the 16 C.5 prompts (dense 3/16, fixed 9/16) stopped before writing any row when the
workspace reached its spend limit (00:52; `modal run` then fails with "exceeded its spend limit"). No 4M result
exists. Stage G spend: about $15 (G.1 complete, G.2 half, the 4M jobs' setup).

### Declared before G.3 / G.4 run (2026-12-09)

Main method for both: the 3-pass loop, 16K -> 2K, compact positions (`z16k_2k`; `ZOOM_MAIN`).

* **G.3** (`launch_stage_g3.sh`): the 16 C.5 multikey prompts at 4M (dense 3/16, fixed 9/16). The first 4 run alone to
  catch bugs (pass 1 must reproduce the stored fixed answers); the other 12 follow whatever those 4 score. 12/16 or
  better is worth announcing; 9/16 or less means the loop does not help at 4M.
* **G.4** (`launch_stage_g4.sh`): the 82 G.2 prompts that did not run, read together with G.2's 78. Same job: the loop
  with its first selection made by a dense skim (`d16k_2k`) or by keyword search (BM25 on the question; `b16k_2k`, and
  `b2k` with one 2K read). If keyword search does as well, the gain is the re-read, not Bigger Bird's skim.

### G.3 result: multikey at 4M, 16/16 (B200, 2026-12-09)

Pass 1 reproduced the stored fixed answer on 16/16 prompts. Same 16 prompts, 4.04M tokens, 4 keys, retrieve 1:

| arm | exact | vs dense | vs fixed | tokens read last |
|---|---:|---|---|---:|
| dense (stored, teacher-forced) | 3/16 | | | 4.04M |
| fixed (pass 1) | 9/16 | +7 / -1, p = 0.07 | | 4.04M |
| **loop 16K -> 2K (declared)** | **16/16** | **+13 / -0, p = 0.0002** | **+7 / -0, p = 0.016** | 2.6K |
| re-read 16K | 16/16 | +13 / -0, p = 0.0002 | +7 / -0, p = 0.016 | 16.9K |
| loop 16K -> 2K -> 512 | 15/16 | +12 / -0, p = 0.0005 | +7 / -1, p = 0.07 | 1.0K |
| re-read 16K, original positions | 12/16 | +9 / -0, p = 0.004 | +4 / -1, p = 0.38 | 16.9K |
| loop 16K -> 2K, original positions | 11/16 | +8 / -0, p = 0.008 | +3 / -1, p = 0.63 | 2.6K |
| loop 16K -> 2K -> 512, original positions | 9/16 | +8 / -2, p = 0.11 | +3 / -3, p = 1 | 1.0K |
| keyword search (BM25), one 2K read (prompts 4-15) | 12/12 | +9 / -0, p = 0.004 | +4 / -0, p = 0.13 | 2.6K |
| oracle | 16/16 | +13 / -0 | +7 / -0 | 0.6K |

* The skim kept the queried needle in the 16K read on 16/16, including the 7 prompts where the skim's own answer was
  wrong: there the model finds the right place and then reads out the wrong key. Re-reading fixes the read-out.
* Cost: the re-reads' prefill is ~0.6 s after a 125 s skim. 512 tokens is too few (one needle lost); original
  positions hurt.
* Caveats: the needle repeats the question's key word for word, so keyword search alone also gets every prompt it ran
  on: this shows the loop fixes Bigger Bird at 4M, not that it beats search. Dense with the re-read was not run at 4M.
  16 prompts, one task, one model.

### G.4 result: the other 82 fresh BABILong prompts, with fairness controls

| arm | new 82 | all 160 fresh (G.2 + G.4) |
|---|---:|---:|
| dense | 33 | 58 |
| fixed | 23 | 41 |
| re-read 16K | 34 | 64 |
| **loop 16K -> 2K (declared)** | **37** (+16 / -12 vs dense, p = 0.57) | **77** (+34 / -15, p = 0.009) |
| loop 16K -> 2K -> 512 | 45 (+20 / -8, p = 0.036) | 86 (+40 / -12, p = 0.0001) |
| dense skim -> 16K -> 2K | 43 | - |
| keyword search -> 16K -> 2K | 32 | - |
| keyword search -> 2K | 34 | - |
| oracle (facts only) | 41 | 93 |

* The loop beats dense on the 160 fresh prompts, but the declared 3-pass loop's margin on the new 82 alone is within
  noise; most of the pooled lead comes from G.2's 78. The 4-pass loop is ahead of it (86 vs 77, p = 0.08) here but
  lost a needle at 4M.
* **At 128K the gain is the re-read, not Bigger Bird's skim:** a dense skim does at least as well (43 vs 37,
  +8 / -2 for dense, p = 0.11) and keyword search about as well (34 and 32). Keyword search fails on qa3 (1/17 vs 5/17).
* The "oracle" is not a strict ceiling: the 4-pass loop passes it on the new 82 (45 vs 41).
* **Fixed alone is less accurate than dense here** (paired test added 2026-12-31; per-prompt scores in
  `experiments/prefill/results/g4_babilong_128k_scores.json`): 23 vs 33 on the new 82, +2 / -12, p = 0.013. With G.2
  (+3 / -10) it is 41 vs 58 of the 160 fresh prompts, +5 / -22, p = 0.002. D.1's 80 prompts point the same way (28 vs
  34, +3 / -9). So "level with dense at 128K" holds for single needles, LongMemEval (44 vs 44, H.2) and the exp 20
  pilot, but not for BABILong. The re-read is what makes up the loss.
* The loss is on every task, not only the multi-fact ones. D.1 + G.4, dense / fixed: qa1 12 / 10 of 31, qa2 7 / 1 of
  33, qa3 7 / 3 of 33, qa4 10 / 8 of 31, qa5 31 / 29 of 34. It is largest on qa2 and qa3, but dense is itself near
  chance there, so this does not show that the number of facts is the cause.

Spend: ~$27 (UTMIST Modal, `bigger-bird` environment).

## Stage H: LongMemEval (declared 2026-12-10, before any run)

Question: does the 3-pass loop hold up on a benchmark we did not make, where the question does not repeat the needed
words? LongMemEval (Wu et al., ICLR 2025): one question about a user's dated chat history, open answer. Version S is
about 115K tokens per question.

* **Data and prompt:** the cleaned release, pinned (`longmemeval.REPO`). The official full-history prompt in JSON, never
  cut; the text matches the official code on all 500 oracle entries in both styles: `direct` (500 new tokens) and `con`,
  step by step (800, the authors' recommendation). Greedy. `<|eot_id|>` also stops an answer (the checkpoint's
  generation config only lists `<|end_of_text|>`).
* **Questions:** 470 = all but the 30 preference ones (graded on taste), in a fixed order in which every prefix has each
  type in proportion (`longmemeval.order`). Pilot = the first 10, both styles. They count towards the 470 only if
  nothing in the method changes after it.
* **Main comparison:** the 3-pass loop exactly as in G.3 / G.4 (`z16k_2k`: Bigger Bird skim -> 16K -> 2K) against full
  attention. Secondary: Bigger Bird alone; the loop at 2, 4 and 5 passes; the loop after a full-attention skim or a
  keyword search; ordinary keyword search (2K and 16K of whole chat rounds); GemFilter; only the evidence messages; no
  history; the 16K read repeated 2 and 4 times; and the loop's text plus the date line of each chat it came from (the
  plain loop can drop a chat's date, which a third of the questions need).
* **Grading:** blind, by the official rubric: all distinct answers to a question in random order under random ids, no
  method names (`longmem_report sheet`).
* **Choosing the style for the rest:** by full attention's accuracy and by cost, not by the loop's accuracy.
* **After:** the other 460 only if the pilot runs clean and the spend is agreed. The 1.5M-token version only if the loop
  is at least as good as full attention on the 470 and beats keyword search.
* **Everything is logged** (`longmem_run` module doc): every token's log-probability, both skims' question attention per
  layer, what each read kept, times, memory, power, source, versions.

### H.1 Pilot: 10 questions, both styles (B200, 2026-12-10)

All 20 question-style pairs finished with no errors in about 13 minutes: $2.08, plus $0.08 for checking every prompt's
length first. 276 distinct answers graded blind. Raw data: `experiments/search/results/longmemeval_pilot_20261210/`; the arrays
(880 MB: token ids, both skims' per-layer question attention, kept positions) are on the volume at
`/vol/results/lme/lme_pilot10/arrays/`.

| method | direct /10 | step by step /10 | both /20 |
|---|---:|---:|---:|
| full attention | 5 | 4 | 9 |
| Bigger Bird alone (pass 1) | 4 | 2 | 6 |
| loop, 2 passes (16K) | 4 | 5 | 9 |
| **loop, 3 passes (2K), main** | **3** | **5** | **8** |
| loop, 4 passes (512) | 3 | 4 | 7 |
| loop, 5 passes (128) | 2 | 2 | 4 |
| 3 passes + date lines | 5 | 5 | 10 |
| 2 passes + date lines | 4 | - | - |
| 16K read twice / four times | 5 / 5 | - | - |
| full attention + loop, 2 passes | 5 | 7 | 12 |
| full attention + loop, 3 passes | 6 | 7 | 13 |
| keyword search 2K / 16K | 4 / 4 | 4 / 6 | 8 / 10 |
| block keyword search 16K / + re-read 2K / 2K | 4 / 3 / 2 | 5 / 5 / - | 9 / 8 / - |
| GemFilter | 2 | - | - |
| only the right messages (best case) | 8 | 7 | 15 |
| only the right chats / no history | 6 / 0 | - | - |

* **No difference is significant** (main against full attention: direct +2/-4, p = 0.69; step by step +3/-2, p = 1).
  Counting every borderline grade as wrong or right moves the main loop from 8 to 8-9 and full attention to 8-9. This is
  a tie, not the gap seen on 4M multikey or BABILong.
* **More passes did not help here:** 9, 8, 7, 4 of 20 for 2 to 5 passes. Part of the needed text is cut at each pass:
  the share of the right messages kept is 97-98% at 16K, 58-74% at 2K, about a third at 512 and 9-17% at 128, and at 2K
  only 41-43% of the chat dates survive.
* **What it wins and loses (direct):** it gains the two questions where full attention had the text and reasoned badly
  (001, 005), and loses four that full attention got (000, 002, 003, 009), in three of them by answering from part of the
  evidence or an older message. The date lines bring back 002 and add 008.
* **Offline check on the saved skims (free):** share of the right messages kept when cutting straight from the skim:
  2K 64%, 4K 79%, 8K 91%, 16K 98%. Keeping whole messages instead of 32-token pieces barely helps at 2K (66-69%).
  So the fix this supports is cutting less and keeping dates.
* **Time at 115K tokens:** before the first word 4.66 s full attention, 3.59 s Bigger Bird, 4.37 s loop; per answer token
  11.1 / 8.0 / 6.6 ms; peak memory 47 / 26 / 26 GB. At this length the loop saves memory but little time.
* **If anything in the method changes, these 10 become practice questions** and the final score uses the other 460.

### H.2 Skim, check each piece, answer (method fixed 2026-12-10 on the 10 pilot questions, before any fresh one)

H.1's loss was in the cuts: at 2K the old loop keeps about two thirds of the needed text. Development on the 10 pilot
questions only, by how many needed messages each way of choosing keeps (21 messages; no answers generated; tag
`lme_dev1`, `experiments/search/longmem_dev.py`, about $1):

| what chooses the text | kept at 1K | 2K | 4K |
|---|---:|---:|---:|
| Bigger Bird's question attention, whole messages (layers 8-23) | 55% | 69% | 79% |
| keyword search (BM25), whole messages | 54% | 74% | 76% |
| keyword search's top 96, then the check below | 69% | 78% | 78% |
| **Bigger Bird's top 96, then the check below** | **96%** | **98%** | **98%** |
| the check on every message (4 s more per question) | 76-84% | 94-96% | 100% |

Why keyword search cannot get there: some needed messages share no word with the question (ranks 260, 363 and 447 of
about 490), while Bigger Bird's skim ranks all but one in its top 96. Putting the question first in the prompt as well
did not help. (The middle 16 layers rank better than all 32, as retrieval-head work would suggest.)

**The method (`c2k`), 3 passes:**
1. **Skim:** Bigger Bird reads everything; the question's attention (layers 8-23) ranks the chat messages (long ones
   cut into 256-token pieces) by the mean of each piece's 16 highest token scores.
2. **Check:** each of the top 96 pieces is read again on its own, with its date, as a short prompt: "does the message
   contain information that helps answer the question?" They are ranked by the Yes / No logits. About 24K tokens.
3. **Answer:** the best 2K tokens of messages, with their chats' date lines, in order, dense; greedy answer.

**The test:** questions 10-99 of `longmemeval.order` (90 no method has seen), `direct` style. Main comparison: `c2k`
against full attention, paired. Also `c2k` against Bigger Bird alone, the old loop (2 to 5 passes, and the gentler cuts
with dates of H.1), keyword search (2K, 16K of whole rounds), embedding search (bge-base, 2K), the same check after a
keyword, embedding or full-attention first pass, no check (`m2k`), 1K and 4K, and only the right messages. Blind grading
as in H.1. If the method does not change after it, the other 370 can be added later for 460 in total; the 10 pilot
questions never count.

### H.2 result: 90 fresh questions (B200, 2026-12-10)

Run `lme_h2_90`: all 90 questions, no errors, 32.5 minutes; about $5.30 with the development run (environment total
$33.89). 711 distinct answers graded blind. Raw data: `experiments/search/results/longmemeval_h2_20261210/`; arrays (2.7 GB) on
the volume at `/vol/results/lme/lme_h2_90/arrays/`.

| method | right /90 | vs full attention (+/-, p) | needed text kept | seconds to the full answer |
|---|---:|---|---:|---:|
| full attention | 44 | | 100% | 4.75 |
| Bigger Bird alone | 44 | +2 / -2, p = 1 | 100% | 3.6 |
| **skim, check, answer at 2K (`c2k`, declared main)** | **64** | **+22 / -2, p = 0.00004** | 96% | 4.5 |
| skim, check, answer at 1K / 4K | 62 / 59 | p = 0.0005 / 0.0015 | 87% / 98% | |
| skim, answer at 2K, no check (`m2k`) | 59 | +18 / -3, p = 0.0015 | 80% | 3.8 |
| old loop, 2 / 3 / 4 / 5 passes | 54 / 53 / 58 / 38 | p = 0.006 / 0.035 / 0.004 / 0.29 | 94 / 69 / 45 / 23% | 4.1-4.3 |
| old loop + dates, 2K / 4K / 8K | 53 / 52 / 57 | p = 0.035 / 0.077 / 0.002 | 69 / 82 / 92% | |
| full attention skim, check, answer at 2K | 61 | +21 / -4, p = 0.0009 | 96% | |
| keyword search 2K / 16K | 57 / 57 | p = 0.011 / 0.004 | 72% / 96% | 0.2 / 0.5 |
| keyword search, check, answer at 2K | 63 | +22 / -3, p = 0.0002 | 90% | |
| **embedding search 2K** | **64** | **+22 / -2, p = 0.00004** | 91% | **1.3** (0.25 with the index built ahead) |
| **embedding search, check, answer at 2K** | **68** | **+25 / -1, p < 0.00001** | 93% | 1.6 |
| only the right messages (best case) | 62 | +21 / -3, p = 0.0003 | 100% | |

`c2k` against the others, paired: Bigger Bird alone +23 / -3 (p = 0.00009); old 3-pass loop +13 / -2 (p = 0.007); old
4-pass loop +11 / -5 (p = 0.21); no check +9 / -4 (p = 0.27); keyword 2K +14 / -7 (p = 0.19), keyword 16K +8 / -1
(p = 0.04); embedding search +7 / -7 (p = 1); embedding + check +3 / -7 (p = 0.34); full-attention skim + check
+5 / -2 (p = 0.45). Counting all 38 borderline grades as wrong / right: `c2k` 60 / 66, full attention 42 / 45,
embedding search 63 / 64.

* **The new loop beats full attention clearly** (71% against 49%) and is as good as reading only the right messages
  (62), so what is left is the 8B model's own mistakes (counting and dates across messages: multi-session 13/25,
  temporal 14/25 even for `c2k`), not the text choice.
* **Most of the gain is the re-read, not the sparse skim:** a full-attention skim does as well (61). Bigger Bird alone
  ties full attention (44 each), so the sparse skim costs no accuracy here, and it is what still works at 4M.
* **It does not beat ordinary search.** Embedding search (bge-base) scores the same 64 in 1.3 s, indexing included, and
  68 with the check. It also ranks the needed messages better than the skim does (in its top 20: 93% against 83%;
  top 96: 99% against 97%), so a longer LongMemEval would not change this. On this benchmark and length the claim is "beats full attention", not "beats search".
* **The check helps in the right direction everywhere** (59 -> 64, 57 -> 63, 64 -> 68) but no single step is
  significant; cutting less and keeping dates (the H.1 idea) did not help the old loop much (52-57).
* Prior work to cite: QRHead (arXiv 2506.09944) already re-reads by question attention on this benchmark (Llama-3.1-8B:
  46.5 full history, 60.2 theirs, 58.4 embedding search); yes/no relevance checks are standard LLM re-ranking. What is
  ours is the sparse skim that reaches 4M tokens on one GPU.
* **Next:** the 370 left (about $10 with only the main methods) would mostly confirm the win over full attention. The
  better test is one where picking by attention is known to beat search: CLIPPER (true / false claims about whole
  books, ~90K tokens; `chtmp223/CLIPPER`, Apache-2.0). QRHead's Table 1 there, Llama-3.1-8B: full text 31.3, embedding
  search 39.6, picking by attention 47.6. About $5 for 200 claims.

### H.3 Both pick, then check (declared 2026-12-11, before running)

Union of Bigger Bird's top 96 and embedding search's top 96 pieces, each checked, best 2K tokens read to answer
(`uc2k`, main). Same 90 questions as H.2, reusing its saved rankings (`experiments/search/longmem_union.py`). Compared, paired,
with `c2k` (64), `ec2k` (68) and full attention (44). Secondary: top 48 of each (`uc2k_48`), and rank fusion without
the check (`u2k`). These 90 questions have been seen, so this is exploratory, not a fresh test.

**Result (B200, 8.5 min, about $1; `experiments/search/results/longmemeval_h3_20261211/`, `score.py`):** the reused rankings gave
the saved `c2k` and `ec2k` answers on 90/90 questions. 32 new answers graded by the same rubric.

| method | right /90 | needed text kept | s per question |
|---|---:|---:|---:|
| **both pick, check (`uc2k`, main)** | **67** | 93% | 6.0 |
| both pick 48 each, check (`uc2k_48`) | 65 | 94% | 5.5 |
| both rankings fused, no check (`u2k`) | 64 | 96% | 4.9 |
| embedding search + check (`ec2k`) | 68 | 93% | 1.6 |
| Bigger Bird + check (`c2k`) | 64 | 96% | 4.5 |

`uc2k` vs full attention +25 / -2 (p < 0.00001), vs `c2k` +7 / -4 (p = 0.55), vs `ec2k` +2 / -3 (p = 1). Combining adds
nothing over embedding search + check and costs about 4 times the time: the reader model, not the text choice, limits
the score (only the right messages: 62). More candidates (169 instead of 96) also gave the check more wrong pieces to pass.

## Stage I: official RULER at 4M, Bigger Bird + loop vs embedding + loop (declared 2026-12-11, before any GPU run)

Question: on RULER at 4M tokens, what does the loop score when Bigger Bird picks the pieces, and when embedding search
does? (SubQ reports a 13-task average of 92.6 at 4M and 98.0 at 128K; it does not publish its 4M setup.)

* **Prompts**: NVIDIA's own generators (RULER commit db43f92, `ruler_data.py`), all 13 tasks, seed 42, meta-llama3
  template with RULER's answer prefix, 131,072 and 4,194,304 tokens including the answer. Scored with RULER's metric
  (share of the reference strings in the answer), each task weighted equally.
* **Methods** (`ruler_loop.py`), both exactly as stage H.2 fixed them, nothing tuned on RULER: rank the pieces (at most
  256 tokens, cut at a newline or sentence end), re-read the top 96 one by one with a Yes/No question, read the best 2K
  tokens, answer. Main pair: `c2k` (Bigger Bird ranks) and `ec2k` (bge-base ranks). The check's wording says "part of
  a long text" instead of "message from my past chats"; everything else is stage H's.
* **Extras**: both rankings checked together, keyword search + loop, the two main ones over 64-token pieces, the two
  main ones without the check, Bigger Bird's own answer, the older 16K -> 2K loop, full attention at 128K only.
* **Expected**: embedding + loop loses the tasks whose key has no meaning (multikey_2, multikey_3: thousands of similar
  lines), Bigger Bird + loop keeps them; both near 0 on cwe (counting over the whole text cannot be done from 2K tokens)
  and fine on fwe (2K tokens are enough of a sample); Bigger Bird ahead overall.
* **Budget**: $25 in all. 128K with 1 prompt per task first (~$1), then 4M with 1 per task (~$5), then more per task.

### I.0 The 128K check, and one change before 4M (2026-12-11)

13 prompts, one per task (`results/ruler_20261211/ruler_128k`; RULER average): full attention 82.7, Bigger Bird alone
82.7, Bigger Bird + loop 75.0, embedding + loop 65.4. With 64-token pieces instead of 256: 84.6 and 82.1. The checks
passed (decoder vs prefill, the fast embedder vs stage H's: cosine 1.000, prompt lengths equal RULER's own count).

Every multi-answer miss of the two loops came from 256-token pieces: only 8 fit in the 2K read, so one wrong piece
costs an answer (multivalue: all four were in the top 6 pieces, one was read). So **the main pair at 4M uses 64-token
pieces** (`c2k_s`, `ec2k_s`), for both methods, chosen on these 13 prompts; the 256-token pair also runs. Nothing else
changes, and the 4M prompts are all new.

### I.1 Result: official RULER at 4M, 37 prompts (B200, 2026-12-11)

3 prompts per task, 1 for cwe (0 for every method at 128K and 4M, so not repeated). RULER average, tasks weighted
equally; seconds = measured parts from text to answer. `results/ruler_20261211/` (`score.py ruler_4m_?`).

| method | RULER avg | seconds | 128K (1 per task) |
|---|---:|---:|---:|
| both rankings + loop, 64-token pieces | 85.0 | 136 | |
| **Bigger Bird + loop, 64-token pieces (main)** | **84.6** | 130 | 84.6 |
| **embedding + loop, 64-token pieces (main)** | **83.3** | 5.9 | 82.1 |
| Bigger Bird ranks, no check, 64-token pieces | 82.1 | 130 | |
| embedding ranks, no check, 64-token pieces | 81.4 | 5.7 | |
| older loop 16K -> 2K | 80.0 | 130 | 92.3 |
| Bigger Bird + loop, 256-token pieces | 74.1 | 130 | 75.0 |
| keyword search + loop, 256-token pieces | 67.5 | 2.0 | 74.6 |
| embedding + loop, 256-token pieces | 47.2 | 5.1 | 65.4 |
| Bigger Bird's own answer | 32.5 | 130 | 82.7 |
| full attention (not run at 4M: an hour a prompt) | | | 82.7 |

* **The loop is what makes Bigger Bird work at 4M**: 32.5 -> 84.6, better on 26 prompts and worse on 0 (p = 3e-8).
* **The main pair ties**: Bigger Bird ahead on 4 prompts (3 fwe, 1 multivalue), embedding on 1 (qa_2); p = 0.38. The
  embedding is 22x faster (5.5 s to index 4M tokens, kept for the next question) and needs 17 GB, not 145 GB.
* **The declared guess was wrong**: embedding search found the look-alike keys (multikey_2, multikey_3) on 6/6 with
  64-token pieces. With 256-token pieces it did fail them (2/6, Bigger Bird 6/6): Bigger Bird's ranking cares much
  less about piece size (74.1 vs 47.2, better on 15 and worse on 3). That is its one clear edge, and smaller pieces
  remove it.
* Both at once: 85.0, no real gain.
* Where points are lost: cwe is 7.7 of the 100 and out of reach of any method that reads 2K of 4M tokens; the rest is
  qa, where the 8B model answers wrong with the right text in front of it.
* Against SubQ's reported 92.6 at 4M (prompts per task and setup unpublished): below it either way.
* Caveats: few prompts (3 per task); the 64-token piece size was chosen on the 13 128K prompts, for both methods.
* Cost: $16.5 in all (CPU prompt generation, 128K check, 4M runs).

## Stage J: closing the gap to 92.6 (development round declared 2026-12-21, before any run)

Target: Canadian AI 2027 (deadline 12 Feb 2027, 12 pages, double-blind, PMLR). Question: which changes to the loop could
take RULER at 4M past SubQ's reported 92.6? I.1 lost 16.7 points with embedding + loop: cwe 7.7, fwe 2.6, qa_1 2.6,
qa_2 2.6, multivalue 1.3.

**Development only.** `experiments/search/ruler_next.py` runs on the 50 prompts stage I already used (37 at 4M, 13 at 128K),
starting from I.1's saved embedding ranking, check scores and selections. Whatever wins here is then fixed and tested on
fresh prompts (4M indices 3-4 and new seeds), which nothing has seen.

* `r8_2k`: the 8B re-reads ec2k_s's own selection (gate: same text as I.1).
* `r8_6k`: the 8B reads the checked pieces up to 6K tokens.
* `q32_2k`, `q32_6k`: Qwen3-32B (Apache-2.0, thinking off) reads the same text.
* `e16k`, `e16k_2k`: embedding search picks 16K, the 8B reads it, and its question attention narrows that to 2K (stage G's
  re-read, with embedding search in place of the Bigger Bird skim).
* Counting tool (both models): from the task text alone the model says FIND or COUNT. On COUNT, it writes `extract(text)`
  from three excerpts, the code runs over the whole text (no file, process or network access), and the model answers
  from the 50 most common items. It is scored on cwe / fwe always and wherever the router says COUNT, so false COUNTs
  count against it. Prior work: Recursive Language Models (code over the context).
* Expected: the counting tool fixes cwe and fwe if the 8B or 32B can write the extraction code; the 32B reader fixes
  some qa; the re-read gives no gain over the check. Budget: about $5 (one B200 job, CPU download).

### J.1 Development result (B200, 2026-12-21; `results/ruler_next_20261221/`, runs j1_dev + j2_fix)

Gate: the 8B re-read reproduced I.1's text on all 48 prompts it ran. j1 lost two 4M prompts (niah_multikey_1_1, _1_2) to an
out-of-memory error: Qwen's router said COUNT, its code returned whole paragraphs as items, and the answer prompt grew to
80 GB. j2 cut items to 80 characters and ended the counts prompt with a rule ("use only the program's counts, not any
example in the task; copy items exactly"): j1's answers had copied RULER's worked example in the cwe instructions. j2
re-ran cwe / fwe and the two lost prompts. Scores combine both runs (j2 where it ran). RULER average:

| system (embedding search + check, then ...) | 128K (13) | 4M (37) |
|---|---:|---:|
| 8B reads 2K (I.1 main) | 82.1 | 83.3 |
| 8B reads 2K, 8B router + 8B counting code | 89.7 | 91.0 |
| 8B reads 6K, 8B router + 8B counting code | 82.1 | 92.3 |
| 8B reads 2K, 8B router + Qwen3-32B counting code | 84.6 | 92.8 |
| **8B reads 6K, 8B router + Qwen3-32B counting code** | 76.9 | **94.1** |
| Qwen3-32B reads 6K, 8B router + 8B counting code | **97.4** | 92.3 |
| Qwen3-32B reads 6K, 8B router + Qwen3-32B counting code | 92.3 | 94.1 |
| embedding 16K -> 8B attention 2K (re-read) | 84.6 | 80.3 |

* **Counting tool:** the 8B router said COUNT exactly on cwe and fwe (6 of 50 prompts, no false COUNT); Qwen's router
  said COUNT on 14 of 37 4M prompts, so the 8B routes. The 8B's code (`text.split()`) solves cwe at 128K and 4M (1.0
  each, with the rule) but merges fwe's "word..." variants (0.67 on all 4); Qwen's code solves fwe (1.0 on all 4) and
  cwe at 4M (0.9: it wrote "expire" for "expirate"), but at 128K it copied the worked example's word list into its code
  (0.0). Time at 4M: router 0.1 s, code 0.3-2.4 s, running it 0.1-0.4 s, answer 0.2-3.2 s.
* **Reader:** Qwen3-32B helps at 128K (qa_2) but not at 4M (qa 67 either way). The 4M qa misses are not search misses:
  the gold passage was in the read on 6 of 6. One is a reasoning miss (qa_2_1), one is RULER's exact-string metric
  ("Denmark, Iceland, Norway" against "Denmark, Iceland and Norway").
* **Read size:** 6K tokens is +1.3 at 4M and -5.2 at 128K (multikey_2: a look-alike key in the longer read). Mixed.
* **The re-read** (embedding 16K, then attention 2K) loses to the check at 4M (80.3 vs 83.3): not pursued.
* Caveats: development prompts (the counts rule was written after seeing j1's answers on them); 3 prompts per task,
  cwe has 1 at 4M; 128K has 1 per task. **Not a result to quote**: the next step is to fix the method and test it on
  fresh prompts.
* Cost: about $4 (Qwen download, two B200 runs of 11 and 2 minutes of prompts).

## Stage K: attention-guided hop (plan, 2026-12-28; nothing run)

Protocol for this round (2026-12-28): Question -> Model -> Answer. Loops and embedding search are allowed; counting
tools, routers, a second LLM and prompts tuned on scored prompts are not (so stage J's counting tool is dropped).

**Problem.** Embedding + check (`ec2k_s`) is the best allowed method so far, but it searches once, with the question.
Multi-step questions fail: in BABILong qa2 ("Where is the football?") the first fact ("Mary picked up the football")
looks like the question, the second ("Mary went to the kitchen") does not, so one search never finds it.

**Idea.** Let the model's own attention pick the next search. While the 8B reads round 1's pieces, its question rows
(the last 64, layers 8-23, as stage G's re-read) attend most to the tokens it is using. Tokens it attends to that are
not in the question (here "Mary") are what it needs to know more about. Search again with them; stop when the model is
sure. No new prompt is written for the hop, and the signal is the same one Bigger Bird routes and re-reads with.

**Method (`ah`), fixed after the development round and before any fresh prompt:**
1. Round 1 = `ec2k_s` (64-token pieces, embedding top 96, Yes/No check, best 2K read), recording question attention.
2. Stop if the first answer token's margin (top-1 minus top-2 log-prob, already logged) is at least tau.
3. Else take the k = 3 most-attended 32-token blocks of the read's context (`zoom_select` scoring, no halo) whose words
   are mostly not in the question; query 2 = question + their text.
4. Embedding search with query 2 (round 1's pieces excluded), top 96, checked with the same prompt (its question field =
   query 2). Read: round 1's 2K + up to 1K of the new pieces, original order; answer.
5. Repeat 2-4 at most twice in all (3 rounds; qa3 has three supporting facts).
tau and k are the only things set on development prompts.

**Arms (same process, paired):** dense (128K only); `ec2k_s` at 2K and at 3K (more text, no hop: the control for
reading more); `prf` (query 2 = question + all of round 1's read text: is attention needed, or just feedback?);
`rand` (3 random blocks of the read instead of the most-attended); `need` (the model writes what it still needs, one
fixed prompt: the text version of the same loop); `ah` (main); `ah_always` (hop without the stop rule).

**Development (seen prompts):** BABILong qa1-qa5 at 128K, idx 0-15 (the D.1 / G.1 80), and RULER 4M (I.1's 37) for the
lookup check. Diagnostics: share of fact tokens in the read after each round; how often the chosen blocks hold a fact
or a bridge name. **Stop the stage** if the chosen blocks mostly repeat the question or round 2 adds no fact tokens on
qa2 / qa3.

**Fresh test (nothing has seen these):** BABILong idx 48-99 (D.1 used 0-15, G.2 / G.4 16-47): qa1-qa5 at 128K (260
prompts), and qa2 + qa3 at 4M (idx 48-73, 52 prompts; no dense). RULER 4M on new seeds for the lookup check.

**Declared predictions:**
* P1 (main): `ah` beats `ec2k_s` 2K on qa2 + qa3 at 128K (paired McNemar, p < 0.05), and at 4M.
* P2: `ah` beats `rand` and is at least `prf`: the attention, not just more searching, does the work.
* P3: `ah` is within noise of `need` or better, without generating a query.
* P4: on qa1 and RULER lookup `ah` loses at most 1 prompt to `ec2k_s` (the stop rule leaves easy questions alone).
* P5: `ah` beats `ec2k_s` 3K: the gain is not from reading 1K more.

**Cost (estimate):** development ~$3-5; fresh ~$15-20 (embedding arms ~1-6 s a question, dense ~6 s at 128K). Code:
`experiments/search/attn_hop.py` reusing `ruler_loop` (Embedder, check), `longmem_run.read(record=...)`, `lean_prefill.zoom_select`,
`babilong.build`; CPU tests for block picking and the stop rule before any GPU run.

### K.1-K.2 Development rounds (B200, 2026-12-28; `results/attn_hop_20261228/`, runs k1_*, k2_*; seen prompts)

`experiments/search/attn_hop.py` (+ `hop_pieces.py`, CPU tests in `tests/test_hop_pieces.py`). BABILong qa1-qa5 at 128K, idx 0-15
(80 prompts, the D.1 / G.1 set) and RULER 4M (I.1's 37). k1 used the planned signal (last 64 rows, layers 8-23, max over
32-token blocks); k2 the single last position (the one that predicts the first answer token), mean over 16-token blocks,
after k1's sweep. Round 1 (`ec2k`) reproduced I.1 exactly on RULER (83.3) and was identical in k1 and k2.

| BABILong 128K, 80 prompts | right % | facts in the read | facts a hop adds | hop query holds a fact | s / question |
|---|---:|---:|---:|---:|---:|
| embedding + check, 2K / 3K / 4K (`ec2k/3k/4k`) | 38.8 / 38.8 / 48.8 | 39 / 42 / 44% | | | 0.5 |
| + attention hop, k2 signal (`ah`, 3K) / two hops (`ah_r3`, 4K) | 42.5 / 43.8 | 46 / 48% | 1.69 / 0.69 | 78% / 50% | 0.9 / 1.4 |
| + hop with k1's signal (last 64 rows) | 38.8 | 40% | 0.41 | 28% | 1.0 |
| + DRAGIN-style query (16 most-attended tokens, k2 signal) | 36.2 | 46% | 1.69 | | 0.8 |
| + the model writes what it needs (`need`) | 43.8 | 43% | 0.79 | | 0.9 |
| + feedback: the 3 best pieces (`prf`) | 38.8 | 42% | 0.79 | | 1.1 |
| + 3 random blocks (`rand`) | 36.2 | 40% | 0.29 | 10% | 0.9 |
| dense, reads all 128K | 42.5 | 100% | | | 5.9 |
| **dense attention ranks, check, 2K / 3K / 4K (`dc2k/3k/4k`)** | **50.0 / 51.2 / 51.2** | 45 / 48 / 51% | | | 6.2 |
| + attention hop (`dah` / `dah_r3`) | 48.8 / 50.0 | 51 / 55% | 1.65 / 0.96 | 81% / 53% | 6.6 / 7.1 |

* **The signal matters a lot.** In the read, fact tokens get 43x the attention of other text from the last position
  (layers 8-23) but only 5.5x from the last 64 rows. Blocks picked by the last position hold a fact 78% of the time
  (random 10%), and its search finds 27% of the facts not yet read (`need` 21%, `prf` 16%, random 10%).
* **More facts did not become more right answers.** `ah` vs `ec2k` +6 / -3 (p = 0.51); `ah_r3` vs reading 4K with no
  hop (`ec4k`) +3 / -7; `dah` vs `dc3k` +5 / -7. qa2 / qa3 stay at 0-25% for every method: the 8B does not chain the
  facts it is given (stage G's oracle, only the facts: 50/80).
* **On RULER 4M no hop helps** (lookup: the needles are already read). `ah` 82.5, `ec2k` 83.3, `ec3k` 85.5.
* **The clearer result is the ranker:** the 8B's own attention ranks BABILong's facts better than embedding search
  (top-96 recall 53% vs 47%) and answers better after the same check and read: `dc2k` vs `ec2k` +13 / -4 (p = 0.049).
  Smaller pieces also help embedding (facts in the first 2K: 16-token pieces 54%, 64-token 38%).
* **Prior work:** DRAGIN (arXiv 2403.10081) already forms the next query from the model's attention and triggers on
  uncertainty; ATTRIEVAL (2503.09819) ranks facts by attention from chain-of-thought tokens; QRHead (2506.09944) and
  in-context reranking rank by query attention. The hop here is a variant of DRAGIN's query, not a new idea; and
  DRAGIN-style tokens find as many facts (8 tokens: 32% vs 27%).
* Verdict: not a main method (no accuracy gain over reading more, no originality). Not run on fresh prompts.
* Cost: about $8 (smoke, two dev rounds on two B200s, ~70 GPU-minutes).

## Stage L: the question in the sink (declared 2026-12-28, before any run)

Continue the Stage K protocol. Stop early if the added computation fails to improve answer quality.

**Idea.** Bigger Bird's context rows attend to the sink (first 64 tokens), a 16K window and 512 routed keys. The question
is at the end, so no context token ever sees it: the 4M tokens are read blind, and only the 256 question rows must find
the answer among every key (G.3: they find the right place, then read out the wrong key; F: the damage is in how the
context is written). Put the question also at the start, inside the sink ("Question: <q>" right after the user header,
the rest of the prompt unchanged): every token then reads the text knowing the question, at no extra cost, at any
length. For dense attention this is the known query-first prompt (Liu et al. 2023, query-aware contextualization); for a
fixed-budget sparse model the sink makes it free and reachable from every row, which dense cannot afford at 4M.

**Arms (`experiments/search/qsink.py`, same process, paired):** `fixed` / `qfixed` (Bigger Bird's own one-pass answer without /
with the question in the sink); `c2k` / `qc2k` (its question attention, last 64 rows, layers 8-23, ranks 64-token pieces
-> check top 96 -> read 2K; = stage I's `c2k_s`); `c2k_r1` / `qc2k_r1` (last position only); `c2k_l16` / `c2k_e8`
(layers 8-15 / 0-7 only: a skim that stops at layer 16 / 8 costs a half / a quarter); `ec2k` (embedding + check, the
reference); `dense` / `qdense` at 128K. Sink = 64, or the next multiple of 64 that covers the inserted question.

**Development (seen or near-seen prompts):** RULER 4M idx 0 (13 prompts; `fixed` stored from I.1, not rerun), BABILong
qa1-qa5 idx 0-7 at 128K and at 1M (40 each).

**Declared predictions:** P1 `qfixed` beats `fixed` at 4M (RULER, multikey and single_3 above all) and at 1M BABILong;
P2 `qc2k` ranks facts at least as well as `c2k` (top-96 recall); P3 `c2k_l16` loses at most 2 points to `c2k` (the
speed variant); P4 at 128K `qdense` ~ `dense` (query-first is a small effect where dense works). **Stop** the RULER job
if `qfixed` is not ahead of stored `fixed` after 6 prompts.

**Cost (estimate):** ~100 B200-minutes, ~$12.

### L.1 Development result (B200, 2026-12-28; `/vol/results/qsink/l1_*`; seen prompts)

Runs: `l1_ruler4m` (RULER 4M idx 0, 13 prompts, question-in-sink arms only; `fixed`, `c2k_s`, `ec2k_s` from I.1),
`l1_ruler128` (RULER 128K idx 0, 13), `l1_bl128` (BABILong 128K qa1-qa5 idx 0-7, 40), `l1_bl1m` (BABILong 1M, stopped by
its 60-minute limit at 15 of 40: building a 1M prompt on the CPU takes ~1 minute). `ec2k` reproduced I.1's `ec2k_s` on
all 13 RULER 4M prompts. Sink stayed 64 everywhere (the question ends by token 36-42).

| | RULER 4M (13) | RULER 128K (13) | BABILong 128K (40) | BABILong 1M (15) |
|---|---:|---:|---:|---:|
| Bigger Bird one pass: `fixed` / question in sink `qfixed` | 36.7 / **51.3** | 82.7 / 73.1 | 42.5 / 30.0 | 20.0 / 26.7 |
| dense one pass: `dense` / `qdense` | | 82.7 / 75.0 | 50.0 / 37.5 | |
| Bigger Bird ranks (last 64 rows), check, 2K: `c2k` / `qc2k` | 84.6 / 84.6 | 84.6 / 84.6 | **57.5** / 55.0 | 40.0 / 40.0 |
| ranked by the last position: `c2k_r1` / `qc2k_r1` | - / 84.6 | 84.6 / 84.6 | 55.0 / 42.5 | 26.7 / 46.7 |
| ranked by layers 8-15 / 0-7 only: `c2k_l16` / `c2k_e8` | | 82.7 / 84.6 | 50.0 / 37.5 | 53.3 / 46.7 |
| embedding + check (`ec2k`) | 85.9 | 82.1 | 35.0 | 33.3 |
| top-96 fact recall (BABILong): c2k / c2k_r1 / c2k_l16 / ec2k | | | 0.54 / **0.76** / 0.49 / 0.47 | 0.35 / **0.52** / 0.38 / 0.34 |

* **The question in the sink is not adopted.** It helps Bigger Bird's one-pass answer at 4M (+4 / -1 prompts, +15
  points: multikey_1, multikey_3, multivalue and multiquery improve), as P1 predicted, but it hurts wherever the model
  already reads well: RULER 128K (-2 / +0; variable tracking 1.0 -> 0.0 for both Bigger Bird and dense, whose prompt opens
  with a worked example the early question collides with) and BABILong 128K (Bigger Bird +1 / -6, dense +1 / -6). P4 is
  wrong. With the loop, it changes nothing (`qc2k` = `c2k` on RULER).
* **The clearest result is again the ranker:** Bigger Bird's own attention + check beats embedding + check on BABILong
  128K, +9 / -0 (p = 0.004; stage K saw the same with dense attention, +13 / -4). Seen prompts.
* The last position (r = 1) finds far more facts (top-96 recall 0.76 vs 0.54 vs embedding 0.47 at 128K; 0.52 vs 0.35
  vs 0.34 at 1M), but the answers do not follow (55.0 vs 57.5): the 8B reader is the limit, as in stage K.
* Stopping the skim at layer 16 (half the cost) keeps most of the ranking (128K: 50.0 vs 57.5, +1 / -4; RULER 128K -1
  prompt); stopping at layer 8 does not (37.5, 0 / -8, p = 0.008).
* BABILong at 1M is near the floor for every method (15 prompts; 20-53%).
* Cost: ~125 B200-minutes, about $14.

## Stage M: the model's own keys as a search index (declared 2026-12-28, before any run)

**Problem.** The 8B's attention ranks pieces better than embedding search on BABILong (K, L.1), but it needs a skim of
the whole text with the question at the end, for every question (4.5 s at 128K, 130 s at 4M); embedding search indexes
once and answers each question in about a second.

**Idea.** Skim the text once without any question and keep the keys of layers 8-23 (the index; 4.3 GB at 128K). A
question is then one short pass: the prompt's first 64 tokens and the part after the text (question, answer cue) at
their real positions, whose queries score the kept keys (softmax over them, max over heads). The keys are the model's
own, written in context (each has read its 16K window, the sink and the routed keys); the query has not read the text.
This also separates the two things the in-context score mixes: keys written in context, and a query that has read the
text (which is what a multi-hop question needs).

**Arms (`experiments/search/kindex.py`, paired), each ranking -> check top 96 -> read 2K:** `ec2k` (embedding), `c2k` / `c2k_r1`
(in-context Bigger Bird, last 64 rows / last position), `k2k_r1` / `k2k_rm` (index from a Bigger Bird skim of the text
alone; question pass last row / mean of its rows), `kd2k_r1` (index from a dense skim, 128K only).

**Development:** BABILong qa1-qa5 128K idx 0-7 (40) and RULER 128K idx 0 (13), seen prompts.

**Declared predictions:** P1 `k2k_r1` ranks better than embedding (top-96 recall) and answers at least as well on
BABILong; P2 it loses to in-context `c2k_r1` on qa2 / qa3 (the query has not read the text) and ties on qa1 / RULER;
P3 Bigger Bird's keys rank as well as dense keys (`k2k_r1` ~ `kd2k_r1`). **Worth a 4M test** only if P1 holds.
Cost: ~25 B200-minutes, ~$3.

### M.1 Result (B200, 2026-12-28; `/vol/results/kindex/m1_*`; seen prompts): the index fails where it matters

RULER 128K idx 0 (13) and BABILong 128K idx 0-3 (20; stopped there, the answer was clear). Plumbing check first (CPU,
one head): scoring kept keys from a pass over the full prompt equals the in-context softmax restricted to those keys
(max error 1e-9), so what follows is the method, not a bug.

| | RULER 128K | BABILong 128K | BABILong top-96 fact recall (qa1 / qa2 / qa3) |
|---|---:|---:|---|
| in-context, last position (`c2k_r1`) | 84.6 | 55.0 | 0.62 / 0.81 / 0.83 |
| key index, question pass last position (`k2k_r1`) | 69.2 | 15.0 | 0.04 / 0.20 / 0.11 |
| key index, mean of the question pass's rows (`k2k_rm`) | **84.6** | 25.0 | 0.12 / 0.20 / 0.12 |
| key index from dense keys (`kd2k_r1`) | 69.2 | 20.0 | 0.04 / 0.15 / 0.11 |
| embedding + check (`ec2k`) | 82.1 | 30.0 | 0.35 / 0.34 / 0.25 |

* **P1 fails.** On BABILong the index ranks facts at chance (recall 0.04-0.20 against 0.62-0.83 in context; `k2k_r1` vs
  `c2k_r1` +1 / -9, p = 0.02). For exact lookup it works (RULER 128K: `k2k_rm` 84.6, = in-context, 0.06-0.09 s per
  question after a 4.0-4.5 s index), but there embedding search already works.
* Dense keys are no better than Bigger Bird's (P3 holds): the keys are not the problem. **The query is**: the model's
  attention finds BABILong's facts only after the question position has read the text. So attention-quality search
  needs a read per question; there is no index shortcut, and Bigger Bird's skim is the cheap way to do that read.
* Not taken to 4M. Cost: ~25 B200-minutes, ~$3.

## Stage N: zoom by the last position, no check (declared 2026-12-28, before any run)

**Why.** L / M: Bigger Bird's last position ranks BABILong's facts well (top-96 recall 0.83 on qa2 / qa3), but after the
Yes/No check only about half reach the 2K read (`c2k_r1`: 0.83 -> 0.54): the check asks each piece alone whether it
helps, and a bridge fact ("Mary went to the kitchen" for "Where is the football?") does not on its own.

**Method (`experiments/search/zoom_r1.py`).** No check, no extra prompt: the model's last position (layers 8-23) picks what to
read, as stage G's loop but with K's better signal: 4M/128K skim -> 16K (32-token blocks, one either side) -> the model
reads them and picks 2K (same) -> 512 (16-token blocks); each read answers (`z16k`, `z2k`, `z512`). Also `r2k` / `r2k_16`
(the skim's ranking of 64- / 16-token pieces, best 2K read, no check). References `ec2k`, `c2k_r1`, `fixed`.

**Development:** BABILong 128K idx 0-7 (40, seen). **Declared:** P1 `z2k` beats `c2k_r1` on qa2 + qa3 and overall; P2
it keeps more fact tokens in its read than `c2k_r1`. If P1 holds: RULER 4M idx 0 (lookup must not drop) and fresh
BABILong (idx 48+). Cost: ~$1.5 for the development run.

### N.1 Development result, BABILong 128K (B200, 2026-12-28; `/vol/results/zoom_r1/n1_bl128`; 40 seen prompts)

| arm | right /40 | qa1 | qa2 | qa3 | qa4 | qa5 | fact tokens in the read |
|---|---:|---:|---:|---:|---:|---:|---:|
| embedding + check (`ec2k`) | 14 | 2 | 0 | 0 | 4 | 8 | 0.38 |
| Bigger Bird alone (`fixed`) | 17 | 3 | 1 | 1 | 4 | 8 | (all) |
| last position ranks, check, 2K (`c2k_r1`) | 22 | 6 | 2 | 2 | 4 | 8 | 0.50 |
| **last position ranks, no check, 2K (`r2k`)** | **26** | 5 | **4** | **4** | 5 | 8 | 0.63 |
| same over 16-token pieces (`r2k_16`) | 24 | 6 | 2 | 2 | 6 | 8 | 0.82 |
| zoom 16K / 2K / 512 (`z16k`, `z2k`, `z512`) | 17 / 22 / 22 | | | | | | 0.86 / 0.64 / 0.62 |

`r2k` vs `ec2k` +12 / -0 (p = 0.0005), vs `fixed` +10 / -1 (p = 0.012), vs `c2k_r1` +5 / -1 (p = 0.22). P2 holds (the read
keeps more facts without the check); P1 as declared (`z2k`) fails: the step-by-step zoom is no better than one pick
(22 vs 26); the single pick without the check is the best arm. qa2 and qa3 double (2 -> 4 of 8 each), above stage G's
oracle rate for these tasks. The 16-token pieces keep more fact tokens but answer worse (they cut sentences from their
neighbours). Seen prompts: a fresh test decides.

### N.2 Fresh test on BABILong (declared 2026-12-28, before any of these prompts ran)

**Method fixed (`r2k`, nothing changes from N.1):** Bigger Bird reads the whole prompt once; the last prompt position's
attention (max over heads of its softmax, summed over layers 8-23) scores each token; a 64-token piece scores the mean of
its 16 best tokens; the best pieces up to 2K tokens are kept in their original order with the prompt's head and tail;
the model reads that short prompt densely and answers. No check, no extra prompt.

**Prompts nothing has seen:** BABILong qa1-qa5 idx 48-63 at 128K (80), idx 48-55 at 1M (40), idx 48-51 at 4M (20). The
1M / 4M prompts are built on the CPU by `experiments/prefill/bl_build.py` into `/vol/babilong_cache` (`Item.babilong` reads them;
a save / load round trip is compared field by field before each build).

**Arms (`zoom_r1.py --dense`, paired):** `r2k` (main), `ec2k` (embedding + check), `fixed` (Bigger Bird alone),
`c2k_r1` (same ranking + check), `dense` (128K); secondary `r2k_16`, `z16k`, `z2k`, `z512`.

**Declared predictions:** P1 `r2k` beats `ec2k` at 128K (McNemar p < 0.05) and on 1M + 4M pooled (p < 0.05); P2 `r2k`
is at least `dense` at 128K; P3 `r2k` beats `fixed` at every length. **Budget:** ~$13 (three B200 jobs).

### N.1 RULER 4M development (B200, 2026-12-28; `/vol/results/zoom_r1/n1_ruler4m`; idx 0, 13 seen prompts)

| arm | all | multikey_2 | multikey_3 | qa_2 | seconds |
|---|---:|---:|---:|---:|---:|
| embedding + check (`ec2k`, = I.1 `ec2k_s` on all 13) | **85.9** | 1 | 1 | 1 | 6 |
| 64 last rows rank, check (I.1 `c2k_s`, stored) | 84.6 | 1 | 1 | 0 | 132 |
| last position ranks, check (`c2k_r1`) | 69.2 | 0 | 0 | 0 | 130 |
| last position ranks, no check (`r2k`; `r2k_16`, `z*` the same) | 66.7 | 0 | 0 | 0 | 130 |
| Bigger Bird alone (`fixed`) | 36.7 | 0 | 0 | 0 | 132 |

The last position misses the key on the two lookups with many look-alike keys: its top 96 pieces hold the gold piece
0 times on multikey_2 / multikey_3 (and its 16K zoom none of the gold tokens), where the 64 question rows put it first
(I.1). On BABILong it was the other way (top-96 recall 0.76 vs 0.54, L.1). `r2k` beats `fixed` (+5 / -0, p = 0.06) but
not `ec2k` (+1 / -3) here, and at 4M it costs the 130 s skim against embedding's 6 s.

### N.2 Result: BABILong 128K, fresh (B200, 2026-12-28; `/vol/results/zoom_r1/n2_bl128`; idx 48-63, 80 prompts)

| arm | all | qa1 | qa2 | qa3 | qa4 | qa5 | fact tokens read | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **last position ranks, no check, 2K (`r2k`)** | **50.0** | 62.5 | **31.2** | 25.0 | 50.0 | 81.2 | 0.60 | 4.4 |
| zoom 16K -> 2K (`z2k`) / -> 512 (`z512`) | 53.8 / 50.0 | 56.2 / 62.5 | 18.8 / 12.5 | 56.2 / 43.8 | 43.8 / 37.5 | 93.8 / 93.8 | 0.64 / 0.60 | 4.9 |
| `r2k_16` | 48.8 | 50.0 | 31.2 | 37.5 | 43.8 | 81.2 | 0.77 | 4.4 |
| embedding + check (`ec2k`) | 35.0 | 56.2 | 0.0 | 0.0 | 37.5 | 81.2 | 0.35 | 0.7 |
| last position ranks, check (`c2k_r1`) | 33.8 | 50.0 | 6.2 | 0.0 | 43.8 | 68.8 | 0.45 | 4.7 |
| dense, everything (`dense`) | 32.5 | 43.8 | 0.0 | 0.0 | 31.2 | 87.5 | (all) | 5.8 |
| Bigger Bird alone (`fixed`) | 25.0 | 18.8 | 0.0 | 0.0 | 37.5 | 68.8 | (all) | 4.3 |

All three predictions hold at 128K: P1 `r2k` vs `ec2k` +18 / -6 (p = 0.023); P2 `r2k` vs `dense` +17 / -3 (p = 0.003,
better than dense, not only equal); P3 `r2k` vs `fixed` +22 / -2 (p < 0.001). `z2k` (not a main arm) is level with
`r2k` (+9 / -6). Reading 2K tokens chosen by the model's own attention answers better than reading all 128K.

**The 1M and 4M jobs were lost to a bug, and cost ~12 B200-hours (~$75).** `Item._babilong` took the question from the
first "Question: " anywhere in the prompt. 11 of the 60 cached 1M / 4M prompts (3 of 40 at 1M, 8 of 20 at 4M) have that
string in a filler book, whose sentences are joined without newlines, so the "question" was the rest of the context
(0.6-17.6M characters). `ec2k`'s check prompts then held millions of tokens, and both jobs sat on one prompt until the
6-hour function limit (n2_bl1m finished 1 prompt, n2_bl4m none). Not affected: every 128K record (160 checked, questions
up to 43 characters), L.1's 15 1M prompts, RULER. Fixed 2026-12-29: the question is read after "</context>" (cached
prompts re-read it from their tail; `experiments/prefill/bl_qcheck.py` checks all 60 against the bAbI samples), a question over
500 characters raises, and `zoom_r1.py` ends itself `--hard-minutes` after its start (default max-minutes + 20) even
inside a prompt.

### N.3 1M rerun, and one ranking for lookups and reasoning (declared 2026-12-29, before any run)

**Why.** N.1 RULER / N.2: the last position (`r2k`) wins on BABILong reasoning but misses the key on look-alike lookups
at 4M, where the 64 question rows find it. **New arms, no new pass:** `q2k` (rank by the 64 last rows, no check, 2K) and
`u2k` (the two rankings taken in turn without repeats, `ruler_pieces.merge`, 2K, no check): each signal gets half the
budget; nothing is tuned.

**Runs.** `n3_bl1m`: BABILong 1M idx 48-55 (40, as declared in N.2; with the fix). `n3_ruler4m`: RULER 4M idx 0 (13;
development for `q2k` / `u2k`, seen by the others). Later, only if they hold: BABILong 4M idx 48-51 (20, N.2's) and a
fresh RULER 4M set (idx 3).

**Declared predictions:** N.2's P1 and P3 at 1M (`r2k` beats `ec2k` and `fixed`); P4 `u2k` is within 1 prompt of the
better of `r2k` / `q2k` on each run and reaches `ec2k` on RULER 4M (>= 80); P5 `q2k` gets multikey_2 / multikey_3 at 4M.
**Budget:** ~$7 (two B200 jobs, hard stops at 60 minutes each).

## Stage O: embedding cuts to 128K, the model's attention picks 2K (declared 2026-12-29, before any run)

**Why.** N: the 2K that Bigger Bird's own attention picks beats reading everything at 128K, but at 1M-4M the pick
needs a skim of the whole text (33 s at 1M, 130 s at 4M; embedding + check: 3-6 s) and finds few facts at 1M (n3_bl1m
partial: top-96 recall 0.2-0.3 for every ranker). Embedding search is cheap and its top 96 miss facts, but a much
larger cut may keep most of them.

**Method (`experiments/search/ezoom.py`).** Embedding search (bge-base, as `ec2k`) keeps the best 64-token pieces up to 128K
tokens, in their original order with the prompt's head and tail; Bigger Bird reads that once (`e128` answers from it);
its last position (`e_r2k`), 64 last rows (`e_q2k`) or both in turn (`e_u2k`, main) pick 2K as in N.3; the model reads
the 2K densely and answers. No check, no extra prompt. 128K is not tuned: it is the length N.2 tested the pick at.
`ec2k` runs in the same process and must equal N's on the same prompts.

**Runs.** `o1_bl1m`: BABILong 1M idx 48-55 (40; paired by name with `n3_bl1m`'s whole-text arms). `o1_ruler4m`: RULER
4M idx 0 (13, development). Only if they hold: BABILong 4M idx 48-51 (20) and RULER 4M idx 3 (13, fresh).

**Declared predictions:** P1 the cut keeps >= 80% of BABILong's fact tokens at 1M on average, and the gold on >= 12 of
13 RULER 4M prompts. P2 `e_u2k` is within 2 prompts of `u2k` (whole-text skim) at 1M and on RULER 4M, at under half
its time. P3 `e_u2k` beats `ec2k` on BABILong 1M and is within 1 prompt of it on RULER 4M. P4 under 20 s per question
at 4M. **Budget:** ~$3 (two short B200 jobs, hard stop 40 minutes each).

### O.2 Fresh test (declared 2026-12-29, after O.1 and before any of these prompts ran with the cut)

**Method fixed (`e_u2k`, nothing changes from O.1):** embedding search cuts the text to its best 128K tokens (64-token
pieces, original order, with head and tail); Bigger Bird reads the cut; its last position's and its 64 last rows'
rankings (layers 8-23, max over heads, a piece = mean of its 16 best tokens) are taken in turn up to 2K tokens; the
model reads those 2K densely and answers. No check, no extra prompt.

**Prompts:** RULER 4M idx 1-3 (37; idx 1-2 have I.1's stored `fixed`, `c2k_s`, `ec2k_s`; idx 3 never ran); BABILong
128K idx 48-63 (80; N.2's prompts, where the cut keeps nearly everything, so `e_u2k` is `u2k`, which never ran there);
BABILong 4M idx 48-51 (20, never ran: N.2's job was lost).

**Declared predictions:** P1 RULER 4M: `e_u2k` within 1 prompt (net) of `ec2k` or above it, beats `fixed` (p < 0.05,
idx 1-2), under 20 s per question. P2 BABILong 128K: `e_u2k` beats `ec2k` and `dense` (each p < 0.05). P3 BABILong 4M:
`e_u2k` >= `ec2k` (20 prompts: no significance expected). **Budget:** ~$4 (three B200 jobs, hard stops 45-50 minutes).

### N.3 / O.1 / O.2 results (B200, 2026-12-29; `/vol/results/zoom_r1/n3_*`, `/vol/results/ezoom/o1_*`, `o2_*`)

`ec2k` in the stage O jobs equals stage N's on every shared prompt (133 of 133; and I.1's `ec2k_s` on RULER idx 1-2, 24 of 24), and on the 39 BABILong 128K prompts the
cut keeps whole, `e_r2k` / `e128` equal `r2k` / `fixed` token for token.

| | BABILong 128K (80) | BABILong 1M (40) | BABILong 4M (20) | RULER 4M dev idx 0 (13) | RULER 4M fresh idx 1-3 (37) |
|---|---:|---:|---:|---:|---:|
| dense, everything | 32.5 | (fails: 1/9, C) | (cannot run) | (3/16, C.5) | |
| Bigger Bird alone (`fixed`) | 25.0 | 2.5 | | 36.7 | 32.9 (idx 1-2, 24) |
| embedding + check (`ec2k`) | 35.0 | 20.0 | 20.0 | **85.9** | **90.1** |
| whole-text pick: last position (`r2k`) | **50.0** | 20.0 | | 66.7 | |
| whole-text pick: 64 rows (`q2k`) / in turn (`u2k`) | | 22.5 / 27.5 | | 84.6 / 82.1 | |
| **cut to 128K, then pick in turn (`e_u2k`)** | 45.0 | 35.0 | 30.0 | 82.1 | 87.4 |
| cut, then last position / 64 rows (`e_r2k` / `e_q2k`) | 41.2 / 36.2 | 35.0 / **40.0** | 20.0 / **35.0** | 82.1 / 82.1 | 87.4 / 87.4 |
| Bigger Bird reads the cut and answers (`e128`) | 27.5 | 12.5 | 15.0 | 78.2 | 81.3 |
| fact tokens kept by the cut | 0.999 | 0.579 | 0.397 | gold in cut 9/13 | 31/37 |
| seconds per question (`e_u2k` / whole-text pick / `ec2k`) | 4.8 / 4.4 / 1.0 | 5.9 / 33.6 / 1.9 | 10.6 / - / 6.1 | 11.9 / 130.8 / 7.5 | 9.2 / - / 5.1 |

Predictions. N.3: N.2's P1 fails at 1M (`r2k` = `ec2k`, 20.0 each, +5 / -5); P3 holds (`r2k` vs `fixed` +7 / -0, p =
0.016); P4 holds (`u2k` 27.5 vs the better single 22.5 at 1M; 82.1 vs 84.6 on RULER, -0.33 prompt; >= 80); P5 holds
(`q2k` gets multikey_2 and multikey_3 at 4M, where `r2k` gets neither). O.1: P1 fails (the cut keeps 58% of the fact
tokens at 1M, not 80%); P2 holds (`e_u2k` vs `u2k` +6 / -3 at 1M, 0 / 0 on RULER, at 1/6 and 1/11 of the time); P3
`e_u2k` vs `ec2k` at 1M +8 / -2 (p = 0.11, not significant); P4 holds (12 s at 4M). O.2: P1 holds at its edge
(`e_u2k` vs `ec2k` net -1.0 of 37; vs `fixed` +16 / -0, p < 0.001; 9.2 s); **P2 fails** (128K: vs `ec2k` +18 / -10,
p = 0.19; vs `dense` +16 / -6, p = 0.052); P3 holds (4M: 30.0 vs 20.0, +2 / -0).

* **What holds.** Cutting with embedding search before the model's attention picks is as good as picking from the
  whole text at 1M and 4M (better at 1M: +3 net for `u2k`, +6 / +7 for the single signals) at 1/6 (1M) to 1/14 (4M) of
  the time: 9-12 s per question at 4M against 131 s, with the 8B never reading the 4M text. On lookups it matches
  embedding + check within a prompt; on BABILong it is ahead at every length (fresh, pooled after the fact over 128K +
  1M + 4M: +28 / -12, p = 0.016; not a declared test).
* **What does not.** At 128K the whole-text pick (`r2k`, 50.0) stays the best arm. The cut there drops only the 2-3%
  of least-relevant text, on 41 of 80 prompts, and that alone changes 15 of their answers (net -7 for `e_r2k`): the
  attention pick is sensitive to small edits of its input, so single-run differences of a few prompts are not reliable.
  At 1M-4M every method stays low on BABILong (<= 40%) because the cut keeps only 40-58% of the fact tokens and the 2K
  read keeps 13-23%: the filler books mention the same names (wrong answers come from the books).
* **Two signals, opposite failures** (N.1 RULER, N.3): the last position finds BABILong's bridge facts (128K: 50.0 vs
  embedding 35.0) but misses look-alike keys at 4M (multikey_2 / multikey_3: 0 of 2); the question's own 64 rows find
  those keys (2 of 2) and do worse on bridge facts. Taking them in turn costs nothing and is never far below the
  better one.
* **Prior work.** The last-position pick is GemFilter's (early-layer last-query attention, re-run on the kept tokens;
  arXiv 2409.17422); the question-row pick is close to QRHead's re-ranker (query-token attention of selected heads,
  which also beats full context on multi-hop; arXiv 2506.09944); ATTRIEVAL (arXiv 2503.09819) retrieves facts by
  attention on BABILong. New here: the two signals together with their opposite failure modes, run at 1M-4M on one
  GPU without head selection or labelled data, and the cut that makes it ~10 s at 4M.
* Cost today: ~$16 of runs, plus ~$75 lost on the two N.2 jobs (bug above).
* **Correction (2026-12-29): the RULER columns above are means over prompts, not RULER's average.** RULER's own
  average weights the 13 tasks equally (as I.1 does), and cwe has 1 prompt against 3 for the others. With tasks weighted
  equally: fresh idx 1-3 (37) `ec2k` 85.5, `e_u2k` 82.9, `e128` 77.1; on I.1's 37 prompts (idx 0-2) `e_u2k` 79.5 against
  `ec2k_s` 83.3, `c2k_s` 84.6, `z16k_2k` 80.0, `fixed` 32.5. (Idx 0 has one prompt per task, so the dev column is
  unchanged.) So on lookups cut + pick is 2.6-3.8 points behind embedding + check, not tied; the loss is qa_2 (1 of 3
  prompts) on the fresh set.

## Stage P: does stage F hold on a second model family? (declared 2026-12-29, before any run)

The proposed paper pairs two ideas. A = stage F's finding (full attention fails at extreme length
because the text's own tokens read too much filler), B = stage O's cut + pick. A rests on 8 prompts and one checkpoint, so
it is tested first; B's fixes and the GemFilter comparison run only if it holds.

* **Model:** Qwen2.5-7B-Instruct-1M (another family: other training data, tokenizer, width and head count; RoPE base 1e7,
  no scaling). Dense attention only; Bigger Bird is not involved. Code: `bigger_bird/attention/dilute_second.py`.
* **Prompts:** stage F's generator (niah_multikey_1, four needles, depth 0.5, seed 42). Main prompts idx 0-15; the gate
  uses idx 16-19 only.
* **Length:** the longest of ~1M / 512K / 256K tokens at which plain dense gets 4 of 4 gate prompts. If none, stop: a
  model that fails without any change cannot show the effect.
* **Factor:** D = the power of two that makes D x tokens ~ 8M (stage F: 8 x 1M).
* **Arms:** `base`; `ctx` (far filler x D for every row but the last 256); `q` (last 256 rows + answer only); new:
  `needle` (only the four needle sentences' rows) and `filler` (`ctx` without those rows), which say whose
  representation breaks; `s4` (positions x 4) only if 4 x tokens is inside the trained length.
* **Predictions:** P1 (main) `ctx` loses prompts that `q` keeps (exact McNemar p < 0.05). P2 `q` loses at most 2 of 16
  against `base`. P3 `s4`, if run, loses at most 2. No prediction for `needle` against `filler`.
* **If P1 fails**, A is reported as a finding about one checkpoint and the paper's main claim is reconsidered.
* Budget: $20 at most (B200; the job stops starting prompts at 100 minutes).
* **On hold (2026-12-29):** B took priority to conserve the compute budget. No GPU time was used; Qwen's weights are on the
  volume and the prompts are partly built (CPU).

## Stage Q: one method that is good on every axis (declared 2026-12-29, development, seen prompts)

Test passage selection across all four benchmarks (BABILong 128K / 1M,
RULER 4M, LongMemEval, speed at 4M). Budget for development: ~$10.

**Free look at stored answers first** (no GPU; N / O records). Choosing between finished answers of several pickers by the
model's confidence or by vote is not reliable (best rule differs per set; most rules land below the best single picker).
What decides is the read: on BABILong 1M + 4M, reads with no fact are right 0 of 189 times, reads with every fact 57%
(1M, 21 of 37) and 80% (4M, 4 of 5). At 1M-4M the loss is in finding.

**Method (`experiments/search/hopcut.py`).** (1) The cut scores 16-token pieces (stage K: small pieces rank facts better) but keeps
each with one neighbour either side, so sentences stay whole. (2) Hop: the 8 small pieces the skim's last position
attends to most become the next search's examples (nearest in embedding space). `g`: the skim's best 8K + the 8K nearest
to the examples, read densely, then 2K by that read's attention. `h`: a second 128K cut, half by the question, half by
the examples, skimmed again. Each ends in stage O's 2K pick in turn (`_u2k`) or stage G's 16K -> 2K (`_z2k`).
Control for the attention's part: the same second cut with the search's own top 8 as examples (`cut_prf`, recall only).

**Order and stops:** BABILong 1M idx 48-55 first (40 prompts seen by N.3 / O.1). Go on to RULER 4M, 128K and 4M only if
fact recall of a new cut is clearly above stage O's 0.58 and a new arm answers better than `e_u2k`. Whatever wins is
fixed, then tested on fresh prompts against `ec2k`, `e_u2k` and `z2k`.

### Q result: stopped at 10 of 40 prompts by its own rule (B200, 2026-12-29; `/vol/results/hopcut/q1_bl1m`)

* No new cut finds more facts (share of fact tokens in the 128K cut): stage O's 0.597; 16-token pieces 0.584, with
  neighbours 0.560; second cut from the model's attention 0.521, from the search's own top 8 0.570. Only 29% of the
  attention's example pieces hold a fact.
* No arm answers better (10 prompts): `ec2k`, `e_u2k`, `e_z2k`, `g_z2k` 30; `p_*`, `h_*` 20. Dropped. Cost ~$1.

**Free study: what a plain keyword search finds** (laptop, 14 of the same BABILong 1M prompts; recall of the facts that
*decide* the answer, by rules on bAbI's templates, tasks weighted equally).

| ranked list | 1K | 2K | 4K | 16K |
|---|---|---|---|---|
| BM25 over 64-token pieces | 0.62 | 0.68 | | |
| BM25 over sentences | 0.84 | 0.84 | 0.84 | 0.84 |
| the same + a second BM25 search with the 5 heaviest words of the first one's top 5 sentences | 0.93 | 0.93 | 0.94 | 0.94 |

* The first search misses bridge facts ("John moved to the bathroom" for a football question); the second one gets most.
* Caution: bAbI's few names and objects are rare in the filler books, which favours keyword search. 14 prompts, seen.
  G.4's keyword control at 128K (32-token blocks) was weak (34 of 82), so the unit (whole sentences) seems to matter.

## Stage R: search twice, then re-read (declared 2026-12-29, before any run; development on seen prompts)

**Method (`experiments/search/hybrid.py`, `experiments/search/keyword.py`).** Two standard searches over the text, keyword (BM25, sentences)
and embedding (bge-base, 64-token pieces), then a second keyword search with the 5 heaviest words of what was found.
Lists are read in turn, one span each, until the budget. The 5 sentences the second search starts from come either from
the search itself (`prf`, a textbook baseline) or from the model's own attention while it reads the first 4K (`att`).
16K reads are narrowed to 2K by stage O's pick. No check, no written query, no per-task setting.

* This round adds keyword search to the earlier embedding and rereading pipeline.
* Bigger Bird's skim is not used. If this wins, Bigger Bird's role on these axes is only as the long-text baseline.
* **Development:** BABILong 1M idx 48-55 (40), RULER 4M idx 0 (13), then BABILong 128K idx 48-55 (40): all seen, paired
  with stored `ec2k`, `e_u2k`, `z2k`. No skim, so ~10-20 s a prompt; expected cost $3-6.
* **Go on if** one arm beats `e_u2k` on BABILong 1M and is within 3 points of `ec2k` on RULER 4M. That arm is then fixed and
  tested on fresh prompts. `att` is kept only if it beats `prf`; otherwise the simpler one is used.

### R.1 Development round 1, BABILong 1M (B200, 2026-12-29; `/vol/results/hybrid/r1_bl1m_ruler4m`; 40 seen prompts)

`att16k_u2k` 57.5 (2.9 s a prompt) against `e_u2k` 35.0, `z2k` 30.0, `ec2k` 20.0, Bigger Bird alone 2.5; 11 won / 2 lost
against `e_u2k`. The second search carries most of it: `ke2k` 30.0 -> `prf2k` 47.5 / `att2k` 47.5 (7 won, 0 lost).
So far the attention-chosen search is no better than the search's own (`prf`), and the control that would say whether
attention helps at 16K was missing. **Round 2 (declared before running, same prompts; `--round2`):** `ke16k_u2k`,
`prf16k_u2k` (that control), `loop16k_u2k` (a third search from the 16K read's attention), `mix16k_2k` (2K from attention
and keyword lists in turn); also BABILong 128K idx 48-55. The simplest arm within 2 prompts of the best on both is fixed.

### R.2 Development round 2 and what is fixed (2026-12-29; `r2_bl128` 40 prompts, `r2_bl1m` 32 of 40 when fixed)

| BABILong, % right | `ec2k` | `e_u2k` | `z2k` | `prf2k` | `ke16k_u2k` | `prf16k_u2k` | `att16k_u2k` | full attention |
|---|---|---|---|---|---|---|---|---|
| 128K (40) | 35.0 | 45.0 | 55.0 | 42.5 | 47.5 | 52.5 | 55.0 | 30.0 |
| 1M (32) | 22.9 | 35.7 | 26.2 | 41.0 | 32.4 | 53.3 | 57.1 | not run |

* Both parts are needed at 1M: without the second search 32.4, without the narrowing 41.0, with both 53.3.
* A third search (`loop16k_u2k`) and mixing keyword lists into the 2K (`mix16k_2k`) do not help. Dropped.
* Whose words start the second search, the model's attention (`att`) or the search's own top sentences (`prf`), makes no
  clear difference (4 won / 3 lost at 128K, 3 / 2 at 1M). By the rule set before the run the simpler one is the method.
* RULER 4M idx 0 (13 prompts): every lookup task 100; mean 82.1 (`prf2k`) / 79.5 (`att16k_u2k`) against `ec2k` 85.9; the
  difference is one yes/no question (qa_2) and one word of fwe.

### R.3 Fresh test (declared 2026-12-29, before any of these prompts ran with the method; nothing changes after this)

* **Method: `prf16k_u2k`.** Keyword + embedding search -> second keyword search with 5 words of the first one's top 5
  sentences -> the best 16K tokens -> the model reads them, its attention picks 2K -> the model reads those and answers.
  Also reported: `att16k_u2k` (the model's attention starts the second search), `ke16k_u2k` (no second search), `ke2k`.
* **Prompts:** BABILong 1M idx 56-71 (80, never used); BABILong 128K idx 56-71 (80; 56-63 were used by stage N / O arms,
  not by this method) with full attention; RULER 4M idx 1-3 (37; used by O.2 for other arms, whose answers are the pairs);
  LongMemEval, stage H's 90 questions (never used by this method), graded blind; BABILong 4M idx 56-63 (40, never used).
* **Main tests** (exact McNemar): against `ec2k` and `e_u2k` at 1M, against full attention at 128K. Lookups: RULER 4M mean
  within 3 points of `ec2k`; LongMemEval within 3 questions of `ec2k` (68 of 90).
* If it passes, GemFilter runs on the 1M prompts idx 56-63 (~$8). Expected cost of this test: ~$13.

### R.4 Result of the fresh test (B200, 2026-12-29; `results/hybrid_20261229/`): 3 of 4 targets met

| % right | method `prf16k_u2k` | attention starts search 2 `att16k_u2k` | no search 2 `ke16k_u2k` | no narrowing, no search 2 `ke2k` | cut + pick `e_u2k` | embedding + check `ec2k` | full attention |
|---|---|---|---|---|---|---|---|
| BABILong 1M, 80 fresh | **47.5** | 42.5 | 33.8 | 32.5 | 35.0 | 27.5 | not run |
| BABILong 128K, 80 | **50.0** | 46.2 | 45.0 | 40.0 | (45.0 on idx 48-63) | 35.0 | 35.0 |
| RULER 4M, 37, tasks equal | **86.3** | 85.5 | 83.8 | 85.5 | 82.9 | 85.5 | not run |
| LongMemEval, 90, graded | 67.8 | 62.2 | 66.7 | 71.1 | not run | **75.6** | 48.9 |

* **1M (met):** 19 won / 3 lost against `ec2k` (p < 0.001), 14 / 4 against `e_u2k` (p = 0.03), 13 / 2 against the same without
  the second search (p = 0.007). 2.8 s a prompt, searches included.
* **128K (met):** 18 / 6 against full attention (p = 0.02), 0.9 s against 5.8 s; 16 / 4 against `ec2k` (p = 0.01).
* **RULER 4M (met):** 86.3 against 85.5: level. Every needle and variable-tracking task 100; cwe 0 (needs counting).
* **LongMemEval (missed):** 61 of 90 against `ec2k`'s 68 (3 won / 10 lost, p = 0.09; the target was within 3), well above
  full attention's 44 (20 / 3, p < 0.001) and level with reading only the evidence turns (62). It keeps less evidence (0.83
  against 0.93 of the evidence tokens), mostly on questions that add up several chats. The 72 answers not graded in
  stage H were graded with the official rubric. The first sheet held only the method's answers, so the grader knew
  which arm had produced them.
* **The model's attention is not a better start for the second search** than the search's own top sentences (1 won / 5 lost at
  1M, 1 / 4 at 128K, 4 / 9 on LongMemEval). What attention does add is the 16K -> 2K narrowing.
* **GemFilter at 128K** (published; `gem_bl128`, idx 48-63, 80 prompts, half of them the method's development prompts): as
  published 26.2, at 2K 31.2, at 2K with the question always kept 37.5; the method 51.2 on the same prompts. On the 40 that
  are fresh for the method: 25.0 / 30.0 / 37.5 against 50.0 (13 / 3, p = 0.02; 12 / 4, p = 0.08; 10 / 5, p = 0.30).
* **Caution.** bAbI's few names are rare in the filler books, which favours keyword search; `ke2k` without anything else is
  level with `ec2k` at 1M (8 / 4), so the gain is the second search with the narrowing, not keywords alone. Each part is
  known (hybrid search, pseudo-relevance feedback, attention-based selection); the combination and the finding that reading
  less after finding more is what helps are ours to claim, after a proper prior-work search.

**BABILong 4M** (`f_bl4m`, idx 56-63, 40 prompts never used; no target was declared): method 32.5, `att16k_u2k` 45.0, `ke16k_u2k`
25.0, `ke2k` 22.5, `ec2k` 25.0. The method is ahead of `ec2k` but not clearly (6 won / 3 lost, p = 0.51), so its lead shrinks
from 1M to 4M. Here the attention-started second search is the better one (6 / 1 against the method, p = 0.12; 10 / 2 against
`ec2k`, p = 0.04), the reverse of 1M (1 / 5) and 128K (1 / 4): over the three lengths 8 / 10, no difference. The method stays
as declared; choosing the variant per length from these prompts would be tuning on the test. 9.5 s a prompt, 9 s of it indexing.

**GemFilter at 1M** (`gem_bl1m`, idx 56-63, 40 prompts fresh for every arm): as published 20.0, at 2K 17.5, at 2K with the
question always kept 25.0; the method 45.0 on the same prompts (13 won / 3 lost, p = 0.02; 12 / 1, p = 0.003; 10 / 2, p = 0.04).
117 s a prompt against 2.8 s: its filter runs full attention through 14 layers. It keeps 13-16% of the facts, the method 52%.
This is our implementation from the authors' code, run on Nemotron-8B-UltraLong; they do not report 1M.

Cost of stages Q and R today: ~3.0 h of B200, ~$19, $8.5 of it GemFilter at 1M. No GPU job is left running.
* **Prompt caveat (found 2026-12-30, checked against `babilong/prompts.py` in booydar/babilong):** our BABILong prompt is not
  the official one, in every stage. It has no worked examples (official: 2-3 per task), ends in our "Answer with a single
  word.", and qa4 / qa5 are reworded; qa5 also has a line of ours, "Pay attention to who gave which item to whom." All arms
  read the same prompt, so comparisons between them stand; comparisons with published BABILong scores are not like for like.
  Use the official prompts in the paper's final runs. RULER and LongMemEval use the official prompts.

## Stage S. Following a name to a missing article (2026-12-30)

See [the protocol, results and launch replay](../experiments/atlas/ATLAS.md). On 256 fresh HotpotQA questions over an external archive of 371M tokens, a question-conditioned attention pass found both supporting titles in a two-article final prompt 118 times, versus 99 with the same lexical ranking features alone (paired p = 0.0043). The exact-answer change from 106 to 114 was inconclusive. An eight-article lexical rule got 116 with no attention probe. All jobs stopped at an estimated $2.66 for this round.

## Stage T. Sharing the first article (2026-12-30)

[Protocol, paired results and reproduction](../experiments/atlas/ATLAS_T.md) · [Comparison figure](figures/atlas-t.html).
Isolating articles did not beat the matched word rule on 512 new questions. On the next 512, letting
each article read the first hit recovered 331 supporting pairs versus 318 with isolation (p = 0.0072),
but only four more exact answers (228 vs 224, p = 0.50). The full probe got 238. The shared probe kept
50.9% of full causal token pairs with no clear probe speedup. **CPU indexing** cut median search-through-answer
time from 254 to 164 ms with the same shared-first reader (64 warm queries, one B200, 371M external tokens).
All eight jobs stopped; estimated Stage T compute $3.94.

## Stage U. Search or count at 4M (2026-12-30)

[Protocol, results and reproduction](../experiments/dual_memory/STAGE_U.md) · [Score and timing chart](figures/stage-u.html).
On 104 fresh RULER prompts (eight per task), Stage R scored 83.73. Adding
a word counter raised it to **93.03** and cut mean time from 9.38 to
7.80 s. The entire gain came from 16 frequency questions. The planned
shared-block reader with looping and counts scored 92.07. The extra loop
improved none of the 88 retrieval scores. Sparse attention cut median
selection time from 406 to 261 ms against a matched full probe. This is a
tool-assisted pilot on a frozen Nemotron 8B. Modal reported $5.17 for all
six apps, including prompt generation and smoke tests. All stopped.

## Stage R follow-up (2026-12-31) — wider retrieval with Bigger Bird v3

**Question.** If the search keeps more of the story, can v3 find better evidence for the final 2K read?
Stage O used embeddings alone. Here we keep Stage R's two searches, including the second BM25 query.

**Development protocol.** Reuse the 40 custom BABILong 1M prompts from R.1 (qa1–5, indices 48–55).
These are separate from R.4's 80 evaluation prompts. Use one frozen Nemotron UltraLong 8B 4M on a B200.
Build the three ranked lists once per document with Stage U's deterministic tie breaking. Take spans in turn
up to 16,384, 65,536 and 131,072 document tokens. The prompt frame and question are extra. Restore document
order and verify that each wider selection contains the smaller one.

**Decision before inference.** For each prompt, measure the fraction of tokens from the inserted bAbI
sentences that the selection retained. This includes irrelevant story sentences. A complete story retains
every such token. Run the wider selection if the mean rises by at least five percentage points or at least
two more stories are complete. Test 64K against 16K first. If it qualifies, test 128K against 64K. Otherwise
test 128K against 16K. Compare the first qualifying width with full attention on the identical selection.
Use the same set of methods for every question, with order shuffled deterministically per question.

**Reading.** Collect the last-token and last-64-token attention signals from layers 8–23 in one pass.
Stop after layer 23 since later layers cannot change the ranking. The v3 pass uses Stage O's 16K window,
64 sinks, 512 routed positions and 256 exact final queries. All methods interleave the two rankings and
use full attention on up to 2,048 selected document tokens plus the frame to answer. Score the first
answer-vocabulary word as in Stage R. Record recall again on the final selection.

**Timing.** Charge each method its share of the pipeline as if run alone, including the entire index and
search time, selection, and the final read with CUDA graph capture. Exclude data loading, warmup, model
loading and grading. Compare times within this pilot. R.4's timing omitted graph capture.

**Results.** Mean story-token recall at 16K, 64K and 128K was 64.42%, 69.70% and 74.47%.
Complete stories rose from 8 to 9 to 10 of 40. The 5.28-point increase at 64K qualified.
The next increase was 4.77 points and one story, so 128K stopped after retrieval.

| First read | Correct | Final story-token recall | Mean selection s | Mean total s | Median total s |
|---|---:|---:|---:|---:|---:|
| 16K full | 21/40 | 48.29% | 0.309 | 2.588 | 2.551 |
| 64K v3 | 18/40 | 35.90% | 1.639 | 3.964 | 3.834 |
| 64K full | 19/40 | 34.42% | 1.563 | 3.899 | 3.857 |

* Against 16K full, 64K v3 gained 3 and lost 6 (two-sided exact McNemar p = 0.508).
  The 64K full control gained 3 and lost 5 (p = 0.727). At a matched 64K, v3 gained 1 and lost 2 (p = 1).
  One v3 question took 8.07 s. The small mean speed difference between the 64K readers reverses at the median.
* On the 13 questions where 64K retrieved extra story tokens, v3 gained one correct answer and lost one
  against 16K full. On the other 27 it gained two and lost five. These are exploratory splits.
  Both wider readers retained less story text at 2K. Check the narrowing step before widening the search again.
* All 40 baseline responses matched R.2's completed archive verbatim. The R.2 decision above was made after
  32 questions. Regrading all 120 saved answers against the pinned dataset reproduced every score.
* Modal tag `wide_bl1m_dev1`, one B200, 309 s in the runner, $0.74 before credits.
  [Runner and reproduction](../experiments/search/README.md#wider-first-read-on-babilong-1m) ·
  [Scores and timings](../experiments/search/results/wide_bl1m_dev.json).

## Stage V: the model asks for what is missing (2027-01-01)

**Question.** Stage R searches with the question's words. If the model reads the kept 2K, says what is still missing and
searches again, does it answer more questions, and at what cost? This settles which method the final benchmark runs use,
so that they only run once.

**Method** (`experiments/search/reason_loop.py`). `main` is Stage R unchanged. One round of the loop adds three steps:

1. **Note.** The model reads the kept 2K and writes three lines: the facts it has, what is missing, and a sentence it
   would expect the missing passage to say.
2. **Search.** Stage R's search runs again with that sentence as the query, on the same index.
3. **Re-read.** The kept 2K and the new hits fill a 16K read, and the attention keeps 2K again. Sentences that the note
   restates always stay.

Every final read has at most 2,048 tokens plus the prompt's own frame, with full attention. The note prompt is the same for
every benchmark. Nothing sees an answer, a fact position or the name of a benchmark.

| Name | What the final answer sees |
|---|---|
| `main` (A) | Stage R's 2K |
| `loop1` (B), `loop2` (C) | The 2K after one or two rounds, in the same prompt as `main` |
| `main_notes` | `main`'s evidence and the model's note, no new search |
| `loop1_notes`, `loop2_notes` | The loop's evidence and the notes, which use up part of the 2K |
| `story`, `story_notes` | BABILong only, a ceiling: every story sentence and no filler |

### V.1 Development round (B200; `/vol/results/reason_loop/v1_dev`, `v2_dev`; 44 seen questions, one round)

BABILong 128K indices 0-3 and 1M indices 4-7 (30 questions), RULER 128K index 0 (10 tasks), LongBench v2 positions 30 and
32-34 of Exp 20's shuffled order (4). Two choices were open: the wording of the note prompt, and whether the 2K pick also
sees the notes.

| Variant of `loop1` | Questions | Score | `main` on the same | Won / lost |
|---|---:|---:|---:|---:|
| **Expected sentence, pick sees the question only** | 44 | **59.1** | 59.1 | 2 / 2 |
| Expected sentence, pick also sees the notes | 44 | 54.5 | 59.1 | 4 / 6 |
| Short search query, question only | 15 | 53.3 | 60.0 | 0 / 1 |
| Short search query, also notes | 15 | 46.7 | 60.0 | 0 / 2 |
| "Copied word for word", "or nothing", question only | 29 | 55.2 | 58.6 | 2 / 3 |
| "Copied word for word", "or nothing", also notes | 29 | 48.3 | 58.6 | 0 / 3 |

* **Fixed:** the first row. It changes the fewest answers and keeps the most deciding sentences.
* **The search already finds the evidence.** `main`'s 16K read holds every sentence that decides the answer on 29 of 30 BABILong
  questions, and its 2K on 24. Of its 12 wrong answers, none is a search miss, 5 lost a sentence in the 2K pick, and 7 had
  everything and read it wrong. A loop that looks for missing evidence has little to find here.
* Given "or nothing", the model wrote that nothing was missing on 12 of 20 BABILong questions. A deciding sentence was absent
  in 2 of those 12 and in 2 of the other 8, so its own judgement is not a usable stop rule.
* With only the story to read, writing a note first raised the score from 20 to 24 of 30 (`main`: 18). With `main`'s 2K, which
  also holds filler, the same note lowered it from 18 to 15.

### V.2 Pilot (declared before any of it ran)

**Questions.** 136, the same for every arm, on B200s. None was used to choose the note prompt.

| Set | Questions | Already used by |
|---|---:|---|
| BABILong 1M, qa1-qa5, indices 48-55 | 40 | R.1, R.2 and the 64K follow-up (development of `main`) |
| BABILong 128K, qa1-qa5, indices 48-55 | 40 | R.2 (development of `main`) |
| Official RULER 1M, 13 tasks x 2 (chunk 100, seed 142) | 26 | nothing |
| LongBench v2, first 30 of the 503 in Exp 20's shuffled order, full length, official prompt without reasoning | 30 | Exp 20 (full attention and v3) |

**Overlap with the final runs.** LongBench v2 has no development split, so these 30 are part of its 503. The official BABILong
files use the same bAbI stories by number, so stories 48-55 (and 56-71 if Stage 2 runs) return there with other filler.
Stories 72-99 are in none of our sets from here on. The final report will also give scores without the overlap.

**Measure.** The mean score over the 136 questions. BABILong and LongBench v2 count right or wrong; RULER counts its official
partial credit. Also reported: each benchmark alone, exact paired tests against `main`, seconds per question, and whether
each read holds the deciding sentences (`bigger_bird/eval/babi_key_facts.py`, diagnosis only) or RULER's answers.

**Decision.** Gain = the better of `loop1` and `loop2`, minus `main`.

* Under 3 points: keep Stage R and stop. 3 to 5: a small confirmation run. Over 5: Stage 2, 120 more questions.
* If `loop2` is within 1.5 points of `loop1`, use one round.
* More than 1.5 times `main`'s time: weigh the gain against the cost.
* If the loop's reads hold fewer deciding sentences or RULER answers than `main`'s, reject it or find out why.
* The `_notes` arms let the model write before it answers, which the team has not approved. They are judged by the same
  thresholds but cannot be adopted without that decision.

A difference of about 3 points is one standard error here, so the pilot can rule out a large gain but cannot prove a small
one. Spending cap for Stage 1, development included: $5. Stage 2: $3.

### V.3 Pilot result (two B200s; `/vol/results/reason_loop/v3_pilot`; 136 questions, none missing)

**Keep Stage R and do not run Stage 2.** The better loop gained 2.9 points, just under the 3-point cutoff.

| Arm | BABILong 128K (40) | BABILong 1M (40) | RULER 1M (26) | LongBench v2 (30) | All (136) | Better / worse than `main` | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`main`** | 52.5 | 52.5 | 83.7 | 33.3 | **54.2** | | **1.89** |
| `loop1` | 57.5 | 52.5 | 83.7 | 40.0 | 57.2 | 10 / 6 (p = 0.45) | 2.89 |
| `loop2` | 52.5 | 50.0 | 82.8 | 46.7 | 56.3 | 13 / 11 (p = 0.84) | 3.88 |
| `main_notes` | 60.0 | 45.0 | 80.4 | 46.7 | 56.6 | 12 / 11 (p = 1.00) | 2.52 |
| `loop1_notes` | 57.5 | 45.0 | 80.4 | 30.0 | 52.1 | 10 / 15 (p = 0.42) | 2.87 |
| `loop2_notes` | 55.0 | 42.5 | 80.4 | 43.3 | 53.6 | 11 / 14 (p = 0.69) | 3.87 |
| `story` (ceiling) | 65.0 | 65.0 | | | | | |
| `story_notes` (ceiling) | 57.5 | 57.5 | | | | | |

**Rule by rule:**

* **Gain:** 2.9 points, 95% interval -2.9 to 8.8. This is a near miss: one more right answer would have passed the cutoff.
* **Second round:** lower than the first, 56.3 against 57.2.
* **Time:** 1.53 times `main`, over the 1.5 limit.
* **Evidence:** `loop1`'s 16K read holds every deciding sentence on 76 of 80 BABILong questions, `main`'s on 79. After the cut to
  2K both hold them on 66. The final reads hold 93.5% of RULER's answers against 93.8%.
* **`_notes` arms:** none gains 3 points either.

**Why the loop adds so little:**

* **Search is not what fails.** `main` got 38 of the 80 BABILong questions wrong. Search missed a deciding sentence on 1, the cut to
  2K dropped one on 12, and on 25 the final read held them all and the model still answered wrong.
* **No gain on multi-hop questions, which the loop was meant for.** qa2 and qa3 need two or three facts. There `main` and `loop1` both
  get 12 of 32 and `loop2` gets 7. With the whole story and no filler the model gets 10, so evidence is not the limit.
* **The answers that changed did not come from new evidence.** `loop1` changed 12 BABILong answers, 7 for the better. On 11 of the
  12 both final reads held the same deciding sentences, so only the text around them differed.
* **The model repeats itself.** On 39 of 136 questions the second note was word for word the first.
* **Ceiling.** With the story alone and no filler the model gets 52 of 80 against `main`'s 42 (p = 0.08). Perfect search and selection
  would add about 12.5 points on BABILong. The rest is how well the 8B model reads.

**Why Stage 2 would not settle a near miss.** One round changed 12% of the answers. At that rate, detecting a true 3-point gain
takes about 1,000 questions (80% power, p < 0.05). Stage 2's 120 would detect it about 1 time in 10.

**Read with care.** LongBench v2 is close to guessing here: `main` has 10 of 30 right and guessing gives 7.5, so the gains there
say little. Exp 20 found the same for full attention on another 8B model (29 of 100).

**LongBench v2, question by question** (read after the run, not blind; key passages checked by exact text match). One or two rounds
changed eight answers, six for the better.

* Two gains are real finds (positions 15 and 18): the second round read a relevant passage that `main` had missed.
* Four gains look like luck: nothing relevant was new (4, 25, 26), or `main` had already read the key passage (22).
* Both losses are real (9 and 14): the loop dropped the passage that `main` had used.

So real finds and real losses are level. `main_notes` also reached 14 of 30 without searching again. Noise alone would give one of the
four benchmarks a gain of 13 points about 1 time in 5.

**Checks.** `main` repeats the stored Stage R answer word for word on all 80 BABILong questions (the report command repeats this for the
40 at 1M, whose stored answers are in Git). On both GPUs the fast decoder matches a plain forward pass on 32 of 32 tokens. Scores: [`reason_pilot.json.gz`](../experiments/search/results/reason_pilot.json.gz).
Commands: [search study](../experiments/search/README.md#searching-again-for-what-is-missing).

**Cost:** $4.10 before credits: $2.49 for the pilot, the rest for the two development runs and the CPU preparation. Stage 2's $3 was
not spent.

### V.4 LongBench v2 with both loops (declared 2027-01-01, before any of it ran)

The team asked to run LongBench v2 first among the final benchmarks, with both loops alongside, because their gain there (10, 12 and
14 of 30) could be real. The final runs need `main` on all 503 questions anyway, and the loops reuse its first steps.

**Questions.** The 473 that the pilot left out, full length, official prompt without reasoning. The pilot's 30 complete the 503. Five
of the pilot's questions (4, 9, 14, 15, 18) run again first and must give the same answers. Nothing about the method changes; the
`_notes` arms are skipped, and no other arm depends on them.

**Decision.** It uses the 469 questions that the method has never seen: the 473 without positions 30, 32, 33 and 34, which the
development round used.

* If `loop1` or `loop2` scores at least 5 points more than `main`, run it on the other final benchmarks too. If both do, take
  `loop1` unless `loop2` is more than 1.5 points better.
* If neither does, drop the loop for good.

In the pilot the loops changed 13% and 20% of the answers. At those rates the 95% interval is about 3 to 4 points either way, and
noise alone would reach 5 points less than 1 time in 100 per loop.

**Also reported.** Exact paired tests, seconds per question, and the benchmark's own breakdown by length, difficulty and domain.

**Prompt fix before the run.** Four documents (positions 86, 94, 352 and 375, mostly code about chat models) spell out control tokens
such as `<|eot_id|>`, and tokenizing turned those into the real token that ends the user's turn. They are now kept as plain text. None
of the pilot's or development questions had any.

**Cost.** About $5.50 expected, $3 of it for the loops. Cap for this step: $8.

### V.5 LongBench v2 result (four B200s; `/vol/results/reason_loop/v4_longbench`; none missing, none failed)

**Drop the loop.** Neither one comes near the 5 points that V.4 asked for.

| Percent right | `main` | `loop1` | `loop2` |
|---|---:|---:|---:|
| **Unseen (469)** | **29.4** | 28.6 | 30.9 |
| Gain, 95% interval | | -0.9 (-3.8 to 2.1) | +1.5 (-1.3 to 4.5) |
| Better / worse than `main` | | 23 / 27 (p = 0.67) | 28 / 21 (p = 0.39) |
| **All (503)** | **29.4** | 29.0 | 31.6 |
| Short, under 32K words (180) | 32.2 | 31.1 | 32.2 |
| Medium, 32K to 128K words (215) | 28.8 | 27.4 | 31.2 |
| Long, over 128K words (108) | 25.9 | 28.7 | 31.5 |
| Easy (192) | 36.5 | 35.4 | 37.5 |
| Hard (311) | 25.1 | 25.1 | 28.0 |
| Seconds per question | 1.29 | 2.45 | 3.63 |

* **The pilot's rise was luck:** 10, 12 and 14 of 30 then, 138, 134 and 145 of 469 now.
* **Final score of the main method: 29.4% (148 of 503, 95% interval 25.5 to 33.6).** Guessing gives 25 (p = 0.01). The benchmark's
  [authors](https://longbench2.github.io/) report 30.0 for Llama 3.1 8B, which our model was built from, with full attention on prompts cut
  in the middle to 128K tokens. So we are level with the published 8B score, not ahead. This is not a paired comparison. The other
  three 7B to 9B models on the leaderboard get 30.0 to 30.8 without reasoning, so this benchmark barely separates methods at this size.
* **Largest gains of `loop2` in a subgroup:** long texts, +5.6 (8 / 2, p = 0.11), and in-context learning, +8.6 (12 / 5, p = 0.14). Among
  eleven subgroups some gaps of this size are expected by chance, and switching the loop on only there would be routing. Not followed up.

**Checks.** All 15 repeated pilot answers are the same word for word. On each GPU the fast decoder matches a plain forward pass on 32 of
32 tokens. Two of `main`'s 503 answers name no letter in the official form and count as wrong. Scores:
[`longbench_v2.json.gz`](../experiments/search/results/longbench_v2.json.gz).

**Cost:** $6.67 before credits, $6.34 of it GPU time.

**For the other final benchmarks:** run `main` only.

## Stage W: the final benchmark runs of the main method (declared 2027-01-01, before any of it ran)

**Question.** How does Search + Re-read score on the benchmarks' own prompts and scorers, and how does its time grow with the text?
LongBench v2 is done (V.5). The team agreed to run the other three with the main method only, once.

**Method.** `main`, unchanged: the code of V.5 (`reason_loop.Loop.start`). On LongMemEval the text units are chat messages with their
date lines, as in Stage R (`longmem_hybrid.py`). No setting depends on the benchmark, except each benchmark's own answer length.

| Benchmark | Questions | Prompt and score |
|---|---:|---|
| BABILong 128K and 1M, qa1 to qa5 | 2 x 500 | **Official prompts for the first time** (worked examples, answer format, 20 new tokens) and official scorer |
| RULER 128K, 256K, 512K, 1M and 2M, 13 tasks | 5 x 104 | Official generator and scorer, the seed and chunk of Stage U, which has the 104 at 4M |
| LongMemEval S (cleaned) | 500 | Official prompt without reasoning. Official judge (GPT-4o, 2024-08-06) and its prompts |

**Reported.** The benchmark's own average for each length, each task, seconds per question with the index included, and peak GPU memory.

* **BABILong against full attention, question by question.** The authors published every answer of Nemotron UltraLong 8B 1M on these same
  questions ([babilong_evals](https://huggingface.co/datasets/RMT-team/babilong_evals), revision 0121bf5): 43.0 at 128K and 22.8 at 1M
  with their scorer. Exact McNemar test at each length. It is a sister of our model (the 1M version, ours is the 4M one) and had a system prompt,
  so this compares model and method together.
* **LongMemEval against full attention** on the 100 questions of Stage H, whose stored answers go to the same judge in the same shuffled batch.
* **RULER** has no paired baseline here. It shows how score and time change from 128K to 4M.

**Seen before.** BABILong stories 48 to 55 chose the method and 56 to 71 tested it, with other filler and prompts. LongMemEval: 90 questions
ran once in Stage R and changed nothing. Scores without these are reported too. The RULER prompts from 128K to 2M are new.

**Checks.** Eight questions of earlier runs go first and must give the same answers word for word. The 90 stored LongMemEval answers are
compared as well. If they differ, the cause is found before any score is used. Every prompt is loaded and checked on a CPU machine first, and the
replayed story must give the official answer.

**Cost.** About $12 expected. Cap for this step: $16, without the judge (about $1).

### W.1 Result (four B200s; `/vol/results/final/final`; 2,028 answers, none missing, none failed)

**Search + Re-read beats full attention of the same model family on BABILong and LongMemEval. Its score does not fall from 128K to 1M tokens on BABILong, nor to 2M on RULER.**

| Percent right | Search + Re-read | Full attention | Better / worse |
|---|---:|---:|---:|
| **BABILong 128K, 500 questions** | **56.8** | 43.0, UltraLong 1M, published | 123 / 54, p = 2e-7 |
| **BABILong 1M, 500 questions** | **57.6** | 22.8, UltraLong 1M, published | 198 / 24, p = 3e-35 |
| **LongMemEval, the 100 questions of Stage H** | **64.0** | 48.0, our model, Stage H | 21 / 5, p = 0.003 |
| LongMemEval, all 500 | 56.8 | not run | |

BABILong at 128K and LongMemEval are both 284 of 500. That is a coincidence.

**BABILong by task**

| Percent right of 100 | qa1 | qa2 | qa3 | qa4 | qa5 | Average |
|---|---:|---:|---:|---:|---:|---:|
| 128K, Search + Re-read | 69 | 49 | 32 | 61 | 73 | **56.8** |
| 128K, UltraLong 1M | 43 | 22 | 31 | 52 | 67 | 43.0 |
| 1M, Search + Re-read | 75 | 39 | 34 | 64 | 76 | **57.6** |
| 1M, UltraLong 1M | 13 | 3 | 13 | 31 | 54 | 22.8 |

* **On stories the method never saw** (without 48 to 71, 380 questions a length): 54.5 against 43.9 at 128K (85 / 45, p = 0.0006) and 57.1
  against 22.1 at 1M (152 / 19, p = 6e-27).
* **Against other models that the authors scored on the same questions.** At 128K it is level with Gemini 1.5 Pro (59.1, p = 0.40) and Qwen 2.5
  72B (57.8, p = 0.75), and ahead of the other 7B to 9B models (20.4 to 45.0, p < 0.001 for each). At 1M it is ahead of Gemini 1.5 Pro (42.5,
  p < 0.001) and Gemini 2.0 Flash (18.0, p < 0.001). Gemini 1.5 Pro's service refused 20 and 74 of the 500 questions. The authors leave
  refusals out of their averages, and so do we.
* **Against the authors' own search baseline:** 45 at 128K and 39 at 1M, in whole percents from
  [their table](https://github.com/booydar/babilong/blob/main/images/babilong_evals_all.png). It is Llama 3 ChatQA 1.5 8B with the Dragon multi-turn
  retriever, on 50 questions a task (unpaired p = 0.002 and p < 0.001).
* **Small models trained on each of the five tasks can score far higher.** In the same table ARMT (137M) has 97 at 128K and 93 at 1M, Mamba (130M)
  has 93 at 128K, and RMT (137M) has 59 and 43. They had 10,000 training examples per task. Our model was not trained on them.
* **Most lost questions are misread, not missed.** Of 500 at 128K, search missed a deciding sentence on 15 and the cut to 2K dropped one on
  53. On 148 the final read had every one and the answer was still wrong. At 1M: 63, 40 and 109.

**RULER**, 104 questions a length. 4M is Stage U.

| | 128K | 256K | 512K | 1M | 2M | 4M |
|---|---:|---:|---:|---:|---:|---:|
| **Average of 13 tasks** | **86.5** | **86.6** | **86.1** | **85.4** | **86.5** | **83.7** |
| 95% interval | 83-90 | 83-90 | 82-90 | 82-89 | 83-90 | 80-88 |
| Without the two word-counting tasks | 94.3 | 93.8 | 93.8 | 93.2 | 94.3 | 92.9 |
| Seconds per question | 1.01 | 1.28 | 1.88 | 3.05 | 5.44 | 9.38 |

* `cwe`, which asks for the ten most common words, scores 0 to 2.5 at every length. Its answer needs the whole text, not a selection.
* The lengths share RULER's seed, so many needles repeat. They are not independent samples.
* **Published for full attention at 128K** ([RULER](https://github.com/NVIDIA/RULER), many more questions per task): Llama 3.1 8B 77.0, ProLong 8B
  81.6, GLM-4 9B 83.1, Qwen 2.5 7B 1M 84.4, Qwen 2.5 14B 1M 92.2, Llama 3.1 70B 66.6, Gemini 1.5 Pro 94.4.
* **Our own model with full attention:** its [paper](https://arxiv.org/abs/2504.06214) gives averages over all lengths up to 128K, 512K and 1M: 84.2, 80.0
  and 78.0. That works out to about 67 at 256K and 512K and about 62 at 1M. This is our calculation. It assumes that every length from 4K
  up counts equally, which reproduces RULER's own average for the paper's three baselines.

**LongMemEval S**

| | Questions | Percent right |
|---|---:|---:|
| Something the assistant said in one chat | 56 | 98.2 |
| Something the user said in one chat | 70 | 82.9 |
| A fact that changed later | 78 | 75.6 |
| Dates and order | 133 | 40.6 |
| Facts from several chats | 133 | 39.1 |
| Taste of the user | 30 | 20.0 |
| **All** | **500** | **56.8** |
| Average of the six types | | 59.4 |
| Only the 30 with no answer in the chats | 30 | 6.7 |
| Only the 400 that no earlier run used | 400 | 55.0 |

* **It rarely says that it does not know.** When the chats do not hold the answer, it says so on 2 of 30 questions. On the others it often
  gives a fact about something else, such as a cat's name for a hamster.
* **The cut to 2K loses evidence here.** The first read holds 97% of it and the final read 83%. Where under half is left (81 questions) 21% are
  right, where at least 90% is left (348) 70%.
* **Published with the full history:** [Llama 3.1 8B 45.4, GPT-4o 60.6](https://arxiv.org/abs/2410.10813). That is the first release of the data and another
  judge, so it is only a rough guide.

**The judge is not the one we declared.** GPT-4o needs an OpenAI key, which we do not have. OpenAI also stops serving that version on
2027-01-14. We used Llama 3.1 70B Instruct, the other judge in the authors' script, with their prompts. It also marked the 1,088 earlier
answers that we had graded by hand in Stages H and R and agreed on **96.9%**. Only the judge said right on 9, only we did on 25, so it is a
little stricter. None of those were questions about taste, so that row is unchecked.

**Earlier methods, marked blind in the same batch.** This replaces the grading in Stage R that was not blind.

| Method | Questions | Percent right | Final run on them | Final run better / worse |
|---|---:|---:|---:|---:|
| Full attention | 100 | 48.0 | 64.0 | 21 / 5, p = 0.003 |
| Bigger Bird v3 | 100 | 47.0 | 64.0 | 20 / 3, p < 0.001 |
| Bigger Bird v3 + Re-read | 100 | 55.0 | 64.0 | 11 / 2, p = 0.02 |
| Only the right messages (a ceiling) | 100 | 69.0 | 64.0 | 6 / 11, p = 0.33 |
| Embedding search + check | 90 | 73.3 | 65.6 | 3 / 10, p = 0.09 |
| Embedding search | 90 | 71.1 | 65.6 | 4 / 9, p = 0.27 |
| Search only, no re-read | 90 | 70.0 | 65.6 | 4 / 8, p = 0.39 |
| No second search | 90 | 63.3 | 65.6 | 5 / 3, p = 0.73 |

On the 90 questions of Stage R alone, the lead over Bigger Bird v3 + Re-read is 59 to 52 (9 / 2, p = 0.07).

**Time and memory.** The index takes 2.2 s per million tokens. Everything else takes 0.5 to 1.2 s at any length. Peak GPU memory is 17.5 to 17.7 GB
from 115K to 2M tokens.

**Checks.** The eight repeated questions gave the same answers word for word, and so did 89 of the 90 from Stage R. In the last one, three
words tied for fifth place in the second search. The old code broke ties at random and the current code takes them in alphabetical
order. All 2,028 prompts were loaded and checked on CPU machines first. The replayed story gave the official answer on 998 of
1,000 BABILong questions, and the two others are one story with a known error in the dataset. While the run was going, a second
process read the coming prompt files into memory, so the GPU did not wait for storage. Measured times did not change.

**Limits.** UltraLong 1M is a sister of our model, and its published run used a system prompt. One model only. RULER has eight questions a task.
The authors' search baseline uses another 8B model, so it does not isolate the search method. None of our other methods ran on the official prompts.

**Cost:** $12.26 before credits: $10.4 for the GPU runs, $0.4 for the judge, the rest for building and checking prompts on CPU machines.

## Stage X: v3 between the two reads, narrowing in two steps (declared 2027-01-01, before any of it ran)

**Question.** Does Search + v3 + Re-read beat Search + Re-read if v3 knows what the first pass found, and if the text is narrowed in two steps
(128K, 16K, 2K)? The two earlier tries (Stage O, and the Stage R follow-up) cut a wide read straight to 2K and lost evidence there.

**Arms** (`v3_middle.py`), all answering from 2,048 tokens that full attention picks out of 16,384: `main` (Stage R), `v3` (search fills 128K, v3 keeps
16K), `hint_v3` (v3 also sees the 2K that `main` kept, next to the question, and those stay in the 16K) and `hint_full` (full attention in place
of v3).

**Questions.** Official BABILong at 1M, stories 56 to 71 of qa1 to qa5 (80). Earlier stages used these stories, so no clean test question is spent.
`main` gets 48 right there. Search misses evidence on 15 and the 2K cut on 6, so 21 is the most a better selection can fix.

**Rule.** A v3 arm goes on to a larger test only if it gets at least 4 more right than `main` and has all the evidence in the final read more often.
v3 itself counts as useful only if `hint_v3` is at least level with `hint_full` or clearly faster. Otherwise the idea is closed.

**Cost.** About $3 expected, hard stop near $4.

### Result (2027-01-01): closed by its own rule

All 80 questions ran in every arm. The recomputed `main` gave the stored Stage W answer word for word on all 80.

| Arm | Right of 80 | Better / worse than `main` | All evidence in 128K / 16K / 2K | Right when the 2K has it all | Mean s |
|---|---:|---|---|---:|---:|
| **`main`** | **48** | | none / 65 / **59** | 43 of 59 | **2.78** |
| `v3` | 36 | 5 / 17, p = 0.02 | 68 / 54 / 48 | 32 of 48 | 6.18 |
| `hint_v3` | 43 | 6 / 11, p = 0.33 | 68 / 65 / 57 | 41 of 57 | 6.37 |
| `hint_full` | 41 | 6 / 13, p = 0.17 | 68 / 66 / 55 | 37 of 55 | 7.66 |

- **No v3 arm passes.** Both got fewer right than `main` and had all the evidence in the final read less often, at over twice the time.
- **A wider search finds little more.** Eight times the text holds all the evidence on 68 questions instead of 65. The other 12 need sentences
  that neither search ranks in the top 128K.
- **Without the hint, the cut from 128K loses evidence.** 68 questions go in with all of it, 54 come out at 16K and 48 at 2K.
- **The hint protects what `main` found but adds almost nothing.** Against `main`, `hint_v3` gained all the evidence on 2 questions and lost it on 4.
- **v3 is not the weak part.** `hint_v3` against `hint_full`: 8 better, 6 worse (p = 0.79), and the 128K read takes 3.2 s instead of 4.5 s.

**Correction to the declaration.** 21 questions lack evidence in `main`'s final read, but `main` gets 5 of them right anyway. So a better selection
could fix at most 16, not 21. The rule does not change.

**Limits.** 80 questions show only large differences, so "`hint_v3` is worse" is not established. "Not better by 4" is what the rule asked.
One benchmark, one model, and questions that earlier stages had used.

**Cost:** $3.42 before credits.

## Stage Y: passage-sparse attention in the first read (declared 2027-01-02, before any of it ran)

**Question.** Can the first read of Search + Re-read (16,384 tokens, 2,048 kept) use sparse attention without losing accuracy on questions that
join facts from several passages? Stage U tried this on RULER at 4M, mostly single lookups: 83.4 against 83.7 with 11.5% of the token pairs.
V3 cannot be tested here. Its window is as long as this read, so it is full attention.

**Arms** (`sparse_read.py`). Only the attention of the first read differs. The pick and the final read are the same code.

- `main`: Stage R, full attention.
- `full`: full attention in Stage U's kernel with the best search hit moved to the front. A control for that move.
- `sparse1`: Stage U's mask. Each 512-token passage attends to itself, the header and the passage of the best search hit. The question
  attends to everything.
- `sparse4`: as `sparse1`, with the passages of the four best hits shared.

**Questions.** Official BABILong, stories 48 to 71 of qa1 to qa5, at 128K and 1M (240). Earlier stages used these stories. The same story
appears at both lengths, so these are 120 independent stories, not 240.

**Rule.** A sparse arm passes if, over the 240, it gets at most 5 fewer right than `main` and keeps all the evidence on at most 5 fewer questions.
If both pass, `sparse1` is taken because it compares fewer pairs. If neither passes, the idea is closed. Anything called a gain needs p < 0.05.
A pass means "about level", with a margin of about 2 points, and does not show equality.

**Not expected.** A faster total: the first read is 0.33 s of 0.91 s at 128K and of 2.76 s at 1M.

**Cost.** About $3 expected, hard stop near $4.

### Y.1 Result (2027-01-02): both sparse arms pass

All 240 questions ran in every arm. The recomputed `main` gave the stored Stage W answer word for word on all 240. The sparse kernel matched
masked PyTorch attention on a real prompt (cosine above 0.9999).

| First read | Right of 240 (128K / 1M) | Better / worse than `main` | All evidence kept in the 2K | Kept: better / worse | Token pairs | First read, median |
|---|---|---|---:|---|---:|---:|
| `main`, full attention | 148 (77 / 71) | | 190 | | 100% | 341 ms |
| `full`, best hit in front | 152 (79 / 73) | 19 / 15, p = 0.61 | 190 | 4 / 4, p = 1 | 100% | 442 ms |
| `sparse1` | 143 (79 / 64) | 17 / 22, p = 0.52 | 191 | 11 / 10, p = 1 | 12.2% | 298 ms |
| **`sparse4`** | **148** (81 / 67) | 23 / 23, p = 1 | **201** | 13 / 2, p = 0.007 | **28.6%** | 324 ms |

- **The rule names `sparse1`, but it passes with nothing to spare:** exactly 5 fewer right, and 7 fewer at 1M.
- **`sparse4` is the better candidate, chosen after seeing the result.** It is level on answers and keeps all the evidence on 11 more questions.
  It needs new questions before it replaces `main`.
- **The evidence gain is not established yet.** The same story appears at both lengths. Counted by story it is 9 better, 2 worse (p = 0.07). Nine
  of the 13 gained questions are qa3, which needs three facts.
- **More evidence did not give more right answers.** With all the evidence in the 2K, the model still answers 59 of 201 wrong (`main`: 55 of 190).
  The final read limits the score.
- **The total time does not change:** 1.86 s against 1.88 s. Against full attention in the same kernel the first read is 27% (`sparse4`) to 33%
  (`sparse1`) faster, but the read is a small part of the total.

**Limits.** Seen stories, one benchmark, one model. A pass allows for a loss of about 2 points. Swings of 46 changed answers in 240 mean this test
cannot tell apart methods that differ by a few points.

**Cost:** $2.68 before credits.

### Y.2 New questions (declared 2027-01-02, before any of them ran with sparse attention)

**What runs.** `sparse4` alone, unchanged, on the other 76 stories of qa1 to qa5 at 128K and 1M: 760 questions that no sparse arm has seen. `main` is not
rerun. Its Stage W answers are stored, and the 320 recomputed in Stages X and Y matched word for word.

**Rule.** `sparse4` replaces full attention in the first read if it gets at most 15 fewer right than `main` (2 points, the margin of Y.1) and keeps
all the evidence on at most 15 fewer questions. With as many changed answers as in Y.1, a method that is truly level passes about 9 times in 10, one
that is 2 points worse half the time, one that is 4 points worse 1 time in 10.

**Evidence.** The gain in kept evidence counts as established only if the sign test by story gives p < 0.05 on these new questions alone.

**Also reported:** each length and task, a 95% interval that draws whole stories, and all 1,000 questions together.

**Cost.** About $4 expected, hard stop near $5.

### Y.3 Result on the new questions (2027-01-02): `sparse4` passes

All 760 ran. The search found the same text as in Stage W on every one. Scoring the stored answers again gave the same marks.

| 760 new questions | `sparse4` right | `main` right | Better / worse | By story | Difference, 95% interval |
|---|---:|---:|---|---|---|
| 128K (380) | **227** | 207 | 35 / 15 | p = 0.007 | +5.3 points, 1.6 to 8.9 |
| 1M (380) | 217 | 217 | 30 / 30 | p = 1 | 0.0 points, -3.9 to 3.9 |
| **Both** | **444** | 424 | 65 / 45 | 57 / 39, p = 0.08 | **+2.6 points, 0.0 to 5.4** |

| All evidence kept in the 2K | `sparse4` | `main` | Better / worse | By story |
|---|---:|---:|---|---|
| 128K (380) | 330 | 316 | 20 / 6 | p = 0.009 |
| 1M (380) | 288 | 286 | 17 / 15 | p = 0.86 |
| **Both** | 618 | 602 | 37 / 21 | 31 / 20, p = 0.16 |

- **The rule is met.** 15 fewer right was allowed and it got 20 more. `sparse4` replaces full attention in the first read. (Reversed in Y.5.)
- **Not worse is established, more accurate overall is not** (p = 0.08). The lead is all at 128K. That split was to be reported, but it was
  not the declared test, so treat it as a strong hint.
- **The evidence gain misses its own rule:** p = 0.16 by story on the new questions, where 0.05 was asked.
- **At 1M nothing changes.** Search already misses evidence there on 78 of 500 questions, and the first read cannot bring it back.

**All 1,000 official questions.** `sparse4` 61.6% at 128K and 56.8% at 1M, `main` 56.8% and 57.6%. The 240 questions that chose `sparse4` are in these
numbers, so comparisons should quote the 760.

**Time.** 0.79 s at 128K and 2.63 s at 1M. Stage W's 0.91 and 2.78 come from another run. Side by side in Y.1 the totals were the same.

**Limits.** One benchmark and one model. RULER, LongMemEval and LongBench v2 have not run with `sparse4`. On RULER at 4M, `sparse1` was level (Stage U).

**Cost:** $4.08 before credits. Stage Y in total: $6.76.

### Y.4 LongMemEval and LongBench v2 (declared 2027-01-02, before any of it ran)

**What runs.** `sparse4` alone, unchanged, on all 500 questions of LongMemEval S and all 503 of LongBench v2. No sparse arm has seen either
benchmark. `main` is not rerun: its answers are stored (Stage W and V.5). On LongMemEval the steps are those of Stage W, with chat messages as the
text units. Only the attention of the first read changes.

**Marks.** LongBench v2 by its letter. LongMemEval by the judge of Stage W, Llama 3.1 70B with the official prompts. An answer that is word for
word the one of `main` keeps its mark. `main`'s 500 answers go to the judge again in the same shuffled batch, to see how often it repeats itself.
The stored marks count for `main`.

**Rule.** On each benchmark `sparse4` passes if it gets at most 10 fewer right than `main` (2 points, the margin of Y.1 and Y.2).

* If it passes both, it is the main method, and RULER is the only final benchmark left that used full attention in the first read.
* If it fails one, the main method keeps full attention everywhere, and `sparse4` is reported as a cheaper version with its losses. The attention is
  not chosen per benchmark, because that would be a router.

Anything called a gain needs p < 0.05 in the exact paired test on that benchmark.

**Also reported.** The share of LongMemEval's evidence in the first and final read, each question type, and LongBench v2 by length and difficulty.

**Cost.** About $4 expected with the judge, hard stop near $6.

### Y.5 Result on LongMemEval and LongBench v2 (2027-01-02): level on one, fails the other

All 1,003 ran, none failed. The search found the same words on every question, and the first read held the same evidence on all 479 LongMemEval
questions that have any. So the attention of the first read is the only difference.

| | `sparse4` right | `main` right | Better / worse | Difference, 95% interval | Rule: at most 10 fewer |
|---|---:|---:|---|---|---|
| LongBench v2 (503) | 148 | 148 | 29 / 29, p = 1 | 0.0 points, -3.0 to 3.0 | passes |
| **LongMemEval S (500)** | 268 | **284** | 29 / 45, p = 0.08 | **-3.2 points, -6.6 to 0.2** | **fails, 16 fewer** |

**By the rule, the main method keeps full attention in the first read.** `sparse4` is reported as a cheaper version with this loss. It is not used on
some benchmarks and dropped on others, because that would be a router. This reverses the decision of Y.3.

**LongMemEval by type**

| | Questions | `sparse4` | `main` | Better / worse |
|---|---:|---:|---:|---|
| Something the assistant said in one chat | 56 | 85.7 | 98.2 | 0 / 7, p = 0.02 |
| Something the user said in one chat | 70 | 80.0 | 82.9 | 1 / 3 |
| A fact that changed later | 78 | 71.8 | 75.6 | 3 / 6 |
| Dates and order | 133 | 43.6 | 40.6 | 14 / 10 |
| Facts from several chats | 133 | 33.8 | 39.1 | 11 / 18 |
| Taste of the user | 30 | 16.7 | 20.0 | 0 / 1 |
| **All** | **500** | 53.6 | **56.8** | 29 / 45, p = 0.08 |

- **The pick loses evidence.** The final read holds 78.8% of it, `main`'s 82.8%. It holds more on 40 questions and less on 70 (p = 0.005).
- **The lost answers come from there.** Where both reads hold the same share of the evidence (369 questions), 18 are better and 21 worse. Where
  `sparse4` holds less (70), 3 are better and 21 worse. Where it holds more (40), 7 and 1.
- **Fewer right answers is likely, not proven** (p = 0.08). The loss of evidence is. The first row's p = 0.02 is one of seven tests.
- **Why chats and not books is not known.** One guess: the passages are cut every 512 tokens wherever that falls, so a message can lose its date line or
  its question. Not tested. Every LongMemEval question is now used, so a repaired version has no new ones to be tested on here.
- **LongBench v2 cannot tell the methods apart.** 392 of 503 answers are the same word for word, and scores there are near guessing (25).

**Checks.** The judge gave `main`'s 500 answers the same marks a second time, all 500. The sparse kernel matched masked PyTorch attention on both GPUs.
27% to 29% of the token pairs were compared. Times match `main`'s from the earlier runs: 1.33 s against 1.32 on LongBench v2, 1.25 against 1.24 on LongMemEval.

**What stands from Y.3.** On official BABILong `sparse4` is not worse, 444 against 424 of 760. That result does not carry over to chat history.

**Cost:** $4.66 before credits, with the judge and its download. Stage Y in total: $11.42.
