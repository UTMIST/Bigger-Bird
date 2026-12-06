# Budget R&D: how small can Bigger Bird's budget be, and does it hold as context grows?

Status: stages A, A2 (v5 R&D), B (1M scaling with decode) and C (Blackwell kernel; 4M tokens on one GPU, with dense on
the same prompts) done 2026-12-05; stage D (per-tile routing for multi-fact reasoning: not adopted) done 2026-12-06.
Code: `modal_rd/budget_probe.py`. Results: `bb-vol:/vol/results/budget/`.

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
Tables: `python -m modal_rd.budget_report <json>`. "Keys/query" = sink + window + routed.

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

Implemented in `modal_rd/attention.py` (uses the kernel's existing per-chunk route path). End to end it is mixed:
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

`modal_rd/scale_1m.py`, tag `b1_scale`, RULER `niah_multikey_1`, depth 0.5, one B200 (178 GiB). Arms on the same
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

Design (`kernels/bigger_bird_flash_v5.py`, new file so the v3 kernel and its hash gates are unchanged): for each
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

v5t router (`modal_rd/routing_v5.py`, `route_mode="tile2"`): per 64-query tile and KV head, (1) best-first descent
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

### C.1 Kernel: v6 (`kernels/bigger_bird_flash_v6.py`)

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

### C.2 Lean layer-by-layer prefill (`modal_rd/lean_prefill.py`)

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

(Token counts: 128K = 130,886 mean, 1M = 989,581, 2M = 2,019,503, 4M = 4,038,617. `python -m modal_rd.stage_c_report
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
prompts (tags f3_mk_dense_2..7, g1_4m_8..15, g2_1m, g3_2m_a/b; `python -m modal_rd.stage_c_errors <results> <work>`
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
`python -m modal_rd.budget_factorial <results>`; tags h1_mk_*, h2_*. Exact count (mean partial credit):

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

`modal_rd/babilong.py` builds BABILong-style prompts at any length: bAbI qa1-qa5 facts (RMT-team/babilong 0k,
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

`python -m modal_rd.stage_d_report <results> d1_`; tags d1_qa*_{0,8}. Exact answers per task (16 prompts each):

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

Stage C prompts (`python -m modal_rd.stage_d_4m <results>`; tags d2_vt_4m_*, d2_mk_4m_*, paired with the stage C files):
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
