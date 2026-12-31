# Decode speed summary: Nemotron-8B-UltraLong-1M on one H100

Status: final, 2026-12-20. The main timing table was measured on **Rorqual** (Alliance H100 80GB HBM3), with every arm on the same prompts and cluster. The stock baseline and the vLLM comparison were measured on **Fir**. Timings from the two clusters are never mixed in one table. The default drafting changed on 2026-12-20 (see Result).

## Goal and rules

- **Task:** batch-1 decode latency (ms per generated token) at 128K, 512K and 1M context, on one H100 80 GB.
- **Setup:**
  - Model: Nemotron-8B-UltraLong-1M (Llama-3.1-8B architecture), FP8 weights.
  - Cache: 4-bit TurboKV.
- **Allowed:** speculative drafting, weight quantization, light single-GPU training.
- **Not allowed:** multi-GPU.
- **Lossless only:** the output must equal the model's own greedy decode, token for token. Approximation is allowed only on the draft side, because the target model verifies every emitted token.
- **Accuracy check:** the 1M facts test (`experiments/exp_21_kascade/eval_facts.py`, 25 prompts, `--start 5`). The pass bar is needle ≥19/25, facts ≥90/100 and long ≥3/10. It is a test set, and nothing was tuned on it.

## Result

**Headline (Rorqual):**

| Context | Best plain decode | **Default: drafter + gated suffix lookup** | Speedup |
|---|---|---|---|
| 128K | 6.76 | **2.69** | 2.51x |
| 512K | 11.85 | **4.74** | 2.50x |
| 1M | 18.67 | **8.43** | 2.22x |

- **Prompts and metric:** each cell is the mean ms/token over 14 prompts per length (6 in-template, 6 out-of-template, 2 needle documents).
- **Speedup:** the best plain mean divided by the default's mean. Drafter only gives 2.34x / 2.32x / 2.16x.
- **Generation length:** each prompt generates up to 1024 tokens and stops at EOS. Many stop early: 9 of 14 at 128K, 8 at 512K and 12 at 1M.
- **Token-weighted means**, which weight each prompt by the tokens it generated:
  - Best plain: 6.75 / 11.84 / 18.66 ms.
  - Default: 2.48 / 4.36 / 7.08 ms.
- **Not in ms/token:**
  - Prefill: dense at 128K; sparse "vs" prefill at 512K and 1M, about 13 / 39 / 79 s.
  - Drafter priming (`prime_s`): about 1–4 s per prompt, about 2 s at 1M.

**All arms (Rorqual, same 14 prompts per length, mean ms/token; jobs 29832047, 29832048, 29832586, 29833545 and 29833461; best plain in jobs 29867636 and 29867637):**

| Context | Best plain | Spec decoder, drafting off | Self-draft | Drafter only | **Default** | Default vs best plain | Default vs drafting off |
|---|---|---|---|---|---|---|---|
| 128K | 6.76 | 7.44 | 4.96 | 2.89 | **2.69** | 2.51x | 2.77x |
| 512K | 11.85 | 14.29 | 6.88 | 5.10 | **4.74** | 2.50x | 3.01x |
| 1M | 18.67 | 24.04 | 9.58 | 8.64 | **8.43** | 2.22x | 2.85x |

- **"Best plain"** is the fastest plain (no drafting) decoder we have.
  - It is the exp 25 tile-aligned CUDA cache read at one row per step (`read_kernel="cuda"`, tile mode v8), with split-K FP8 linears and a CUDA graph. exp 32's `dense_direct` and exp 34's "ours" use the same read.
  - It was timed on the same prompts and prefilled state as the other arms (`bench_honest --best-plain`).
  - It reduces in another order than the spec decoder's read, so its greedy text differs (on 41 of 42 prompts over up to 1024 tokens). Both are exact greedy decodes of the same 4-bit-cache model. The spec decoder is lossless against its own plain step (next bullet).
  - On Fir, on other prompts, the same decoder measured 7.05 / 12.03 / 18.84 ms.
- **"Spec decoder, drafting off"** is the spec decoder's own one-token step (gamma 0, the `wg2` tree-verify read).
  - Every speculative arm is checked against it token for token.
  - It is slower than the best plain decoder, because its read kernel is built for verifying 16 rows at once. Its ratio is therefore not the headline.
  - It measured within about 1% of the same step on Fir (7.34 / 14.15 / 23.87). Rorqual is not slower.
- **"Default"** is the exp 33 drafter with the gated suffix lookup: a k4 D8 tree with 15 nodes, plus `lsfx` (6, 5, 2, 3).
  - It has been the default since 2026-12-20. David made it the default after its 1M facts test passed (Rorqual jobs 29864960, 29864961, 29865969, 29865971).
  - Before that, the default was "drafter only": tree k4 D8 T12 plus a 3-token lookup. `--no-lsfx` still selects it.
- **"Stock"** is the repo's earlier baseline: a CUDA-graph one-token decode over the same 4-bit cache, 11.7 / 23.8 / 40.6 ms on Fir. It was not re-measured on Rorqual. It is weaker than the best plain decoder, so it is not used for speedups here.
- **Where drafting is weak: 1M.** Ratios of mean ms/token against self-draft:

  | Prompt group at 1M | Drafter only vs self-draft | Default vs self-draft |
  |---|---|---|
  | In-template | 1.23–1.24x | 1.28x |
  | Out-of-template | 1.02–1.04x | 1.04–1.06x |
  | Needle documents | 0.98x | 0.99–1.01x |

- **Every output is identical to greedy:** every speculative arm matches the drafting-off decode on every prompt (`match=True`).
- **1M facts test: passed with both drafter arms.**
  - Drafter only: needle 19/25, facts 91/100, long 3/10 (Rorqual jobs 29828045, 29828046, 29828964, 29828979). Its needle and fact answers are byte-identical to Fir's run (jobs 11893587 and 11893606) on all 25 items. Its 10 long answers match Fir's in token count, correctness and last 200 characters; the full text was not stored.
  - Default: also 19 / 91 / 3 (jobs 29864960, 29864961, 29865969, 29865971), with the same needle and fact answers as drafter only.
  - Default long answers: identical in token count, correctness and last 200 characters. Their full text was not stored.
- **Determinism:**
  - The two-process test (`test_exp31_determinism.py`, passed on the H100) uses a tiny 2-layer model on the Triton read path, not the production wg2 + split-K stack.
  - For the production stack, the evidence is that the facts test reproduces byte for byte across processes and clusters (Fir and Rorqual), despite fresh prefill.
  - The reduction tile of the autotuned linear kernels is now pinned (see Exactness below). After the pin, gate item 14 is still byte-identical to Fir (job 29867637).

### Against other systems (Fir H100, batch 1, the same 6 prompts, 1024 tokens; exp 34)

ms/token, shown as per-prompt mean / token-weighted mean (exp 34's `compare.py` weights by tokens):

| System | Weights / KV | 128K | 512K | 1M |
|---|---|---|---|---|
| vLLM, plain decode | BF16 / BF16 | 12.52 / 12.54 | — | — |
| vLLM, plain decode | FP8 / FP8 | 8.21 / 8.23 | 18.12 / 18.08 | does not fit comfortably |
| vLLM + EAGLE-3 (public drafter) | BF16 / BF16 | 15.13 / 14.22 | — | — |
| vLLM + DFlash | BF16 / BF16 | 9.01 / 9.65 | — | — |
| vLLM + DFlash | FP8 / FP8 | 5.85 / 5.79 | 14.30 / 13.41 | — |
| vLLM + FOLD + DFlash (best published long-context method) | BF16 / BF16 | 5.18 / 4.77 | out of memory | — |
| Our best plain decode (exp 32 `dense_direct`) | FP8 / 4-bit | 6.98 / 6.97 | 11.85 / 11.85 | 18.84 (other prompts; exp 34 has no 1M run) |
| **Ours, drafter only** (Fir v3 build; the default until 2026-12-20) | FP8 / 4-bit | **2.87 / 2.81** | **4.96 / 4.93** | **8.29 / 7.00** |

- **The 6 prompts favour our drafter.** They are in-template for it: exp 33's held-out documents with its training question templates. On Rorqual, out-of-template questions on the same documents cost drafter only 1% / 9% / 16% more ms/token than in-template ones at 128K / 512K / 1M. The Rorqual table above covers all 14 prompts.
- **The new default was measured only on Rorqual.** On these 6 prompts there, it is 7.5% / 12% / 3.3% faster than drafter only, at 128K / 512K / 1M. No Fir number is shown for it.
- **Prefill differs between the two "ours" runs.** exp 34's plain run (`our_greedy`) used sparse prefill at 128K, while `bench_honest` used dense prefill at 128K. Prefill is excluded from ms/token, but the two runs decode from slightly different states.
- **Lossless claims differ between systems.**
  - Ours: every speculative arm equals our own greedy decode token for token.
  - The vLLM speculative arms do not match vLLM's own plain decode at the same precision (exp 34 RESULTS):
    - BF16 EAGLE-3 at 128K: 4/6 and 3/6 prompts.
    - DFlash at 128K: 3/6.
    - FOLD at 128K: 3/6 and 2/6.
    - FP8 DFlash: 6/6 and 5/6 at 128K, but 0/6 at 512K.
  - vLLM's verify numerics are not row-invariant, so a near-tie can flip. Under our rule, none of the vLLM speculative arms is lossless as shipped.
  - No vLLM arm matches our greedy text either (0/6), because the cache precision differs.
- **No published lossless speculative decoding exists at 1M on one GPU** (see `experiments/PRIOR_ART.md`). The longest on-GPU results are about 256K.

## What made it fast

1. **Speculative decoding with tree verify (exp 31).**
   - A verify kernel reads the 4-bit cache once for up to 16 draft rows (`wg_read_v2`, PATHS tree addressing).
   - FP8 split-K GEMVs.
   - CUDA graphs.
   - A prefill cache for benchmarking.
   - The main-tile addressing fix cut the 1M verify round from 28.9 to 27.6 ms, with bit-identical output (Fir job 11890016).
2. **A trained long-context EAGLE-3 drafter (exp 33).**
   - Self-distilled on the model's own greedy outputs at 2K–128K.
   - Fused draft round, window-capped draft KV. On Rorqual at 1M:
     - k4 D8 tree: about 1.7 ms, plus about 0.3 ms to advance the drafter.
     - The pure tree arm (k8 D6): about 1.3 ms.
3. **Gated suffix lookup (exp 31, 0000L): part of the default since 2026-12-20.**
   - Each round, a hashed suffix index of the context decides between a 5-token copy, a 3-token copy, or giving all rows to the drafter tree.
   - Lossless on every prompt.
   - Against drafter only, over all 14 prompts at 1024 tokens: −7.0% / −7.1% / −2.5% at 128K / 512K / 1M.
   - It is faster in all 18 length / prompt-group / token-count cells, and by more than 1% in 16 of them.
   - **Selection caveat:** the gate was picked on 3 of the 14 prompts per length (in-template pg190, govreport2, code4).
     - On the other 11 prompts: −5.3% / −7.7% / −2.4%.
     - Per cell on those prompts: −0.6% (128K needle documents) to −19% (512K in-template test half).
     - Per prompt at 1024 tokens: from −42% to +1.8%.
   - 1M facts test with it: 19 / 91 / 3, with the same answers as drafter only. Facts answers were 6.8% faster and long answers 2.7% faster.
4. **Exactness engineering.** A token stream that matches greedy only most of the time is not lossless, so these were found and fixed:
   - **Capacity-independent split plans:** `FastSpecDecoder.capacity_for` stops output depending on `max_new`.
   - **Pinned reduction order in autotuned kernels:**
     - `fused_rows` now fixes the K tile (BK) of its linear kernels instead of autotuning it. The BF16 LM head's two BK options timed within 0.6%, so a process could pick either and change the logits.
     - `autotune_pin.py` keeps the remaining tile choices identical across processes.
   - **Fused bookkeeping fixes.**
   - **A drafter-round step-size bug,** added with the suffix lookup. The first Rorqual smoke run caught it, and it was fixed before the final facts test.
   - **Early stops (draft side only):**
     - A stop inside a round now rewinds the suffix index too.
     - Drafter rounds refuse multi-round host blocks, whose stop could not be rewound.
5. **Host-check cleanup (exp 31, 0000K):** async copies replace blocking reads. Same output; on the H100 the gain is within noise (≤0.3%).

## What we tried that did not pay off (kept as documented negatives)

| Idea | Experiment | Outcome |
|---|---|---|
| Sparse / landmark attention for the target | exp 21, 24, 32 | Lossy at 1M, or failed the facts test. Not allowed under the lossless rule |
| INT4 self-drafter, 2-bit bit-plane draft cache | exp 26, 28 | The draft was too inaccurate, or not cheaper end to end |
| Self-speculation over a sparse view of our own cache | exp 25, 31 | Superseded by the trained drafter |
| Adaptive-depth draft tree | exp 33 | Lossless. +5.1% / −4.7% / +1.0% at 128K / 512K / 1M, so it failed the decision rule. Kept as an option |
| FOLD-style far-context memory for the drafter; far-context pages | exp 33, 34 | Tokens per verify −8% to −38%. The oracle ceiling was ≤10.5%. Closed |
| Verify-kernel restructuring (kt, wg3, v8 layouts) | exp 31 | None beat the current kernel at T=16 without changing results. Faster routes need FP8 Q/P math, which is lossy. Closed |
| DFlash block drafter, fine-tuned | exp 35 | Fine-tuning raised tokens per verify by 15–25%. Projected from measured acceptance and round costs (not run end to end), it is still 13–24% slower than our EAGLE-3 drafter. Closed |
| Cutting the "~1 ms/round" overhead | exp 31 | Mostly a stale estimate. The real host cost was ~0.1–0.3 ms/round on a 3080; the H100 A/B shows ≤0.3% end to end |

## Where the time goes now (1M, one round, Rorqual, final build)

- **Verify:** about 27.9 ms. About 24 ms of it is reading the 4-bit cache (32 layers), at roughly half of HBM bandwidth (Fir job 11890016 measured the reads).
- **Draft:** about 1.7 ms for the k4 D8 tree, plus about 0.3 ms to advance the drafter.
- **Bookkeeping and host:** a few tenths of a ms.
- **Tokens per verify, default arm:** 4.26 over all 14 prompts, 4.73 in-template only. Drafter only: 4.14 and 4.5.

## If we come back to this

- **Faster lossless cache-read kernel.** This is the biggest lever. Reaching ~80% of bandwidth would take 1M to roughly 5 ms/token. Several attempts failed to beat the current kernel without changing reduction results.
- **More accepted tokens per round** from the drafter. Each +0.5 tokens per round is about −10%. Gains from training are flattening.
- **Ceiling:** below ~4 ms/token at 1M would need both of the above. Below ~3.5 ms is not credible while staying lossless.

## Where things are

| Item | Location |
|---|---|
| Full run log and per-section results | `experiments/exp_31_fast_spec/HANDOFF.md` |
| Rorqual timing runs and logs | `experiments/exp_31_fast_spec/results/stack/v4_rorqual/`, `experiments/exp_31_fast_spec/results/stack/v5_bestplain_rorqual/` |
| Facts test runs | `experiments/exp_31_fast_spec/results/gate_stack/` (`v3_capfix` Fir, `v4_rorqual`, `v5_lsfx_rorqual`) |
| Drafter | `experiments/exp_33_long_drafter/README.md` |
| Baselines | `experiments/exp_34_vllm_baseline/results/compare_*.json` |
| DFlash negative result | `experiments/exp_35_dflash_ft/README.md`, `experiments/exp_35_dflash_ft/results/` |
| Prior-art map | `experiments/PRIOR_ART.md` |
| Cluster setup | `bigger_bird/runtime/fir/README.md` (Fir), `bigger_bird/runtime/clusters/README.md` (Fir / Rorqual / Nibi differences) |
