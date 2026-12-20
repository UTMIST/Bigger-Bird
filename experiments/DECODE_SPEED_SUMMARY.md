# Decode speed summary: Nemotron-8B-UltraLong-1M on one H100

Status: DRAFT, 2026-12-19. Values marked **[pending]** are filled in from the final runs: the facts gate on the final build, the same-cluster timing table, and the determinism check.

## Goal and rules

- **Task:** batch-1 decode latency (ms per generated token) at 128K, 512K and 1M context, on one H100 80 GB.
- **Setup:**
  - Model: Nemotron-8B-UltraLong-1M (Llama-3.1-8B architecture), FP8 weights.
  - Cache: 4-bit TurboKV.
- **Allowed:** speculative drafting, weight quantization, light single-GPU training.
- **Not allowed:** multi-GPU.
- **Lossless only:** the output must equal the model's own greedy decode, token for token. Approximation is allowed only on the draft side, because the target model verifies every emitted token.
- **Accuracy check:** the 1M facts test (`experiments/exp_21_kascade/eval_facts.py`, 25 prompts, `--start 5`). The pass bar is needle ≥19/25, facts ≥90/100 and long 3/10. It is a test set, and nothing was tuned on it.

## Result

| Context | Stock (`StaticDecoder`) | Our plain decode | **Ours: spec decode (lossless)** | vs stock |
|---|---|---|---|---|
| 128K | 11.7 ms/token | 7.0 | **~3.0**, expected ~2.8 **[pending]** | ~4x |
| 512K | 23.8 | 11.9 | **~5.3**, expected ~4.6 **[pending]** | ~4.5–5x |
| 1M | 40.6 | 18.8 | **8.6** measured; ~6.5–7 expected after the kernel addressing fix and the gated suffix lookup **[pending]** | ~4.7–6x |

- **"Stock"** is the repo's earlier baseline: CUDA-graph one-token decode over the same 4-bit cache. It is weaker than a tuned server. The fairer comparison is the plain column and the vLLM numbers below.
- **Our plain decode** is our optimized one-token decode, with no drafting.
- **Measured outputs are identical to greedy** on every prompt.
  - The 1M facts test passed on the full stack (needle 19/25, facts 90/100, long 3/10, jobs 11846252 and 11846254).
  - It is being re-run on the final build **[pending]**.

### Against other systems (same H100, batch 1, same prompts; exp 34)

| System | 128K | 512K | 1M |
|---|---|---|---|
| vLLM, plain decode, BF16 | 12.5 | — | — |
| vLLM, plain decode, FP8 weights and KV | 8.2 | 18.1 | does not fit comfortably |
| vLLM + EAGLE-3 (public drafter) | 14.2 | — | — |
| vLLM + DFlash, FP8 | 5.8 | 13.4 | — |
| vLLM + FOLD + DFlash (best published long-context method) | 4.8 | out of memory | — |
| **Ours** | **~3.0** | **~5.3** | **8.6 → ~6.5–7** |

- **Lossless is relative to each system's own config.** Each vLLM system is lossless against its own plain decode, not against ours, because it uses a different cache precision.
- **No published lossless speculative decoding exists at 1M on one GPU** (see `experiments/PRIOR_ART.md`). The longest on-GPU results are about 256K.

## What made it fast

1. **Speculative decoding with tree verify (exp 31).**
   - A verify kernel reads the 4-bit cache once for up to 16 draft rows (`wg_read_v2`, PATHS tree addressing).
   - FP8 split-K GEMVs.
   - CUDA graphs.
   - A prefill cache for benchmarking.
   - The main-tile addressing fix cut the 1M verify round from 28.9 to 27.6 ms, with bit-identical output.
2. **A trained long-context EAGLE-3 drafter (exp 33).**
   - Self-distilled on the model's own greedy outputs at 2K–128K.
   - It runs a fused draft round of ~1.3 ms with a window-capped draft KV.
   - Default arm: tree k4 D8 T12 plus a 3-token lookup. This is the default at all lengths.
3. **Exactness engineering.** A token stream that matches greedy only most of the time is not lossless, so these were found and fixed:
   - **Capacity-independent split plans:** `FastSpecDecoder.capacity_for` stops output depending on `max_new`.
   - **Pinned Triton autotune choices:** `autotune_pin.py` stops kernel config choices varying from process to process.
   - **Fused bookkeeping fixes.**
4. **Gated suffix lookup (exp 31, 0000L)** **[pending H100 confirmation]**:
   - Each round, a hashed suffix index decides between a 5-token copy, a 3-token copy, or giving all rows to the drafter tree.
   - Simulated gain: −2.4% / −1.3% / −6.3% at 128K / 512K / 1M.
5. **Host-check cleanup (exp 31, 0000K):** async copies replace blocking reads, about 1%.

## What we tried that did not pay off (kept as documented negatives)

| Idea | Experiment | Outcome |
|---|---|---|
| Sparse / landmark attention for the target | exp 21, 24, 32 | Lossy at 1M, or failed the facts test. Not allowed under the lossless rule |
| INT4 self-drafter, 2-bit bit-plane draft cache | exp 26, 28 | The draft was too inaccurate, or not cheaper end to end |
| Self-speculation over a sparse view of our own cache | exp 25, 31 | Superseded by the trained drafter |
| Adaptive-depth draft tree | exp 33 | Lossless. +5.1% / −4.7% / +1.0% at 128K / 512K / 1M, so it failed the decision rule. Kept as an option |
| FOLD-style far-context memory for the drafter; far-context pages | exp 33, 34 | Tokens per verify −8% to −38%. The oracle ceiling was ≤10.5%. Closed |
| Verify-kernel restructuring (kt, wg3, v8 layouts) | exp 31 | None beat the current kernel at T=16 without changing results. Faster routes need FP8 Q/P math, which is lossy. Closed |
| DFlash block drafter, fine-tuned | exp 35 | Fine-tuning raised tokens per verify by 15–25%, but it is still 13–23% slower than our EAGLE-3 default. Closed |
| Cutting the "~1 ms/round" overhead | exp 31 | Mostly a stale estimate. The real host cost was ~0.1–0.3 ms/round and is fixed |

## Where the time goes now (1M, one verify round)

- **Verify:** ~27.6 ms. About 24 ms of it is reading the 4-bit cache (32 layers), at roughly half of HBM bandwidth.
- **Draft:** ~1.3 ms.
- **Bookkeeping and host:** a few tenths of a ms.
- **Tokens per verify:** about 4.5.

## If we come back to this

- **Faster lossless cache-read kernel.** This is the biggest lever. Reaching ~80% of bandwidth would take 1M to roughly 5 ms/token. Several attempts failed to beat the current kernel without changing reduction results.
- **More accepted tokens per round** from the drafter. Each +0.5 tokens per round is about −10%. Gains from training are flattening.
- **Ceiling:** below ~4 ms/token at 1M would need both of the above. Below ~3.5 ms is not credible while staying lossless.

## Where things are

| Item | Location |
|---|---|
| Full run log and per-section results | `experiments/exp_31_fast_spec/HANDOFF.md` |
| Drafter | `experiments/exp_33_long_drafter/README.md` |
| Baselines | `benchmarks/exp_34_vllm_baseline/compare_*.json` |
| DFlash negative result | `experiments/exp_35_dflash_ft/README.md`, `benchmarks/exp_35_dflash_ft/` |
| Prior-art map | `experiments/PRIOR_ART.md` |
| Cluster setup | `scripts/fir/README` (Fir; Rorqual and Nibi notes **[pending]**) |
