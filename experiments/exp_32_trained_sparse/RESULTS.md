# Exp 32 results: trained DuoAttention gates + trained 1-layer EAGLE drafter, 1M decode on one H100

Nemotron-8B-UltraLong-1M (`BB_MODEL=nemotron`), FP8 weights, 4-bit TurboKV cache, batch 1, one H100 80GB (Fir).
Target was <= 1.5 ms/token at 1M with 1M facts >= ~90/100. **Not reached.**

**Status after round 2 (2026-12-18):**
- **The DuoAttention / trained-gate track is closed as a negative result** (sections 3 and 10). No gate arm passes the 1M facts test: the needle drops by 3-4/25 and long falls to 2/10 vs dense 4/10, even with the format-keyed `/ans` switch. The project now allows only lossless methods (output == the model's own greedy decode), so lossy arms are out of scope regardless.
- **Speed on held-out prompts** (section 12) supersedes the section 4 bench, whose prompt reused the drafter's training paragraphs:
  - best lossless at 1M: `lossless_chain3` with the split-K linears, 15.8 ms/token (2.57x vs the StaticDecoder's 40.6 ms)
  - tokens/verify on held-out text is only 1.21
- **Kept output: the row-invariant split-K FP8 kernel** (`fp8_gemv.py`, section 11). It is 10% faster per forward (3.50 → 3.15 ms), and its stream-safe counters are in place for exp 31 to adopt. Section 13 budgets the next lossless kernel step.

Section 4's speed tables (job 11636195) and the chain arms in section 11's e2e table used the synthetic bench prompt,
so they are superseded by section 12. Section 11's direct-arm deltas and its microbench stand.

All numbers are measured on Fir H100 jobs; nothing here is projected unless labelled so.

## 1. HANDOFF.md claims, checked

| Claim (HANDOFF.md) | Verdict | Evidence |
|---|---|---|
| Gate training: 300 steps, 491.8 s + 129.6 s prep | **Verified** | `exp32-gates-11610660.out` |
| "p=0.125 dense heads ~ p=1.0" | **Refuted at long context** | val 791K: p=0.125 gets 0/8 facts vs 6/8 dense (table 2) |
| 21/21 CUDA tests pass | Verified (re-run on 3080 and H100) | section 7 |
| `duo_tree16` output "100% bit-identical" to `duo_direct` | **Refuted** | match=False at 128K/512K/1M. A branch node sits in a different cache slot during verify than after compaction, so its key is summed in another order. Chains (no compaction) are bit-identical |
| `lossless_tree16` 3.5-5.5 ms/token at 1M | **Refuted** | 27.3 ms/token at 1M: a 16-row full-cache verify costs 55.7 ms per round |
| `duo_tree16` <= 1.5 ms/token at 1M | **Refuted** | 8.7 ms/token at 1M |
| Drafter 5-8 tokens/verify | **Refuted** | offline val estimate 3.7 (chain5) / 4.2 (tree16); measured 1.6-2.3 on the bench, 1.25-1.30 on the real 1M prompts |
| Kernel overhead diagnosis | Misleading | Measured eagerly. In CUDA graphs the real costs were (a) the indexed dense kernel at ~1 TB/s vs fast_read at ~2.5 TB/s and (b) a ~1.3 ms/forward streaming path: one CTA per head, plus fp32 cuBLAS rotations. Both fixed (section 5) |
| Chain round with all drafts accepted | **Bug found and fixed** | `_round_chain` indexed past `st_v` when a == gamma (device assert in job 11617283); new CPU test |
| Streaming window anchored on verify L0 "for row invariance" | **Bug** | Made duo spec arms differ from duo_direct. Fixed with a per-row window (`p - window`); now chain == direct |

## 2. Training cost and gate selection (validation only)

| Component | Job | Cost |
|---|---|---|
| DuoAttention gates (256 params) | 11610660 | 129.6 s prefill prep + 491.8 s train = 10.4 min H100 (+ val sweep) |
| CompactEagleDrafter (38.3M params, 38.6 MB FP8) | 11612149 | 286 s trajectory gen + 24.6 s tap extraction + 48.3 s train (14 epochs) = 6.0 min H100 |

Drafter data: 314 self-distilled trajectories (283 train / 31 val) on synthetic prose at 1-4K context. Final val
top-1 0.74 (train 0.95: overfit). Offline tokens/verify estimate: chain5 3.71, tree16 4.19.

Dense fraction chosen **on the disjoint val split only** (synthetic val templates, never the exp 21 test prompts):

| dense fraction (heads) | val 103K facts | val 791K facts |
|---|---|---|
| 1.0 (256) | 15/16 | 6/8 |
| 0.25 (64) | 15/16 | 7/8 |
| 0.1875 (48) | 14/16 | 6/8 |
| **0.15625 (40)** | **15/16** | **7/8** |
| 0.125 (32) | 10/16 | 0/8 |
| 0.09375 (24) | 2/16 | 1/8 |

Pre-registered test arms: 0.15625 (smallest fraction matching dense on val) and 0.25.

## 3. 1M facts test: exp 21 set (start=5, 25 prompts + 10 long, ~979K tokens), never used for tuning

Same test as `eval_facts.py --arm turbo --kv-bits 4 --bytes 4848732 --start 5 --n 25 --long-n 10 --fp8`
(cached `prompts_mk1_4848732_5_25_10.pt`), one prefill per prompt, all arms restart from the same state.
Baseline from exp 21: needle 19/25, facts 92/100, long 3/10.

**Run B (final), job 11626418:** head-sorted model, prefix kernels, trained drafter
(`facts_1m_exp32_sorted.json`):

| arm | lossy? | needle | facts | long | ms/token | tokens/verify | output == reference |
|---|---|---|---|---|---|---|---|
| dense | lossless (reference) | 19/25 | 91/100 | 4/10 | 19.8 | 1.00 | - |
| lossless_chain3 | lossless | 19/25 | 91/100 | 4/10 | 15.0 | 1.30 | **35/35 identical to dense** |
| duo 5/32 (40 heads) | lossy | 14/25 | **93/100** | 0/10 | 9.6 | 1.00 | - |
| duo_chain3 5/32 | lossy | 14/25 | 93/100 | 0/10 | 8.2 | 1.25 | **35/35 identical to duo 5/32** |
| duo 1/4 (64 heads) | lossy | 16/25 | 89/100 | 0/10 | 11.4 | 1.00 | - |
| duo_chain3 1/4 | lossy | 16/25 | 89/100 | 0/10 | 9.3 | 1.29 | **35/35 identical to duo 1/4** |

**Run A, job 11614083:** unsorted model, indexed kernel, the old L0-anchored window
(`facts_1m_exp32_multi.json`):

| arm | needle | facts | long |
|---|---|---|---|
| dense | 19/25 | 92/100 | 3/10 |
| duo 3/8 (96 heads) | 16/25 | 84/100 | 0/10 |
| duo 1/4 | 17/25 | 89/100 | 0/10 |
| duo 3/16 | 12/25 | 88/100 | 0/10 |
| duo 5/32 | 12/25 | 91/100 | 0/10 |

Reading:
- The facts metric holds: duo 5/32 scores 91-93/100 against dense 91-92.
- The **needle drops by 3-7 / 25**.
- **Long (summarize, then answer) goes to 0/10 at every trained fraction**, even 3/8.
  - The streaming heads lose the needle when the answer comes after ~150 generated tokens. This is the quality blocker for any DuoAttention arm.
- Run A and run B dense differ on 5/25 facts outputs and on all 10 long outputs.
  - Same function, but different attention kernels and summation order, plus greedy decoding.
  - The ±1-2 swings between runs are rounding noise, not signal.
- facts ms/token is decoded in blocks of 8 with a host sync per block, and answers are short. Section 4 has the clean speed numbers.

## 4. Speed: 128K / 512K / 1M (SUPERSEDED by section 12: this prompt reused the drafter's training paragraphs)

Bench: one prefill of a synthetic val prompt per length, a dense-appended summary question, then 192 greedy tokens
per arm in CUDA graphs. `match` = token-identical to the arm's reference:
- dense_direct for LOSSLESS arms
- duo_direct at the same fraction for LOSSY arms

Speedups are vs the original StaticDecoder at the same length (11.7 / 23.8 / 40.6 ms) and vs this run's own dense_direct.

**Final, job 11636195** (`bench_prefix_v3_split.json`, split stream kernel):

| len | arm | lossy? | ms/token | vs StaticDecoder | vs own dense | tokens/verify | match |
|---|---|---|---|---|---|---|---|
| 128K | dense_direct | lossless (ref) | 6.93 | 1.69x | 1.00x | 1.00 | - |
| 128K | lossless_chain3 | lossless | **3.44** | 3.41x | 2.02x | 2.32 | True |
| 128K | duo_direct 5/32 | lossy (ref) | 5.95 | 1.97x | 1.16x | 1.00 | - |
| 128K | duo_chain3 5/32 | lossy | 3.67 | 3.19x | 1.89x | 1.86 | True |
| 128K | duo_chain5 5/32 | lossy | 3.77 | 3.10x | 1.84x | 2.05 | True |
| 128K | duo_chain3 1/4 | lossy | 3.63 | 3.22x | 1.91x | 1.98 | True |
| 512K | dense_direct | lossless (ref) | 12.19 | 1.95x | 1.00x | 1.00 | - |
| 512K | lossless_chain3 | lossless | 7.05 | 3.37x | 1.73x | 1.88 | True |
| 512K | duo_direct 5/32 | lossy (ref) | 7.04 | 3.38x | 1.73x | 1.00 | - |
| 512K | duo_chain3 5/32 | lossy | **4.64** | 5.12x | 2.62x | 1.66 | True |
| 512K | duo_chain5 5/32 | lossy | 5.30 | 4.49x | 2.30x | 1.73 | True |
| 512K | duo_chain3 1/4 | lossy | 5.16 | 4.61x | 2.36x | 1.67 | True |
| 1M | dense_direct | lossless (ref) | 18.83 | 2.16x | 1.00x | 1.00 | - |
| 1M | lossless_chain3 | lossless | **12.49** | 3.25x | 1.51x | 1.61 | True |
| 1M | duo_direct 5/32 | lossy (ref) | 8.00 | 5.08x | 2.35x | 1.00 | - |
| 1M | duo_chain3 5/32 | lossy | **5.39** | 7.53x | 3.49x | 1.65 | True |
| 1M | duo_chain5 5/32 | lossy | 6.53 | 6.22x | 2.88x | 1.70 | True |
| 1M | duo_direct 1/4 | lossy (ref) | 9.61 | 4.23x | 1.96x | 1.00 | - |
| 1M | duo_chain3 1/4 | lossy | 6.25 | 6.49x | 3.01x | 1.68 | True |

**Tree and chain5 arms, job 11622287** (`bench_prefix_v2.json`): same prefix kernels with the earlier one-CTA stream kernel. Not rerun because they lose to chain3.

| len | lossless_chain5 | lossless_tree16 | duo_tree16 5/32 | duo_tree16 1/4 |
|---|---|---|---|---|
| 128K | 3.78 (tpv 2.65, True) | 4.28 (tpv 3.50, **False**) | 4.66 (tpv 2.28, **False**) | 4.95 (**False**) |
| 512K | 9.67 (2.01, True) | 10.22 (3.26, **False**) | 6.95 (1.96, **False**) | 8.47 (**False**) |
| 1M | 18.83 (1.67, True) | 27.35 (2.04, **False**) | 8.69 (2.04, **False**) | 11.49 (**False**) |

`lossless_hier` (job 11619813, 1M, 5/32): 28.6 ms/token, tpv 6.23, match True. It is host-synced and runs an eager full verify every 16 tokens, so it is not competitive.

Kernel progression at 1M (ms/token):

| arm | indexed kernel (as handed over) | prefix + one-CTA stream | prefix + split stream |
|---|---|---|---|
| dense_direct | 39.5 | 18.8 | 18.8 |
| duo_direct 5/32 | 13.6 | 9.10 | **8.00** |
| duo_chain3 5/32 | - | 5.45 | **5.39** |

## 5. Kernel work

1. **Head-sorted prefix layout** (`prefix_attend.py`).
   - Each layer's KV heads are permuted by descending trained alpha. This touches q/k/v rows and o_proj columns, before FP8 install, and leaves the model function unchanged (tested).
   - Any global top-k mask is then a per-layer prefix `kc[:nd]`. Dense heads go through exp 25 `fast_causal_decode` (row-invariant v8 tile, about 2.5 TB/s) on views, with no copies and no head indirection.
   - dense_direct at 1M: 39.5 → 18.8 ms. duo_direct 5/32: 13.6 → 9.1 ms.
2. **Per-row streaming window.** A row at position p sees `k < sink or k >= p - window`. That makes verify row j equal the one-token step at L0 + j bit for bit, so chain spec == direct.
3. **Split stream path** (`fast_stream_attend`, `cuda_head_selective.py`). The profiler showed the streaming heads cost about 1.3 ms per forward at any length (8K: duo_direct 6.19 ms vs dense_direct 4.95 ms):
   - one CTA per streaming head: 26 µs/layer
   - 64 fp32 cuBLAS rotation GEMMs per forward
   - zero/copy/permute launches

   Now each head's sink + window blocks are split over 8 CTAs, assigned by absolute block index (`b % 8`). Each split's keys for a row then depend only on its position, and the merge runs in a fixed split order, so rows stay bit-identical across T. The q rotation and the merge+un-rotation are one-block-per-row kernels like fast_read's prep_q / merge_out.
   - 3 launches instead of about 9 per layer.
   - 3080 microbench, stream-only: 68 → 26 µs/layer.
   - H100: 128K duo_direct 7.00 → 5.95 ms, 1M 9.10 → 8.00 ms.
4. **Where one forward goes now** (H100, `prof_floor.py`; per-kernel GPU time vs CUDA-graph replay time):

   | ms per forward (T=1) | 8K duo 5/32 | 8K dense | 128K duo 5/32 | 128K dense |
   |---|---|---|---|---|
   | graph replay, one-CTA stream kernel (job 11627684) | 6.19 | 4.95 | 6.80 | 6.83 |
   | graph replay, split stream kernel (job 11639935) | **5.25** | 4.91 | **5.82** | 6.87 |
   | FP8 GEMMs (split run) | 3.87 | 3.92 | 4.14 | 3.91 |
   | streaming path, kernels only (one-CTA → split) | 1.27 → 0.62 | - | 1.34 → 0.66 | - |
   | dense attention read (fast_read) | 0.16 (20 of 32 layers have nd > 0) | 0.41 | 0.65 | 2.26 |

   - The graph adds no launch gap: the kernel sum ≈ replay time.
   - The streaming path still costs about 0.34 ms more than dense at 8K. The stream kernel is 12 µs/layer for one 128-token stage per CTA; splitting it into 32-token stages is the next step there.
   - Files: `prof_floor_coop.json`, `prof_floor_split.json`.
   - FP8 GEMMs (`_fused_lin` + `_fused_gate_up_silu`) take 3.9 ms for 8.04 GB of weights, about 2.07 TB/s. Even at T=1, about 4.9 ms of each forward is not attention.
   - At 1M, a dense forward is 18.8 ms, of which about 14 ms is the 4-bit cache read.

## 6. Measured vs projected

| quantity | HANDOFF projection | measured |
|---|---|---|
| duo_tree16 1M | <= 1.5 ms/token | 8.69 ms (tree is not bit-identical either) |
| best lossy 1M | <= 1.5 ms/token | 5.39 ms (duo_chain3 5/32, bench); 8.2 ms on the real facts prompts |
| lossless_tree16 1M | 3.5-5.5 ms/token | 27.3 ms |
| best lossless 1M | 3.5-5.5 ms/token | 12.5 ms (lossless_chain3, bench); 15.0 ms on the facts prompts |
| tokens/verify | 5-8 | 1.6-2.3 bench, 1.25-1.30 real 1M prompts |
| weight floor per forward | 2.9-3.7 ms | 3.9 ms FP8 GEMMs + about 1 ms other non-attention (T=1) |
| p=0.125 quality | ≈ dense | 0/8 val facts at 791K |
| 1M facts at the chosen fraction | >= 90/100 | 91-93/100 facts, but needle 12-14/25 and long 0/10 |

With roughly 5 ms of non-attention cost per forward, 1.5 ms/token needs at least 4 accepted tokens per verify, and
that is before any attention. The drafter delivers 1.25-1.30 on the real prompts.

## 7. Tests

- Mac (CPU): `python3 -m pytest tests/test_exp32_decoder.py tests/test_exp32_prefix.py -q` → `6 passed, 33 skipped`.
- RTX 3080 (sm_86): `pytest tests/test_exp32_prefix.py tests/test_exp32_decoder.py -k "not parse_arm"` → `38 passed`.
  - `parse_arm` needs `exp_21_kascade.common`, which is not synced to the PC. It passes on the Mac.
- H100 (job 11615219, before the split kernel): `21 passed in 420 s`.

New or changed tests:
- `test_fast_stream_attend_matches_reference_and_coop`: L0 ∈ {60, 200, 700, 1660} × T ∈ {1, 4, 16}, causal and branching tree.
- `test_fast_stream_attend_tree_rows_equal_chain_rows`
- `test_verify_row_equals_one_token_step_at_its_position[prefix|prefix_coop|indexed]`
- `test_prefix_attend_row_invariant_across_T_and_chain_tree`
- `test_decoder_prefix_attn_spec_matches_direct`: chain == direct and lossless chain == dense. Tree equality is no longer asserted (see section 1).
- `test_chain_round_all_drafts_accepted_cpu`: the tree depth check was dropped, because topk tie order over all-zero logits is platform-specific.
- `test_set_head_dense_restart_matches_fresh_decoder_cpu`
- `test_sort_kv_heads_same_function_and_prefix_masks`

## 8. Fir jobs

| job | what |
|---|---|
| 11610660 | gate training + val sweep (Gemini's, collected) |
| 11612149 | drafter training (Gemini's, collected) |
| 11614083 | facts run A (unsorted, indexed, old window) |
| 11615219 | bench attempt 1: failed on an inference-mode bug in restore_state (GPU tests passed: 21/21) |
| 11617283 | bench attempt 2: failed on the chain a == gamma bug (fixed) |
| 11619813 | bench v1 (old window; includes indexed kernel and lossless_hier) |
| 11622287 | bench v2 (per-row window, all prefix arms incl. trees) |
| 11626418 | facts run B (final: sorted, prefix, drafter) |
| 11627684 | profiler, one-CTA stream kernel |
| 11631283 | profiler, first split kernel (slow rotation kernels, replaced) |
| 11636195 | bench v3 (split stream kernel) |
| 11639935 | profiler, final split kernel |
| 11643693 | round 2: build disjoint prompt sets (CPU) |
| 11644227 | round 2: val sweep, old gates (windows, floor, /ans) |
| 11644545 | round 2: gate retraining on long targets (77 min) |
| 11651848, 11655742 | fp8_gemv sweep + microbench v1 / v2 (+ H100 tests) |
| 11658355 | e2e old vs split-K linears (synthetic prompt; chain arms superseded) |
| 11659753 | round 2: val sweep, retrained gates |
| 11667198 | round 2: 1M facts test, /ans arms (ran once) |
| 11677186 | held-out speed bench, 4 prompts × 3 lengths |
| 11682590 | 256K conf-switch screen: cancelled before start (lossy track closed) |
| 11691730 | linear floor + fused RMSNorm microbench (section 14) |

## 9. Next steps

Round 1's list is replaced by section 15. Sections 10-14 are round 2.

## 10. Round 2, task 1: long-answer retrieval (summarize, then answer)

All tuning in this section used the disjoint val set from `long_data.py`:
- RULER niah_multikey_1 with seed 2002 (val) or 1001 (train)
- synth_data VAL_TEMPLATES / TRAIN_TEMPLATES facts, at depths 0.08-0.92
- the same LONG_ASK as the test
- `build_rows` refuses seed 42, the test seed

Val set: 10 prompts at 4848732 bytes (~979K tokens), 4 facts each, plus 10 long rows. Test set (exp 21, start=5) was
run once, with arms fixed before the run.

New arm options in `facts_multi.py`:

| option | meaning |
|---|---|
| `/w<N>` | streaming window N |
| `/f<k>` | per-layer floor of k dense heads (`prefix_attend.floor_mask`) |
| `/ans` | decode with the duo mask until the generated text contains "answer is", rewind to that token, then finish the turn with every head dense (`dense_direct`; `lossless_chain g` for `duo_chain g`) |

"answer is" is the answer format that LONG_ASK asks for, so `/ans` keys on the prompt's own output format. It is not a learned trigger. The facts questions end in "The answer is:" inside the prompt, so `/ans` never fires there: facts and needle results equal the plain duo arm.

**Retrained gates (`train_gates_long.py`, job 11644545).**
- Training data: 11 train prompts (6 at 245K, 3 at 490K, 2 at 980K tokens), each used as
  - a long-generation example: the dense teacher summarizes, then answers, up to 400 tokens
  - a facts example: needle plus 4 follow-ups

  That gives 33 weighted examples (long ones ×2).
- Loss weights:

  | token span | weight |
  |---|---|
  | prompt | 0.25 |
  | generated text | 1 |
  | answer span (teacher correct) | 10 |
  | answer span (teacher wrong) | 3 |

- KL to the dense teacher's top-64 logits, plus hidden-state MSE, plus L1. Same trainer as round 1 (`train_duo_gates`, 300 steps).
- Cost: 759 s prep + 3878 s train = **77 min H100**.
- The dense teacher solved 5/11 long examples.
- The new top-40 heads overlap the old top-40 on only 21.

**Val results (10 needle / 40 facts / 10 long).** Two jobs:
- 11644227, old gates (`val_variants_v1.json`)
- 11659753, retrained gates (`val_gates_long.json`)

| gates | arm | dense heads | needle | facts | long | long final number == dense | ms/token (facts prompts) |
|---|---|---|---|---|---|---|---|
| - | dense | 256 | 8/10 | 36-38/40 | 6-7/10 | 10/10 | 18.6 |
| old | duo 5/32 | 40 | 5/10 | 37/40 | 2/10 | 6/10 | 8.08 |
| old | duo 1/4 | 64 | 8/10 | 39/40 | 3/10 | 4/10 | 9.63 |
| old | duo 1/4 /w2048 | 64 | 7/10 | 37/40 | 2/10 | 4/10 | 9.91 |
| old | duo 1/4 /w4096 | 64 | 8/10 | 38/40 | 3/10 | 6/10 | 10.52 |
| old | duo 1/4 /f1 (floor 1 per layer) | 64 | 8/10 | 34/40 | 2/10 | 4/10 | 9.99 |
| old | duo 5/32 /w2048 | 40 | 5/10 | 37/40 | 1/10 | 4/10 | 8.64 |
| old | **duo 1/4 /ans** | 64 | 8/10 | 39/40 | **6/10** | 7/10 | 9.83 |
| retrained | duo 5/32 | 40 | 4/10 | **8/40** | 1/10 | 2/10 | 8.10 |
| retrained | duo 3/16 | 48 | 7/10 | 20/40 | 2/10 | 4/10 | 8.54 |
| retrained | duo 1/4 | 64 | 7/10 | 39/40 | 2/10 | 5/10 | 9.59 |
| retrained | duo 5/32 /ans | 40 | 4/10 | 8/40 | 7/10 | 9/10 | 8.39 |
| retrained | duo 3/16 /ans | 48 | 7/10 | 20/40 | 7/10 | 9/10 | 8.81 |
| retrained | duo 1/4 /ans | 64 | 7/10 | 39/40 | 7/10 | 9/10 | 9.81 |

What the val sweep shows:
- **Retraining on long-generation targets failed.**
  - Long without `/ans` did not improve: 1-2/10 vs 2-3/10 with the old gates.
  - Facts collapsed at low fractions: 8/40 at 5/32 vs 37/40 with the old gates.
  - 33 examples is a small set, and the loss weighting moved the top heads toward the summarizing phase.
- **A wider window and a per-layer floor do not help.**
  - The question stays inside the 512-token window, since the summaries are only 120-200 tokens.
  - What the streaming heads lose is the needle value deep in the context, not the question.
- **`/ans` restores long to the dense level** at any fraction, for about 0.2-0.3 ms/token on these prompts.
  - The switch happens at generated token 120-200, and the dense tail is about 7 tokens.

Pre-registered test arms (old gates, sorted model, trained drafter): dense, duo 1/4 /ans, duo_chain3 1/4 /ans,
duo 5/32 /ans, duo_chain3 5/32 /ans. The primary arm is 1/4 /ans, the one that passed on val. 5/32 /ans is secondary: on val its
facts were 37/40 (old gates), but its needle dropped to 5/10.

**1M test, run once with the arms above (job 11667198, `facts_1m_exp32_ans.json`, 55 min).** Exp 21 set, start=5:
25 facts prompts and 10 long, old gates, sorted model, exp 31 linears.

| arm | lossy? | needle | facts | long | long final number == dense | ms/token | tpv | output == reference |
|---|---|---|---|---|---|---|---|---|
| dense | lossless (reference) | 19/25 | 91/100 | 4/10 | - | 19.9 | 1.00 | - |
| duo 1/4 /ans | lossy | 16/25 | 90/100 | **2/10** | 7/10 | 10.4 | 1.00 | - |
| duo_chain3 1/4 /ans | lossy | 16/25 | 90/100 | 2/10 | 7/10 | 8.0 | 1.30 | **35/35 identical to duo 1/4 /ans** |
| duo 5/32 /ans | lossy | 15/25 | 91/100 | **2/10** | 6/10 | 8.6 | 1.00 | - |
| duo_chain3 5/32 /ans | lossy | 15/25 | 91/100 | 2/10 | 6/10 | 7.0 | 1.27 | **35/35 identical to duo 5/32 /ans** |

**/ans fails on the test**, even before discounting it:
- **Long is 2/10 vs dense 4/10** at both fractions. The goal was ≥ 3/10. Val had shown 6/10 vs dense 6/10, so the val result did not carry over.
- **On one row (long idx 4), every duo arm stopped after 15 tokens** with no number, so the switch never fired.
- **On another row, the dense tail answered with a different number than dense did.** Once the summary is written with streaming heads, reading densely at answer time does not always recover the needle.
- Facts are 90-91/100, which meets ≥ 90. The needle drops by 3-4/25.

**How to read /ans (independent review, accepted).** It is a format-specific diagnostic, not a method and not a pass:
- "answer is" is the literal output format that LONG_ASK asks for.
- `long_data.py`'s val set shares the test's distribution: the same RULER niah_multikey_1 essay haystack, needle template and LONG_ASK, with only the seed changed. So the val → test step above is in-distribution, and the /ans val numbers are not independent evidence.

The trigger-free replacement is section 10b.

### 10b. Trigger-free dense switch on low confidence (`/c<tau>`), screened on a disjoint corpus

**Mechanism** (`facts_multi.ConfChat`, `decoder.conf_out`). Every target forward stores each row's top-1 softmax probability. The DuoAttention arm decodes in 16-token chunks. At the first emitted token whose probability is below tau, that token and everything after it in the chunk are discarded, and that position (plus K-1 more with `/k<K>`) is decoded with every head dense, using `dense_direct` or `lossless_chain g`. Sparse decoding then resumes.
- No text pattern is involved, and it applies to every answer, not only long ones.
- The discarded sparse forwards are counted in ms/token.
- Chain rows store the same probabilities as one-token steps, so `duo_chain3/c` == `duo/c` token for token (test below).

**Tuning set** (`doc_data.py`, never the RULER/essay distribution):
- Haystacks are exp 33's train-split govreport, arxiv and pg19 documents. Exp 33's `clean()` drops any document containing RULER, essay or facts strings.
- Five new fact templates, a "Reply with the number only." needle question, and a long question with a different format: an overview first, then a line "Final value: <number>", scored by the last 5-8 digit number.

Following the cheap-first workflow, the screen runs at 256K (10 prompts, job 11682590) before any 1M run.

**Not run.** The 256K screen (job 11682590) was cancelled before it started, when the project switched to lossless
methods only. A confidence switch only lowers how often a lossy arm is wrong, so it is lossy by construction. The code
(`ConfChat`, `decoder.conf_out`, `doc_data.py`) and its tests stay in the tree as a record:
- tau → 1 reproduces dense_direct exactly; tau → 0 reproduces duo_direct exactly; chain == direct
- `test_conf_switch_all_or_nothing_equals_dense_or_duo_cpu`, `test_conf_out_matches_softmax_and_chain_rows_cpu`

**Negative result, gate track closed:**

| evidence | finding |
|---|---|
| round 1 test (job 11626418) | duo 5/32 and 1/4: facts 89-93/100, needle -3 to -5/25, **long 0/10** (dense 4/10) |
| retrained gates on long targets (job 11644545, 77 H100-min) | worse than the original gates on val (facts 8/40 at 5/32) |
| window 2048/4096, per-layer floor (val) | no gain |
| `/ans` dense answer tail (format-keyed diagnostic) | val 6/10 = dense, but **test 2/10 vs dense 4/10** (job 11667198) |

The streaming heads lose needle values once a long answer is written, and nothing that only re-reads densely at the
end recovers it reliably.

## 11. Round 2, task 2: row-invariant FP8 skinny GEMM (`fp8_gemv.py`)

W8A16, M = 1..16. Each column tile's K range is split over SPLIT CTAs:
- each split stores an fp32 partial and bumps a per-tile counter (acq_rel atomic)
- the last CTA to arrive sums the partials in split order 0..SPLIT-1 and runs exp 31's epilogue: one launch, deterministic

Rows are padded to one 16-row MMA tile, and the config is a fixed function of (kind, N, K), never of T, so each row is
bit-identical for every T in 1..16. Weights whose shape tiles evenly use unmasked 16-byte loads.

**Microbench**, H100, CUDA graphs, random FP8 weights with per-row scales:
- Configs are chosen by sweeping 4 BN × 3 BK × 6 SPLIT × 2 warps × 3 stages per shape.
- Jobs: 11651848 (`fp8_gemv_bench_v1.json`, masked loads) and **11655742 (`fp8_gemv_bench_v2.json`, final)**.

| shape (N × K) | weight MB | exp 31 µs (T=1/4/16) | exp 32 µs (T=1/4/16) | TB/s old → new (T=1) | row-invariant 1..16 | mean abs err vs FP32 new / old |
|---|---|---|---|---|---|---|
| qkv 6144×4096 | 25.2 | 13.8 / 14.6 / 14.3 | 11.8 / 11.8 / 11.8 | 1.82 → 2.13 | True | 5.337e-4 / 5.337e-4 |
| o 4096×4096 | 16.8 | 10.0 / 10.7 / 10.3 | 8.9 / 8.9 / 9.1 | 1.68 → 1.88 | True | 5.402e-4 / 5.402e-4 |
| gate_up 2×14336×4096 | 117.4 | 48.3 / 47.8 / 47.6 | 46.7 / 47.1 / 47.5 | 2.43 → 2.51 | True | 1.998e-4 / 1.998e-4 |
| down 4096×14336 | 58.7 | 32.0 / 34.1 / 32.3 | 25.5 / 25.6 / 25.4 | 1.84 → 2.30 | True | 1.003e-3 / 1.003e-3 |
| lm_head 128256×4096 | 525.3 | 173.8 / 181.3 / 194.1 | 173.7 / 175.6 / 199.7 | 3.02 → 3.02 | True | 5.408e-4 / 5.408e-4 |
| **per forward** (32 layers + lm_head, T=1) | 7505 | **3502 µs** | **3148 µs (-10%)** | 2.14 → 2.38 | | |

The ~3 TB/s target is met only for lm_head:
- **qkv and o are latency-bound.** At 3 TB/s, 17-25 MB is 5.6-8.4 µs, and the fixed cost per kernel (launch ramp plus the last-CTA reduction) is about 3 µs.
- **gate_up does not move** in any config: 2.5 TB/s at BN 32-64 with split 1-2.
- **down gains the most** (+25%): exp 31 ran only 64 CTAs on 132 SMs.

Getting the small shapes near 3 TB/s needs cross-op fusion or a persistent kernel, not a better GEMV.

**End to end in the exp 32 decoder** (job 11658355, `bench_prefix_splitk.json`): the same prefill, with arms run on
`--linears exp31` then `splitk`.

> Two caveats on this table:
> - It used the synthetic bench prompt, which is built from the drafter's training paragraphs. Its **chain-arm ms/token is superseded by section 12**; only the direct-arm deltas carry over.
> - The "(N.Nx)" column printed in that job's log divides by the 1M StaticDecoder time (40.6 ms) at every length. The table below uses per-length baselines. `bench_prefix.py` now does too (`STATIC_MS`). Columns:
- vs Static: speedup vs the StaticDecoder at the same length (11.7 / 23.8 / 40.6 ms)
- vs dense: speedup vs this run's splitk dense_direct
- tpv: tokens per verify
- match: chain == direct, lossless == dense, token-identical, splitk run

| len | arm | lossy? | exp31 ms/token | splitk ms/token | change | vs Static | vs dense | tpv exp31 / splitk | match |
|---|---|---|---|---|---|---|---|---|---|
| 128K | dense_direct | lossless | 6.94 | 6.81 | -0.13 | 1.72x | 1.00x | 1.00 / 1.00 | True |
| 128K | lossless_chain3 | lossless | 3.42 | 3.11 | -0.31 | 3.76x | 2.19x | 2.32 / 2.45 | True |
| 128K | duo_direct 5/32 | lossy | 5.98 | 5.58 | -0.40 | 2.10x | 1.22x | 1.00 / 1.00 | True |
| 128K | duo_chain3 5/32 | lossy | 3.66 | 3.62 | -0.04 | 3.23x | 1.88x | 1.86 / 1.76 | True |
| 128K | duo_direct 1/4 | lossy | 6.28 | 6.00 | -0.28 | 1.95x | 1.14x | 1.00 / 1.00 | True |
| 128K | duo_chain3 1/4 | lossy | 3.62 | 3.60 | -0.02 | 3.25x | 1.89x | 1.98 / 1.89 | True |
| 512K | dense_direct | lossless | 12.19 | 11.83 | -0.36 | 2.01x | 1.00x | 1.00 / 1.00 | True |
| 512K | lossless_chain3 | lossless | 7.04 | 6.36 | -0.69 | 3.75x | 1.86x | 1.88 / 2.03 | True |
| 512K | duo_direct 5/32 | lossy | 7.04 | 6.66 | -0.38 | 3.57x | 1.78x | 1.00 / 1.00 | True |
| 512K | duo_chain3 5/32 | lossy | 4.64 | 4.88 | +0.24 | 4.88x | 2.43x | 1.66 / 1.51 | True |
| 512K | duo_direct 1/4 | lossy | 7.83 | 7.54 | -0.29 | 3.16x | 1.57x | 1.00 / 1.00 | True |
| 512K | duo_chain3 1/4 | lossy | 5.16 | 5.29 | +0.14 | 4.50x | 2.24x | 1.67 / 1.57 | True |
| 1M | dense_direct | lossless | 18.83 | 18.84 | +0.01 | 2.15x | 1.00x | 1.00 / 1.00 | True |
| 1M | lossless_chain3 | lossless | 12.48 | 11.56 | -0.92 | 3.51x | 1.63x | 1.61 / 1.68 | True |
| 1M | duo_direct 5/32 | lossy | 8.00 | 7.65 | -0.35 | 5.31x | 2.46x | 1.00 / 1.00 | True |
| 1M | duo_chain3 5/32 | lossy | 5.38 | 5.11 | -0.27 | 7.95x | 3.69x | 1.65 / 1.65 | True |
| 1M | duo_direct 1/4 | lossy | 9.61 | 9.28 | -0.33 | 4.38x | 2.03x | 1.00 / 1.00 | True |
| 1M | duo_chain3 1/4 | lossy | 6.24 | 5.90 | -0.34 | 6.88x | 3.19x | 1.68 / 1.70 | True |

Reading:
- **Direct arms are the clean comparison:** -0.28 to -0.40 ms/token, matching the -0.35 ms/forward microbench.
  - Dense 1M shows +0.01 here, but that is a measurement artifact of this 192-token run. One graph replay of the dense step (`time_parts`) takes 18.80 ms with exp 31 linears (job 11636195) and 18.50 ms with split-K (job 11658355), so -0.30 ms. The held-out re-bench (4 prompts, section 12) gives 18.47 → 18.23 ms/token (-0.23).
  - At 1M the dense forward is about 14 ms of 4-bit cache read plus about 4.5 ms of everything else, so the GEMM saving is a 1.6% effect there and easily hidden by run-to-run variance in a single short run.
- **Spec arms move with tokens/verify as well.**
  - The new kernel rounds differently from exp 31: same math, different K summation order. That changes the greedy text, and so the acceptance.
  - Example: 512K duo_chain3 5/32 accepted 1.51 instead of 1.66, so it got slower despite cheaper forwards.
- The facts test (section 10) still uses the exp 31 linears, for comparability with run B.

Tests (`tests/test_exp32_fp8_gemv.py`):
- `test_fp8_linear_row_invariant_deterministic_and_accurate`: 4 configs × 2 shapes, including masked/uneven ones. It checks:
  - T = 1..16 row invariance
  - repeat-call determinism
  - error vs FP32 ≤ 1.05 × exp 31
- `test_fp8_gate_up_matches_exp31_epilogue_and_is_row_invariant`
- `test_fp8_linear_cuda_graph_replay_and_error_vs_exp31`
- `test_decoder_splitk_linear_spec_matches_direct`: a tiny FP8 sorted model with `linear="splitk"`. Chain == direct, and lossless chain == dense.
- `test_fp8_counters_per_stream_concurrent_launches_and_clean`: two streams at once, with default per-stream counters and with per-caller ones. Results equal the serial ones, and the counters return to 0.
- `test_fp8_fused_rmsnorm_row_invariant_and_matches_unfused`: covers lin and gate_up, at default and split configs (section 14).

**Counter safety (review item).** The global per-device `_CNT` buffer is gone.
- Callers pass a `SplitKCounters`. The exp 32 decoder owns one; `default_counters` gives one per (device, stream).
- Launches sharing an instance must be stream-ordered; every launch leaves it at zero; `clean()` / `reset()` recover.
- A deliberately shared instance on two eager streams gave 0/800 wrong results on the 3080: eager launches rarely overlap, so the race is avoided by construction, not demonstrated by a test.
- Contract and drop-in recipe for exp 31: `HANDOFF_FP8_GEMV.md`.

Results:
- H100: `12 passed` (jobs 11651848, 11655742, before the counter and norm tests)
- 3080: `17 passed` for `test_exp32_fp8_gemv.py`, plus `59 passed` for fp8_gemv + prefix + decoder, run before the fused-norm tests were added
- Mac CPU: `7 passed, 46 skipped`

## 12. Held-out speed bench (supersedes section 4 and the chain arms of section 11)

The review found that `bench_prefix`'s prompt overlapped the drafter's training data. `synth_data.build_haystack_text` uses
TRAIN_PARAGRAPHS for both splits, and the drafter was trained on those 16 paragraphs.

The new bench uses `bench_prompts.py`:
- exp 33's held-out pools: pg19 test books, arxiv and govreport test splits
- 4 prompts per length: pg19 summarize, arxiv continue-from-snippet, govreport summarize, pg19 continue
- 192 greedy tokens per arm, `block=1` (no rounds past EOS), CUDA graphs

Job 11677186 (`bench_heldout.json`, 20 min). Columns:
- ms/token is token-weighted over the 4 prompts; tpv is tokens per verify, round-weighted
- vs Static: the original StaticDecoder at the same length (11.7 / 23.8 / 40.6 ms)
- vs dense: this run's dense_direct with the same linears
- match: per prompt, chain == direct and lossless == dense_direct

**Lossless arms (the only ones in scope now):**

| len | arm | linears | ms/token | vs Static | vs dense | tpv | match |
|---|---|---|---|---|---|---|---|
| 128K | dense_direct | exp31 | 6.91 | 1.69x | 1.00x | 1.00 | 4/4 |
| 128K | lossless_chain3 | exp31 | 6.88 | 1.70x | 1.00x | 1.15 | 4/4 |
| 128K | dense_direct | splitk | 6.55 | 1.79x | 1.00x | 1.00 | 4/4 |
| 128K | lossless_chain3 | splitk | **6.47** | 1.81x | 1.01x | 1.16 | 4/4 |
| 512K | dense_direct | exp31 | 11.75 | 2.03x | 1.00x | 1.00 | 4/4 |
| 512K | lossless_chain3 | exp31 | 11.04 | 2.16x | 1.06x | 1.16 | 4/4 |
| 512K | dense_direct | splitk | 11.46 | 2.08x | 1.00x | 1.00 | 4/4 |
| 512K | lossless_chain3 | splitk | **10.56** | 2.25x | 1.08x | 1.17 | 4/4 |
| 1M | dense_direct | exp31 | 18.47 | 2.20x | 1.00x | 1.00 | 4/4 |
| 1M | lossless_chain3 | exp31 | 16.53 | 2.46x | 1.12x | 1.18 | 4/4 |
| 1M | dense_direct | splitk | 18.23 | 2.23x | 1.00x | 1.00 | 4/4 |
| 1M | lossless_chain3 | splitk | **15.78** | 2.57x | 1.16x | 1.21 | 4/4 |

**Lossy arms (closed track, kept for the record):**

| len | duo_direct 5/32 | duo_chain3 5/32 | duo_direct 1/4 | duo_chain3 1/4 |
|---|---|---|---|---|
| 128K exp31 / splitk | 5.72 / 5.37 | 5.50 / 5.13 (tpv 1.21) | 6.09 / 5.74 | 5.81 / 5.51 |
| 512K exp31 / splitk | 6.63 / 6.33 | 6.22 / 5.89 (1.21) | 7.46 / 7.13 | 7.13 / 6.51 |
| 1M exp31 / splitk | 7.72 / 7.40 | 7.18 / 6.79 (1.21) | 9.19 / 8.88 | 8.65 / 8.54 |

All chain arms match their direct references (match 4/4).

Reading:
- **On held-out text the 1-layer drafter accepts only about 1.15-1.21 tokens per verify**, against 1.6-2.3 on the old synthetic prompt and 1.25-1.30 on the 1M facts prompts.
  - The section 4 chain speedups came mostly from the drafter having seen the prompt's paragraphs.
  - The exp 33 EAGLE-3 drafter replaces it for lossless work.
- **The split-K linears save 0.24-0.37 ms/token** on every direct arm, at every length, on these prompts.
- Superseded figures:

  | arm (1M) | old (synthetic prompt) | held-out |
  |---|---|---|
  | lossless_chain3, exp31 linears | 12.48 | 16.53 |
  | lossless_chain3, split-K linears | 11.56 | 15.78 |
  | duo_chain3 5/32 | 5.38 | 7.18 |

## 13. Known issues in the exp 32 decoder (not fixed: the decoder is retired for lossless work)

The review found these. The exp 33 EAGLE drafter and exp 31's decoder supersede this decoder, so they are listed, not fixed:

1. **`rewind_to`** (decoder.py, `rewind_to`, and its use in `generate`'s EOS cut) does not restore `d_root_state`, and it zeroes `recent[:2]`.
   - After a rewind, the drafter and the n-gram tables see stale or zeroed context.
   - This costs acceptance only, not correctness: the target still verifies every token.
2. **The drafter's ring KV mask wraps at `d_pos` = 512** (`max_local_pos`) and wipes its KV (`_draft_step`).
   - Long generations lose the drafter's local context every 512 tokens.
3. **`_save` / `_restore` omit the lookup tables** (`tr_next / bi_next / tri_next`) **and the output buffers** (`out`, `conf_out`, `acc_log`).
   - The bench and facts scripts save and restore the tables themselves.
4. **`cuda_head_selective`**: the guard on the query-group factor G (H / Hkv) is missing. A model with a different GQA ratio would read wrong heads instead of failing.

Fixed this round:
- the `bench_prefix.py` "(N.Nx)" column now divides by the same-length StaticDecoder time (`STATIC_MS`)
- `generate` uses `block=1`, so no rounds run past EOS
- `fp8_gemv` counters are now per caller or per stream (section 11)

## 14. Linear floor and fused RMSNorm (Fir 11691730, H100; stops fusion work)

Files: `experiments/exp_32_trained_sparse/results/linear_floor.json`, `fused_norm.json`, `fir_floor_11691730.log`.

**Floor fit** (`bench_linear_floor.py`):
- An empty kernel costs 0.9-1.3 µs.
- Over an (N, K) grid, `t = a + bytes/B` gives a = 3.08 µs and B = 2.44 TB/s, the same at T=1 and T=16.

**gate_up** costs 48.2 µs (2.44 TB/s). A linear with the same bytes (N=28672) costs 43.8 µs (2.68 TB/s). Closing that gap is worth at most 32 × 4.4 µs ≈ 0.14 ms per forward.

**Non-attention chain** (one layer's rms → qkv → rope → o+res → rms → gate_up → down+res, ×32, plus lm_head), per forward:

| T | linears | parts sum | measured chain | GEMMs only | cost model (GEMMs) |
|---|---|---|---|---|---|
| 1 | exp 31 | 3.71 | 3.76 | 3.67 | |
| 1 | splitk | 3.39 | **3.53** | 3.32 | 3.47 |
| 4 | splitk | 3.45 | 3.48 | 3.30 | 3.47 |
| 16 | exp 31 | 3.79 | 3.93 | 3.71 | |
| 16 | splitk | 3.44 | **3.60** | 3.36 | 3.48 |

All values are ms per forward.

- The cost model predicts the GEMMs within 5% (3.47 predicted vs 3.32 measured).
- splitk saves 0.24 ms per forward over exp 31's linears at T=1, and 0.33 ms at T=16.

Floors for the GEMMs:
- 2.50 ms at 3 TB/s
- 3.07 ms at the measured 2.44 TB/s with zero fixed cost

So the most any GEMM work could recover:
- ~0.25 ms from fixed per-launch cost, the part a persistent or fused kernel removes
- ~0.57 ms more only if streaming reached 3 TB/s, which no kernel here does

**Fused RMSNorm prologue** (`bench_fused_norm.py`, `norm=` in `fp8_gemv`):

| op | unfused (µs) | fused (µs) | rms kernel alone (µs) |
|---|---|---|---|
| qkv, T=1 | 13.4 | 23.3 | 1.6 |
| gate_up, T=1 | 49.6 | 69.8 | 1.6 |
| lm_head, T=1 | 176.7 | 214.9 | 1.7 |

- Row-invariant, and bit-equal to unfused (fraction 1.0, max diff 0).
- Predicted saving: at most the RMS kernels, 0.10-0.11 ms per forward.
- **Measured: -1.0 ms per forward at T=1** (-1.2 ms at T=4 and T=16). The fused path is slower.

Why it is slower: with split-K, every CTA loads the full x row and reduces it to get the norm. That redundant work across hundreds of CTAs costs more than one 1.6 µs RMS launch.

**Verdict:**
- Don't use `norm=`. It stays in the code, tested, but off.
- RMS fusion is a ≤0.1 ms prize. Fusion work stops here.
- What a persistent qkv+o kernel would take: one launch per layer with grid-wide barriers around attention, the same split-K reduction order so it stays row-invariant, and weights streamed ahead of the barrier. That is worth ≤0.25 ms per forward (the fixed launch cost above), about 2-4% of a 128K step. Not worth it before acceptance or the cache read improve.

## 15. Next steps (lossless only)

1. **Acceptance is the main lever.** On held-out text the 1-layer drafter gives 1.15-1.21 tokens/verify. Moving to the exp 33 EAGLE-3 drafter is the biggest single gain for every length.
2. **At 1M the verify step is the 4-bit cache read**: about 14 of 18.2 ms. Only acceptance, or a faster full-cache read kernel (exp 25 fast_read territory), moves it.
3. **Non-attention work per verify** is about 3.15 ms of FP8 GEMV plus about 0.6 ms of glue kernels. Section 14 measures that fusion recovers ≤0.25 ms (the RMS prologue is a net loss); adopting `fp8_gemv` in exp 31 (`HANDOFF_FP8_GEMV.md`) is the cheap part.
