# Exp 33: a trained long-context drafter for Nemotron-8B-UltraLong-1M

Goal: more accepted tokens per verify at 128K–1M context (BB_MODEL=nemotron, FP8 weights, 4-bit TurboKV), at a
draft cost far below exp 31's self-draft step (5.35 ms per draft forward at 1M). Use stays lossless. The drafter only
proposes, and the target's greedy verify (exp 31's row-invariant kernels) decides every emitted token.

Results: [RESULTS](#results). Code: this directory. Tests: `tests/test_exp33_*.py`. Outputs:
`experiments/exp_33_long_drafter/results/`.

## Design

- **Drafter = EAGLE-3 head** (1 Llama decoder layer, fc 3×4096→4096 over target hidden states tapped *entering*
  layers (2, 16, 29), the target's frozen embedding, its own 32K-token draft vocabulary with additive `d2t`).
  Initialised from `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`, then fine-tuned on Nemotron's own greedy outputs.
  State-dict names match EAGLE's, so checkpoints load in EAGLE / SGLang tooling.
- **Own attention capped to a local window** (W = 1024, positions relative to the drafter's own start). The head
  never reads the target's KV, so the draft cost is independent of the context length. At 128K–1M, everything
  long-range comes from the target taps, which already summarise the whole context.
- **Training-time test (TTT)**: the head is unrolled k = 7 steps on its own outputs, batched. Step k's queries see the
  stable band (t − W, t] plus the diagonal of every earlier step, as in EAGLE-3. The loss is Σ 0.8^k CE against the
  target's argmax. `drafter.ttt_loss` is checked against an explicit step-by-step chain
  (`test_ttt_unroll_matches_explicit_chain`).
- **Taps from the real decoder**: `taps.tapped_forward` is exp 31's non-draft `_forward_triton` (same fused FP8
  linears, same 4-bit TurboKV write and read kernel) that also returns the three tapped hidden states. Data
  generation, the simulator and the e2e decoder therefore all see exactly what an online exp 31 verify produces.
  `test_tap_session_matches_plain_step` checks tokens and the written K/V bit-for-bit against exp 31's own `extend` +
  `generate`.
- **Offline lossless acceptance simulation** (`sim.py`, `drafter.tree_accept`): greedy verification is lossless,
  so the emitted text is the recorded greedy trajectory whatever the draft is, and tokens per verify (tpv) depends
  only on how far each round's draft matches it. For every root row p, the EAGLE-3 dynamic tree (`topK_genrate`:
  top-k beams, depth D, best T of the candidates by cumulative log-prob) is built in a batch from the drafter's
  teacher-forced KV (window-capped) and scored. Rounds: p += A[p] + 1. Exp 31's prompt-lookup / Token Recycling tables
  (tri→bi→uni hash; hashes and `index_prompt` checked equal to exp 31's in `test_exp33_sim.py`) are mirrored on the
  CPU. "Tree + lookup" arms give the lookup chain n of the 16 verify rows and the tree the other 15 − n, scored as the
  max of both branches. Lookup tables are rebuilt from the prompt for every trajectory and arm.
- **Verify budget = 16 rows** (root + 15 nodes), exp 31's `wg` single-pass read limit (T ≤ 16).

## Data (self-distillation; prompts are public text, answers are Nemotron's greedy outputs)

`data.py` + `gen_data.py`. Downloads were made on the Fir login node into `/scratch/dwjj/data/exp33`.

| source | dataset (license) | train split | eval split |
|---|---|---|---|
| pg19 | emozilla/pg19 (Project Gutenberg books, public domain; dataset Apache-2.0) | shards 00000–00001 | test |
| arxiv | ccdv/arxiv-summarization (arXiv full texts, research use) | document/train-00000 | document/test |
| govreport | ccdv/govreport-summarization (US government reports, public domain) | document/train-00000 | document/test |
| wiki | wikimedia/wikipedia 20231101.en shard 00000 (CC-BY-SA 4.0) | row % 20 ≠ 0 | row % 20 = 0 |
| code | .py sources of installed packages | torch (BSD-3), transformers / datasets / huggingface_hub / accelerate (Apache-2.0), aiohttp (Apache-2.0/MIT), jinja2 (BSD), numpy (BSD-3) | networkx (BSD-3), sympy (BSD) |
| chat | HuggingFaceH4/ultrachat_200k (MIT), user turns only | train_sft shard 00000 | — |

- Documents are packed or windowed to 2K–128K tokens for training (length mix 2K 8%, 4K 10%, 8K 15%, 16K 15%,
  32K 20%, 64K 17%, 128K 15%). Source mix: pg19 30%, arxiv 20%, govreport 15%, wiki 12%, code 23%, plus
  UltraChat conversations.
- Tasks use my own templates in `data.py`: summarise, list key points, locate or continue or quote a snippet,
  characters and themes, method and results, recommendations, quiz, explain / test / debug a named function. Each is
  followed by 0–2 follow-up turns.
- Generation: exp 31's `FastSpecDecoder` prefills the document. The last 256 prompt tokens, the question and every
  generated token are then run through the tapped plain step (greedy, ≤ 384–800 new tokens). Each conversation
  becomes one trajectory: fed, pred, taps [rows, 3, 4096] bf16, segments.
- **Disjointness**:
  - Train and eval use different splits, rows or packages per source (`test_train_eval_pools_disjoint`).
  - Nothing under `eval/` is used: RULER, LongBench-v2, NoLiMa, LRA and IMDB.
  - The NIAH / facts haystack is excluded. That is RULER's noise and essay fillers, used by `bigger_bird/eval/niah.py` and
    `eval_facts.py`, plus the exp 21 facts needle templates. Any document containing one of these strings is dropped
    (`FORBIDDEN`, `test_forbidden_haystack_text_is_dropped`, `test_ruler_fillers_are_in_forbidden_list`).
  - No exp 21 facts seed or template is used. The exp 21 1M facts prompts are never touched.
- **Eval set** (`gen_data --mode eval`): held-out documents at 8K / 32K / 128K / 512K / 1M, with summarise and
  continue-from-snippet tasks (384 new tokens). It also includes the exp 25 RULER-NIAH document prompts at
  128K / 512K / 1M (test only). Each eval trajectory also records exp 31's lossless self-draft (hier g11_d4 and
  g7_d2) run online on the same first turn from the same lookup-table state, with its tpv, ms/token and match flag.

## Measurement rules (after the exp 31 leak review)

- **Every arm fits one wg verify**: ≤ 16 rows (root + 15 nodes). Tree + lookup arms give the lookup chain n of the 15
  slots. An earlier `T15|lookup_n15` arm (31 rows) was removed. `cost.py` rejects any arm over 16 rows.
- **Arm selection on dev lengths only**: each drafter's tree and tree+lookup configuration is picked on doc 8K + 32K
  (`eval_accept --select-on`) and reported unchanged at 128K–1M.
- **No state leaks between arms** (`tests/test_exp33_invariance.py`, `test_exp33_spec.py`, `test_exp33_gen.py`):
  - Simulator arms are pure functions of the trajectory. Their tables are identical under any drafter or tree order
    and with or without a cached stable KV.
  - The e2e chain decoder's acceptance log is identical across arm order, with or without graph-capture warmup, and
    with the true continuation planted in `dec.out`.
  - The exp 31 reference (`gen_data.ref_arm`) captures and discards its warmup, restores the post-prompt lookup tables,
    rewinds, and poisons `out` / `out2` past the current step. Exp 31's `_round_hier` read `out[S0:S0 + gamma]` beyond
    the slots its draft wrote. In a reference run after the plain decode, those slots held the true continuation.
    Exp 31 has since masked them (`valid`); the poisoning covers older copies.
  - **The v1 eval's `ref_hier_*` numbers (job 11658277, `eval_log.json`, `accept_zs.json`) predate both fixes and are
    invalid.** Eval v2 regenerates them.
- **Timing**: `TapSession.decode` defaults to `block=1`, so no post-EOS steps are inside the timed plain loop.
  `ChainSpec.generate` uses `block=1` and rewinds the decoder and the drafter ring past a stop.
- **Offline first**:
  - Eval trajectories (taps of EAGLE-3's and DFlash's layers, greedy tokens, top-32 target logits) are recorded once
    per held-out prompt (`gen_data --mode eval --eval-plan v2`: 6 documents × {8K, 32K, 128K, 512K, 1M}, 1024 new
    tokens, scored at the first 256 and at all tokens).
  - Every drafter, tree shape and window is then scored by `eval_accept.py` (RTX 3080 or a short GPU job), with no
    1M prefill.
  - Costs come from synthetic microbenches: drafter round and DFlash round (`bench_draft.py`), and the tapped wg
    verify on random full-length 4-bit KV (no prefill).
  - `cost.py` predicts ms/token = (t_draft + t_verify(L, rows) + overhead) / tpv.
  - Full H100 e2e runs are for milestones and for the sim-vs-online check (`spec_decode.run_e2e` reports the online
    tpv next to the simulator's on the recorded trajectory).

## Results

Files: `experiments/exp_33_long_drafter/results/v2/` and `logs/` (Fir job logs).
- Eval v2 log: `evalv2_log.json`.
- Offline acceptance: `accept_v2.json`, `accept_soft.json`.
- Microbenches: `bench_zs.json`, `bench_dflash.json`.
- Cost-model predictions: `cost_v2_*.json`.
- E2E: `e2e_zs_128k.json`, `e2e_ft_tree2.json`. `e2e_ft_tree.json` is the pre-fix tree run, kept for the record.
- Pooled exp 31 references: `ref_pooled_v2.txt`.
- `v3/`: far-context oracle (`far_oracle.json`), FOLD sim (`fold_sim.json`), fused round microbench
  (`bench_fused.json`) and e2e (`e2e_fused.json`), cost predictions (`cost_fused0.json` = reference round,
  `cost_fused1.json` = fused), and the job logs.

The v1 files in
the top-level dir (`eval_log.json`, `accept_zs.json`) are superseded; their exp 31 references are invalid (above).

### Data and training

- **Training data** (Fir jobs 11658278 + 11669944): 2,471 conversations, 1,442,829 generated tokens, 2,151,972 tapped
  rows (≈ 50 GB of taps on Fir scratch, not copied). Fit split: 2,354 train / 117 val trajectories.
- **Eval v2** (job 11691578): 30 held-out trajectories, 6 documents (pg19 ×2, arxiv, govreport, wiki, code) × 8K /
  32K / 128K / 512K / 1M. 16,572 generated tokens (≤ 1024 per prompt). Records taps of EAGLE-3's and DFlash's layers
  and the top-32 target logits. Every exp 31 reference run is `match: True`.
- **Fine-tune** (job 11691580): 684 steps, 4 epochs, 12 min on one H100, from the EAGLE-3 checkpoint. Val
  (k4_D8_T15) tpv 2.448 → 3.172 (epoch 1) → 3.202 → 3.241 → 3.236; step-0 accuracy on generated rows 0.602 → 0.732.
  Training-batch accuracy reached ~0.95 while val stayed ~0.69: after epoch 1 the head memorises, so more and more
  varied data will help more than more epochs.
- Weights: `/scratch/dwjj/results/exp_33/ckpt/final` (EAGLE-3 format, 850 MB bf16; too big for the repo, and scratch is
  purged, so copy it before it expires).

### Acceptance (offline, eval v2, `v2/accept_v2.json`, job 11708397)

Tokens per verify, pooled over the 6 held-out documents per length. Arms were picked on 8K + 32K only. Every arm
verifies ≤ 16 rows. The exp 31 reference is the online lossless self-draft on the same prompts.

All generated tokens (≤ 1024 per prompt):

| arm | 8K | 32K | 128K | 512K | 1M |
|---|---|---|---|---|---|
| EAGLE-3 zero-shot, tree k8 D6 T15 | 2.48 | 2.45 | 2.20 | 3.24 | 3.47 |
| EAGLE-3 zero-shot, tree k8 D8 T11 + lookup 4 | 2.72 | 2.50 | 2.86 | 3.31 | 3.56 |
| **fine-tuned, tree k8 D6 T15** | 3.33 | 3.35 | 2.84 | 4.11 | 4.37 |
| **fine-tuned, tree k4 D8 T12 + lookup 3** | 3.47 | 3.31 | 3.47 | 4.21 | **4.58** |
| fine-tuned, chain D7 | 2.63 | 2.60 | 2.43 | 3.42 | 3.78 |
| DFlash zero-shot (block 10) | 2.16 | 2.17 | 2.24 | 3.10 | 3.39 |
| DFlash zero-shot + lookup 5 | 2.49 | 2.33 | 2.79 | 3.20 | 3.47 |
| lookup chain n15 alone | 1.39 | 1.31 | 1.81 | 1.85 | 1.88 |
| exp 31 ref hier g11 d4 (online) | 5.86 | 5.00 | 6.47 | 5.63 | 5.98 |
| exp 31 ref hier g7 d2 (online) | 3.77 | 3.39 | 4.25 | 3.97 | 4.05 |

First 256 generated tokens:

| arm | 8K | 32K | 128K | 512K | 1M |
|---|---|---|---|---|---|
| EAGLE-3 zero-shot, tree k8 D6 T15 | 2.30 | 2.44 | 2.12 | 2.40 | 2.61 |
| fine-tuned, tree k8 D6 T15 | 3.10 | 3.42 | 2.84 | 3.29 | 3.65 |
| fine-tuned, tree k4 D8 T12 + lookup 3 | 3.28 | 3.38 | 3.04 | 3.23 | 3.60 |
| DFlash zero-shot + lookup 5 | 2.41 | 2.39 | 2.27 | 2.26 | 2.40 |
| exp 31 ref hier g11 d4 (online) | 5.97 | 5.06 | 5.27 | 4.54 | 4.38 |

- Fine-tuning adds +0.8 to +1.1 tpv at every length. The 1M pool is high because two of its six prompts (wiki and
  code) generate 1024 repetitive tokens. Per prompt at 1M, the selected tree+lookup arm scores 3.47 (pg19), 3.70
  (arxiv), 4.30 (govreport), 5.48 (wiki), 5.28 (code), 3.99 (pg19).
- The drafter never sees past its 1024-token window, yet tpv does not fall with context. Everything long-range comes
  through the target taps.
- W = 1024 and W = 2048 give identical results here: the recorded trajectories hold ≤ ~1,350 rows.
- **Success bar (≥ 4.5 tpv at 1M, feasible arm):** met on the full generations by the dev-selected tree + lookup arm
  (4.58, 16 rows). It is not met on the first 256 tokens (3.60), nor by the pure tree arm (4.37). The draft-round bar
  (≤ 1.5 ms) is **not** met; see below.

### Draft and verify cost (H100, `v2/bench_zs.json`, `v2/bench_dflash.json`)

Drafter round = advance over the accepted rows + the tree, one CUDA graph, W = 1024:

| round | bf16 | FP8 |
|---|---|---|
| chain D3 / D5 / D7 | 1.34 / 2.19 / 3.02 ms | 1.02 / 1.66 / 2.28 ms |
| tree k8 D6 T15 | 3.22 ms | 2.60 ms |
| tree k4 D8 T15 | 4.18 ms | 3.36 ms |
| tree k8 D8 T15 | 4.26 ms | 3.45 ms |
| advance alone | 0.42 ms | 0.36 ms |
| DFlash round (5 layers, block 10, W = 1024) | 2.93 ms | — |

- These rounds were timed before the stride-0 fix below. The kernels and shapes are the same; the fix adds one 8-row
  copy.
- Per tree level ≈ 0.37 ms FP8. That is launch-bound: one level is ~370 MB of FP8 weights, ~0.11 ms at HBM rate. The
  ≤ 1.5 ms bar needs a fused per-level kernel (≈ 0.15 ms/level → k8 D6 ≈ 1.3 ms). At 1M it moves ms/token by
  only ~0.3: the verify is 29 ms of the 33 ms round.
- Tapped wg verify on synthetic 4-bit KV (no prefill), 16 rows: 5.17 ms (8K), 5.90 (32K), 8.16 (128K), 16.98 (512K),
  29.27 ms (1M). T = 1: 18.1 ms (cuda kernel) at 1M.

### Fused drafter round (`fused_round.py`; H100 job 11730886, `v3/bench_fused.json`)

`FusedDraftRuntime` has the same constructor, state (`Kc` / `Vc` / `slot_pos` / `n` / `last`) and interface
(`advance`, `tree(k, D, T)`, `chain`) as `runtime.DraftRuntime`, so `attach_drafter` takes it unchanged. It is
graph-safe.

A tree level is 11 kernels instead of ~100:
- `_xin`: embedding gather, input_layernorm, beam-parent gather of the state, hidden_norm, concat.
- exp 31 `fused_linear` for qkv.
- `_attn_ring` + `_attn_fin`: RoPE in-kernel (float64 angles, rounded as torch's bf16 ops), ring attention split 8
  ways and merged, then ancestors + self.
- o, post-norm, gate-up-silu, down, norm, lm_head.
- `_topk1` + `_beam`: chunked log-softmax top-k, candidate list, next beams, ancestor table.

advance = fc + one layer + `_commit` (ring write, `slot_pos`, `last`, `n`). The final ancestor-closed top-T
selection is one kernel (`_select`). Per round: 77 kernels instead of 655 (k8 D6).

| FP8, W = 1024 | reference `runtime.py` | fused | |
|---|---|---|---|
| tree k8 D6 T15 | 2.583 ms | **1.318 ms** | −49% (bar ≤ 1.5 ms: **met**) |
| tree k4 D6 T15 | 2.534 | 1.326 | |
| tree k4 D8 T15 | 3.357 | 1.732 | |
| tree k8 D8 T15 | 3.454 | 1.769 | |
| chain γ = 3 / 7 | 1.040 / 2.290 | 0.670 / 1.490 | |
| advance (6 rows) | 0.354 | 0.200 | |

The round is now close to its weight-streaming floor. FP8 weights per k8 D6 round are ~2.3 GB, ~0.75 ms at HBM
peak.

Correctness:
- `tests/test_exp33_fused.py`, 14 tests; all pass on the H100 (in job 11730886's 60-test preamble) and the 3080.
- Advance state is bit-exact against `runtime.py`: ring K / V, `slot_pos`, `n`.
- Tree bookkeeping (top-k, beams, candidates, selection, parents, ancestor table) is exact on tie-free logits for 6
  (k, D, T) shapes.
- The tree layer matches the reference layer.
- Graph capture and replay give the same output, and the tree accepts the simulator's path.
- End-to-end trees differ from `runtime.py` only at exact bf16 logit ties: the order of tied top-k entries is
  implementation-defined. Online, tree tpv was identical on all 6 prompts (below).

**End to end** (job 11730886, `v3/e2e_fused.json`, same prefills, wg verify, FP8). Every arm is `match: True`.

| | 128K ms/token | 128K tpv | 1M ms/token | 1M tpv |
|---|---|---|---|---|
| tree k8 D6 T15, `runtime.py` | 5.210 | 2.315 | 8.413 | 3.960 |
| **tree k8 D6 T15, fused** | **4.687** | 2.315 | **8.183** | 3.960 |
| chain γ = 7, `runtime.py` | 5.564 | 1.878 | 10.143 | 3.057 |
| chain γ = 7, fused | 5.140 | 1.878 | 9.951 | 3.056 |

Plain decode is in the table above (7.10 / 18.79 ms). Fused tree per 1M prompt: 8.52 / 7.96 / 8.19 ms/token.

**cost.py --fused** (`v3/cost_fused1.json`: bench_zs verify + bench_fused draft, accept_v2 full generations, 0.15 ms
overhead), fused draft against the old draft:

| arm | 128K | 512K | 1M |
|---|---|---|---|
| tree k8 D6 T15 | 3.39 (was 3.83) | 4.49 (4.80) | **7.03** (7.32) |
| tree k4 D8 T12 + lookup 3 | 2.90 (3.37) | 4.49 (4.88) | **6.82** (7.17) |

Predicted vs measured on the e2e prompts (`tpv_sim_self`):
- Chains: −2.3% to +1.9%.
- Fused trees at 1M: +3.3% to +5.4%.
- Fused trees at 128K: +9.7% to +13.5%. This is the same exp 31 tree bookkeeping finding as before: it is now a
  larger share of a smaller round, and exp 31 owns it.

### Predicted ms/token (`cost.py`, FP8 drafter, wg verify, 0.15 ms overhead; `v2/cost_v2_full.json`, `cost_v2_n256.json`)

| arm | 8K | 32K | 128K | 512K | 1M |
|---|---|---|---|---|---|
| fine-tuned tree k8 D6 T15 | 2.38 | 2.58 | 3.84 | 4.80 | 7.32 |
| fine-tuned tree k4 D8 T12 + lookup 3 | 2.52 | 2.85 | 3.37 | 4.88 | **7.17** |
| zero-shot tree k8 D6 T15 | 3.20 | 3.52 | 4.95 | 6.08 | 9.24 |
| DFlash zero-shot + lookup 5 | 3.33 | 3.88 | 4.05 | 6.28 | 9.33 |
| exp 31 ref hier g11 d4, measured online | 5.01 | 6.30 | 5.40 | 8.75 | 11.38 |
| plain decode, measured | 5.16 | 5.76 | 7.07 | 11.98 | 18.67 |

First 256 tokens at 1M: fine-tuned tree 8.78 ms/token, exp 31 ref 15.71 ms/token measured. The exp 31 reference is
the Fir copy of exp 31 as of job 11691578 (≈ 17:34 code); exp 31 has improved since.

### Simulator and cost model against online runs (job 11691579, `v2/e2e_zs_128k.json`)

Zero-shot EAGLE-3 chains (γ = 3 / 5 / 7, bf16 and FP8 drafter) run online with `ChainSpec` at 128K on 3 held-out
prompts. All 18 runs are `match: True` against the plain decode.
- **tpv, online vs simulator** (simulator on the recorded trajectory): pooled +1.2% to +2.1%. Per prompt: pg19 0 to
  +1.1%, arxiv +6.6% to +10.3%, govreport −3.5% to +0.5%. The plain decode in the e2e process does not reproduce the
  recorded continuation token for token (`ref_equals_recorded: False`; a different prefill split changes bf16
  rounding). Part of the per-prompt gap is therefore a different continuation, not a simulator error. The e2e script
  now also scores the simulator on the run's own plain trajectory (`tpv_sim_self`).
- **ms/token, cost model vs measured** (with the online tpv): +0.4% to +1.2% on all 18 runs.
- So the zero-shot ~2.9 tpv at 1M (v1) is not a simulator artefact. Zero-shot EAGLE-3 chains give 1.38 tpv at 128K
  here, close to OWL's 1.28. Trees add ~+0.5. The rest comes from the prompt mix: long, repetitive generations at
  512K / 1M.

### DFlash (block-parallel drafter, zero-shot)

- `dflash_sim.py` scores `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` on the same trajectories. It uses 5 Qwen3-style
  layers over target taps entering layers (2, 9, 16, 23, 30), with a non-causal block of 10 (root + 9 mask tokens)
  and the target's embedding and lm_head. It matches the vendored upstream model (`third_party/dflash_ref.py`, MIT)
  in `test_exp33_dflash.py`. Context = all recorded rows or the last 1024 (identical here).
- Zero-shot it is below zero-shot EAGLE-3 at every length (3.39 vs 3.47 at 1M; 2.16 vs 2.48 at 8K). It wins only on
  the code prompt at 1M (6.17 vs 4.18), where one forward guesses 9 tokens of boilerplate. Its round is 2.93 ms bf16,
  no cheaper than an EAGLE-3 tree.
- By the plan's rule (fine-tune it only if it beats EAGLE-3 zero-shot) it is **not** a fine-tune candidate now. A
  DFlash fine-tune would need its own block-diffusion training loop (DFlash's position-weighted CE). Nothing in exp 33
  trains it yet.

### Far context (R2, HiDraft-style): oracle test (job 11729448, `v3/far_oracle.json`)

Question: does the drafter accept more if it also attends to the prompt pages the *target* attends to, re-selected
every verify? This is a training-free oracle on the fine-tuned drafter (ckpt/final), tree k8 D6 T15.

How it was measured (`far_dump.py`, `far.py`):
- The 18 eval v2 documents at 128K / 512K / 1M were prefilled again exactly as in `gen_data`. Forward pre-hooks on
  target layers 2 / 16 / 29 (`FarCollector`) build the drafter's own unrotated K and V for every prompt row.
- Decoding ran through `TapSession` with exp 31's exact per-128-block max-logit harvest at all 32 layers
  (`FarScorer`). The harvest uses the same kernel, so the tokens are unchanged (tested). Each row's page score is the
  mean over layers and KV heads of the softmax over blocks.
- The sim (`far_accept`) then replays each trajectory. Every root's step-0 row and every tree query attends to its
  window plus P pages of 128 tokens. The pages sit in document order at slot positions just below the window.
- Selection modes:
  - `prev`: score of rows p − 4 .. p − 1, which were verified before the round. This is realizable online.
  - `fut`: rows p .. p + 5, the rows being drafted. This is an upper bound.
  - `frozen`: the last 16 rows before generation.
  - `rand`: random pages.
- Checks: `W1024_none` (same float32 path, no pages) equals the standard sim on 14 of 18 documents and is within
  −0.6% to +1.9% on the other four (float32 einsum vs SDPA rounding at near-ties). Tests (`test_exp33_far.py`) check that far tokens at slot positions are exactly a wider
  window, and that zero pages equals the plain sim.

Pooled tokens / verify over the 6 documents per length, full generations:

| variant (F = far tokens) | 128K | 512K | 1M |
|---|---|---|---|
| W1024, none | 2.846 | 4.118 | 4.373 |
| W1024 + `prev` F512 | 3.144 (**+10.5%**) | 4.283 (+4.0%) | 4.446 (+1.7%) |
| W1024 + `prev` F1024 | 2.977 (+4.6%) | 4.248 (+3.2%) | 4.373 (+0.0%) |
| W1024 + `fut` F1024 (upper bound) | 3.028 (+6.4%) | 4.354 (+5.7%) | 4.436 (+1.4%) |
| W1024 + `frozen` F1024 | 2.844 (−0.1%) | 4.086 (−0.8%) | 4.347 (−0.6%) |
| W1024 + `rand` F1024 | 2.832 (−0.5%) | 4.063 (−1.3%) | 4.347 (−0.6%) |
| W512, none | 2.807 (−1.4%) | 4.109 (−0.2%) | 4.307 (−1.5%) |
| W512 + `prev` F512 | 3.338 (**+17.3%**) | 4.283 (+4.0%) | 4.473 (+2.3%) |
| W512 + `fut` F512 (upper bound) | 3.373 (+18.5%) | 4.417 (+7.3%) | 4.511 (+3.2%) |

All percentages are against W1024 none, so the W512 rows compare equal budgets (512 window + 512 far = 1024).
Against W512 none, W512 + `prev` F512 is +18.9% / +4.2% / +3.9%.

First 256 tokens: `prev` F512 gives +12.2% / +5.9% / +3.8% at 128K / 512K / 1M; W512 + `prev` F512 gives +17.1% /
+6.4% / +4.1%.

Reading:
- **The 10% rule. At 512K and 1M the gain is under 10%, so drafter-quality work stops there.** `prev` gives +0–4%
  and even the `fut` upper bound gives +1.4–7.3%. At 1M two of the six documents get worse (arxiv −2.6%, govreport
  −5.9% with F512). The 1M trajectories are already the drafter's best case (4.37 tpv): long, repetitive
  continuations that the window and the taps cover.
- **At 128K the gain clears 10%:** +10.5% (W1024 + F512) and +17.3% (W512 + F512). It is uneven across documents:
  with W512 + F512, pg19 #0 goes 2.02 → 3.01; arxiv +17%; govreport and wiki +7%; code +2%.
- The controls behave: `frozen` and `rand` are 0 to −1.3%, so the gain comes from target-chosen, refreshed pages,
  as HiDraft found.
- Smaller F does better: F512 beats F1024, and W512 + F512 beats W1024 + F512. That points to the untrained drafter
  handling key distances beyond its 1024 training window badly. A short fine-tune with far pages would probably widen
  the 128K gain; this test is a lower bound for a trained R2.

**Cheapest online version (for ≤ 128K only), with a cost estimate.**
1. **Drafter far K / V.** During prefill, the same pre-hooks run the drafter's fc + k / v projections over the
   prompt rows. That is ~67 MFLOP per row, ~10 GFLOP at 128K, a few ms. It keeps 4 KB per row: 0.5 GB bf16 at 128K.
2. **Page scores.** The tree verify harvests block maxima in exp 31's wg read (`harvest=True`, already supported).
   Then: softmax over blocks, sum over the accepted rows, top-4 pages. The test harvested all 32 layers; HiDraft
   reports a middle layer scores the same, which is untested here. One layer costs about 10–30 µs per round.
3. **Drafter attention.** The fused ring kernel reads 512 more keys through a page table (+50% of a 1024-key ring
   read). That adds ~5 µs per level, ~0.03 ms per round.
4. **Estimate at 128K** (cost model: fused round 1.32 ms + ~0.1 ms for the far pieces, 16-row verify 8.16 ms,
   0.15 ms overhead): 3.38 → 2.91 ms/token on these 6 documents (tpv 2.846 → 3.338), −14%. The tree e2e runs
   +10–14% over the cost model at 128K (exp 31's per-round bookkeeping, below), so expect ~3.2–3.3 ms/token measured
   until that is fused.
5. Not built: exp 31 owns integration, and the gain is a 128K-only effect.

### FOLD-style far memory: offline test (job 11812897, `v3/fold_sim.json`)

FOLD (arXiv 2610.20392, `experiments/PRIOR_ART.md`) keeps the drafter's window and puts **every older entry at one
virtual position**, training-free. Here it is applied to this EAGLE-3 head, scored offline only.
- Implementation: `far.FoldMemory` and `fold_accept` (`fold_sim.py`). The far key set is all prompt rows (the
  drafter's own unrotated K / V from the far-oracle dumps above) plus the drafter's own rows older than the window.
  All of them are rotated at pv = (newest window key) − W, just below the window. A rotation identity turns that into
  plain attention of a counter-rotated query over a fixed key set, streamed in 16K-key chunks. The result is merged
  into every stable-row and tree query's softmax by log-sum-exp (`drafter._tree_chunk(mem=)`).
- Tests (`test_exp33_far.py`): FoldMemory equals explicit far keys at pv; own rows plus an empty memory equals the
  plain sim. Same 18 documents and tree (k8 D6 T15) as the far oracle.

Pooled tokens / verify (6 documents per length):

| variant | 128K | 512K | 1M |
|---|---|---|---|
| W1024, none | 2.844 | 4.118 | 4.373 |
| W1024 + FOLD (prompt + own) | 2.615 (−8.1%) | 3.024 (−26.6%) | 2.705 (−38.1%) |
| W1024 + FOLD, prompt rows only | 2.610 | 3.022 | 2.705 |
| W1024 + FOLD, own rows only | 2.840 (−0.1%) | 4.118 (0.0%) | 4.373 (0.0%) |
| W512 + FOLD | 2.533 (−10.9%) | 2.540 (−38.3%) | 2.421 (−44.6%) |
| first 256 tokens: none → FOLD (W1024) | 2.838 → 2.690 (−5.2%) | 3.291 → 2.460 (−25.3%) | 3.649 → 2.240 (−38.6%) |

`W1024 none` reproduces the far oracle's baseline (2.846 / 4.118 / 4.373).

**FOLD does not transfer to this drafter, training-free. No H100 time.**
- The loss grows with context length, so it comes from the collapsed prompt. With 128K–1M keys at one position, their
  combined softmax mass swamps the window. The "own rows only" variant is neutral because few generated rows are
  older than the window.
- FOLD's published numbers use a DFlash-family drafter. An EAGLE-3 head that never saw such keys in training cannot
  ignore them. A trained variant would need far keys in the training data. The page-selection oracle above is the
  better far-context design here, and it is only worth it at ≤ 128K.

### Soft-target loss (top-32 KL) vs hard CE (job 11719579, `v2/accept_soft.json`)

- Data: a fresh self-distillation set with the target's top-32 logits per row (job 11691579, `trainsoft`): 645
  conversations, 380,057 generated tokens, 565,509 rows (625 train / 20 val).
- Three fits from the zero-shot EAGLE-3 init, 2 epochs (92 steps, 2.5 min each), identical except the loss:
  (1 − w)·hard CE + w·soft CE against the top-32 target distribution mapped into the draft vocabulary, w = 0 / 0.5 / 1.
- Val tpv (k4_D8_T15): hard 3.326, soft 0.5 3.347, soft 1.0 3.372. Eval v2 tpv (hard / soft 0.5 / soft 1.0):

| arm, all tokens | 8K | 32K | 128K | 512K | 1M |
|---|---|---|---|---|---|
| tree k8 D8 T15 | 3.29 / 3.35 / 3.36 | 3.25 / 3.27 / 3.26 | 2.87 / 2.91 / 2.92 | 4.30 / 4.28 / 4.28 | 4.52 / 4.51 / 4.47 |
| tree k4 D8 T15 | 3.27 / 3.31 / 3.34 | 3.22 / 3.25 / 3.27 | 2.81 / 2.84 / 2.86 | 4.26 / 4.27 / 4.32 | 4.50 / 4.48 / 4.41 |
| tree k4 D8 T12 + lookup 3 | 3.50 / 3.53 / 3.55 | 3.27 / 3.25 / 3.27 | 3.44 / 3.45 / 3.47 | 4.25 / 4.28 / 4.25 | 4.54 / 4.50 / 4.50 |

- **No measurable gain from soft targets**: all differences are within ±0.07 tpv, and they go both ways (soft slightly
  ahead at 8K–128K, slightly behind at 1M). Soft-KL is not worth more H100 time at this data scale.
- **Side finding**: these fits used 625 conversations and 92 steps, yet reach about the main fit (2,354
  conversations, 684 steps): k8 D8 T15 at 1M is 4.52 vs 4.66, and 3.29 vs 3.32 at 8K. The head saturates early. More
  of the same data is not the lever; the next gains need a different input (far context, R2) or a bigger drafter.

### End-to-end, measured (H100, job 11724657, `v2/e2e_ft_tree2.json`)

Fine-tuned drafter, FP8, W = 1024. Tree rounds go through exp 31's external-drafter hook
(`FastSpecDecoder.attach_drafter` + `generate(ext=(k, D, T))`, wg PATHS tree verify with taps, one CUDA graph per
round). Chains go through exp 33's `ChainSpec`. Three held-out documents per length (pg19, arxiv, govreport), up to
1024 new tokens. **Every arm is `match: True`** against the plain greedy decode of the same process.

| | 128K ms/token | 128K tpv | 1M ms/token | 1M tpv |
|---|---|---|---|---|
| **tree k8 D6 T15 (dev-selected arm)** | **5.22** | 2.31 | **8.32** | 3.93 |
| tree k8 D8 T15 | 5.59 | 2.31 | 8.29 | 4.04 |
| chain γ = 7 | 5.57 | 1.88 | 10.06 | 3.05 |
| exp 31 ref hier g11 d4, same documents (eval v2 run) | 5.27 | — | 15.89 | — |
| plain decode, same documents (cuda read kernel) | 7.10 | 1 | 18.79 | 1 |

Pooled = total time / total tokens. Per 1M prompt, the tree is 8.67 / 8.10 / 8.31 ms/token: 2.18x / 2.31x / 2.27x
over plain. The e2e `speedup_vs_plain` field divides by the same process's plain decode, which uses the wg kernel at
T = 1 (28.3 ms at 1M), so the table uses the cuda-kernel plain time from eval v2 instead. The exp 31 reference is
the Fir copy as of the eval v2 run and generated different continuations, so treat that column as approximate.

**Predicted vs measured** (`cost.py`):
- Chains: −1.9% to +1.7% using the tpv of the run's own trajectory (`tpv_sim_self`). With the tpv recorded in eval v2
  (a different continuation) the gap is −12% to +4%.
- Trees at 1M: +0.9% to +5.0% (`tpv_sim_self`).
- **Trees at 128K: +7% to +12%, over the 10% bar. This is a finding.** A tree round costs ~0.8–1.2 ms more than
  bench draft + bench 16-row verify + 0.15 ms. The extra is exp 31's per-round tree bookkeeping, which the chain
  path does not run: `tree_paths` and `accept_tree` are 15–16-step torch gather loops, plus `_kv_compact` and the
  lookup-table update. Fusing them into one small kernel is worth ~1 ms/round. That is ~0.25 ms/token at 1M and
  ~0.45 ms/token at 128K.

**Simulator vs online tpv** (the sim-vs-online check, now with the run's own trajectory):
- Trees: 2.058 vs 2.069, 3.198 vs 3.126, 3.174 vs 3.152 (128K); 3.782 vs 3.727, 4.117 vs 4.051, 3.933 vs 3.955
  (1M, k8 D6). Within −0.6% to +2.3%.
- Chains: within ±2.5%.

**Bug found on the way (fixed, regression-tested).** The first tree e2e (job 11715089) was lossless but accepted
almost nothing (tpv 1.00). `DraftRuntime.tree` passed `last.expand(k, -1)` (stride 0) into the fused FP8 linears.
Those read `res` as dense rows, so the first expansion read past `last`. On the H100, with the target loaded, that
memory held NaN, and NaN scores won the top-k node selection. The 3080 and a drafter-only H100 run happened to read
finite memory, so the bug didn't show there.
- Fix: `.contiguous()` (`runtime.py`).
- Test: `test_runtime_fp8_linears_get_dense_rows` checks every fused-linear input is dense and that the tree is
  unchanged with NaN planted after `last`. It fails on the old code (checked on the 3080) and passes now.
- Debug runs: jobs 11717600, 11719339, 11720599, 11722933. The chain path and all offline numbers were unaffected.
  The synthetic draft-round timings run the same kernels.

### Adaptive-depth trees (Neon's `dyn_tree.py`, reproduced; fused `AdaptiveTree`)

Neon's offline study (`experiments/exp_33_long_drafter/results/DYN_TREE.md`, Fir CPU job 11814082) found that one change wins:
adaptive depth. The arm is `beam_k8_maxp0.20_D15_T15`: a width-8 beam that keeps expanding up to depth 15. After each
level d ≥ 2 it stops if either holds:
- no next beam beats the 15th-ranked candidate so far. This is exact branch and bound: no descendant could enter
  the selection.
- the best next beam's cumulative probability is below 0.20.
The 15 verified nodes are then the best candidates of depths 1..d. Hyperparameters were chosen on the dev half and
scored on the held-out half (arxiv, wiki, pg19 #2 at each length; no facts prompts).

**1. Reproduction on this repo's simulator** (`adaptive_sim.py`, `drafter.tree_accept(stop=(tau, d_min))`, RTX 3080
CUDA, same checkpoint (md5 checked), held-out half; `v3/adaptive_sim_test.json`). The stop rule is written separately
from `dyn_tree.py`. A CPU test shows it equals `dyn_tree`'s trace + `_choose_stop_step("maxp")` root for root. Other
tests: τ = 0 equals the fixed D_max tree exactly; τ > 1 equals the fixed d_min tree.

| held-out half | fixed k8 D6 T15 tpv (this sim / Neon) | adaptive tpv (this sim / Neon) | mean depth (this sim / Neon) | cost.py fused ms/token, adaptive (this sim / Neon) |
|---|---|---|---|---|
| 128K | 3.617 / 3.617 | 3.648 / 3.671 | 5.45 / 5.38 | 2.616 / 2.579 (fixed 2.661) |
| 512K | 4.688 / 4.658 | 6.000 / 6.048 | 7.11 / 7.05 | 3.114 / 3.086 (fixed 3.936) |
| 1M | 4.486 / 4.486 | 4.954 / 4.920 | 6.17 / 6.15 | 6.217 / 6.203 (fixed 6.852) |

Reproduced within ±1% tpv. The remaining gap is 3080 vs CPU bf16 rounding plus `dyn_tree` storing the max beam score
in fp16. One caveat on the 512K gain: most of it is one document. Wiki goes 6.40 → 11.64 tpv at mean depth 11.9,
while arxiv drops 3.82 → 3.67. At 1M, wiki goes 5.25 → 6.78 and the other two documents move ±2%.

**2. Fused implementation** (`fused_round.AdaptiveTree`; lossless by construction, since the drafter only chooses
what gets verified):
- The round runs as CUDA graphs: a head graph (root + levels up to d_min), then one graph per further level. The host
  reads a device stop flag (one sync) between graphs.
- `_select` gained a `CHECK` mode. At the end of every level graph it writes that depth's 15-node tree to the static
  `ot` / `op` / `od` buffers *and* the stop flag, so stopping costs no extra launch.
- Integration with exp 31 needs no exp 31 edits:
  - `AdaptiveExt` is attached with `attach_drafter`. Its `tree()` launches nothing and returns the static buffers.
  - `generate_adaptive` wraps `FastSpecDecoder.run`. Each round is `AdaptiveTree.draft()`, then exp 31's round graph
    (verify + accept + K/V compaction + drafter advance).
  - The lookup branch (`n_lookup`) works unchanged.
- Tests on the 3080 (`test_exp33_fused.py`):
  - `_select(CHECK)` writes the same tree as plain `_select` and the torch stop flag at every level, for τ ∈ {0, 0.05,
    0.2, 0.5, 2}.
  - `AdaptiveTree` (graphs and eager, over several advance steps) drafts *exactly* the fixed fused `tree(k, d, 15)`
    at the depth d where it stops, and d is the first depth where the rule holds on fixed trees.
  - `force_depth` overrides the flag.
  - Results: 39 passed + 1 H100-only skip, with `test_exp33_spec`, `_drafter` and `_sim`.
- The lossless e2e test (`test_adaptive_rounds_are_lossless_e2e_cuda`) runs through `spec_decode.run_e2e` with fixed,
  lookup and adaptive arms. It needs exp 31's Hopper-only wg PATHS verify, so it runs in the H100 job's preamble.
- Per-level host-check overhead on the 3080 (`bench_draft.py --adaptive`, `v3/bench_adapt_3080.json`, forced depth D
  vs the fixed round graph, wall time with one sync per round): 0.03 / 0.13 / 0.23 / 0.36 ms at D = 2 / 4 / 6 / 8,
  ~60 µs per extra level. WSL2 adds latency to every sync; the H100 number is below.

**3. H100 e2e** (job 11820893, 19 min; `v3/e2e_adapt.json`, `v3/bench_adapt.json`):
- Setup: the held-out half (arxiv, wiki, pg19 #2) at 512K and 1M, fine-tuned drafter, FP8, fused runtime, wg verify,
  up to 1024 new tokens.
- exp 31: the current code from this checkout, copied into the job snapshot unmodified. Its lookup branch is needed
  for the default arm.
- Tests: the preamble passed 69 tests, including the new H100 lossless adaptive e2e test. `test_exp31_ext_hook.py`
  passed 80.
- **Every arm is `match: True` on all six documents.**
- Pooled ms/token is total time / total tokens:

| arm | 512K ms/token | 512K tpv | 1M ms/token | 1M tpv |
|---|---|---|---|---|
| tree k4 D8 T12 + lookup 3 (current default) | 3.692 | 5.44 | 7.440 | 4.36 |
| tree k8 D6 T15 (Neon's baseline) | 4.122 | 4.74 | 7.829 | 4.07 |
| **adaptive k8 τ0.20 D15 T15** | **3.309 (−10.4%)** | 6.23 | **7.240 (−2.7%)** | 4.42 |
| adaptive k8 τ0.20 D15 T12 + lookup 3 | 3.293 (−10.8%) | 6.14 | 7.345 (−1.3%) | 4.35 |

Percentages are against the current default. Per document (default → adaptive, ms/token):
- 512K: arxiv 5.43 → 5.62 (+3.4%), **wiki 2.61 → 2.04 (−22%)**, pg19 6.41 → 6.33 (−1.2%).
- 1M: arxiv 7.87 → 8.02 (+1.9%), wiki 7.22 → 6.86 (−5.0%), pg19 7.68 → 7.62 (−0.7%).
- Mean depth: 5.5 / 10.2 / 4.1 (512K), 5.0 / 5.5 / 5.4 (1M).

Reading:
- **Against fixed k8 D6 the gain is what Neon predicted.** At 512K the speedup is 1.25x (predicted 1.28x); at 1M
  ms/token drops 7.5% (predicted 9.5%).
- **Against the current default the gain is smaller and comes from one kind of text.** Pooled it is −10% at 512K
  and −3% at 1M. Per document it is −22% / −5% on wiki (repetitive; it also supplies 1024 of the 1500 tokens at 512K),
  about −1% on pg19, and +2–3% on arxiv. With documents weighted equally: −3.2% at 512K and −1.2% at 1M. Three
  documents per length cannot settle a 1–3% effect.
- Adding lookup 3 on top of adaptive does not help. Adaptive depth already captures the long repetitive runs that
  lookup was catching.
- The simulator matches online tpv on this run's own trajectories within −1.3% to +1.2% for the adaptive arm
  (`tpv_sim_self`).
  - The plain decode in this job does not equal the recorded eval v2 continuation (`ref_equals_recorded: False`).
    It is the newer exp 31 code with different near-tie rounding, and several documents hit EOS earlier (191–364
    tokens), so the documents here are shorter than in Neon's split.
- **Host-check cost on the H100**, wall time with one sync per round, forced depth vs the fixed graph:
  - +0.019 / 0.061 / 0.109 / 0.160 / 0.252 / 0.298 ms at D = 2 / 4 / 6 / 8 / 12 / 15, about 24 µs per level after
    the head;
  - about 0.1 ms per round at the observed depths: ~0.3% at 1M and ~0.5% at 512K. Not worth more work.
- Round time against `cost.py` (sim-self tpv, fused per-level cost, measured host overhead): +3% (1M pg19) to +6%
  (512K wiki). Within the 10% bar.

**4. Default-arm decision run** (job 11835657, 18 min; `v3/e2e_adapt_dev.json`):
- Docs: all six 128K documents plus the dev half at 512K / 1M (pg19 #1, govreport, code).
- Arms: the default k4 D8 T12 + lookup 3 vs adaptive k8 τ0.20 D15 T15. Same snapshot and exp 31 code as job 11820893.
- Checks: 25 tests passed, including the H100 lossless adaptive test. **Both arms are `match: True` on all 12
  documents.**
- Prefill cache: exp 31's cache, read-only. No hits: entries are keyed on the exact prompt ids and prefill sources,
  and the existing 16 are exp 31's bench prompts.

Per document, ms/token (tpv), default → adaptive:

| length | document (tokens) | default | adaptive (mean depth) | Δ |
|---|---|---|---|---|
| 128K | pg19 #1 (1024) | 3.822 (2.77) | 4.941 (2.05, d 2.6) | +29.3% |
| 128K | arxiv (322) | 3.477 (3.05) | 3.255 (3.20, d 4.3) | −6.4% |
| 128K | govreport (145) | 3.263 (3.24) | 3.353 (3.17, d 4.9) | +2.8% |
| 128K | wiki (343) | 2.714 (3.91) | 2.759 (3.82, d 5.5) | +1.7% |
| 128K | code (1024) | 2.673 (3.92) | 2.678 (3.84, d 5.0) | +0.2% |
| 128K | pg19 #2 (491) | 2.829 (3.79) | 2.759 (3.87, d 5.5) | −2.5% |
| 512K | pg19 #1 (485) | 5.969 (3.28) | 6.033 (3.20, d 4.6) | +1.1% |
| 512K | govreport (596) | 4.754 (4.08) | 4.715 (4.12, d 6.0) | −0.8% |
| 512K | code (1024) | 2.739 (7.24) | 2.076 (10.08, d 11.0) | −24.2% |
| 1M | pg19 #1 (205) | 8.909 (3.57) | 8.671 (3.65, d 5.3) | −2.7% |
| 1M | govreport (348) | 7.818 (4.07) | 7.680 (4.09, d 5.5) | −1.8% |
| 1M | code (1024) | 7.108 (4.49) | 7.711 (4.08, d 5.5) | +8.5% |

| length | equal-weight mean, default → adaptive | pooled, default → adaptive |
|---|---|---|
| 128K (6 docs) | 3.130 → 3.291 (**+5.1%**) | 3.154 → 3.475 (+10.2%) |
| 512K (dev 3) | 4.487 → 4.275 (−4.7%) | 4.054 → 3.735 (−7.9%) |
| 1M (dev 3) | 7.945 → 8.021 (**+1.0%**) | 7.499 → 7.829 (+4.4%) |
| 512K, dev + held-out (6) | 4.652 → 4.468 (−4.0%) | |
| 1M, dev + held-out (6) | 7.768 → 7.762 (−0.1%) | |

**Decision (rule set by the reviewing agent): keep k4 D8 T12 + lookup 3 as the default; adaptive stays an option.**
The rule needs the equal-weight mean to be faster at 512K and 1M and no worse than +2% at 128K.
- 128K fails: +5.1%. pg19 #1 is +29%: on low-confidence prose the rule stops at depth 2.6 on average, and tpv falls
  2.77 → 2.05.
- 1M fails on the dev half: +1.0%, and −0.1% over all six documents.
- Adaptive wins big only on long repetitive runs: 512K code −24%, 512K wiki −22%.
- It loses where lookup 3 carries the default (1M code: tpv 4.49 vs 4.08).
- Adaptive + lookup 3 was no better than adaptive alone on the held-out run.
- A τ tuned per length, or a depth floor of about 4, could fix the 128K prose case. That would need a new dev / test
  split before another H100 run.

**Why 1M measured 7.24 ms/token when Neon predicted 6.20.** Each step changes one input of `cost.py`, fused bench,
1M 16-row verify 29.27 ms:

| step | ms/token | Δ |
|---|---|---|
| Neon (`dyn_tree`, recorded eval v2 trajectories) | 6.203 | |
| this repo's sim, same recorded trajectories (`v3/adaptive_sim_test.json`) | 6.217 | +0.01 |
| this run's own trajectories (`tpv_sim_self`, measured depths) | 6.870 | **+0.65** |
| + measured host stop-check cost (24 µs / level) | 6.888 | +0.02 |
| + online tpv instead of sim tpv | 6.948 | +0.06 |
| measured | 7.240 | **+0.29** |

- **~65% of the gap is different trajectories.** This job's plain decode differs from the recorded eval v2
  continuation (newer exp 31 code).
  - wiki's new continuation is far less repetitive: sim tpv 6.74 on the recorded one, 4.74 on this run's.
  - arxiv and pg19 hit EOS after 316 and 364 tokens instead of 573 and 543, so the pooled number is now 60% wiki
    tokens.
  - The documents are the same; the text generated from them is not.
- **~28% is per-round cost the model leaves out:** 31.96 ms measured per round vs 30.73 predicted, +1.2 ms (+4%).
  The default arm shows the same +1.05 ms per round (32.26 vs 31.21), so this is exp 31's round (real decoder verify
  vs the synthetic-KV bench, ext bookkeeping), not the adaptive drafter.
- The remaining ~8% is sim vs online tpv and the host check.

## Summary against the bar

- **≥ 4.5 tpv at 1M with a feasible arm:**
  - Offline, full generations: met by the dev-selected tree + lookup arm (4.58, 16 rows); k8 D8 T15 gives 4.66.
  - Offline, first 256 tokens: not met (3.60–3.66).
  - Online: 4.42 for the adaptive k8 arm and 4.36 for the default k4 D8 T12 + lookup 3 (held-out half, job 11820893).
    Earlier, 3.93 for k8 D6 (job 11724657). Not met online.
- **Drafter round ≤ 1.5 ms: met** with the fused round: 1.32 ms for k8 D6 T15, FP8 (was 2.58 ms).
- **Cost at 1M, measured:**
  - Adaptive k8: 7.24 ms/token. The current default is 7.44 and fixed k8 D6 is 7.83, on the held-out half.
  - Fused k8 D6: 8.18 ms/token on the earlier three documents (job 11730886).
  - Plain decode is 28.5–29.2 ms on the same documents (wg kernel at T = 1).
- **Far context:** the page-selection oracle clears the 10% rule only at 128K. FOLD (training-free) loses 8–38%.
- **H100 time:** 37,182 s ≈ 10.3 H100-hours over 27 jobs, failed and debug jobs included (`sacct`, list below).

### Fir jobs

| job | what | elapsed |
|---|---|---|
| 11654453, 11656136, 11654454, 11656137 | first eval / train attempts (inference-tensor bug), failed / cancelled | 10 min |
| 11658277 | eval v1 (refs invalid, superseded) | 18 min |
| 11658278, 11669944 | training data parts 0 / 1 | 2 h 42 m, 2 h 23 m |
| 11691578 | synthetic-KV bench + eval v2 | 34 min |
| 11691580 | fine-tune (ckpt/final) | 15 min |
| 11691579 | zero-shot chain e2e at 128K + top-32 soft-target data | 1 h 18 m |
| 11708397 | DFlash bench + offline acceptance on eval v2 | 7 min |
| 11712370, 11713860 | e2e attempts (test arg bug; missing configs in the snapshot) | 8 min |
| 11715089 | e2e with tree arms: lossless but tpv 1.0 (FP8 expand bug) | 14 min |
| 11717600, 11719339, 11720599, 11722933 | debug of the tree bug | 13 min |
| 11719579 | soft-KL vs hard fits + their acceptance | 13 min |
| 11724657 | e2e with the fixed tree (results above) | 11 min |
| 11729448 | far-context oracle: re-prefill 18 documents with harvest + far K / V dumps, sim | 30 min |
| 11730886 | fused round: tests, microbench, e2e at 128K / 1M (fused vs reference) | 15 min |
| 11812897 | FOLD far memory, offline sim over the far-oracle dumps | 10 min |
| 11820893 | adaptive-depth trees: tests, host-check bench, e2e at 512K / 1M on the held-out half | 19 min |
| 11835657 | default vs adaptive on the dev half + all 128K docs (decision run) | 18 min |

The e2e and debug jobs ran from `/scratch/dwjj/exp33_snap`, a read-only snapshot of this checkout. That kept the
local exp 31 hook code away from the shared Fir repo copy, which other exp 31 jobs use.

## Recommended next step

1. **Default arm: keep k4 D8 T12 + lookup 3** (decided on job 11835657, above).
   - Adaptive k8 τ0.20 D15 T15 (`fused_round.AdaptiveTree` + `generate_adaptive`) stays an option for
     repetitive / code-heavy long outputs. It needs no exp 31 change.
   - If revisited, tune a per-length τ or a depth floor on the dev half first. The 128K prose loss (pg19 +29%)
     is the case to fix.
2. **Drafter-quality work is done at 512K / 1M.** Better data, epochs and soft targets saturated. Far-context pages give
   < 10% there, and FOLD hurts. The only far-context lever left is page selection at ≤ 128K (−14% estimated, not
   built).
3. **The remaining lever is the verify kernel.** At 1M the 29 ms verify is ~85–90% of a round. Any further drafter win
   is capped at a few percent.

## Hook spec: the drafter's tree in exp 31's wg tree verify

**Status: implemented by exp 31** (`FastSpecDecoder.attach_drafter`, `generate(ext=)`, `tree_paths`, `verify_tree`,
`accept_tree`, `_kv_compact`; exp 31 HANDOFF 000E). Exp 31's CUDA tests `tests/test_exp31_ext_hook.py` pass on the
H100 (75 passed, job 11713860). It was used e2e above via `spec_decode --trees`. Missing: the lookup branch
("+lookup_n{n}" arms). The original spec follows.

`spec_decode.ChainSpec` is the working e2e decoder for draft *chains* (one row per depth), built only from exp 31's
public pieces. A *tree* verify needs exp 31's wg PATHS read (`wg_read.paths_from_parents`, `_forward_triton(...,
depth=, paths=)`). The integration exp 31 needs, per round (all static shapes, one CUDA graph):

1. **Draft** (exp 33, ready): `tok, par, dep = DraftRuntime.tree(k, D, T)` with T = 15. Nodes are 1..T, `par[i]` is
   a node index (0 = the pending root, always < i), `dep` is 1-based. The selection is ancestor-closed and identical to
   the simulator's (`test_runtime_tree_is_ancestor_closed_and_matches_simulator`). Lookup merge: give n of the 15
   slots to exp 31's lookup chain as one extra branch under the root, as in the "+lookup_n{n}" arms.
2. **Verify** (exp 31 hook, needed): `pred, taps = verify_tree(toks=[root]+tok, depth=[0]+dep,
   paths=paths_from_parents([-1]+par))`. This is `_forward_triton(is_draft=False, depth, paths)` that also returns
   the hidden states entering layers (2, 16, 29) for every node (`taps.tapped_forward` shows the 3-line change: keep
   `h` at those layer indices). It needs a GPU-side `paths_from_parents` for graph capture. Its loops have ≤ 16
   leaves × ≤ 16 depth, so a 1-block Triton kernel or a fixed unrolled torch version will do.
3. **Accept**: node i is correct iff `tok[i] == pred[par[i]]` and its parent is correct. The accepted path is the
   deepest correct node's root chain (length a). Emit `pred` of the path nodes plus the bonus `pred[last]`. Move the
   K/V of each accepted node from slot `L0 + node` to `L0 + depth` (exp 31's `_kv_move`, ≤ a launches or one batched
   copy), then `length += a + 1`. Update lookup tables from the accepted path, as `_round_tree` does.
4. **Advance the drafter** (exp 33, ready): `rt.advance(taps[path_nodes + [last]], pred[path_nodes + [last]], a + 1)`.
   The rows are the root and the accepted nodes in depth order. `advance` takes ≤ 16 rows and a device-side `valid`
   count, so the rows are gathered into a fixed 16-row buffer.

Losslessness: PATHS makes every node's row arithmetic identical to the chain row at its depth on its own path.
Every accepted path is therefore exactly the plain greedy step's output (exp 31's own invariant). The drafter only
chooses which tokens are tried.
