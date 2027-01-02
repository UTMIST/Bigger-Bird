# Experiments

One folder per study. Each has its scripts, notes and results. Click a name to read more.

The goal behind all of them is to remove the quadratic cost of self-attention. The [team report](../docs/RESEARCH_STATUS.md) explains how they fit together, and labels what we are pursuing.

## Reading very long inputs (stages A to W)

| Study | Question | What we found |
|---|---|---|
| [`prefill/`](prefill/README.md) (A–G) | Can sparse attention read up to 4M tokens on one GPU? | **Bigger Bird v3.** Yes, in linear time: 123 s against 3,630 s for full attention. Alone it is less accurate on BABILong at 128K. A re-read more than makes up for that |
| [`search/`](search/README.md) (H–R, V, W) | Is it better to search first, then re-read? | **Search + Re-read, our main method.** Yes on most tests. On official BABILong at 1M tokens it gets 57.6% right, full attention 22.8% |
| [`atlas/`](atlas/README.md) (S, T) | Can attention find a second article that the answer needs? | It finds more pairs. Better answers not shown |
| [`dual_memory/`](dual_memory/README.md) (U) | Does Search + Re-read hold on fresh 4M prompts? | 83.7 out of 100, with no task-specific tools |
| [Exp 20](exp_20_sota_long_context/README.md) | Does sparse prefill hold up on real questions? | Pilot of 481: 46.4% against 47.4%, no clear difference. Full run not done |

## Writing answers faster (decoding and memory)

Most of these use speculative decoding. A cheap model, the *drafter*, proposes several tokens. The 8B model verifies them all in one pass and keeps only the ones it would have generated itself, so the output does not change.

The [decode summary](DECODE_SPEED_SUMMARY.md) covers all of these. [Prior art](PRIOR_ART.md) lists related papers.

| Study | Question | What we found |
|---|---|---|
| [Exp 21](exp_21_kascade/SUMMARY.md) | How much of the prompt must stay in memory? | At 1M keep 64K tokens, or keep everything in 4 bits. Reusing routes across layers did not pay off |
| [Exp 22](exp_22_decode_speed/README.md) | Where does the time per token go? | 36.1 to 21.1 ms on an RTX 3080, same output |
| [Exp 23](exp_23_turbo_tree/kernel.py) | Can several proposed tokens read the 4-bit cache at once? | Yes. A building block for later work |
| [Exp 24](exp_24_landmark_sparse/README.md) | Can we read summaries of the cache instead? | Close at 32K on a 1B model, but not exact. Not used |
| [Exp 25](exp_25_self_spec/self_spec.py) | Can the model draft for itself? | Yes, 1.4 to 2 times faster than plain decoding. Replaced by the trained drafter |
| [Exp 26](exp_26_int4_draft/README.md) | Is a 4-bit copy a good drafter? | It agrees 94% of the time but costs too much |
| [Exp 27](exp_27_lm_head/README.md) | Can the last layer be cheaper and still exact? | Yes, 0.88 ms less per token on an RTX 3080. Not in the default decoder |
| [Exp 28](exp_28_kv_bitplane/README.md) | Is a 2-bit cache enough? | No. Too lossy alone, and not worth it as a drafter |
| [Exp 29](exp_29_batched/README.md) | What about many users at once? | 16 short inputs at once give about 10 times the tokens per second (RTX 3080). At 1M it barely helps (projected) |
| [Exp 30](exp_30_launch/README.md) | How much time goes to starting kernels? | About 3% |
| [**Exp 31**](exp_31_fast_spec/HANDOFF.md) | Put the best parts together | **Current default decoder** |
| [**Exp 33**](exp_33_long_drafter/README.md) | Train a small drafter for long inputs | **Used in the default.** 2.2 to 2.5 times faster in total |
| [Exp 34](exp_34_vllm_baseline/RESULTS.md) | How do we compare with vLLM? | Ours is faster on the same prompts. Those prompts favour our drafter |
| [Exp 35](exp_35_dflash_ft/README.md) | Is a different drafter better? | No, projected 13 to 24% slower |

## Training

| Study | Question | What we found |
|---|---|---|
| [Exp 32](exp_32_trained_sparse/RESULTS.md) | Can we train which tokens to skip? | No, it lost too many answers at 1M. Its faster FP8 kernel was kept |
| [Exp 36 proposal](../docs/SPARSE_TRAINING_REVIEW.md) | Does training under a sparse mask help? | Not started |

## Earlier work

| Study | What it is |
|---|---|
| [Exp 0](exp_0_baseline/model_llama.py) | Full attention on R1-Distill-Llama-8B. The baseline for the old experiments |
| [Exp 18](exp_18_confidence_gated/PLAN.md) | Confidence-gated attention. Built, but no accuracy or speed result |
| [Exp 19](exp_19_bigger_bird_flash/README.md) | Bigger Bird v2 and our first fast sparse kernel |
| [Exps 1–17](../archive/README.md) | Retired, in the archive |

`exp_data_train_configs/` holds settings that the old experiments share. `team_report_figures.py` draws the [team report](../docs/RESEARCH_STATUS.md) charts. `benchmark_visual.py` builds the [benchmark explorer](../docs/figures/bigger-bird-benchmarks.html) (download it and open it in a browser).

## Add a study

Make `exp_NN_short_name/` with a `README.md` (question, how to run, what we found), a `run.py` and a `results/` folder for small files. The next free number is **37**. Then add a row here. If a second study needs your code, move it to `bigger_bird/`.
