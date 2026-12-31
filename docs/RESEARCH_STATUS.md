# Team report: where Bigger Bird stands

December 31, 2026. Everything above the "Details" line is enough to catch up.

## The short version

We want a small open model (8 billion parameters) to read millions of tokens on one GPU and still answer correctly.

1. **Reading 4 million tokens on one GPU works.** Our sparse attention takes 2 minutes. Full attention takes an hour on the same GPU.
2. **Searching first, then re-reading, is our best method.** It scores 83.7 out of 100 on RULER at 4M tokens, in about 9 seconds a prompt. The model is frozen, and there are no task-specific tools.
3. **We have a lead on why full attention fails at this length.** The text's own tokens soak up too much filler as the model reads. We have shown this on one model only.
4. **Writing the answer is 2.2 to 2.5 times faster.** Drafting does not change the output.
5. **Training under a sparse mask is still untested.** Exp 36 is the plan for it.

**Not ready to publish yet.** We still need a second model, the official BABILong prompts and blind grading on LongMemEval.

## Direction

The plan is one paper with two parts:

- **A, the finding:** why full attention breaks down at millions of tokens.
- **B, the method:** search the text, let the model's own attention keep the best parts, then answer from those.

We are doing B first to save compute.

Suggested next steps:

| Step | Part | Status |
|---|---|---|
| Rerun search + re-read on the official BABILong prompts, and regrade LongMemEval blind | B | Next |
| Repeat the filler test on a second model (Qwen 2.5 7B 1M) | A | Code ready. On hold until we agree to spend up to $20 |
| Check prior work before we claim anything is new | A, B | To do |
| Sparse LoRA pilot (π and Mima): correctness tests first, then one fixed budget | Separate | [Reviewed](SPARSE_TRAINING_REVIEW.md), not started |
| Finish Exp 20, 697 real questions left | Separate | About 10–12 H100-hours |

**Two things the team should decide:**

- Does the final method keep keyword search, or use embedding search only? The best version uses both.
- Does Bigger Bird's sparse pass belong in the method? The best version does not need it. It reads short selections with full attention.

## How sure are we?

| Claim | Evidence | Confidence |
|---|---|---|
| Sparse reading is about 30 times faster at 4M | 123 s against 3,630 s, 16 prompts, one B200 | **High** |
| It is about as accurate at 128K | Needles 30/30 against 28/30. Real questions 46.4% against 47.4% (481 of 1,178 done) | Medium |
| It is more accurate at 4M | 9/16 against 3/16, p = 0.07 | **Low** |
| Search + re-read beats full attention at ~128K | BABILong 40 against 28 of 80 (p = 0.02). LongMemEval 61 against 44 of 90 (p < 0.001) | Medium |
| Search + re-read holds at 4M | 83.7 out of 100 on 104 new RULER prompts | **High** on RULER, low on BABILong (13/40) |
| Filler is what breaks full attention, not distance | 8/8 falls to 0/8 on eight prompts | Low, one model |
| Decoding is 2.2–2.5 times faster, and drafting does not change the output | 14 prompts at each of 128K, 512K and 1M, checked token for token | **High** |
| Attention finds the right second article more often | 118 against 99 of 256 (p = 0.004) | Medium. Better answers not shown |

## What did not work

Please check this list before you retry an idea.

- **A smaller reading budget** (3–4 thousand tokens per query). It drifts further from full attention as the text grows.
- **Choosing tokens again for every block of text,** or running layers twice. Slower, with no steady gain.
- **Reusing one layer's choices in other layers.** Fine at 128K, fails at 1M, and does not work with cache eviction.
- **The question at the start of the prompt.** It helps at 4M and hurts at 128K.
- **The model's keys as a search index.** Only good for exact lookups.
- **More search rounds.** They improved 0 of 88 scores on the 4M test.
- **Training which tokens to skip while decoding** (Exp 32). It lost too many answers at 1M.
- **Other drafters:** a 4-bit copy, a 2-bit cache and a fine-tuned DFlash. None beat the default.
- **Experiments 1–12.** Most missed the needle. Some were never trained, so they only show zero-shot results. See the [archive](../archive/README.md).

---

## Details

### 1. Reading with sparse attention

Each token reads the first 64 tokens, the previous 16,384, and 512 positions chosen by the end of the prompt. The last 256 tokens read everything. Nothing is trained.

![Prefill time, decode speed and cache size from 128K to 4M tokens](../experiments/prefill/figures/stage_c_speed_memory.png)

| Four needles, ask for one | Prompts | Full attention | Bigger Bird v3 |
|---|---:|---:|---:|
| 1M | 8 | 8 right, 229 s | 7 right, 31 s |
| 2M | 8 | 7 right, 932 s | 8 right, 60 s |
| 4M | 16 | 3 right, 3,630 s | 9 right, 123 s |

- Times cover reading the prompt only. With one needle at 4M, both methods get it right.
- At 2M and 4M full attention cannot write an answer, because its cache does not fit. We gave it the right answer and checked whether it would have predicted it.
- Newer kernels read 127K tokens in 5.7 s on an H100, or 4.1 s with 8-bit math and merged kernels. Full attention takes 16.7 s.

More: [prefill study](../experiments/prefill/README.md), [Exp 20](../experiments/exp_20_sota_long_context/README.md).

### 2. Why full attention fails

At 1M tokens full attention gets 8 of 8. At 4M it gets 3 of 16. We took the eight 1M prompts and changed one thing at a time:

| Change | Right, of 8 |
|---|---:|
| Nothing | 8 |
| Distances stretched to 4M scale | 8 |
| 8 times the filler, seen by the text's own tokens only | **0** |
| 8 times the filler, seen by the question only | 7 |

So distance is not the problem. The damage happens while the text is being read, before the question. Sparse attention limits how much filler each token can see, which may be why it holds up better.

This is one model and eight prompts, and it reproduces only part of the real 4M failure. [Chart](../experiments/prefill/figures/stage_f_dilution.png)

### 3. Search, then re-read

Search twice (keywords and embeddings), read the best 16K tokens, let the model's attention keep 2K, then answer.

| Test | Search + re-read | One search, then re-read | Embedding search + yes/no check | Full attention |
|---|---:|---:|---:|---:|
| BABILong 128K | **40/80** | 36/80 | 28/80 | 28/80 |
| BABILong 1M | **38/80** | 27/80 | 22/80 | not run |
| BABILong 4M | **13/40** | 10/40 | 10/40 | not run |
| LongMemEval | 61/90 | 60/90 | **68/90** | 44/90 |
| RULER 4M (37 prompts, out of 100) | **86.3** | 83.8 | 85.5 | not run |

- The second search helps clearly at 1M (p = 0.007). At 4M the lead is too small to call.
- On LongMemEval the simpler yes/no check did better.
- At 4M the sparse pass is not needed for this. Bigger Bird plus checking scored 84.6 in 130 s, and embedding search plus checking 83.3 in 6 s.
- **Limits:** our BABILong prompts are not the official ones, so do not compare them with published scores. Some LongMemEval grading was not blind.

More: [search study](../experiments/search/README.md).

### 4. The 4M test

104 new RULER prompts, eight for each of 13 tasks. Search + re-read scored **83.7**. Without the two tasks that count words, it scored 92.9.

As a side test we gave the model a word counter for those two tasks, and the total rose to 93.0. We do not count that as our method. The tool was built after seeing the task list, and all of the gain comes from those two tasks.

More: [4M test](../experiments/dual_memory/README.md).

### 5. Questions that need two articles

We searched 5.2 million Wikipedia article openings (371 million tokens, kept in an index outside the model). The model's attention found both needed articles more often than word matching did: 118 against 99 of 256. Exact answers went from 106 to 114, which could be chance. A simple rule that keeps eight articles got 116.

More: [Atlas study](../experiments/atlas/README.md).

### 6. Memory and faster answers

| Tokens in the prompt | Best normal decoding | With our trained drafter | Speedup |
|---|---:|---:|---:|
| 128K | 6.76 ms per token | 2.69 | 2.5× |
| 512K | 11.85 | 4.74 | 2.5× |
| 1M | 18.67 | 8.43 | 2.2× |

- One H100, 8-bit weights, 4-bit cache. Reading the prompt is not included.
- A small model guesses the next tokens and the main model checks every one. The output matches the same decoder with guessing turned off. The fastest normal decoder rounds differently, so its text can differ.
- **Memory at 127K:** dropping unneeded tokens after reading cuts the peak from 38.1 to 26.3 GB. All 20 needles were still found.
- **Memory at 1M:** keeping 16K tokens answers 62 of 100 follow-up questions, keeping 64K answers 85, and keeping everything in 4 bits answers 91.

More: [decode summary](../experiments/DECODE_SPEED_SUMMARY.md), [cache study](../experiments/exp_21_kascade/SUMMARY.md).

### 7. Training

Exp 32 trained switches that decide which tokens to skip while decoding. It did not reach the quality we need at 1M. Exp 35 fine-tuned another drafter, and it was projected to be slower than the one we use. Nobody has trained on full sequences with a sparse mask yet. That is [Exp 36](SPARSE_TRAINING_REVIEW.md).

---

## Where to look

| I want to | Go to |
|---|---|
| See every study in one table | [Experiment index](../experiments/README.md) |
| Read the full log for stages A to U, with failures | [BUDGET_RD.md](BUDGET_RD.md) |
| See the older running notes | [AGENTS.md](../AGENTS.md) |
| Find a file that moved | [MOVED_FILES.md](MOVED_FILES.md) |
| Browse the scores | [Benchmark explorer](figures/bigger-bird-benchmarks.html) (download it and open it in a browser) |

## Check the numbers yourself

These need no GPU. Run them from the repository root. They read the stored answers and recompute sections 4 and 5.

```bash
python -m experiments.dual_memory.stage_u_report
D=experiments/atlas/results/atlas_20261230
python -m experiments.atlas.atlas_report "$D" --round
python -m experiments.atlas.atlas_t_report "$D/tdev1.json.gz" "$D/tfresh1.json.gz" "$D/tanchor1.json.gz" \
  --live "$D/tlive1.json.gz" --anchor-live "$D/tlive2.json.gz"
python -m pytest -q tests/test_atlas.py tests/test_atlas_t.py tests/test_dual_memory.py tests/test_hybrid.py
```

- Scores for section 3 are in [`paired_scores_20261229.json.gz`](../experiments/search/results/paired_scores_20261229.json.gz).
- Scores for sections 1 and 2 at 1M to 4M come from the research log. The raw GPU records are not in Git.

## Cost

Modal usage from October 1 to December 31 was $351.29 before credits. This leaves out cluster time.
