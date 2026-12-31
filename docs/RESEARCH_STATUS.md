# Bigger Bird research update · December 30, 2026

[Benchmark explorer](../output/bigger-bird-benchmarks.html) · [4M pilot](../modal_rd/STAGE_U.md) · [Recorded search example](../modal_rd/atlas_demo.html) · [Experiment 36 review](SPARSE_TRAINING_REVIEW.md) · [Cleanup plan](REPOSITORY_PLAN.md)

**Where we stand.** We can run sparse prefill over four million tokens on one B200. We can also search a document of that size and answer from a few selected passages much faster. Those paths have different evidence and different uses. The immediate paper question is whether training with a causal sparse mask can recover accuracy at a smaller attention budget. For the demo, show the model following a reference to a second article and reveal exactly what it read.

## What the team can use today

| Work | Entry point | Best supported finding |
|---|---|---|
| Sparse prefill, the initial pass over a prompt | [RDAttention](../modal_rd/attention.py), [lean prefill](../modal_rd/lean_prefill.py) | At 4M on one B200, fixed v3 averaged 123 s versus 3,630 s for dense prefill on 16 multikey prompts. The 29.6× ratio covers prefill only. |
| Cache and decode | [Cache study](../experiments/exp_21_kascade/SUMMARY.md), [decode report](../experiments/DECODE_SPEED_SUMMARY.md) | At 1M on H100, speculative decoding took 8.43 ms/token versus 18.67 for the fastest plain decoder. The default reproduced its own verification decoder’s greedy output. |
| Feedback search and rereading | [Hybrid reader](../modal_rd/hybrid.py), [keyword search](../modal_rd/keyword.py) | On 80 custom 1M BABILong prompts, feedback search answered 38 correctly versus 27 without feedback and 22 with embeddings plus checking. |
| Multiple documents | [Stage S](../modal_rd/ATLAS.md), [Stage T](../modal_rd/ATLAS_T.md) | Attention recovered more supporting articles in two controlled comparisons. The advantage in final answers remains unproven. |
| Routed counting | [Stage U code](../modal_rd/dual_memory.py), [paired results](../output/stage-u.html) | Feedback search with a word counter scored 93.03/100 on a fresh RULER 4M pilot. All gains came from the frequency tasks. |
| Training | [Exp 32](../experiments/exp_32_trained_sparse/RESULTS.md), [proposed Exp 36](SPARSE_TRAINING_REVIEW.md) | The earlier work trained decode gates with a frozen prefix. Full-sequence sparse LoRA and a backward pass for the exact v3 pattern remain open. |

## How the research developed

### 1. Sparse attention and memory

* **Experiments 0–19.** Early sweeps compared token selection, block summaries, pooling, fixed patterns and learned gates. Some gates were never trained. Treat their failures as zero-shot results only. The older `--seq` axis counted characters and some early runs truncated input. Use measured token lengths and the [audit notes](../AGENTS.md) when interpreting those plots.
* **v3 confirmation.** A fixed 64-token sink, 16,384-token local window, 512 routed columns per head and a globally attending 256-token tail gave 24/24 held-out single-needle answers at about 128K, versus 22/24 dense. Mean prefill on all 30 was 8.61 versus 16.25 s. The first six were used for tuning. [Confirmation records](../modal_rd/RESULTS.md)
* **Real tasks.** The [Exp 20 A100 pilot](../experiments/exp_20_sota_long_context/RESULTS.md) covered 481 paired examples. Overall accuracy was 46.4% sparse and 47.4% dense (paired p = 0.53). LongCodeQA accuracy matched in aggregate, while LongBench v2 and Code.Debug were weak for both. This is partial coverage.
* **Memory.** On A100, eviction cut peak allocation from 38.1 to 26.3 GB at about 127K and retained 20/20 single needles. At 1M on Nemotron, keeping 64K cache slots retained 85/100 follow-up facts versus 62 with 16K. A 4-bit full cache kept 91/100 using the default codebook. [Memory settings](../modal_rd/MEMORY_DEFAULTS.md) · [1M results](../experiments/exp_21_kascade/SUMMARY.md)
* **Checkpoint changes.** The [Nemotron 1M bring-up](../modal_rd/NEMOTRON.md) fixed an indexing overflow and reached 30/30 simple needles. The later 4M work uses a different checkpoint. The [model registry](../modal_rd/model_config.py) pins both revisions. The default v8 implementation uses a FlashAttention-3 window on supported Hopper systems with a v7 fallback. Kernel versions and attention patterns are separate settings.

### 2. What actually scales

[Stages A–G in the experiment journal](../modal_rd/BUDGET_RD.md) document the hardware, budgets, tags, teacher-forced scoring and failed alternatives. These historical numbers come from the journal. The original full GPU traces for these stages are stored outside this checkout.

| Stage C multikey on B200 | Paired prompts | Dense prefill | Fixed v3 prefill | Dense correct | Fixed correct |
|---|---:|---:|---:|---:|---:|
| 1M | 8 | 229 s | 31 s | 8 | 7 |
| 2M | 8 | 932 s | 60 s | 7 | 8 |
| 4M | 16 | 3,630 s | 123 s | 3 | 9 |

Dense used teacher-forced value scoring because its full cache would not fit at 2M and 4M. At 4M the paired quality difference had p = 0.070. The experiment supports a speed claim. The evidence for better accuracy is weaker.

* **A–D.** Reducing the budget to roughly 3–4K keys increased divergence from dense as length grew. A square-root budget reduced divergence but cost 326 s at 4M for 8/16. Per-tile routes slowed the pilot and lost correct answers. With fixed window, routing queries, routed keys and tail, the v3 attention score count grows linearly with input length. This says nothing about the complexity of every other router in the project.
* **E–F.** Repeating layers or feeding an answer back into routing added work without a reliable accuracy gain. In a diagnostic on eight 1M prompts, multiplying distant filler mass by eight in the context rows dropped dense accuracy from 8/8 to 0/8. Applying it to question rows alone gave 7/8. This is a one-checkpoint intervention. The planned second-family replication remains on hold.
* **G.** Rereading a smaller selection helped. On 160 fresh custom BABILong examples at 128K, the planned 16K → 2K reread got 77 correct versus 58 dense and 41 fixed sparse. A further 512-token pass got 86 in an exploratory comparison. At 4M the reread recovered 16/16 multikey answers. Keyword search alone also solved its 12-example subset.

### 3. What the reader should see

**H–J.** On 90 LongMemEval histories, full attention got 44 right, sparse skimming plus checking got 64, and embedding search plus checking got 68. On the earlier 37-prompt 4M RULER sample, the sparse pass alone scored 32.5. Checking and rereading reached 84.6 in about 130 s, while embeddings plus checking reached 83.3 in 5.9 s. A later two-model counting prototype reached 94.1 on reused examples. Its prompt was revised after seeing errors, so exclude it from validation claims.

**K–Q.** Attention sometimes found missing facts without improving answers. Putting the question in the sink, indexing cached keys and running extra hops failed to give consistent gains. Last-position attention and the last 64 query rows have different failure modes. Combining their rankings after an embedding shortlist led to Stage R. The Stage N question-extraction error invalidated two long runs. The journal records the failure and the corrected runs. Stage P’s Qwen replication has no result.

**R.** The frozen 8B reader combines BM25 sentence matches, 64-token embeddings and another keyword search using prominent terms in the first hits. It reads up to 16K selected tokens, then uses attention to choose roughly 2K for the final answer. The whole input is indexed. This is an inference pipeline around the model.

| Paired test | Feedback + reread | Single search + reread | Embeddings + check | Dense |
|---|---:|---:|---:|---:|
| Custom BABILong 128K | 40/80 | 36/80 | 28/80 | 28/80 |
| Custom BABILong 1M | 38/80 | 27/80 | 22/80 | — |
| Custom BABILong 4M, exploratory | 13/40 | 10/40 | 10/40 | — |
| RULER 4M, 37 prompts, task mean /100 | 86.32 | 83.76 | 85.47 | — |
| LongMemEval | 61/90 | 60/90 | 68/90 | 44/90 |

On 1M BABILong, feedback improved 13 answers and lost two relative to single search (paired p = 0.0074). At 4M the attention-started search got 18/40 versus 13/40 with feedback (p = 0.125). The lead has not been established at 4M. Our BABILong prompts omit the official examples and change some wording. Some LongMemEval grades were unblinded. Evaluate on the official prompts and use blind scoring before publishing.

### 4. Following evidence across documents

[Stage S](../modal_rd/ATLAS.md) searched 5,233,329 Wikipedia leads containing 371,331,537 tokens in an external index. On 256 fresh HotpotQA questions, the two-article attention reader retrieved both supporting titles 118 times versus 99 for its lexical control (p = 0.0043). Exact answers rose from 106 to 114 (p = 0.20). The cheaper eight-article word rule got 116. The [recorded replay](../modal_rd/atlas_demo.html) shows a selected pilot case. The model never took a 371M-token prompt.

[Stage T](../modal_rd/ATLAS_T.md) tested a sparse transformer pass on the candidate articles. In the first 512-question split, isolation got 230 exact answers versus 241 with a full probe. In a different 512-question split, letting every article see the first hit recovered 331 supporting pairs versus 318 with isolation (p = 0.0072). Exact answers were 228 versus 224 (p = 0.50), with 238 for the full probe. Optimizing CPU search cut median warm time from 253.6 to 163.8 ms for the same reader on 64 queries. The sparse mask alone had little timing effect here.

### 5. The latest 4M test

[Stage U](../modal_rd/STAGE_U.md) paired seven configurations on 104 new prompts across 13 tasks. The planned sparse reader with extra search and counting scored 92.07 versus 83.73 for feedback search. The simpler feedback reader with counts had the highest observed score, 93.03. Its lead over the full combination is inconclusive. Removing the two frequency tasks leaves feedback search unchanged at 92.90 with or without the tool.

* The model chose COUNT for 16 prompts and FIND for 88. Two phrases reproduced every decision in a retrospective check. A counter scanned the document and the model read the table. The other path used passage selection. Extra searches improved zero of the 88 retrieval scores.
* The matched sparse probe took 261 ms versus 406 ms for full attention on the same selected text. It allowed 88.5% fewer causal pairs. Retrieval indexing averaged 8.80 s. Across all prompts, counts reduced mean path time from 9.38 to 7.80 s by skipping indexing on frequency questions.
* Report this as a tool-assisted pilot. Avoid claims about full-context attention, general reasoning, SubQ leadership or a production latency guarantee. The two older 37-prompt runs and the 104-prompt pilot have different samples.

### 6. Team decoding and training work

[Experiments 21–35](../experiments/DECODE_SPEED_SUMMARY.md) cover cache compression, batched and tree decoding, speculative verification, drafting and external comparisons. The final Rorqual H100 timings use 14 prompts per length, FP8 weights and a 4-bit cache. At 128K, 512K and 1M the default took 2.69, 4.74 and 8.43 ms per generated token. Each speculative output matched its own drafting-off verifier. The fastest plain decoder uses a different reduction order and can generate different text. These numbers exclude prefill and drafter priming.

[Exp 32](../experiments/exp_32_trained_sparse/RESULTS.md) trained 256 decode gates over a frozen prefix. The gates missed the long-context quality target. Its backward code is a useful reference for differentiating a live suffix. [Exp 35](../experiments/exp_35_dflash_ft/README.md) improved its own draft acceptance but its projected decode time on held-out examples was slower than the default EAGLE-3 path. No end-to-end trial followed. These are team results from upstream main.

## Compute record

UTMIST Modal reported **$351.29** in usage before credits for October 1 through December 31, 2026 at 03:00 UTC. This counts the named Bigger Bird apps in the earlier team environment ($61.32) and the dedicated project environment ($289.97, including review jobs). The last $5.17 covered the six Stage U apps and is already in the total. The figures exclude Alliance cluster time. Historical stage estimates in the journal use different methods and should not be added to these charges.

## Next decisions

1. **Training team.** Start the [Exp 36 correctness and feasibility pilot](SPARSE_TRAINING_REVIEW.md). Compare sparse-trained and dense-trained adapters under exactly the same causal mask. Defer the large sweep until the gap and throughput are measured.
2. **Retrieval team.** Test unseen aggregation templates, including misleading frequency wording, with a literal phrase rule, model routing and always-retrieve controls. Check evidence recall separately from final answers. Optimize cold indexing before adding more passes.
3. **Demo and paper.** Show the two-article trace alongside its token counts and failure cases. Publish prefill, decode and tool-assisted answer timing separately. Replicate the strongest quality effect on fresh official prompts and a second checkpoint before generalizing.

## Review the code in chunks

| Commit | Scope |
|---|---|
| `ff69eb5` | Lean prefill, layer and routing loops, dilution probes and rereading |
| `4af6a55` | LongMemEval, official RULER generator and batched scoring |
| `7c76c91` | Attention-guided search, question placement, key and embedding indexes |
| `cebb585` | Feedback search, keyword retrieval and GemFilter comparisons |
| `4265241` | Compact paired evidence and local export exclusions |
| `8dd6279` | Atlas evidence retrieval and the recorded replay |
| `7cbbd62` | Sparse article selection, controls and CPU search |
| `267b832` | Frozen 4M validation and counting ablations |
| `3b685e4` | Offline comparison dashboard and extended LongMemEval scores |
| `a9f9d32`, `9da38e7` | Integration of upstream main and regression coverage |

## Offline checks

The [score archive](../modal_rd/results/paired_scores_20261229.json.gz) contains 564 scored rows across nine result groups, with some groups sharing prompts. It preserves grades and scores, omitting the raw histories. The [exporter](../modal_rd/score_archive.py) requires the original dated local directories only to rebuild the archive. [Stage S/T records](../modal_rd/results/atlas_20261230/) and [Stage U shards](../modal_rd/results/stage_u_20261230/) include the logged comparisons. Commit `267b832` matches all source hashes recorded for Stage U before integrating upstream kernel changes. No new GPU runs were used for this report.

A clean Git export passed 204 focused tests on CPU. One Triton INT8 test required CUDA and was skipped. The Stage T figure, Stage U chart and benchmark explorer rebuilt byte for byte. This checks the stored results and CPU paths. No GPU timings or post-merge kernel outputs were remeasured.

Run from the repository root with the research dependencies installed.

```sh
D=modal_rd/results/atlas_20261230
python3 -m modal_rd.atlas_report "$D" --round
python3 -m modal_rd.atlas_demo --check
python3 -m modal_rd.atlas_t_report "$D/tdev1.json.gz" "$D/tfresh1.json.gz" "$D/tanchor1.json.gz" \
  --live "$D/tlive1.json.gz" --anchor-live "$D/tlive2.json.gz"
python3 -m modal_rd.stage_u_report --chart output/stage-u.html
python3 -m modal_rd.benchmark_visual
python3 -m pytest -q tests/test_atlas.py tests/test_atlas_t.py tests/test_dual_memory.py tests/test_hybrid.py
```

[Repository cleanup and ownership](REPOSITORY_PLAN.md) · [Full development log](../modal_rd/BUDGET_RD.md)
