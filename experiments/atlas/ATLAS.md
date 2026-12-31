# Stage S • Looking up the second article

[Results](#what-held-up-on-256-new-questions) · [Launch example](#the-launch-example) · [Scaling](#where-scaling-comes-from) · [Reproduction](#budget-and-reproduction)

## Protocol recorded before the first GPU pilot, 2026-12-30

Can the answer model use its own attention to fetch a missing Wikipedia page before it generates a single word? This is a change from stage R. It tests document retrieval over an indexed collection with real questions. There is no BM25 + BGE fusion here, no generated search query, no extra training, no direct enlargement of the context window.

* Use the entire [BEIR HotpotQA collection](https://huggingface.co/datasets/BeIR/hotpotqa), one entry per article lead. Count each article separately as title plus newline plus body with the Nemotron tokenizer without special tokens. Build once, independently of all questions. Keep the original row order for offsets. Queries come from [HotpotQA validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa), in file order. Ignore the supplied contexts. Use answers, types and supporting titles only to grade. Use strict title equality and [HotpotQA answer EM and F1](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py). This is a development evaluation on BEIR's archive.
* Fetch the top 32 BM25 abstracts (title term frequency weighted 4x). Locate mentions of other indexed titles in their text by a question-independent string match. Cache this superset on CPU. At most 128 mentions per source, 7 words each, first 4,096 characters. A fixed number of possible jumps per source makes it practical to prepare the candidates before renting the GPU. Forwarding the cache to the reader never gives it the full text of every candidate in the prompt.
* Rank mentions in the first read (at most 6,144 prompt tokens). Keep the first five abstracts, add three destinations, then answer from at most 2,048 prompt tokens. Compare BM25 top 8 and top 32, no documents, lexical title expansion (target text overlap), raw attention, and contrastive attention. All three expansion scores use the same prior on source rank and title length. The attention signal is the last prompt position's maximum probability across heads, summed over layers 8 through 23. Contrast divides it by the square root of that signal for a generic question about the same documents. Score a span by its peak. Also score retrieval with generic attention alone. The stock HF reader uses greedy decoding, capped at 24 new tokens.
* CPU run wiki_s1 prepares rows 0–415. Pilot rows 0–63 only. Primary outcome is the number of questions with **both supporting titles in the final prompt**. Secondary outcomes are answer exact match and F1. Advance the stronger attention variant on complete evidence (tie goes to cheaper raw) if it gains at least five pairs over top 8 and two over lexical and loses no more than two exact answers against top 8. Otherwise inspect the failures before spending more. Reserve rows 64–319 for a fresh paired check and 320–415 for a follow-up. Do not select a demo from the fresh check before scoring the full check. Record costs and all failures. Estimate under $5 for this round at list rates.
* Known related work includes [HyperAddress](https://arxiv.org/abs/2610.35412) and [IN-Retriever](https://arxiv.org/abs/2611.18617). Both explore using attention for retrieval. The question here is what one can do using surface matches with the same frozen reader, and how much of the gain a cheap lexical rule can explain.

### S1 decision and S2 protocol (before S2 GPU)

The first pilot stopped on a list/tuple padding bug before any answers. Fixed and tested. The CPU client lost its connection during export. The index finished and rows 0–353 were present on the volume. This covers both planned samples. On the completed pilot (s1p), raw and lexical both found 37 pairs and contrast found 36. BM25 top 8 found 20. Raw lost one answer to lexical. Stop S1 here. Only 1 win and 1 loss for raw against lexical on both-title retrieval. Comparison questions suffered when a second title was already in the search results.

S2 asks if a *single* jump to one page helps when only two paragraphs are allowed in the final read. Use disjoint explicit article names matched in the original question if there are two. Otherwise choose a source and a title mentioned in it. The cheap rule uses source rank, whether the source is named, title length, capitalization and word overlap. The attention version multiplies that same rule by the measured attention on the mention. No extra control read. The title matching rule has no access to the question type. No change to the reader prompt.

Re-use the 64 development questions. Proceed to 256 new questions (64–319) if guided2 gains at least 3 supporting pairs over text2 and has at least as many exact answers, else follow up on the cheaper rule if it beats bm2. Main fresh comparison is both titles for the chosen method vs its matched control, followed by exact answer. Score other controls descriptively. Save the actual edge, model output and title offsets for replay.

### Frozen comparison, before scoring rows 64–319

S2 pilot (s2p) passed. The guided2, text2 and bm2 arms found both titles on 26, 22 and 8 of 64 questions. Exact answer counts were 32, 27 and 24. Keep the implementation unchanged. Primary paired comparison is guided2 vs text2 on complete title pairs for rows 64–319, then answer EM. Report wins and losses and two-sided exact McNemar p-values. The easier comparison with BM25, the larger evidence budgets, answer F1 and question-type splits are descriptive. An arm called closed measures the reader with the question and no articles. One GPU, 540-second hard limit.

### Diagnostic controls planned during the fresh run

The interim scores are visible in the logs. Keep the original endpoints and samples fixed. Run two exploratory controls in one last short GPU job, with no new training or tuning.

* For all numeric pilot cases where the destination fell outside the top 32 and the reference digit string occurs exactly once there, run the first page alone, both pages and both with one digit changed. Hold the question and selected route fixed. Add 5 to the last digit modulo 10. Use the reference only to construct the edit. This is a selected demonstration of sensitivity to the supplied text, excluded from all accuracy tables.
* For rows 64–319 replace only the question at the end of the attention probe with “What is the main topic?” Keep BM25, the document order, named titles, lexical features and final prompt packing for the real question. Check whether attention still helps when it cannot see the question in this pass. Measure title retrieval only. The query still influences search and lexical ranking.

## What held up on 256 new questions

**Using the question to choose the second article improved evidence retrieval.** The two-article reader recovered both supporting titles on 118 questions with attention and 99 with word matching alone. It gained 30 pairs and lost 11. The difference was 7.42 percentage points (paired 95% bootstrap interval 2.73 to 12.11, two-sided exact McNemar p = 0.0043). All 19 net gains came on the 214 bridge questions. The 42 comparison questions were tied at 35.

The gain in exact answers was smaller. Attention won 19 and lost 11, a difference of 3.125 points (95% interval −1.17 to 7.42, p = 0.2005). With both titles present, the guided reader still missed 42 answers. It also answered 38 correctly without both titles. An exact answer alone tells us little about whether it used both articles.

| Method | Both titles / 256 | Exact / 256 | Answer F1 (%) | Mean probe tokens | Mean final prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Question only | 0 | 47 | 26.7 | 0 | 78 |
| BM25 top 2 | 42 | 92 | 45.6 | 0 | 249 |
| Word matching, 2 | 99 | 106 | 52.4 | 0 | 288 |
| Attention, 2 | 118 | 114 | 55.9 | 1,624 | 278 |
| BM25 top 8 | 96 | 101 | 50.6 | 0 | 709 |
| Word matching, 8 | 163 | 116 | 57.0 | 0 | 805 |
| BM25 top 32 | 134 | 104 | 50.6 | 0 | 2,537 |

All rows use the same 256 validation questions in file order. There are two distinct reference titles per question. The first 64 development questions are disjoint by ID and wording. Accuracy is normalized exact match on the whole decoded answer. The paired intervals use 100,000 bootstrap draws over question-level differences, seed 20261230. File order, correlated topics, possible pretraining exposure and the single checkpoint limit generalization. The intervals describe sampling variation within this slice.

The eight-article word rule is the baseline to beat. It kept the first five results and added three title matches. It had the highest observed answer count and needed no model pass to rank titles. The attention reader used 1,902 prompt tokens per question on average across its two passes. Its small final prompt conceals the cost of the first read. The probe runs only the first 24 transformer layers. The reader runs the full model. No end-to-end speedup follows from these token counts.

### What the model actually did

* The first search returned 32 articles for each question. On 93 questions the rule found two disjoint names in the question and skipped the attention pass. The other 163 used one partial forward pass on an average of 2,551 tokens. The longest probe was 4,822 tokens, the longest final prompt 563. Each pass ran once, with no internal layer loop or generated search query.
* Both scoring rules examined the same possible jumps, including lexical matches in the **text of potential destinations** on CPU. The model saw only the seed articles in the probe. Its score multiplied the lexical prior by the attention signal on each mention. The final two articles changed on 108 questions. The attention rule selected a page outside the initial 32 on 126 questions. It recovered both gold titles on 44 of these and got the answer right on 27. The lexical rule did so on 26 and 18, respectively.
* The exploratory generic probe recovered 72 pairs. The real question inside the probe won 49 pairs and lost 3 against that control. The generic probe did worse than the unweighted lexical rule. This comparison isolates the question in the probe while retaining the question in the original search and lexical scoring. It also changes the length of the prompt suffix. No answers were generated for the generic control.
* All three eligible development examples followed the digit change. With the first article alone, one already had the right answer. The selection rule uses the known answer and tests sensitivity to edited evidence. These three examples cannot establish a general rate of factual reliance.

### The launch example

[Pilot 51](atlas_demo.html) asks how many hypermarkets Euromarché's buyer ran at the end of 2016. The first result mentioned Carrefour. Its article and the number 1,462 were absent from the 32 search hits. Two candidate names tied at 6 on the lexical rule. The probe gave Carrefour a score of 1.061 and Saint-Michel-sur-Orge 0.013. The reader got 1,500 from Euromarché alone, 1,462 with both pages, then 1,467 after we changed one digit in a copy of the second page. The last value is fictional.

The silent [22-second replay](atlas_demo.html) uses actual archive offsets, scores and answers. The clock measures screen time. The question is shortened and the dot texture is decorative. The case comes from the pilot and was chosen for clarity. It used 2,212 probe tokens and 270 final prompt tokens.

**Suggested post**

> The first 32 results missed the page with the answer. Our 8B model used its own attention to pick a name in the first article and look it up. Then we changed one digit on the page it found.
>
> Watch what happens to the answer.
>
> We searched 5.23 million Wikipedia abstracts, about 371 million indexed tokens. On 256 fresh HotpotQA questions, attention found both supporting articles 118 times, up from 99 with the same two-article word rule. The answer accuracy gain is still uncertain.

## Where scaling comes from

The external archive contains 5,233,329 article leads. The tokenizer counted 371,331,537 tokens, encoding each title plus newline plus body as one sequence without special tokens. Positions are cumulative offsets for visualization. The archive stays on CPU. A GPU only handles the bounded prompts. We used an instrumented read of a frozen Nemotron 8B and stock Hugging Face generation. This experiment makes no change to the model's trained context limit or the asymptotic cost of its dense attention.

For D abstracts and N words plus document boundaries, constructing the posting lists and normalized title map takes expected O(N) time and space with ordinary hashing and bounded word lengths. The query uses at most 24 distinct terms. It scores their postings, scans a D-entry score array and partitions it, then sorts at most 32 winners. This is O(D + postings visited) per query, linear in archive size in the worst case for fixed query and abstract lengths. Mention matching caps source length, name length and outgoing candidates. The dense model term is bounded by fixed probe and reader budgets, independent of D. With growing prompt budgets that term could become quadratic again. The implementation packs document IDs into 24 bits and must be widened before reaching 16,777,216 rows.

| Abstracts | Indexed tokens | Median CPU search and title expansion (ms) |
| ---: | ---: | ---: |
| 16,384 | 1,608,304 | 7.83 |
| 65,536 | 5,513,462 | 8.42 |
| 262,144 | 22,133,249 | 14.49 |
| 1,048,576 | 84,267,954 | 39.85 |
| 2,097,152 | 158,078,106 | 65.43 |
| 5,233,329 | 371,331,537 | 130.27 |

One warmup per prefix followed by the same 16 development questions on a separate CPU worker. All 16 full rankings matched the original first-stage exports. Peak process RSS reached 5.96 GiB. The original pipelined build took 190 seconds. The separate, sequential prefix run took 367 seconds to build. The original export worker recorded a much slower median BM25 time of 631 ms on the 256 fresh questions. Treat 130 ms as a warm microbenchmark. It excludes index construction, disk I/O, candidate scoring by the reader and generation. The prefix test measures cost only. It does not demonstrate accuracy at every length.

### Decision

Stop the sweeps here. The two-article retrieval effect warrants the replay. For a paper, test a fixed total token or latency budget against the eight-article word rule, a trained retriever and strong multi-hop retrieval methods on a separate question set and a second corpus. Include all CPU candidate work and preprocessing. A useful next hypothesis is whether the model should spend a probe only when cheap title scores are ambiguous. Repeated loops, broad reasoning, native sparse prefill and leaderboard comparisons remain untested in this round.

## Budget and reproduction

All seven Modal apps stopped. The two CPU apps ran for 861 seconds in total. Five B200 apps, including the failed pilot, had combined lifetimes of 1,113 seconds. At [Modal list prices](https://modal.com/pricing) the estimate is $2.66 against the $5 working limit. This counts full app lifetimes including startup and idle time, one B200 at $0.002081/s per GPU app, plus 8 cores and 32 GiB per app. It excludes persistent storage, network charges and credits. It is an estimate of compute. Actual billing can differ.

The [results directory](results/atlas_20261230/) contains raw records as lossless JSON lines in file order, run metadata and source hashes, [the scaling measurements](results/atlas_20261230/scale_s1/scale.json), [the edits](results/atlas_20261230/s2edit/edits.json) and [the generic probe](results/atlas_20261230/s2edit/neutral.jsonl). All seven arms ran on the same GPU for the fresh sample with the same frozen [checkpoint](https://huggingface.co/nvidia/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct/tree/02ae0431f885eb8f4994112a7f132a38451abe52). The attention probe passed a short-prompt last-logit check against stock HF with zero mean absolute error. The 19.62 GB peak is for the entire multi-arm run. Compute clocks in individual records can include other arms or shared work.

Run these commands from the repository root to check the saved data without cloud jobs.

```sh
D=experiments/atlas/results/atlas_20261230
python3 -m experiments.atlas.atlas_report "$D" --round
python3 -m experiments.atlas.atlas_report "$D/s2fresh" --breakdown
python3 -m experiments.atlas.atlas_report "$D/s1p"
python3 -m experiments.atlas.atlas_report "$D/s2p"
python3 -m experiments.atlas.atlas_demo --check
python3 -m pytest -q tests/test_atlas.py
```

Open the [standalone replay](atlas_demo.html) offline. To record a fresh video, use `python3 -m experiments.atlas.atlas_demo --check --record new-replay.mp4` with Playwright, Chrome and ffmpeg available. The recorder refuses to overwrite an existing output.

The following commands reproduce the experiment on the UTMIST workspace, using unique output names and existing model weights. They incur compute costs. The CPU step builds an in-memory index and saves candidate sets for the requested questions on `bb-vol`. A new question needs the index rebuilt or a worker that retains it. The original export attempted 416 rows, of which only the first 320 are needed here. To repeat only the model runs, set `index=wiki_s1` and skip both CPU commands.

```sh
export MODAL_PROFILE=utmist-infrastructure MODAL_ENVIRONMENT=bigger-bird BB_MODEL=nemotron4m
export BB_MEMORY_MB=32768
unset BB_SPAWN
prefix=atlas_$(date +%Y%m%d_%H%M%S)
index=${prefix}_index
BB_GPU=none modal run --detach bigger_bird/runtime/app.py::run_cpu --module experiments.atlas.atlas_index \
  --args "--tag $index --count 320"
BB_GPU=none modal run --detach bigger_bird/runtime/app.py::run_cpu --module experiments.atlas.atlas_scale \
  --args "--tag ${prefix}_scale --index $index --count 16"
export BB_GPU=B200
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas \
  --args "--index $index --tag ${prefix}_s1p --start 0 --count 64 --hard-seconds 215"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas \
  --args "--index $index --tag ${prefix}_s2p --pair --start 0 --count 64 --arms bm2,text2,guided2 --hard-seconds 210"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas \
  --args "--index $index --tag ${prefix}_s2fresh --pair --start 64 --count 256 --hard-seconds 540"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_intervention \
  --args "--index $index --source ${prefix}_s2p --tag ${prefix}_s2edit --start 0 --count 64 --neutral-count 256 --hard-seconds 200"
```

Use `modal volume get bb-vol "/results/atlas/${prefix}_s2fresh/" ./` inside an empty results directory to fetch numbered records. The per-run report accepts numbered files or a single `rows.jsonl.gz` alongside `run.json`.

## Follow-up timing run (s2time1)

The initial seven-way batch shared work. For separate latency measurements, [atlas_latency.py](atlas_latency.py) runs six methods individually on the same 48 random questions from the fresh set (seed 42), with two warmup questions, randomized method order and GPU synchronization. One Nemotron 8B on a B200, greedy answers up to 24 new tokens. The clock starts after loading cached candidates and stops after decoding the answer. It includes candidate selection, tokenization and generation. The lexical eight-article path uses the existing shared routing helper, which also computes unused scores. This is a comparison of current implementations. Output lengths vary, and there is one observation per method per question.

| Method | Median ms | P90 ms | Mean ms |
|---|---:|---:|---:|
| Word matching, 2 | 72.4 | 148.5 | 85.3 |
| BM25 top 2 | 87.3 | 290.2 | 120.9 |
| Attention, 2 | 122.5 | 257.3 | 145.3 |
| BM25 top 8 | 141.4 | 308.8 | 182.4 |
| Word matching, 8 | 147.7 | 262.2 | 168.3 |
| BM25 top 32 | 194.8 | 310.4 | 231.5 |

All 288 selected article lists matched the earlier evaluation. Five decoded strings differed from the batched run, including one for attention. The probe ran on 29 questions. Its median paired preparation overhead vs word matching was 66 ms on those questions. The 19 questions that skipped the probe took a median of 58 ms total after candidate retrieval. Stage S finished ahead of BM25 top 32 in 39/48 cases and eight-article word matching in 28/48. The initial search and expansion on the original CPU worker took a median 640 ms for these questions, measured separately. There is no live end-to-end measurement. [Raw timings](results/atlas_20261230/s2time1/latency.json) · [Chart](../../docs/figures/atlas-speed.html). Additional compute estimated at $0.24 using the full 108-second app lifetime. App stopped.
