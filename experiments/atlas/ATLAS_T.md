# Stage T. Can sparse attention choose what to read next?

[Comparison figure](../../docs/figures/atlas-t.html) · [Shared-first results](#t2-result-one-shared-article-helps-retrieval) · [Live timings](#live-search-through-answer) · [Reproduce](#reproduction-and-cost)

**The index got faster. Sharing one article helped retrieval, but didn't
establish an answer-quality win.** With the same shared-first reader, changing
CPU search cut median question-to-answer time from 254 to 164 ms on 64 warm
queries. The full causal probe had the highest exact-answer count on both
512-question validation groups. Use that as the accuracy baseline going forward.

The model is frozen [Nemotron 8B](https://huggingface.co/nvidia/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct/tree/02ae0431f885eb8f4994112a7f132a38451abe52).
The 371,331,537 tokens are an **external index** over 5,233,329 Wikipedia
article leads, counted as in [Stage S](ATLAS.md). On T2 the longest
shared-first probe was 1,600 tokens; the longest final prompt was 1,116.
Only the selection pass uses sparse transformer attention. The final answer
comes from ordinary dense greedy generation, capped at 24 new tokens.

## Design recorded before the pilot · 30 December 2026

Stage S used a dense 32-article attention pass to follow a mention. That sometimes improved retrieval, yet the cheap eight-article word rule matched answer quality and used fewer total input tokens. Bigger Bird v3 would keep the entire probe in its 16K local window. This experiment changes the connectivity inside the transformer for the selection pass.

Give the frozen 8B model a short shared instruction and a set of candidate articles. Each article can attend to the instruction and its own causal prefix. The question at the end can attend across all articles. A tiled Triton kernel skips the missing edges. The ranking step can follow a name to a new article. A short, standard dense read generates the answer. There is no training. The external archive stays outside the model.

* First check grouped-query attention against an explicit mask. Compare sparse and dense question signals on identical prompts. Inspect development rows 0–127, all previously used. Use them to select a small reader budget and to decide if the idea merits a larger run. Compare with the old two-article rule and the eight-article word baseline. Stop a direction that loses both retrieval and speed.
* Reserve validation rows 384–895 for a fresh comparison with frozen scoring. Use the same entire BEIR archive. The CPU worker prepares candidate caches during development, independent of the selection rule. Exclude all earlier questions by ID. Exclude no errors or hard questions. Keep ranking independent of reference answers, supporting titles and question type. Use the same normalized exact answer and supporting-title metrics as Stage S.
* Measure time with explicit CUDA synchronization. Separate CPU retrieval, selection and final reading. Count valid causal query/key pairs separately from elapsed time. An attention edge count excludes projections, MLPs, answer generation and indexing. Target under $5 of additional Modal compute. Save unsuccessful experiments too.

## Development decision, before generating Stage T answers

The original probe (`tprobe1`) finished all 128 questions. Across three BF16 GQA
tests the worst absolute error vs masked FP32 SDPA was 0.0091. On one real prompt,
the sparse signal had cosine 0.99996 with a masked reference; dense vs the S2
implementation was 0.9999995. These are implementation checks, not quality scores.

Keeping S2's two-page rule, the sparse probe over 8 results recovered 61 pairs,
versus 58 with 32. Dense recovered 67 and 63 respectively. The word rule with
eight pages recovered 82. We also saw bridge questions with two literal names
that were not the two supporting titles. Merely changing the mask isn't enough.

Exploratory choices on these same 128 prompts included 8 vs 32 seeds, layer bands,
mixing anchors with links, when to skip the probe, and how to weight new words.
Use an eight-article probe. Only skip it when the **first two** results both match
disjoint question spans; then read just those two. Otherwise keep up to two named
articles from the first 32 and the first search hit, without duplicates. Rank
mentions in the eight seeds by S2's weight times (1 + the number of distinct
question terms found in the destination body but not the source body), times the
peak attention on the mention. Append unseen endpoints in score order, then
fill unused slots from search. Read whole articles up to 2,048 prompt tokens.
No second search is generated. This is one adaptive expansion, not a recursive loop.

Run the answer pilot on 0–127 with reader caps of four and six. Prefer four
if it is within three complete pairs and two exact answers of six; otherwise use six.
Compare against the unchanged S2 selection rule, the eight-page word rule,
the same new rule without attention and an all-causal version of the same
Triton kernel. Check the eight-page word plan against the original on every row.
Also time PyTorch dense SDPA at six. The 32-article probe is dropped here.
Pilot results are for selection only. The 512 fresh rows remain unscored.

## Frozen comparison, before scoring rows 384–895

The [128-question answer pilot](results/atlas_20261230/tdev1.json.gz) chose six.
Sparse four recovered 80 title pairs and 68 exact answers, versus 88 and 71 for
six. Sparse six beat both earlier methods on title pairs and median time from
cached candidates (77 ms versus 83 ms for word eight and 130 ms for S2).
It tied word eight on exact answers. **The mask itself did not give a clear
speedup.** Full causal attention in the same kernel recovered 90 pairs and 72
answers, with a median probe of 12.34 ms vs 12.41 ms sparse. Comparing only
with the PyTorch implementation (38.35 ms) would conflate backend and mask.
Keep the full-kernel control, and stop the four-page and 32-seed variants.

* Freeze `sparse6`. Primary contrast: both supporting titles vs `text6`,
  which has identical candidates, anchors, residual-word bonus, gate and
  reader budget but no model signal. Secondary: whole-answer exact match.
  Report paired wins/losses, two-sided exact McNemar p and the paired bootstrap
  interval (100,000 draws, seed 20261230). Other comparisons are descriptive.
* Include `full6` (same kernel without the mask), `guided2` (Stage S) and
  `lexical8` (strong previous baseline). In `neutral6`, change only the probe
  suffix to “What is the main topic?” and measure retrieval, not generation.
  Record probe, selection including prompt packing, and whole post-search
  time on every row. Two seen warmups, one question and method at a time,
  shuffled order per question (seed 20261230). CPU retrieval was done on a
  different worker. Do not sum component medians or call that live latency.
* Separately time the full path on a warm in-process index, from question
  through search, title expansion, sparse selection and decoded answer. Use
  64 of those same 512 indices sampled without replacement by Python's
  `random.Random(42)`; no selection for answer, retrieved pages or timing.
  Verify first-stage and reader IDs against the scored rows. Exclude model
  load/index build, report them separately, and retain slow queries.

## T1 result: isolation cost evidence

On [512 fresh questions](results/atlas_20261230/tfresh1.json.gz), the isolated
probe **did not beat the same scoring rule without attention**. It won 14
title pairs and lost 20 (−1.17 pp, 95% interval −3.32 to 0.98, p = 0.392).
It won 17 exact answers and lost 21 (−0.78 pp, −3.12 to 1.56, p = 0.627).
There were 412 bridge and 100 comparison questions, each with two reference
titles. No ID or exact normalized question text overlapped the earlier Stage S runs.

| Selection → final reader | Both titles | Exact | F1 % | Mean probe + final tokens | Median / p90 ms after search |
|---|---:|---:|---:|---:|---:|
| Stage S attention → 2 | 217 | 205 | 53.4 | 1,447 + 274 | 146.0 / 255.5 |
| Stage S words → 8 | 324 | 231 | 59.1 | 0 + 803 | 96.3 / 233.9 |
| Residual words → 6 | 329 | 234 | 60.1 | 0 + 641 | 79.7 / 163.7 |
| Isolated articles → 6 | 323 | 230 | 59.8 | 616 + 609 | 84.8 / 163.0 |
| Full causal probe → 6 | 345 | 241 | 62.2 | 616 + 611 | 85.9 / 162.8 |
| Isolated, generic probe question → 6 | 271 | — | — | 603 + 621¹ | — |

¹ Packed for title scoring only. No answer generated. All six-page methods
skipped the probe on 58 questions and read only two articles there. Token means
include skips. Each probe runs 24 layers; each answer uses the stock dense reader.

Removing 67.9% of valid causal edges (37,375,959 vs 116,514,148 per layer
summed across active prompts) did not materially speed up the probe: 13.27 vs
13.23 ms median. The full probe won 23 pairs against isolation and lost one.
It also won 21 and lost five vs residual words, but the corresponding exact
answer difference was just +7 (21 wins, 14 losses, p = 0.31). On the 242
questions for which the original 32 search hits lacked a supporting page,
full attention recovered both titles on 119 and got 59 of those answers right.
These are secondary comparisons. Dense beats isolation here; the result
against Stage S alone cannot be credited to sparse attention.

## Follow-up fixed after T1, before scoring rows 896–1407

Stop pursuing fully isolated articles as the default. On 336 of the 454 T1
queries that ran a probe, the first search hit was a reference title. Test one
change: **make that first article part of the shared prefix**. Later articles
see it and their own history, but not one another. The question still sees all
eight. Keep every other selection, budget and reader choice frozen. On the
next 512 file-order questions, compare `anchor6` vs `sparse6` on complete
title pairs, then exact answers. Include `full6`, `text6`, `guided2` and
`lexical8` for context. No further tuning on these questions.

For the previously specified live T1 timing sample, also test a warm index
that precomputes BM25 contributions for terms in at least 128 documents and
partitions only the rows touched by the query. Repeat the entire lookup for
each reader. Run `sparse6` on both original and optimized search; compare
all five readers with optimized search. Audit the optimized top 32 against
the original CPU export on all 512 T1 questions **after** timing. This is an
index optimization, independent of the attention mask.

## T2 result: one shared article helps retrieval

On the [next 512 questions](results/atlas_20261230/tanchor1.json.gz), sharing
the first article recovered 331 supporting pairs vs 318 under isolation. There
were **17 wins and 4 losses** (+2.54 pp, paired 95% interval 0.78 to 4.30,
p = 0.0072). Exact answers improved by only four (12 wins, 8 losses,
+0.78 pp, −0.98 to 2.54, p = 0.503). The two sets of 512 do not overlap.

| Selection → final reader | Both titles | Exact | F1 % | Mean probe + final tokens | Median / p90 ms after search |
|---|---:|---:|---:|---:|---:|
| Stage S attention → 2 | 219 | 231 | 57.9 | 1,383 + 278 | 110.9 / 186.0 |
| Stage S words → 8 | 324 | 218 | 57.5 | 0 + 810 | 72.3 / 168.7 |
| Residual words → 6 | 316 | 228 | 59.4 | 0 + 620 | 56.4 / 124.7 |
| Isolated articles → 6 | 318 | 224 | 58.6 | 610 + 607 | 66.8 / 124.2 |
| **Shared first article → 6** | **331** | **228** | **59.5** | **610 + 609** | **65.6 / 118.1** |
| Full causal probe → 6 | 337 | 238 | 61.8 | 610 + 608 | 66.8 / 123.9 |

Of the 512 questions, 405 were bridge and 107 comparison questions. The
six-page methods took the direct two-page path on 71. Across the other 441,
the shared-first mask allowed 59,684,898 causal token pairs per layer vs
117,265,227 full (50.9%) and 37,632,787 isolated (32.1%). The shared probe
matched the explicit mask on a seen question with cosine 0.99995. Median
probe times were 12.47, 12.43 and 12.42 ms respectively. Fewer valid pairs
do not imply fewer milliseconds; projections and MLPs still process every
token, and the kernel rounds blocks to tiles.

The full probe got the most answers right in both validation groups. On T2,
shared-first lost ten exact answers to full (4 wins, 14 losses) and tied
the unweighted six-page rule. These are descriptive comparisons, not a
non-inferiority test. The gain over isolation is in **retrieval**, not
established answer quality.

### T2 timing protocol, fixed after measuring quality

Repeat the T1 timing protocol for the shared-first reader on the T2 questions,
including all matched baselines. Use the same sampling seed and two warmups.
Change no weights, index ranking, prompts, routing or decoding. Measure
the new configuration directly; the 149 ms T1 measurement was for isolation.

## Live search through answer

One process on a B200 worker, with the index resident on CPU. We timed each
question from just before BM25 through mention expansion, selection, prompt
packing, generation and text decoding. No candidate or answer cache. Each
method searched again, in shuffled order. Times exclude loading, building
the index, warmup, file I/O for results and any client/server round trip.
There was no concurrent query load. These are **64 timed queries per group**,
sampled from the scored questions, not extra accuracy samples or a service SLA.

| Group and method | Median ms | P90 ms | Slowest ms | Under 1 s | Exact / 64 |
|---|---:|---:|---:|---:|---:|
| T1 isolated, original search | 287.0 | 421.7 | 1,557.1 | 63 | 31 |
| T1 isolated, new search | 149.3 | 326.2 | 589.3 | 64 | 31 |
| T2 shared first, original search | 253.6 | 340.4 | 427.8 | 64 | 29 |
| **T2 shared first, new search** | **163.8** | **302.2** | **492.1** | **64** | **29** |
| T2 isolated, new search | 162.5 | 317.2 | 1,007.5 | 63 | 29 |
| T2 full, new search | 166.7 | 270.1 | 1,059.8 | 63 | 29 |
| T2 residual words, new search | 175.6 | 348.6 | 714.3 | 64 | 28 |
| T2 Stage S words → 8, new search | 222.5 | 423.6 | 903.2 | 64 | 26 |
| T2 Stage S attention → 2, new search | 319.9 | 461.5 | 822.0 | 64 | 28 |

On T2, the shared-first reader finished faster with the new index on 48 of 64
queries, saving a paired median of 90 ms (bootstrap 95% interval 59–110 ms).
Median **BM25 alone** fell from 118.7 to 16.2 ms. On T1, the same switch
with the isolated reader saved a paired median of 128 ms (101–157 ms).
The intervals resample the 64 per-question differences 50,000 times, seed
20261230. They reflect variation across questions, not across GPU rentals.
The similar T2 times for all three masks do not support a kernel speedup.
Don't add medians or compare clocks from different workers as if paired.

[ImpactArchive](atlas_t_search.py) stores the document IDs and BM25 weights
of 46,507 terms with at least 128 postings. It computes rarer contributions
on demand, accumulates the same floating-point increments in query order,
and partitions only touched documents. Ties go to the lower archive row.
The extra arrays take 958 MB (0.89 GiB) plus Python overhead. Each serial
worker needs its own scratchpad. Space remains linear in the corpus; search
is proportional to postings visited plus touched documents for a bounded
query, still linear in the worst case. No postings are dropped.

The optimized and original top-32 **ordered** lists matched on all 1,024
questions. All 384 T1 and 448 T2 timed runs matched their respective saved
reader IDs and answer strings. On T2 the worker spent 20.0 s setting up the
model, 150.4 s rebuilding the archive from pinned text and saved offsets, and
2.0 s preparing posting weights. The corresponding T1 times were 18.7,
160.7 and 2.2 s. This is a warm-worker result, not a cold start.

### A recorded example, not a new benchmark

T2 row 1062 asked when the director of a short slasher film released on
Halloween 2011 was born. The first hit was *Maniac (2011 film)*. None of the
32 search hits was Shia LaBeouf's article. His name in the first hit ranked
above the other mentions after attention weighting. The reader followed
that link and answered **June 11, 1986** in 233 ms, including search. The
matched six-page word rule omitted his article and answered June 2, 1970.
Full attention, isolated attention and the older eight-page rule also got
it right. This example was selected after scoring and illustrates the
lookup, not an advantage unique to the new mask.

Across T2, 250 questions lacked at least one supporting title in the first
32 hits. Sharing the first article recovered both on 117 of them and answered
50 of those correctly. The corresponding figures for the matched word rule
were 113 and 50. Retrieving a title does not prove use of its contents.

**Suggested announcement**

> Our frozen 8B model searched 5.23 million Wikipedia abstracts and finished
> its answer in a median 164 ms on one B200, including CPU retrieval. We
> timed 64 questions with a warm index. The archive held 371M tokens; the
> model read a small selection. On 512 HotpotQA questions it recovered both
> supporting articles 331 times and answered 228 exactly. Faster search made
> the biggest difference to latency.

## Reproduction and cost

[Saved records](results/atlas_20261230/): `tprobe1.json` (initial kernel checks),
`wiki_t1.json` and `wiki_t2.json` (export manifests), `tdev1.json.gz`,
`tfresh1.json.gz`, `tanchor1.json.gz`, `tlive1.json.gz`, `tlive2.json.gz`.
The bundles include question IDs, model and source metadata, per-arm records,
and timing order. Validation scripts check the pinned questions before routing.
The offline report rejects missing rows, overlapping IDs, inconsistent masks,
changed scores or ranking mismatches. The T2 runner adds the shared-prefix
option; the T1/T2 reports keep the two question groups separate.

From the repository root, without CUDA or cloud access:

```sh
D=experiments/atlas/results/atlas_20261230
python3 -m experiments.atlas.atlas_t_report "$D/tdev1.json.gz" "$D/tfresh1.json.gz" "$D/tanchor1.json.gz" \
  --live "$D/tlive1.json.gz" --anchor-live "$D/tlive2.json.gz"
python3 -m experiments.atlas.atlas_t_figure
python3 -m pytest -q tests/test_atlas.py tests/test_atlas_t.py tests/test_keyword.py tests/test_hybrid.py
```

Paid runs on UTMIST require `bb-vol`, the pinned checkpoint, and the
[Stage S](ATLAS.md) `wiki_s1` development export. To ask a new question in
a new process, use a unique tag. The single-question call includes cold
initialization and its first kernel compilation; it isn't a warm latency test.

```sh
export MODAL_PROFILE=utmist-infrastructure MODAL_ENVIRONMENT=bigger-bird
export BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=32768
unset BB_SPAWN
prefix=atlas_t_$(date +%Y%m%d_%H%M%S)
modal run bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_live \
  --args "--tag ${prefix}_ask --split anchor --question 'Who founded the company that sponsors the CFL game of the week?'"
```

For a full rerun use the environment above and a new prefix. The CPU
commands below recreate the canonical candidate exports; the live jobs use
only their manifests and question-independent offsets to rebuild the index.

```sh
BB_GPU=none modal run --detach bigger_bird/runtime/app.py::run_cpu --module experiments.atlas.atlas_t_index \
  --args "--tag ${prefix}_i1 --start 384 --count 512"
BB_GPU=none modal run --detach bigger_bird/runtime/app.py::run_cpu --module experiments.atlas.atlas_t_index \
  --args "--tag ${prefix}_i2 --start 896 --count 512"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_probe --args "--tag ${prefix}_probe"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_run \
  --args "--tag ${prefix}_dev --split dev --hard-seconds 380"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_run \
  --args "--tag ${prefix}_t1 --index ${prefix}_i1 --split fresh --budget 6 --hard-seconds 980"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_run \
  --args "--tag ${prefix}_t2 --index ${prefix}_i2 --split anchor --budget 6 --hard-seconds 740"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_live \
  --args "--tag ${prefix}_live1 --index ${prefix}_i1 --split fresh --hard-seconds 640"
modal run --detach bigger_bird/runtime/app.py --module experiments.atlas.atlas_t_live \
  --args "--tag ${prefix}_live2 --index ${prefix}_i2 --split anchor --hard-seconds 590"
```

Retrieve `bb-vol:/results/atlas/<tag>/results.json.gz` for each answer
and timing job. The larger development signal dump stays on the volume at
`/results/atlas/tprobe1/dev.jsonl.gz`; pass a downloaded copy to
`python3 -m experiments.atlas.atlas_t_report --probe <path>` for the initial S2 replay.

All eight Stage T apps stopped. Full lifetimes were 631 + 351 CPU-only
seconds and 109 + 165 + 391 + 347 + 327 + 332 B200 seconds. At
[list rates](https://modal.com/pricing) this gives **$3.94** against the $5
target (8 cores, 32 GiB, one B200 on GPU jobs). This estimate includes
startup and idle app time, not network, persistent storage or credits.
