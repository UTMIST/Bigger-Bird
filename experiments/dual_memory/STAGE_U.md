# Stage U: can a sparse reader handle both lookup and counting at 4M?

[Paired scores and timing](../../docs/figures/stage-u.html) · [All benchmarks](../../docs/figures/bigger-bird-benchmarks.html) · [Reproduce](#reproduction-and-spend)

**Keep Stage R with a count tool. Drop the extra loop for this workload.**
On 104 fresh prompts the planned combination scored 92.07 against 83.73 for
Stage R. The simpler R + counts control scored 93.03. Its entire gain came
from the 16 frequency prompts. The experiment measures a tool-assisted system
with a frozen Nemotron 8B. It gives no evidence of improved general reasoning.

## Protocol fixed before scoring the new prompts (2026-12-30)

The 86.3 Stage R pilot used 37 prompts. It got all needle and variable-tracking
prompts right, but had just **one** common-word prompt and scored zero on it.
Stage J already showed counting can help on development prompts. Here the
question is whether the gain survives fresh examples, whether making the
reader sparse helps, and whether a further search is worth doing.

* Generate eight new prompts for each of the 13 RULER tasks. Use the same
  NVIDIA generator (`db43f92`), meta-llama3 template, tokenizer and 4,194,304
  token budget as Stage R. Use chunk 200 of 201 equal chunks (base seed 42,
  effective seed 242). The two QA tasks take source indices 1600–1607, past
  the Stage S/T HotpotQA slices. Check prompt hashes against the old export.
  Only the original seed-42 set is available for development.
* Pair every arm on every prompt. Use the same frozen Nemotron UltraLong 8B
  4M, BGE embedder, question framing, greedy reader and official task-specific
  generation limits. Report the mean of the 13 task means using the existing
  RULER reference-string metric. No picking an arm per task, no dropping
  failures, no comparing a partial run against a complete one.
* **R**: rerun Stage R feedback search, not its historical score. Combine
  sentence BM25, 64-token embeddings and a feedback search from five top
  sentences. The model narrows 16,384 retrieved tokens to 2,048 by interleaving
  ranks from the last query row and last 64 rows, layers 8–23. Collect both
  signals in one pass. Break tied feedback terms deterministically.
* **Full / shared**: move the 512-token block containing the best keyword hit
  (else embedding hit) to the front of the same 16K selection. Compare
  all-causal and shared-first masks in the same Triton kernel. The shared
  prefix and each block's own history are visible; the question and at least
  the last 64 positions can read all preceding tokens. Restore source order
  for the final answer. This adapts the Stage T mask to continuous text;
  no Wikipedia title graph or external corpus is used.
* **Loop**: when an answer token's top-two logit gap is below 2, search
  again with up to five new terms from the best-attended passages. Retain
  2K tokens and add up to 2K never read before, then narrow and answer.
  Stop on confidence, no new evidence, an unchanged answer, or two extra
  lookups. Keep the final answer, never the best-scoring one.
* **Global memory**: the 8B model chooses FIND or COUNT from the prompt
  frame without seeing the task ID, references, or scores. COUNT replaces the
  context with a table of up to 50 high-frequency words from the full text;
  the model still generates the answer. No generated code. FIND uses the
  ordinary reader. Include R + memory and shared + memory controls.
* **Primary comparison:** loop + global memory vs R. Report the increments
  separately, including results without the two frequency tasks. This is a
  tool-assisted system, not native 4M attention. SubQ's prompts and tool
  policy are not matched; its published percentage is not a head-to-head.
* Use synchronized component times including cold per-prompt indexing,
  excluding data preparation, file fetches, model loads and warmup. Shared
  stages are measured once and charged to each arm that uses them. Target
  less than $10 additional UTMIST Modal compute, including data generation.

### Smoke checks and freeze

On one old 128K example per task the first router saw just the question. It
mistook the common-word query for a lookup. Restore the original Stage J
router wording, which includes the last 1,500 characters of the instruction
and the question but no context body. In the repeat, both frequency prompts
and only those prompts triggered COUNT; both were answered correctly.
The shared mask missed one of four values on a multivalue prompt. Scores
were 84.62 for R, 92.31 for R + memory and 90.38 for the combination.
These are development checks, not 4M results. The two smoke records are
`smoke.json.gz` and `smoke_frame.json.gz`. Freeze the second version for all
104 validation prompts, including false routing decisions and loop failures.

## Results on the fresh 4M prompts

Each example contains 3,805,678 to 4,194,274 tokens. There are 434,820,920
tokens across the 104 prompts. The evaluation gives partial credit for
matched reference strings and accepts any matching reference for QA. Scores
are out of 100. Each task has eight prompts.

| Reader | All 13 tasks | Excluding frequency tasks | Mean seconds | Median seconds |
|---|---:|---:|---:|---:|
| Stage R feedback search | 83.73 | 92.90 | 9.38 | 9.00 |
| Full probe, anchor first | 82.53 | 91.48 | 9.52 | 9.26 |
| Shared blocks | 83.41 | 91.76 | 9.36 | 8.99 |
| Shared blocks + loop | 83.09 | 91.76 | 9.77 | 9.25 |
| **R + counts** | **93.03** | 92.90 | 7.80 | 8.09 |
| Shared blocks + counts | 92.07 | 91.76 | 7.79 | 8.06 |
| Shared blocks + loop + counts (primary) | 92.07 | 91.76 | 8.09 | 8.54 |

**Planned comparison.** The combination gained 8.33 points over R
(95% paired bootstrap interval +5.37 to +10.74). It improved 15 prompts,
lost ground on two and tied on 87. The two-sided sign test on the 17
non-ties gives p = 0.00235. Intervals use 50,000 paired resamples within
tasks, seed 20261231. Differences use unrounded scores. These intervals keep
the 13 tasks fixed. They cannot tell us how the method transfers to a new
task or a new way of phrasing a question.

**What changed.** R + counts gained 9.29 points over R (interval +7.05
to +10.90, 14 improvements, zero regressions). The difference between the
combination and R + counts was inconclusive at −0.96 points (−3.12 to
+0.48, one improvement and two regressions). Treat these secondary
comparisons as exploratory.

| Task group | Prompts | R | R + counts | Shared + loop + counts |
|---|---:|---:|---:|---:|
| Eight needle tasks | 64 | 98.05 | 98.05 | 96.48 |
| Variable tracking | 8 | 100 | 100 | 100 |
| Common words | 8 | 0 | 87.50 | 87.50 |
| Frequent codes | 8 | 66.67 | 100 | 100 |
| QA 1 | 8 | 75 | 75 | 75 |
| QA 2 | 8 | 62.50 | 62.50 | 62.50 |

* **Counting.** The model chose COUNT on all 16 frequency prompts and FIND
  on the other 88. Checking the stored tables afterward, the highest-ranked
  words matched the reference set on all 16. The reader earned full credit
  on 15. On the first common-word prompt it repeated a single unrelated
  word ten times. Regrading with whole-word matches left every frequency
  score unchanged.
* **Routing.** The 16 count prompts use just two distinct question strings.
  A post-hoc check for “most common” or “most frequent” in the question
  reproduced all 104 routing decisions. The model saw the instruction and
  question, with boundaries extracted by the RULER adapter. It saw neither
  labels nor task IDs. This run cannot establish an advantage for using an
  LLM to choose the tool.
* **Looping.** Of 88 FIND prompts, 17 needed no extra lookups, 60 had one
  and 11 had two. Eight responses changed. All 88 scores stayed the same.
  When forced to retrieve on the frequency prompts as well, looping lost
  partial credit on one frequent-code prompt.
* **Matched mask comparison.** The shared probe finished sooner on all 104
  prompts. Its median was 261 ms versus 406 ms for the same Triton kernel
  with full causal attention, a 35.7% reduction. The allowed causal pairs
  fell 88.5%, from 14.26 billion to 1.63 billion summed over prompts for a
  single head and layer. These are logical pairs. The ordinary Stage R
  probe used a different implementation and took 298 ms. With retrieval
  only, shared minus full was +0.88 points (−1.84 to +3.61).
* **Additional control reconstructed after scoring.** Apply each recorded
  router decision to the full probe, using the existing count response on
  COUNT and the full response plus routing time on FIND. This gives 91.83
  at 7.92 s mean. Shared + counts differs by +0.24 points (−2.40 to +2.88).
  This reuses measured responses and times without running another model.

### What makes it faster

On a B200, R + counts cut mean time on the 16 frequency prompts from
12.41 s to 1.35 s by skipping the retrieval index. On the 88 other prompts
the router added about 147 ms (8.82 s to 8.97 s). Building and querying
the retrieval index took 8.80 s on average over all 104 examples. Speeding
up that step has more potential than another pass through the reader.

The numbers charge each path for the components it uses. Both counterfactual
branches ran for evaluation. The totals exclude model loading, tokenization
of the original prompt, initial passage preparation, file transfer and warmup.
They describe component timings, not measured serving latency.

The counter scans the text once. The retrieval path embeds bounded passages
and ranks them before the model processes a 16K selection. The largest
final input for R + counts was 2,603 tokens including instructions. Only the
shared variants use the sparse transformer mask during passage selection.
The full document never enters a single transformer attention pass. This
one-length experiment cannot establish an empirical scaling curve or a
head-to-head win over SubQ.

**Next test.** Hold out new question templates, including questions that
mention frequency but ask for a specific passage. Compare the router with
the two-phrase rule and an always-retrieve baseline. Use fresh questions
requiring aggregation across documents before making a broader memory claim.

## Reproduction and spend

Run locally from the repository root. The two validation shards, the two
smoke checks and the earlier QA records are already on disk.

```sh
python3 -m experiments.dual_memory.stage_u_report --chart docs/figures/stage-u.html
python3 -m experiments.benchmark_visual
python3 -m pytest -q tests/test_dual_memory.py
```

The [validation records](results/stage_u_20261230/) include model revisions,
source hashes, outputs, per-step timing and decoder checks. Both shards used
Nemotron UltraLong 4M 8B at revision `02ae0431` and BGE base at `a5beb1e3`.
All 104 prompt hashes were distinct. No normalized QA question matched the
checked Stage R, S or T slices. The generation gate agreed with the reference
on 31 of 32 next-token choices. Both selection signals had cosine similarity
above 0.9998 against their references. Small numerical differences remain.

For a paid rerun, use fresh tags and the existing `bb-vol` with both the
128K preflight prompts and the completed 4M chunk. Commit `267b832`
matches the model and runner hashes saved for validation. The newer team
kernels changed some model source files. To reproduce the frozen run, use
that commit for generation and the current report for offline scoring.
The generator refuses to overwrite completed manifests. Only run the
commented preparation command on a volume without this chunk. For a
partial export, pass `--tasks` with only the missing task names.

```sh
export MODAL_PROFILE=utmist-infrastructure MODAL_ENVIRONMENT=bigger-bird
# modal run bigger_bird/eval/ruler_data.py --tokens 4194304 --samples 8 --chunk-idx 200
export BB_MODEL=nemotron4m BB_GPU=B200
modal run bigger_bird/runtime/app.py --module experiments.dual_memory.stage_u_run --args "--tag new_a --start 0 --count 4 --hard-seconds 1400"
modal run bigger_bird/runtime/app.py --module experiments.dual_memory.stage_u_run --args "--tag new_b --start 4 --count 4 --hard-seconds 1400"
```

Each tag writes `/vol/results/stage_u/<tag>/results.json.gz`. Keep the
original validation files intact. To check a rerun, put its two files in a
separate directory under `experiments/prefill/results` as `validation_a.json.gz` and
`validation_b.json.gz`, copy the frozen `smoke_frame.json.gz` there and
pass that directory to the report with `--root`.

Modal's hourly billing report for 01:00–03:00 UTC on December 31 lists
**$5.17** for all six apps ($1.0249 for data, $0.7347 for smoke tests,
$3.4110 for validation). All six stopped. This is the incremental cost for
Stage U before credits.
