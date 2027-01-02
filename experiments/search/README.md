# Search + Re-read, our main method (stages H to R, V and W)

**Question:** can the model find the right passages in a huge document, read only those, and answer better than when it reads everything?

**Answer:** yes on most of our tests. This is our best method so far (Stage R). It needs no training and no special tools.

## How it works

1. **Search twice.** Look for the question's words and meaning (keyword search plus embedding search). Then search again with the main words of the first hits.
2. **Read 16K tokens.** The model reads the best 16,384 tokens.
3. **Keep 2K.** The model's own attention picks the best 2,048 of those.
4. **Answer** from the 2K.

The model is a frozen Nemotron 8B. The whole document is indexed, but the model never reads all of it.

## Results

**Final benchmarks,** with each benchmark's own prompts and scorer:

| Test | Search + Re-read | Full attention |
|---|---:|---|
| BABILong 128K, 500 questions, percent right | **56.8** | 43.0, same model family, published |
| BABILong 1M, 500 questions, percent right | **57.6** | 22.8, same model family, published |
| LongMemEval, 100 questions, percent right | **64.0** | 48.0, same model |
| LongMemEval, all 500 questions, percent right | 56.8 | not run |
| RULER 128K to 2M, 104 prompts per length, score out of 100 | 85.4 to 86.6 | not run |
| RULER 4M, [104 prompts](../dual_memory/README.md), score out of 100 | 83.7 | not run |
| LongBench v2, all 503 questions, percent right | 29.4 | 30.0, Llama 3.1 8B, published |

Charts, other models and how the answers were marked are in the [team report](../../docs/RESEARCH_STATUS.md#final-benchmarks).

**Earlier tests, which chose the method.** They use our own BABILong prompts, so do not compare them with published scores:

| Right answers | Search + Re-read | Embedding search + check | Full attention |
|---|---:|---:|---:|
| BABILong 128K, 80 prompts | **40** | 28 | 28 |
| BABILong 1M, 80 prompts | **38** | 22 | not run |
| BABILong 4M, 40 prompts | 13 | 10 | not run |
| LongMemEval, 90 questions, graded by hand | 61 | **68** | 44 |
| RULER 4M, 37 prompts, score out of 100 | 86.3 | 85.5 | not run |

- The lead over full attention is clear on BABILong 128K (p = 0.02) and LongMemEval (p < 0.001).
- The second search is what helps at 1M: 38 right against 27 without it (p = 0.007).
- The lead at 4M on BABILong is not clear. On LongMemEval the simpler check did better.
- Against [GemFilter](https://arxiv.org/abs/2409.17422), a published method, on 40 prompts at 1M: 45% right against 17.5–25%, in 2.8 s against 117 s a prompt.

**Still missing:** our own baselines on the official BABILong prompts, and a second model.

## Which file is which stage

| Stage | File | What it tried | Outcome |
|---|---|---|---|
| H | `longmem_run.py` | Skim, check each piece, answer (chat histories) | Beat full attention, 64 and 68 against 44 of 90 |
| I | `ruler_loop.py` | The same loop on official RULER at 4M | 83.3 to 84.6 out of 100 |
| J | `ruler_next.py` | Two models and a word counter | Not a fair test: its prompt was changed after seeing errors |
| K | `attn_hop.py` | Let attention choose the next search | Found more facts, no steady gain in answers |
| L | `qsink.py` | Put the question at the start of the prompt | Helped at 4M, hurt at 128K. Dropped |
| M | `kindex.py` | Use the model's own keys as a search index | Only worked for exact lookups. Dropped |
| N | `zoom_r1.py` | Pick text by the last token's attention | 50% right against 32.5% for full attention at 128K. No better than search at 1M |
| O | `ezoom.py` | Embedding search cuts to 128K, attention picks 2K | Fast at 1M and 4M, then beaten by R at 1M |
| P | [`dilute_second.py`](../../bigger_bird/attention/dilute_second.py) | Stage F's test on a second model | Ready, never run |
| Q | `hopcut.py` | Smaller pieces and a second hop | Stopped early by its own rule |
| **R** | **`hybrid.py`**, `keyword.py`, `longmem_hybrid.py` | Search twice, then re-read | **Best so far** |
| R | `gemfilter.py` | Published baseline | Lower scores, 40 times slower at 1M |
| V | `reason_loop.py`, `reason_run.py`, `reason_report.py` | The model writes what is missing, then searches and re-reads again | +2.9 points on a 136-question pilot, then -0.9 and +1.5 on 469 new ones. Not used |
| **W** | `final_build.py`, `final_run.py`, `longmem_judge.py`, `final_report.py` | The final benchmarks, once, with the method of Stage R | Ahead of full attention on BABILong and LongMemEval. The score does not fall with length |
| X | `v3_middle.py` | Bigger Bird v3 between the two reads, 128K to 16K to 2K | 36 and 43 of 80 against 48, at twice the time. Closed |
| Y | `sparse_read.py`, `sparse_other.py` | Sparse attention in the first read: a passage sees itself and the four best search hits, 29% of the token pairs | BABILong 444 right against 424 of 760, LongBench v2 148 against 148, LongMemEval 268 against 284 of 500. Failed its rule there, so not used |

The full protocol and every result are in the [research log](../../docs/BUDGET_RD.md).

## Run it

On Modal, from the repository root, with `MODAL_PROFILE` and `MODAL_ENVIRONMENT` set:

```bash
bash experiments/search/launch_longmem.sh my_tag "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-tokens 1048576 --bl-start 48 --bl-count 8" experiments.search.hybrid
```

Tests, no GPU: `python -m pytest -q tests/test_hybrid.py tests/test_keyword.py`.

Stored scores: [`results/paired_scores_20261229.json.gz`](results/paired_scores_20261229.json.gz) has 564 scored rows. The raw chat histories and prompts are not in Git.

## Wider first read on BABILong 1M

The [40-question development pilot](../../docs/BUDGET_RD.md#stage-r-follow-up-2026-12-31--wider-retrieval-with-bigger-bird-v3)
compares the main method with Bigger Bird v3 after the same two searches. Every final read uses full attention at 2K.
The prompt indices are 48–55 for each of qa1–5. The separate 80-question result above uses indices 56–71.

Recompute the pilot from the [saved records](results/wide_bl1m_dev.json) without a GPU.
Add `--regrade` to check the model responses against the pinned bAbI targets from Hugging Face.

```bash
python -m experiments.search.wide_report
```

To rerun on the team's Modal volume, choose an unused tag. The runner stops after 900 seconds and saves partial results.
The report checks for missing rows before scoring.

```bash
export MODAL_ENVIRONMENT=bigger-bird BB_MODEL=nemotron4m BB_GPU=B200
TAG=wide_bl1m_repeat
modal run bigger_bird/runtime/app.py --module experiments.search.wide_read --args "--tag $TAG --hard-seconds 900"
modal volume get bb-vol /results/wide_read/$TAG/pilot.json .local/$TAG.json
python -m experiments.search.wide_report .local/$TAG.json
```

### Narrowing in two steps, with v3 in the middle

[Stage X](../../docs/BUDGET_RD.md#stage-x-v3-between-the-two-reads-narrowing-in-two-steps-declared-2027-01-01-before-any-of-it-ran) let v3 read 128K tokens
after the search and keep 16K, before the usual 2K re-read. With the passages that Search + Re-read had already found shown to v3, it got 43 of 80
against 48. Recompute it without a GPU:

```bash
python -m experiments.search.v3_middle --report experiments/search/results/v3_middle.jsonl
```

### Sparse attention in the first read

[Stage Y](../../docs/BUDGET_RD.md#stage-y-passage-sparse-attention-in-the-first-read-declared-2027-01-02-before-any-of-it-ran) changes only the attention of
the 16K read. Each 512-token passage attends to itself, the header and the passages of the best search hits, and the question attends to everything.

```bash
python -m experiments.search.sparse_read --report experiments/search/results/sparse_read.jsonl             # 240 questions, all versions
python -m experiments.search.sparse_read --fresh --report experiments/search/results/sparse_fresh.jsonl    # 760 new ones, the chosen version
python -m experiments.search.sparse_other                                                                  # LongMemEval and LongBench v2
```

## Searching again for what is missing

The [Stage V pilot](../../docs/BUDGET_RD.md#stage-v-the-model-asks-for-what-is-missing-2027-01-01) adds a loop to the main method:
the model reads its 2K, writes down what is missing, searches for that and re-reads. One round scored 57.2 against 54.2 on 136
questions, just under the 3-point cutoff set before the run. LongBench v2 had the largest rise, so the loops then ran on all of it.
On the 469 new questions one round scored 28.6 and two rounds 30.9, against 29.4 for the main method. The loop is not used.

Recompute every table from the saved scores without a GPU:

```bash
python -m experiments.search.reason_report experiments/search/results/reason_pilot.json.gz
python -m experiments.search.reason_report experiments/search/results/longbench_v2.json.gz
```

To rerun the pilot on the team's Modal volume, choose an unused tag. The prompts are already there. Each half takes about 9 minutes
and saves after every question, so the same command picks up where a stopped run ended. For LongBench v2, use `--set longbench
--no-notes` in four parts of about 10 minutes.

```bash
export MODAL_ENVIRONMENT=bigger-bird BB_MODEL=nemotron4m BB_GPU=B200
TAG=loop_repeat
for k in 0 1; do
  BB_SPAWN=1 modal run --detach bigger_bird/runtime/app.py --module experiments.search.reason_run \
    --args "--set pilot --part $k/2 --tag $TAG --hard-seconds 1000"
done
# when `modal app logs <app id>` ends with "complete 68" for both
mkdir -p .local/$TAG
for k in 0 1; do modal volume get bb-vol /results/reason_loop/$TAG/part_${k}of2.json .local/$TAG/part_${k}of2.json; done
python -m experiments.search.reason_report --merge .local/$TAG --set pilot --out .local/$TAG.json.gz
```

`lbv2_build.py` prepares the LongBench v2 prompts on a CPU machine, and `--check` loads every prompt of a set without a GPU.
Tests: `python -m pytest -q tests/test_reason_loop.py tests/test_reason_report.py tests/test_babi_key_facts.py`.

## The final benchmark runs

[Stage W](../../docs/BUDGET_RD.md#stage-w-the-final-benchmark-runs-of-the-main-method-declared-2027-01-01-before-any-of-it-ran) ran official BABILong at
128K and 1M, RULER from 128K to 2M, and LongMemEval. Recompute every table from the stored answers without a GPU:

```bash
python -m experiments.search.final_report
```

To rerun on the team's Modal volume, choose an unused tag. The prompts are already there. Each of the four parts takes about 20 minutes, and the same
command continues a part that stopped. `--merge` replaces the stored answers.

```bash
export MODAL_ENVIRONMENT=bigger-bird BB_MODEL=nemotron4m BB_GPU=B200 BB_MEMORY_MB=65536
TAG=final_repeat
for k in 0 1 2 3; do
  BB_SPAWN=1 modal run --detach bigger_bird/runtime/app.py --module experiments.search.final_run --args "--part $k/4 --tag $TAG"
done
# when all four part_<k>of4.json are in /results/final/$TAG
mkdir -p .local/$TAG
for k in 0 1 2 3; do for e in json jsonl; do modal volume get bb-vol /results/final/$TAG/part_${k}of4.$e .local/$TAG/; done; done
python -m experiments.search.final_report --merge .local/$TAG
```

- **New LongMemEval answers need new marks.** [`longmem_judge.py`](longmem_judge.py) lists the three commands. The judge is Llama 3.1 70B on one B200, or GPT-4o with an OpenAI key.
- **Prompts:** `final_build.py` builds BABILong and LongMemEval, [`ruler_data.py`](../../bigger_bird/eval/ruler_data.py) builds RULER. `final_run.py --check` loads every prompt without a GPU.
- **Published scores:** [`results/babilong_published.json`](results/babilong_published.json) holds the scores of the answers that the BABILong authors released, marked with their scorer, and four rows of their printed table.
- **Tests:** `python -m pytest -q tests/test_final_run.py tests/test_final_report.py tests/test_longmem_judge.py tests/test_babilong_official.py`.
