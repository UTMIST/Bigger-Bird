# Team report: where Bigger Bird stands

January 2, 2027. Everything above [Details](#details) is enough to catch up.

## The goal

**We want to remove the quadratic cost of self-attention.** Full attention compares every token with every earlier token. For a prompt of *n* tokens that is about n²/2 comparisons in every head of every layer, so twice the text takes four times the work. We want the cost to grow linearly, O(n), without losing accuracy. Then an 8-billion-parameter model can answer from millions of tokens on one GPU.

![Time per prompt from 128K to 4M tokens. Full attention reaches 3,630 seconds, Bigger Bird v3 123 seconds, Search + Re-read 9.5 seconds.](figures/report/scaling.png)

Growth factors are measured from 1M to 4M tokens. Full attention and Bigger Bird v3 are timed on the same prompts, reading only. Search + Re-read is timed from indexing to the finished answer, on other prompts of about the same lengths.

## What we are pursuing

**Search + Re-read is our main method for answering long-document questions.** Bigger Bird v3 remains our approach to making self-attention itself scale linearly.

| Label | Name | What it does | How it avoids the quadratic cost |
|---|---|---|---|
| **MAIN METHOD** | **Search + Re-read**<br>Stage R, `prf16k_u2k` | Searches the document, then uses full attention to select evidence and answer | The two reads have fixed evidence budgets of 16,384 and 2,048 tokens. Only retrieval has to process the whole document |
| **SPARSE ATTENTION** | **Bigger Bird v3**<br>Stages A–C, `fixed`, `vs`, `bb_v3` | Changes which tokens can attend to each other inside the model | Most queries attend to at most 16,960 positions. Only the last 256 queries can attend to the full prefix at long lengths |
| **MAIN FINDING** | **Attention dilution**<br>Stage F | Irrelevant text can absorb attention while the model reads the document | A possible reason shorter reads help accuracy as well as speed |

Both methods use the frozen Nemotron 8B UltraLong model, with no training. The plan is one paper with the main method and the main finding, and we are doing the method first to save compute.

In every chart, blue is what we pursue or use by default, orange uses Bigger Bird v3, and gray is everything else.

### Why we lead with Search + Re-read

**The biggest time saving comes from limiting how much text the 8B model reads.** With v3, all 4M tokens still pass through every layer before the model chooses what to re-read. With search, BM25 and an embedding model find the first 16K. The trade-off is that the 8B model cannot recover a passage the search missed.

On the [same 24 RULER prompts at 4M](#accuracy-against-time), Search + Re-read averaged **10.0 seconds per answer** including indexing, versus **128.8 seconds** for v3 + Re-read on a B200. The scores were 90.3 and 85.6 out of 100. That sample is too small to establish an accuracy advantage. On LongMemEval, Search + Re-read answered 64 of 100 questions correctly versus 55 for v3 + Re-read (paired p = 0.02), marked by a [judge that could not see the method](#how-the-answers-were-marked).

**Why not combine them?** V3’s 16K window already covers the entire 2K answer prompt. We therefore tested v3 on a wider first read in a [40-question BABILong pilot](#does-a-wider-first-read-help). With 64K tokens after search, v3 took 3.96 seconds per question and got 18 right. Our 16K method took 2.59 seconds and got 21 right. Full attention at 64K got 19 right. Both wider reads found more story text initially but kept less of it in the final 2K. Narrowing in two steps (128K, 16K, 2K) and showing v3 what Search + Re-read had already found [did not help either](#does-a-wider-first-read-help): 43 of 80 right against 48. A different kind of sparse attention, one passage at a time, [holds up on two benchmarks but not on chat history](#can-the-first-read-use-sparse-attention), so the main method keeps full attention in both reads.

**Where v3 still matters.** V3 directly addresses our original goal of linear-cost self-attention over the entire prompt. It can select evidence without an external search index. On [BABILong at 128K](#does-linear-cost-keep-the-accuracy), v3 alone fell behind full attention, but adding a re-read brought it ahead. We still need to [decide its role in the paper](#what-comes-next).

### Main method: Search + Re-read

The 8B model never reads the whole text. It reads two short selections. [Every step](#3-search--re-read-every-step)

![Four steps. Index all 4M tokens, search twice and pick 16,384, read them and keep 2,048, read those and answer.](figures/report/search_reread.png)

### Sparse attention: Bigger Bird v3

The 8B model reads the whole text in one pass, with the pattern on the right in every layer. [Details](#1-bigger-bird-v3-reading-with-sparse-attention)

![Which earlier tokens each token attends to, for full attention and for Bigger Bird v3](figures/report/attention_pattern.png)

## Where we are

1. **Our main method does not lose accuracy from 128K to 1M tokens.** On the official BABILong test, Search + Re-read gets 56.8% right at 128K and 57.6% at 1M. The same model family with full attention gets 43.0% and 22.8%. [All final benchmarks](#final-benchmarks)
2. **Reading cost is linear up to 4M tokens.** On one B200, Bigger Bird v3 reads 4M tokens in 123 s. Full attention takes 3,630 s, 29.6 times as long.
3. **On its own, sparse attention keeps the accuracy on some tests but not all.** At about 128K tokens, Bigger Bird v3 is level with full attention on a single planted fact, on chat history and on real questions. On BABILong, where the facts are scattered through books, it gets 41 of 160 prompts right and full attention 58 (p = 0.002).
4. **Re-reading a short selection more than makes up for it.** Bigger Bird v3 reads everything, its attention picks 2,048 tokens, and the model answers from those. That gets 77 of the same 160 right, more than one pass of full attention (p = 0.009).
5. **Full attention itself loses accuracy at 4M tokens.** With four planted facts it answers 8 of 8 prompts at 1M tokens and 3 of 16 at 4M. Our [attention dilution experiment](#2-attention-dilution-why-full-attention-fails) suggests one reason reducing irrelevant text could help. We have tested that mechanism on one model and eight prompts.
6. **Generation is 2.2 to 2.5 times faster with speculative decoding.** A small trained model, the *drafter*, proposes the next several tokens. The 8B model verifies them all in one forward pass and keeps only the tokens it would have generated itself. The output is therefore identical, token for token, to the same decoder with the drafter switched off.
7. **No model has been trained with a sparse attention mask yet.** Exp 36 is the plan for that.

**Not ready to publish.** We still need a second model, a check of prior work, and our own baselines on the official BABILong prompts.

## How the methods compare

What the tests ask:

- **Needles:** find a fact planted in unrelated text.
- **BABILong:** answer from facts scattered through books, one to three per question.
- **LongMemEval:** answer questions about a long chat history.
- **RULER:** 13 synthetic tasks, mostly lookups.
- **Real questions:** questions about code and long documents (Exp 20 pilot).
- **LongBench v2:** 503 multiple-choice questions about long real documents, code and tables.

*p* is the chance of a gap at least this large if the two methods were equally good (exact sign test on the prompts where they differ). We call a gap clear when *p* is below 0.05.

### Final benchmarks

The main method on four public benchmarks, each with its own prompts and scorer. The settings were fixed before the runs. They are the same for all four, except that LongMemEval is searched by chat message.

| Percent right | Length in tokens | Questions | Search + Re-read | Full attention |
|---|---|---:|---:|---|
| **BABILong** | 128K | 500 | **56.8** | 43.0, same model family, published |
| | 1M | 500 | **57.6** | 22.8, same model family, published |
| **LongMemEval** | 115K | 100 | **64.0** | 48.0, same model, our run |
| | 115K | all 500 | 56.8 | not run |
| **RULER,** out of 100 | 128K to 2M | 520 | 85.4 to 86.6 | about 62 at 1M, same model, [our estimate](#how-the-answers-were-marked) |
| | 4M | 104 | 83.7 | not run |
| **LongBench v2** | up to 3.3M | 503 | 29.4 | 30.0, Llama 3.1 8B, published |

![Score against length. BABILong: Search + Re-read 56.8 at 128K and 57.6 at 1M, full attention 43.0, 30.0 and 22.8 at 128K, 512K and 1M. RULER: 86.5 at 128K to 83.7 at 4M. Seconds per question on RULER: 1.0 at 128K to 9.4 at 4M.](figures/report/length.png)

- **The score stays level as the text grows.** On BABILong the gap to full attention widens from 14 points at 128K to 35 at 1M (p < 0.001 at both).
- **Time grows linearly and memory does not grow.** Nearly all the added time is the search index, 2.2 s per million tokens. Peak GPU memory is 17.5 to 17.7 GB from 115K to 2M tokens.

![BABILong scores. At 128K tokens: Search + Re-read 56.8, the authors' search baseline 45, five 7B to 9B models with full attention 20.4 to 45.0, Gemini 1.5 Pro 59.1, Qwen 2.5 72B 57.8. At 1M: Search + Re-read 57.6, the search baseline 39, UltraLong 8B 22.8, Gemini 1.5 Pro 42.5, Gemini 2.0 Flash 18.0. Trained on these tasks: ARMT 97 and 93, RMT 59 and 43.](figures/report/babilong_official.png)

- **At 128K it is ahead of every full-attention model of our size** (p < 0.001 for each), and level with Gemini 1.5 Pro and Qwen 2.5 72B.
- **At 1M it is ahead of Gemini 1.5 Pro,** 57.6 against 42.5 (p < 0.001).
- **It is ahead of the benchmark authors' own search baseline,** 45 at 128K and 39 at 1M. In the chart that is *RAG*, retrieval-augmented generation. It uses another 8B model, so part of the gap may come from the model.
- **Small models trained on these five tasks can score far higher.** ARMT, a 137M model with a recurrent memory, gets 97 and 93. Ours was never trained on them.

Where it still fails:

- **Reading.** On BABILong at 128K, 148 of the 216 wrong answers had every needed sentence in front of the model.
- **Questions about the whole text.** RULER asks for the ten most common words. The method reads 2,048 tokens, so it scores almost zero.
- **Questions without an answer.** When a LongMemEval chat history does not hold the answer, the model answers anyway 28 times out of 30.
- **Dates, and facts spread over several chats.** About 40% right on LongMemEval. The cut to 2,048 tokens also loses evidence there, from 97% to 83%.

#### How the answers were marked

- **BABILong:** the authors' scorer, on the same 500 questions per length as the [published answers](https://huggingface.co/datasets/RMT-team/babilong_evals). Scores in whole percents come from the [authors' table](https://github.com/booydar/babilong/blob/main/images/babilong_evals_all.png). Questions that Gemini 1.5 Pro's service refused are left out, as the authors do. "Same model family" is the 1M version of Nemotron UltraLong 8B. We use the 4M version, so this compares model and method together. On the stories the method had never seen, the gaps are 10.6 and 35.0 points.
- **LongMemEval:** Llama 3.1 70B with the authors' prompts. It could not see which method wrote an answer. It agrees with our own grades by hand on 96.9% of 1,088 earlier answers. The authors' first choice, GPT-4o, needs an OpenAI key that we do not have, and OpenAI retires that version on January 14, 2027.
- **RULER:** eight questions per task and length. The 95% interval is about 4 points either way. Full attention at 1M is worked out from the averages in the [model's paper](https://arxiv.org/abs/2504.06214), not measured.

Every table: `python -m experiments.search.final_report` · [Stage W log](BUDGET_RD.md#w1-result-four-b200s-volresultsfinalfinal-2028-answers-none-missing-none-failed)

### Does linear cost keep the accuracy?

![Percent right for full attention, Bigger Bird v3 alone and Bigger Bird v3 + Re-read on six tests](figures/report/sparse_vs_full.png)

- **Alone, on most tests.** At about 128K, Bigger Bird v3 is level with full attention on one needle, real questions and LongMemEval. On BABILong it is worse (p = 0.002).
- **With a re-read, on every test so far.** It beats one pass of full attention on all three tests that ran both: LongMemEval (p = 0.04), BABILong (p = 0.009) and four needles at 4M (p < 0.001).
- **The gain comes from the re-read, not from sparse attention.** Full attention followed by the same re-read gets 54 against 53 of 90 on LongMemEval, and 43 against 37 of 82 on BABILong (p = 0.11). What Bigger Bird v3 adds is a first pass with linear cost.

One needle and real questions used R1-Distill-Llama 8B. The other tests used Nemotron 8B.

### Search + Re-read against other methods

![Scores of five methods on BABILong at 128K, 1M and 4M tokens, LongMemEval, and RULER at 4M tokens](figures/report/accuracy.png)

- **BABILong:** of these five, Search + Re-read scores highest at every length. Its lead over embedding search + check is clear at 128K and 1M. At 4M it is 13 against 10 of 40, which could be chance.
- **LongMemEval:** simpler search does at least as well. Embedding search + check is ahead, 68 against 61 of 90 (p = 0.09).
- **RULER:** the four search methods are within 3 points of each other.

So the second search and the re-read help on BABILong. On LongMemEval and RULER they add nothing we can measure.

These are the earlier tests that chose the method. They use our own BABILong prompts, so compare them with each other, not with published scores. The LongMemEval answers here were graded by hand. The blind judge gives the same order, 65.6 for Search + Re-read, 73.3 for embedding search + check and 46.7 for full attention.

### Accuracy against time

![Score and seconds per question for each method, on BABILong at 1M tokens and RULER at 4M tokens](figures/report/accuracy_and_time.png)

- **BABILong at 1M, 40 prompts:** Search + Re-read gets 45% right in 2.8 s per question. GemFilter, the closest published method we have tested, gets 25% in 117 s (p = 0.04).
- **RULER at 4M, 24 prompts:** every method that answers from a short selection scores 86 to 92 out of 100, too close to separate. Those that pick it by search need 6 to 10 s. Those that read everything with Bigger Bird v3 first need about 129 s.
- **Bigger Bird v3 alone** scores 32.9 on the same 24 prompts. One pass over 4M tokens is not enough for most of these tasks.

### LongBench v2

Search + Re-read gets **29.4%** of the 503 questions right, in 1.3 s each.

| Percent right | Search + Re-read | Llama 3.1 8B, full attention (published) | Guessing |
|---|---:|---:|---:|
| **All, 503 questions** | **29.4** | 30.0 | 25 |
| Short, under 32K words | 32.2 | 35.0 | 25 |
| Medium, 32K to 128K words | 28.8 | 27.9 | 25 |
| Long, over 128K words | 25.9 | 25.9 | 25 |

- **Level with the published 8B score, not ahead.** Our model was built from Llama 3.1 8B. The [published run](https://longbench2.github.io/) cut prompts to 128K tokens. We did not run the two side by side.
- **This test barely separates methods at our model's size.** All four 7B to 9B models on its leaderboard score 30 to 31 without reasoning, close to guessing.

### Other methods, by status

- **OPEN:** waiting for a team decision.
- **DEFAULT:** switched on in our current code.
- **BASELINE:** what we compare against.
- **ABLATION:** the main method with one part changed.
- **REPLACED:** an earlier method of ours that Search + Re-read matches or beats in less time.

| Status | Method | What it is | Name in the code |
|---|---|---|---|
| **OPEN,** see [decision 1](#what-comes-next) | Bigger Bird v3 + Re-read | The version without search. Bigger Bird v3 reads everything, its attention picks 16,384 tokens, then 2,048, and the model answers from those | Stage G, `z16k_2k` |
| **DEFAULT** | Speculative decoding | A trained drafter and suffix lookup propose tokens, and the 8B model verifies them. See [section 6](#6-generation-speed-and-memory) | Exp 31, Exp 33 |
| **DEFAULT** | 4-bit KV cache | Keeps every token, with keys and values stored in 4 bits. The speculative decoder reads this | Exp 21, `turbo_kv` |
| **DEFAULT** | KV cache eviction | After Bigger Bird v3 reads the prompt, keeps the first 64 tokens, the last 16,384 and the 16,384 the question attends to most | Exp 21, `kv_evict` |
| BASELINE | Full attention | Compares every token with every earlier token | `dense` |
| BASELINE | Embedding search + check | Embeddings rank the chunks. The model says Yes or No to each of the top 96, then answers from the best 2,048 tokens | Stages H, I, `ec2k` |
| BASELINE | GemFilter | Published. Full attention through 14 of 32 layers picks the tokens, then the model answers from those | `gem2k_f` |
| CHEAPER, loses on chats | Search + Sparse Re-read | The main method with sparse attention in the first read. Each passage sees itself and the four best search hits. [Result](#can-the-first-read-use-sparse-attention) | Stage Y, `sparse4` |
| ABLATION | Search + Re-read, no second search | Shows what the second search adds | `ke16k_u2k` |
| ABLATION | Search only, no re-read | BM25 and embeddings pick the 2,048 tokens directly | `ke2k` |
| ABLATION | Search + Re-read, attention picks search 2 | The model's attention chooses the words for the second search | `att16k_u2k` |
| ABLATION | Search + Re-read, with the loop | The model writes down what is missing, then searches and re-reads again. [Not adopted](#does-searching-again-help) | Stage V, `loop1`, `loop2` |
| REPLACED | Bigger Bird v3 + check | Bigger Bird v3 ranks the chunks instead of embeddings | Stages H, I, `c2k` |
| REPLACED | Embedding cut + Bigger Bird v3 + Re-read | Embeddings keep 128K tokens, Bigger Bird v3 reads those, and its attention picks 2,048 | Stage O, `e_u2k` |
| EXPLORATORY | Linked articles (Atlas) | Attention picks the second article a question needs | Stages S, T |
| SIDE TEST | Word counter | A tool for RULER's two counting tasks. Not our method | Stage U |
| PLANNED | Sparse LoRA (π and Mima) | Fine-tune under Bigger Bird-B’s causal, block-routed mask. V3 serves as an inference comparison | Exp 36 |

## How sure are we?

| Claim | Evidence | Confidence |
|---|---|---|
| Bigger Bird v3 reads 4M tokens 29.6 times faster than full attention, in linear time | 123 s against 3,630 s, same 16 prompts, one B200 | **High** |
| Alone, it is level with full attention at about 128K on one needle, chat history and real questions | 30 against 28 of 30. 44 against 44 of 90. 46.4% against 47.4%, with 481 of 1,178 questions done | Medium |
| Alone, it is less accurate on BABILong at 128K | 41 against 58 of 160 (p = 0.002) | Medium. One benchmark, and full attention itself gets only 36% right |
| With a re-read, it is more accurate than one pass of full attention | BABILong 77 against 58 of 160 (p = 0.009). LongMemEval 53 against 44 of 90 (p = 0.04), or 52 against 42 by the blind judge (p = 0.01). Four needles at 4M 16 against 3 of 16 (p < 0.001) | Medium. The gain comes from the re-read |
| Search + Re-read is more accurate than full attention at 115K to 128K | Same model: LongMemEval 64 against 48 of 100 (p = 0.003), BABILong with our prompts 40 against 28 of 80 (p = 0.02). Same family: official BABILong 56.8% against 43.0% of 500 (p < 0.001) | **High** |
| At 1M the lead is larger | Official BABILong 57.6% against 22.8% of 500 (p < 0.001) | **High** for this test. Same family, not the same model |
| Sparse attention in the first read costs no accuracy on BABILong, but does on chat history | BABILong 444 against 424 of 760 (0.0 to 5.4 points better). LongMemEval 268 against 284 of 500 (p = 0.08), and it keeps less of the evidence (p = 0.005) | **High** on BABILong. Medium on LongMemEval: the lost evidence is clear, the lost answers are likely |
| Search + Re-read keeps its score as the text grows | BABILong 56.8 at 128K, 57.6 at 1M. RULER 86.5 at 128K, 86.5 at 2M, 83.7 at 4M. BABILong at 4M, with our prompts, only 13 of 40 | **High** up to 1M. At 4M high on RULER, low on BABILong |
| On LongBench v2, Search + Re-read is level with the published score of Llama 3.1 8B | 29.4% against 30.0% of 503 | Medium. Not run side by side |
| Attention dilution breaks full attention | 8 of 8 falls to 0 of 8 | Low, one model and eight prompts |
| Speculative decoding is 2.2 to 2.5 times faster with identical output | 14 prompts at each of 128K, 512K and 1M, compared token for token | **High** |
| Attention finds the right second article more often than word matching | 118 against 99 of 256 (p = 0.004) | Medium. Better answers not shown |

## What comes next

| Step | For | Status |
|---|---|---|
| Final benchmark runs of Search + Re-read, and blind marks for LongMemEval | Main method | **DONE.** [Results](#final-benchmarks) |
| Run full attention with our exact model on the official BABILong prompts at 128K | Main method | **PROPOSED,** about $7. The published baseline is a sister model |
| Run embedding search + check and search only on the same prompts, 128K and 1M | Main method | **PROPOSED,** about $7. Shows which part of the method earns the gain |
| Repeat the main runs on a second model | Main method | **PROPOSED.** So far everything rests on one 8B model |
| Repeat the dilution test on a second model (Qwen 2.5 7B 1M) | Main finding | **ON HOLD.** Code ready, up to $20 |
| Check prior work before we claim anything is new | Both | **TO DO** |
| Finish Exp 20: Bigger Bird v3 against full attention on 697 more real questions | Sparse attention | **OPEN.** About 10–12 H100-hours |
| Sparse LoRA pilot: correctness tests first, then one fixed budget | Training | **PLANNED.** [Reviewed](SPARSE_TRAINING_REVIEW.md) |

**Two decisions for the team:**

1. **Should the paper present v3 as a second method or as a comparison?** [Our current results](#why-we-lead-with-search--re-read) favor search for fast answers. A claim about changing self-attention itself would need to rest on the v3 experiments.
2. **Do we keep keyword search (BM25), or use embeddings only?** The best version uses both. We tried embeddings only once, on development prompts. It scored 80.3 on RULER at 4M, against 83.3 for embedding search + check.

## What did not work

Please check this list before you retry an idea.

- **A smaller attention budget,** 3,000 to 4,000 tokens per query. The model's predictions drift further from full attention as the text grows.
- **Choosing the 512 positions again for every block of text,** or running layers twice. Slower, with no steady gain in accuracy.
- **Reusing one layer's chosen positions in other layers.** Fine at 128K, fails at 1M, and does not work with cache eviction.
- **Putting the question at the start of the prompt.** It helps at 4M and hurts at 128K.
- **Using the model's own keys as the search index.** Only good for exact lookups.
- **More search rounds.** They improved 0 of 88 scores on the 4M test. Letting the model write down what is missing before each new search gained 2.9 points in a pilot. On 469 new questions it lost 0.9 with one round and gained 1.5 with two. [Details](#does-searching-again-help)
- **Trained gates that skip tokens during generation** (Exp 32). They lost too many answers at 1M.
- **Other drafters:** a 4-bit copy of the model, a 2-bit cache and a fine-tuned DFlash. None beat the default.
- **Experiments 1–12.** Most missed the needle. Some have routing layers that were never trained, so they only show zero-shot results. See the [archive](../archive/README.md).

---

## Details

### 1. Bigger Bird v3: reading with sparse attention

Each token attends to the first 64 tokens, the previous 16,384, and 512 more positions in each head. Those 512 are the ones the last 64 prompt tokens attend to most. The last 256 prompt tokens attend to everything. Choosing the 512 and those last 256 tokens also cost O(n).

| Four needles, ask for one | Prompts | Full attention | Bigger Bird v3 |
|---|---:|---:|---:|
| 1M tokens | 8 | 8 right, 229 s | 7 right, 31 s |
| 2M tokens | 8 | 7 right, 932 s | 8 right, 60 s |
| 4M tokens | 16 | 3 right, 3,630 s | 9 right, 123 s |

- Times cover reading the prompt only. With one needle at 4M, both methods get it right.
- At 4M, 9 against 3 of 16 could still be chance (p = 0.07). With a re-read, Bigger Bird v3 gets all 16 right. Keyword search also got all 12 prompts it ran on, because each needle repeats the question's key word for word. So this test shows that re-reading works, not that sparse attention beats search.
- On BABILong at 128K, Bigger Bird v3 alone was also behind in an earlier batch of 80 prompts, 28 against 34. On the 162 prompts we can split by task, it trails on all five tasks, whether the answer needs one fact or three.
- With the re-read, most of the lead on BABILong comes from the first 78 of the 160 prompts, 40 against 25. On the other 82 it was 37 against 33.
- At 2M and 4M full attention cannot generate an answer, because its KV cache does not fit on the GPU. We gave it the right answer and checked whether it would have predicted each token.
- After reading, Bigger Bird v3 keeps about 33,000 tokens in the KV cache. Generation then takes about 8 ms per token at every length from 128K to 4M.
- Newer kernels read 127K tokens in 5.7 s on an H100, or 4.1 s with 8-bit weights and fused kernels. Full attention takes 16.7 s.

More: [prefill study](../experiments/prefill/README.md), [Exp 20](../experiments/exp_20_sota_long_context/README.md).

### 2. Attention dilution: why full attention fails

At 1M tokens full attention answers 8 of 8 prompts. At 4M it answers 3 of 16. We took the eight 1M prompts and changed one thing at a time.

- **Filler × 8** multiplies the attention weight of irrelevant text by 8, as if the prompt held 8 times as much of it. Filler is every token more than 16K back, except the first 64 and the needles.
- **Distances × 4** stretches the position numbers, so tokens are as far apart as in a 4M prompt.

![Right answers out of eight after each change. Filler times 8 applied only to the document's tokens gives 0 of 8.](figures/report/attention_dilution.png)

The damage happens while the document's own tokens are read, before the question. Bigger Bird v3 limits how much distant text each of those tokens can attend to, and Search + Re-read leaves most of it out. That fits the results, but we have not tested the link directly.

**Limits:** one model and eight prompts. Filler × 4 with distances × 4 is the closest match to a real 4M prompt. It gives 5 of 8, while real 4M prompts give 3 of 16, so dilution explains only part of the failure.

### 3. Search + Re-read: every step

1. **Index the text.** BM25 over sentences, and bge-base embeddings of 64-token chunks.
2. **Search twice.** Rank by BM25 and by embedding similarity to the question. Then run BM25 again with only the five most distinctive new words from the top five sentences (pseudo-relevance feedback).
3. **First read.** Fill 16,384 tokens from the three ranked lists in turn. The model reads them with full attention. It writes nothing yet, and only its attention is used.
4. **Keep 2,048 tokens.** Rank the 64-token chunks by how much the end of the prompt attends to them in layers 8 to 23.
5. **Second read.** The model reads only those 2,048 tokens and the question, and answers.

On LongMemEval the selection keeps whole chat messages, cut at 256 tokens, instead of sentences and chunks.

| Right answers | Search + Re-read | No second search | Search only | Embedding search + check | Full attention |
|---|---:|---:|---:|---:|---:|
| BABILong 128K | **40/80** | 36/80 | 32/80 | 28/80 | 28/80 |
| BABILong 1M | **38/80** | 27/80 | 26/80 | 22/80 | not run |
| BABILong 4M | **13/40** | 10/40 | 9/40 | 10/40 | not run |
| LongMemEval | 61/90 | 60/90 | 64/90 | **68/90** | 44/90 |
| RULER 4M, 37 prompts, out of 100 | **86.3** | 83.8 | 85.5 | 85.5 | not run |

- **What the second search and the re-read add:** a clear gain at 1M, over no second search (p = 0.007) and over search only (p = 0.004). The gains at 128K and 4M are too small to call.
- **Against embedding search + check:** clear at 128K (p = 0.01) and 1M (p < 0.001), not at 4M (p = 0.51).
- **Another way to start the second search:** letting the model's attention choose the words scored 18 of 40 at 4M, but less at 128K and 1M. We kept the simpler version.
- **Against GemFilter at 1M:** 45.0 against 25.0 for its best setting (p = 0.04). GemFilter here is our implementation of the authors' code.
- **Limits:** this table uses our own BABILong prompts and grades by hand. For the official prompts and blind marks, see [final benchmarks](#final-benchmarks).

#### Does a wider first read help?

**Keep the 16K first read for now.** We ran the same two searches on 40 BABILong 1M development questions and gave both 64K readers exactly the same passages. All three methods used full attention on the final 2K. These questions are separate from the 80 in the table above.

| First read | Story tokens retrieved | Story tokens kept in the final 2K | Correct | Mean seconds per question |
|---|---:|---:|---:|---:|
| **16K full attention (main)** | 64.4% | **48.3%** | **21/40** | **2.59** |
| 64K Bigger Bird v3 | 69.7% | 35.9% | 18/40 | 3.96 |
| 64K full attention | 69.7% | 34.4% | 19/40 | 3.90 |

Widening the search found more of the story, but both 64K readers lost more of it when choosing the final 2K. Percentages measure the share of **all inserted story tokens** retained, averaged over questions. Some story sentences are irrelevant to the answer.

Compared with the main method, 64K v3 gained three correct answers and lost six (paired p = 0.51). This pilot is too small to establish an accuracy difference. It gives us no speed advantage for v3 at 64K either. Times include search and both reads on one B200. At 128K we measured retrieval only (74.5%). The gain over 64K fell just short of the [cutoff set before the run](BUDGET_RD.md#stage-r-follow-up-2026-12-31--wider-retrieval-with-bigger-bird-v3).

**Narrowing in two steps did not help either.** On 80 BABILong 1M questions, search filled 128K tokens, a second reader kept 16K, and full attention kept the final 2K.

| Method | Correct | Questions with all needed sentences in the final 2K | Mean seconds per question |
|---|---:|---:|---:|
| **Search + Re-read (main)** | **48/80** | **59** | **2.78** |
| Search + v3 + Re-read | 36/80 | 48 | 6.18 |
| Search + Re-read + v3 + Re-read (v3 also sees the 2K already found) | 43/80 | 57 | 6.37 |
| The same with full attention in place of v3 | 41/80 | 55 | 7.66 |

V3 did as well as full attention in that place (8 better, 6 worse, p = 0.79) and was faster, so v3 is not what fails. Reading eight times more text found all the needed sentences on only 3 more questions, 68 against 65. What the search misses at 16K, it mostly misses at 128K too. The idea is closed by the [rule set before the run](BUDGET_RD.md#stage-x-v3-between-the-two-reads-narrowing-in-two-steps-declared-2027-01-01-before-any-of-it-ran).

[Search study](../experiments/search/README.md) · [Paired pilot records](../experiments/search/results/wide_bl1m_dev.json) · [Two-step records](../experiments/search/results/v3_middle.jsonl)

#### Can the first read use sparse attention?

**Not without a loss on chat history, so the main method keeps full attention in both reads.** Search finds 16K tokens and the model reads them to choose 2K. We changed only the attention of that read: each 512-token passage sees itself and the four best search hits, and the question sees everything. That compares 29% of the token pairs. V3 cannot do this, because its window is as long as the read.

| Right answers | Sparse first read | Full attention (main) | Better / worse |
|---|---:|---:|---|
| Official BABILong 128K, 380 new questions | **227** | 207 | 35 / 15, p = 0.007 |
| Official BABILong 1M, 380 new questions | 217 | 217 | 30 / 30, p = 1 |
| LongBench v2, 503 questions | 148 | 148 | 29 / 29, p = 1 |
| **LongMemEval, 500 questions** | 268 | **284** | 29 / 45, p = 0.08 |

- **It failed on LongMemEval.** The [rule set before the run](BUDGET_RD.md#y4-longmemeval-and-longbench-v2-declared-2027-01-02-before-any-of-it-ran) allowed 10 fewer right answers and it got 16 fewer. We do not use sparse attention on some benchmarks and full attention on others, because that would be a router.
- **The reason is lost evidence.** The final 2K holds 79% of the needed chat text, against 83% with full attention (p = 0.005). Where both hold the same share, the answers are level. We do not know yet why chats suffer and books do not.
- **On BABILong it costs nothing.** Its [own rule](BUDGET_RD.md#y2-new-questions-declared-2027-01-02-before-any-of-them-ran-with-sparse-attention) allowed 15 fewer right answers of 760, and it got 20 more. More accurate overall is not established (p = 0.08 by story).
- **No faster in total.** Side by side on 240 questions both took 1.9 s, because most of the time goes to building the search index.
- **How we chose it:** on 240 other BABILong questions, sharing four hits got 148 right, the same as the main method, and sharing one got 143.

[Protocol and full result](BUDGET_RD.md#stage-y-passage-sparse-attention-in-the-first-read-declared-2027-01-02-before-any-of-it-ran) · Records: [240](../experiments/search/results/sparse_read.jsonl), [760](../experiments/search/results/sparse_fresh.jsonl), [1,003](../experiments/search/results/sparse_other.jsonl)

#### Does searching again help?

**No, so the method stays as it is.** In the *loop*, the model reads its 2K, writes down what is still missing, searches for that and re-reads, all before it answers. Each round adds about a second. We tested it twice, each time with a cutoff set before the run.

![Pilot scores of Search + Re-read with no loop, one round and two rounds on BABILong, RULER and LongBench v2. Over all 136 questions: 54.2, 57.2 and 56.3.](figures/report/loop_pilot.png)

1. **Pilot, 136 questions, cutoff 3 points.** One round gained 2.9. It got 10 questions right that the main method missed and lost 6, which could be chance (p = 0.45). Two rounds gained 2.0.
2. **LongBench v2, 469 new questions, cutoff 5 points.** The pilot's largest rise was on this test, from 10 to 14 of 30. It did not hold up: one round lost 0.9 points and two rounds gained 1.5 (p = 0.39).

Why it does not help:

- **No gain on questions that need two or three facts,** which the loop was meant for. With and without one round, the model gets 12 of those 32 BABILong questions right.
- **Search is rarely what fails.** The main method got 38 of the pilot's 80 BABILong questions wrong. Search missed a needed sentence on 1 of them, and the cut to 2K dropped one on 12. On the other 25 the model had every needed sentence and still answered wrong.
- **The 8B model itself sets the ceiling.** With the whole story and no filler it gets 52 of 80 right, against 42 for the main method. On the questions that need two or three facts it gets only 10 of 32.

[Stage V log](BUDGET_RD.md#stage-v-the-model-asks-for-what-is-missing-2027-01-01) · [Pilot scores](../experiments/search/results/reason_pilot.json.gz) · [LongBench v2 scores](../experiments/search/results/longbench_v2.json.gz)

### 4. Search + Re-read on 104 new 4M-token prompts

RULER has 13 tasks, and we ran eight new prompts for each. Search + Re-read scored **83.7 out of 100**. Without the two tasks that count words, it scored 92.9.

As a side test we gave the model a word counter for those two tasks, and the total rose to 93.0. We do not count that as our method. The tool was built after seeing the task list, and all of the gain comes from those two tasks.

More: [4M test](../experiments/dual_memory/README.md).

### 5. Questions that need two articles

We indexed 5.2 million Wikipedia article openings (371 million tokens) outside the model. The model's attention found both needed articles more often than word matching did: 118 against 99 of 256. Exact answers went from 106 to 114, which could be chance. A simple rule that keeps eight articles got 116.

More: [Atlas study](../experiments/atlas/README.md).

### 6. Generation speed and memory

![Milliseconds per generated token for four decoders at 128K, 512K and 1M tokens](figures/report/decoding.png)

- **Plain decoding** runs the 8B model once per token. This is our fastest plain version.
- **Speculative decoding** proposes several tokens cheaply, then the 8B model verifies them all in one forward pass. It keeps a proposed token only if it is the one it would have generated itself.
  - **Model drafts for itself:** the 8B model makes the proposals with a cheaper, approximate pass.
  - **Trained drafter only:** a one-layer model (EAGLE-3 architecture), trained on Nemotron's own outputs, makes the proposals.
  - **Drafter + suffix lookup, our default:** when the latest tokens repeat an earlier passage, it also proposes the tokens that followed there.
- **Speedup over plain decoding:** 2.5 times at 128K and 512K, 2.2 times at 1M.
- **Identical output:** on all 42 prompts the default matches the same decoder with drafting off, token for token. The fastest plain decoder adds numbers in another order, so rounding changes its text on 41 of the 42.
- **Conditions:** one H100, 14 prompts per length, 8-bit weights, 4-bit KV cache, the 1M version of Nemotron. Reading the prompt is not included.

The KV cache holds the keys and values of every token the model has read. We shrink it in two ways:

- **Eviction:** after Bigger Bird v3 reads the prompt, drop the tokens the question attends to least. At 127K tokens this cuts peak memory from 38.1 to 26.3 GB, and all 20 needles were still found.
- **4-bit storage:** keep every token, but store its keys and values in 4 bits. The speculative decoder uses this.

To see what each one forgets, we planted facts in 1M-token prompts and asked 100 follow-up questions. Eviction that keeps 16K tokens answers 62, eviction that keeps 64K answers 85, and 4-bit storage answers 91.

More: [decode summary](../experiments/DECODE_SPEED_SUMMARY.md), [cache study](../experiments/exp_21_kascade/SUMMARY.md).

### 7. Training

Exp 32 trained gates that decide which tokens to skip during generation. It did not reach the quality we need at 1M. Exp 35 fine-tuned another drafter, and it was projected to be slower than the default. Nobody has trained the 8B model on full sequences with a sparse mask yet. That is [Exp 36](SPARSE_TRAINING_REVIEW.md).

---

## Where to look

| I want to | Go to |
|---|---|
| See every study in one table | [Experiment index](../experiments/README.md) |
| Read the full log for stages A to W, with failures | [BUDGET_RD.md](BUDGET_RD.md) |
| See the older running notes | [AGENTS.md](../AGENTS.md) |
| Find a file that moved | [MOVED_FILES.md](MOVED_FILES.md) |
| Browse all scores | [Benchmark explorer](figures/bigger-bird-benchmarks.html) (download it and open it in a browser) |

## Check the numbers yourself

These need no GPU. Run them from the repository root. They check the final benchmarks, the wider first read, the loop and LongBench v2, and recompute sections 4 and 5 from the stored answers.

```bash
python -m experiments.search.final_report
python -m experiments.search.wide_report
python -m experiments.search.v3_middle --report experiments/search/results/v3_middle.jsonl
python -m experiments.search.sparse_read --report experiments/search/results/sparse_read.jsonl
python -m experiments.search.sparse_read --fresh --report experiments/search/results/sparse_fresh.jsonl
python -m experiments.search.sparse_other
python -m experiments.search.reason_report experiments/search/results/reason_pilot.json.gz
python -m experiments.search.reason_report experiments/search/results/longbench_v2.json.gz
python -m experiments.dual_memory.stage_u_report
D=experiments/atlas/results/atlas_20261230
python -m experiments.atlas.atlas_report "$D" --round
python -m experiments.atlas.atlas_t_report "$D/tdev1.json.gz" "$D/tfresh1.json.gz" "$D/tanchor1.json.gz" \
  --live "$D/tlive1.json.gz" --anchor-live "$D/tlive2.json.gz"
python -m pytest -q tests/test_atlas.py tests/test_atlas_t.py tests/test_dual_memory.py tests/test_hybrid.py
```

- To redraw the charts, run `pip install matplotlib`, then `python -m experiments.team_report_figures`.
- The charts of Search + Re-read against other methods are computed from [`paired_scores_20261229.json.gz`](../experiments/search/results/paired_scores_20261229.json.gz), the loop chart from [`reason_pilot.json.gz`](../experiments/search/results/reason_pilot.json.gz), and the two final benchmark charts from [`final_runs.json.gz`](../experiments/search/results/final_runs.json.gz) and [`babilong_published.json`](../experiments/search/results/babilong_published.json).
- The numbers in the other charts are typed into [`team_report_figures.py`](../experiments/team_report_figures.py), each with its source. Most of their raw GPU records are not in Git.
- For BABILong in section 1, [`g4_babilong_128k_scores.json`](../experiments/prefill/results/g4_babilong_128k_scores.json) has the per-prompt scores of 82 of the 160 prompts. For the other 78 only the totals are in Git.

## Cost

The October 1 to December 31 Modal snapshot was $351.29 before credits. Since then, the wider first-read pilot cost $0.74, the loop pilot $4.10, the LongBench v2 run $6.67, the other final benchmarks $12.26, the two-step v3 test $3.42, and the sparse first read $11.42. These figures exclude cluster time.
