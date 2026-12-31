# Sparse prefill (Bigger Bird v3, stages A to G)

Prefill is the model's first pass over the prompt. With full attention its cost grows with the square of the length, so 4M tokens take about an hour.

**Question:** can a frozen model read the prompt with sparse attention and still answer correctly?

**Answer:**

- **Speed: yes.** It reads 4M tokens in 123 s on one GPU. Full attention takes 3,630 s.
- **Accuracy at 128K: on most tests.** It is level with full attention on one needle, real questions and LongMemEval, and worse on BABILong. Re-reading a short selection makes up the loss ([team report](../../docs/RESEARCH_STATUS.md#does-linear-cost-keep-the-accuracy)).
- **Accuracy at 4M: not settled.** It looks better than full attention, but on 16 prompts that could be chance.

## How it works

In every layer, each token reads three things:

1. the first 64 tokens (sink),
2. the previous 16,384 tokens (window),
3. 512 positions per head, chosen by the attention of the last 64 prompt tokens (routed).

The last 256 prompt tokens read everything (exact tail). Nothing is trained. Writing the answer uses normal attention over the stored tokens.

```json
{"sink": 64, "window": 16384, "vertical": 512, "exact_tail": 256}
```

## Results

| Test | Bigger Bird v3 | Full attention | Details |
|---|---|---|---|
| One needle, ~128K, 30 prompts (6 used for tuning) | 30/30, 8.6 s | 28/30, 16.3 s | [RESULTS.md](RESULTS.md) |
| Real questions (Exp 20 pilot), 481 pairs | 46.4% | 47.4% (p = 0.53) | [Exp 20](../exp_20_sota_long_context/RESULTS.md) |
| LongMemEval, ~115K, 90 prompts | 44/90 | 44/90 | [Stage H](../../docs/BUDGET_RD.md) |
| BABILong, 128K, 160 prompts | 41/160 | 58/160 (p = 0.002) | [Stage G](../../docs/BUDGET_RD.md), [scores](results/g4_babilong_128k_scores.json) for 82 of them |
| Four needles, 1M, 8 prompts | 7/8, 31 s | 8/8, 229 s | [Stage C](../../docs/BUDGET_RD.md) |
| Four needles, 4M, 16 prompts | 9/16, 123 s | 3/16, 3,630 s (p = 0.07) | [Stage C](../../docs/BUDGET_RD.md) |
| Peak memory at ~127K, A100 | 26.3 GB with eviction, 20/20 needles | 38.1 GB without eviction | [MEMORY_DEFAULTS.md](MEMORY_DEFAULTS.md) |

Times are prefill only. Harder tasks at 128K (several needles, UUIDs) are weak for both methods, and v3 trails on some of them.

![Prefill time, decode speed and cache size from 128K to 4M tokens](figures/stage_c_speed_memory.png)

The same folder holds the question of *why* full attention fails at 4M. See [Stage F](../../docs/BUDGET_RD.md) and [its chart](figures/stage_f_dilution.png).

## Run it

From the repository root. Pick the team's Modal environment, then check the kernels:

```bash
export MODAL_ENVIRONMENT=bigger-bird BB_MODEL=nemotron4m
modal run bigger_bird/runtime/app.py --module experiments.prefill.selfcheck
modal run bigger_bird/runtime/app.py --module experiments.prefill.kernelcheck
```

Needle test at ~127K tokens with the default memory settings:

```bash
modal run bigger_bird/runtime/app.py --module bigger_bird.eval.eval_niah --args "--arm vs --attn '{\"sink\":64,\"window\":16384,\"vertical\":512,\"exact_tail\":256,\"kv_evict\":true,\"evict_pool\":8,\"evict_keep\":16384}' --mlp-chunk 8192 --cpu-embed --inplace-residual --bytes 512000 --n 10 --tag default_127k"
```

- **Full attention baseline:** use `--arm dense_rd` and drop `--attn`.
- **Other tasks:** `--task niah_multikey_1`, `--depths 0.1,0.5`, `--max-new 64`.
- **Keep running after you close the terminal:** add `--detach` after `modal run`.
- **Results** land in the Modal volume at `bb-vol:/vol/results/<tag>.json`.
- **Your own GPU:** run the module directly, `python -m bigger_bird.eval.eval_niah ...`, with the model under `$SCRATCH/models`.
- **Which model:** `nemotron4m` is the 4M model, `nemotron` the 1M one and `r1` the default. The one-needle and memory results above used `r1`. To repeat them on Modal, set `BB_MODEL=r1` and run `modal run bigger_bird/runtime/app.py::download` first. See [NEMOTRON.md](NEMOTRON.md).

Rebuild the 128K tables and charts with `python experiments/prefill/report.py`.

Tests: `pytest tests/test_rd_attention_gqa.py tests/test_kv_evict.py tests/test_kv_int8.py tests/test_mlp_chunk.py tests/test_exact_memory_savers.py`. Most of them also run on a CPU.

## Files that matter

| Path | What it is |
|---|---|
| [`bigger_bird/attention/attention.py`](../../bigger_bird/attention/attention.py) | **The method.** `RDAttention`: routing, sparse prefill, exact tail, cache eviction |
| [`bigger_bird/attention/lean_prefill.py`](../../bigger_bird/attention/lean_prefill.py) | Layer-by-layer prefill for 1M tokens and more |
| [`bigger_bird/kernels/`](../../bigger_bird/kernels) | `bigger_bird_flash_v8.py` is the default kernel. It falls back to v7 when FlashAttention-3 is not available |
| [`bigger_bird/eval/eval_niah.py`](../../bigger_bird/eval/eval_niah.py) | Needle evaluation. Arms: `dense`, `dense_rd` (full attention with the same memory savers), `vs` (v3) |
| [`bigger_bird/runtime/`](../../bigger_bird/runtime) | Memory savers: `mlp_chunk.py`, `cpu_embed.py`, `inplace_residual.py` (all exact). Faster math: `fused.py`, `fp8.py` |
| `scale_1m.py`, `launch_stage_*.sh`, `stage_*_report.py` | Runs and reports for 1M to 4M, one set per stage |
| `selfcheck.py`, `kernelcheck.py` | Correctness checks to run before long jobs |
| `figures/`, `results/` | Charts and stored scores |

## Still open

- Exp 20 has 697 questions left: 294 from Code.Debug and 403 from LongBench v2. Use one GPU type for all timings.
- Long answers need their own test. A single letter read from the prefill output does not show how cache eviction affects a long answer.
