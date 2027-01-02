# Bigger Bird Project — Agent Notes

> **New here? Read the [README](README.md) and the [team report](docs/RESEARCH_STATUS.md) first.** The notes below are
> the detailed running log, oldest results first.
>
> **Layout:** shared code is in `bigger_bird/`, each study is in its own folder in `experiments/`, and retired work is in
> `archive/`. If more than one study uses it, it goes in `bigger_bird/`. [Where files moved](docs/MOVED_FILES.md).

## Project Overview
**Main goal: remove the quadratic cost of self-attention, O(n²) to O(n), without losing accuracy.** Judge every method by
how its cost grows with the prompt and by its accuracy. Current methods: Search + Re-read (main method, Stage R,
`prf16k_u2k`) and Bigger Bird v3 (sparse attention, `vs` / `bb_v3` / `fixed`). Alone, v3 is level with full attention at
~128K on needles, LongMemEval and the exp 20 pilot, but worse on BABILong (41 vs 58 of 160, p = 0.002). A re-read of the
2K tokens it attends to most makes up the loss (77 of 160).

Final benchmarks of the main method (Stage W, Jan 1 2027, official prompts and scorers): BABILong 56.8% at 128K and 57.6% at 1M (published full
attention of the sister model UltraLong 8B 1M: 43.0 and 22.8), LongMemEval 64 against 48 of 100 for full attention, RULER 83.7 to 86.6 from 128K to 4M,
LongBench v2 29.4%. Recompute with `python -m experiments.search.final_report`.

Sparse attention in the main method (Stage Y, Jan 2 2027, `experiments/search/sparse_read.py`, arm `sparse4`): in the 16K first read each 512-token
passage attends to itself and the four best search hits, 29% of the token pairs. Not worse on 760 new BABILong questions (444 right against 424), level
on LongBench v2 (148 against 148 of 503), but it failed its rule on LongMemEval (268 against 284 of 500, and it keeps less evidence, p = 0.005). So the
main method keeps full attention in both reads.

The notes below started with sparse attention on R1-Distill-Llama-8B, on RULER (retrieval) and LRA (classification).

## Key Findings

### RULER Evaluation
- **Generative eval is the correct approach** for RULER niah (needle-in-a-haystack retrieval).
  A classification head cannot learn retrieval — it stays at random accuracy (10%) even with
  2000+ training samples and 10 epochs. Zero-shot generative eval works perfectly for dense
  attention (100% at all tested lengths).
- **Dense attention works perfectly through 128K**: 100% at 4K, 8K, 16K, 32K, 64K, 128K.
  The earlier claim that "dense degrades beyond 8K" was WRONG — it was caused by a tokenizer
  truncation bug (max_length=4096) that removed the needle from long prompts. After fixing
  to max_length=131072, dense R1-Llama-8B retrieves needles at 100% accuracy up to 128K.
  Peak memory: 16.22 GB (4K) → 20.03 GB (128K).

### TopK (exp 1) — PROMISING THROUGH 64K (tuned: top_k=512, low_rank_dim=128)
- **Accuracy**: 100% at 4K-16K, 86.7% at 32K, 90.0% at 64K.
  With k=512: 26.7% at 128K. With k=2048: **80% at 128K** (15 examples).
  Retrieval preserved through 64K with k=512, and through 128K with k=2048!
- **Memory**: Nearly flat — 21.13 GB (4K) → 22.15 GB (64K) → 23.23 GB (128K).
  Only ~2 GB increase across 32x length. This is the key advantage of O(n·k) over O(n²).
- **Latency**: Linear scaling — 25.7s/ex (4K) → 397.4s/ex (64K) → 797.1s/ex (128K).
  Doubles per 2x sequence length, confirming O(n·k) scaling.
- **128K recovery**: k=2048 at 128K achieves 80% (vs 26.7% with k=512).
  The 128K barrier is a budget issue, NOT a RoPE generalization limit.
  k=4096 OOMs on 40GB H100 MIG — k=2048 is the practical max at 128K.
- **Key insight**: Content-based top-k routing with k=512 preserves needle retrieval
  through 64K while using O(n·k) attention instead of O(n²). Memory stays nearly constant
  because only k keys/values are gathered per query regardless of sequence length.
  Increasing k from 512 to 2048 extends retrieval to 128K.

### Complete Results Table (RULER niah, depth=0.5, 30 examples unless noted)

| Method | 4K | 8K | 16K | 32K | 64K | 128K | Memory range |
|--------|-----|-----|------|------|------|-------|-------------|
| Dense (exp 0) | 100% | 100% | 100% | 100% | 100% | 100% | 16-20 GB |
| **TopK k=512 (exp 1)** | **100%** | **100%** | **100%** | **86.7%** | **90.0%** | **26.7%** | 21-23 GB |
| **TopK k=2048 (exp 1)** | **100%** | **100%** | **100%** | **86.7%** | **90.0%** | **80%** | 21-23 GB |
| Lightning (exp 2) | 80% | 37% | 30% | 0% | 0% | 0% | 19-21 GB |
| DynGlobals (exp 3) | 0% | 0% | 0% | 0% | 0% | N/A | 19-23 GB |
| PBS (exp 4) | 0% | 7% | 0% | 0% | 0% | 0% | 23-28 GB |
| BiggerBird v1 (exp 5) | 0% | N/A | N/A | N/A | N/A | N/A | 19 GB |
| LayerAdaptive (exp 7) | 0% | 0% | 0% | 0% | 0% | N/A | 19-20 GB |
| TokenDrop (exp 8) | 0% | 0% | 0% | 0% | 0% | 0% | 21-22 GB |
| GQA Sparse k=512 (exp 10) | 100% | 97% | 100% | 87% | 90% | 10% | 18-23 GB |
| **GQA Sparse k=2048 (exp 10)** | — | — | — | — | — | **60%** | 33 GB |
| NSA (exp 11) | 0% | 0% | 0% | 0% | 0% | N/A | 19-24 GB |
| S2-HHST (exp 12) | 0% | 0% | 0% | 0% | 0% | N/A | 17-22 GB |
| DynamicContext v2, Triton (exp 13) | 100% | 100% | 100% | 93% | 90% | 10% | 16-20 GB |
| **DynamicContext v2, tokens_per_key=16 (exp 13)** | — | — | — | — | — | **97%** | 20 GB |
| BiggerBird proper (exp 15) | 100% | 100% | 100% | 87% | 90% | 13% | 21-32 GB |
| CoarseToFine blocks=256, fine_k=512 (exp 17) | 100% | 100% | 100% | 87% | **93%** | 0% | 21-23 GB |
| **CoarseToFine fine_k=2048 (exp 17)** | — | — | — | — | — | **60%** | 33 GB |

Note: 128K results with k=2048 used 5-15 examples (not 30) due to 12h job time limit.
exp_17 at 32K used topk_blocks=128 (50% coverage), at 64K used topk_blocks=256 (50% coverage).
exp_17 coverage-accuracy relationship at 64K: 6%→3%, 25%→73%, 50%→93%.
exp_17 at 128K with fine_k=512: 0% regardless of block coverage (25% or 50%).
exp_17 at 128K with fine_k=2048: 60% — fine budget is the bottleneck, not block coverage.
exp_10 k=2048 at 128K: 60% (5 examples), 33 GB memory (vs 23 GB for k=512).
exp_13 v2 rows: Oct 2026, full H100 (Trillium), Triton kernel, early stop, 30 examples. 0.34 s/ex at 4K,
3.63 s/ex at 64K (dense: 5.77 s/ex), 7.24 s/ex at 128K with tokens_per_key=16 (k≈2250).
exp_1 k=1024 at 128K: 0% (10 examples) — sharp phase transition between k=1024 and k=2048.
Budget-accuracy phase transition at 128K: k=512→10-27%, k=1024→0%, k=2048→60-80%.

### Other Sparse Methods — ALL FAIL RETRIEVAL
- **Exp 2 (Lightning Hybrid, fixed)**: 80% at 4K → 0% at 32K+. top_k=256 too small.
  Memory: 18.65-20.75 GB. Linear time scaling but accuracy collapses.
- **Exp 3 (Dynamic Globals, fixed)**: 0% at ALL lengths (4K-64K). Learned gate is randomly
  initialized (untrained) — selects irrelevant tokens as globals. Only 16 globals out of
  thousands of tokens means needle is almost never selected.
- **Exp 4 (PBS)**: 0% at most lengths, 6.7% at 8K. Block selection with 8 blocks insufficient.
  Memory: 22.78-28.20 GB (highest of all methods). Also slowest at 128K (531s/ex).
- **Exp 5 (BiggerBird v1)**: 0% at 4K. Gate-based selection fails like exp 3.
- **Exp 7 (LayerAdaptive)**: 0% at ALL lengths (4K-64K). Layer-adaptive top-k with small k
  values (k_early=192, k_mid=64, k_late=32) fails. Memory: 18.68-20.08 GB.
- **Exp 8 (TokenDrop)**: 0% at ALL lengths (4K-128K). Dropping 30% of tokens destroys retrieval.
  Memory: 21.13-22.15 GB. Same as TopK but without content-based selection.
- **Exp 10 (GQA Sparse)**: 0% at ALL lengths (4K-64K). Top-k with top_k=64 too small.
  Memory: 18.23-19.25 GB. Most memory-efficient but completely fails retrieval.
- **Exp 11 (NSA)**: Fixed GQA tensor size mismatch and BFloat16 projection bugs. The sparse-only run
  completed 0% at 4K, 8K, 16K, 32K, and 64K. Memory rose from 18.98 GB at 4K to 24.19 GB at 64K.
- **Exp 12 (S2-HHST)**: 0% at ALL lengths (4K-64K). Strided block-sparse pattern misses needle.
  Memory: 17.41-21.54 GB. Most memory-efficient of all methods.

### Key Insight: Content-Based Routing is Essential
- Methods that use content-based routing (TopK with QK similarity) can preserve retrieval
  because the needle's distinctive content makes it likely to be selected.
- Methods that use fixed/learned selection (TokenDrop, Dynamic Globals, PBS, LayerAdaptive,
  S2-HHST) fail because they don't prioritize the needle's content.
- Methods with too-small budgets (Lightning with k=256) fail at long context because the
  probability of selecting the needle decreases with sequence length.
- Only TopK with k=512 achieves useful retrieval (100% through 16K, ~90% at 32K-64K).

### R&D: New Parameter-Free Experiments (exp 16, 17)
- **Root cause analysis**: Experiments 3, 5, 11, 15 failed at 0% because they use learned
  routing components (nn.Linear gates, compress_k/v, gate_mlp) that are randomly initialized
  and never trained in zero-shot RULER eval. Random routing = random key selection = needle
  almost never selected.
- **Exp 10 (GQA sparse) with k=512**: 100% at 4K, 13.68s/ex, 18.68 GB. Previous 0% was due
  to using k=64 (default). With k=512 and low_rank_dim=128, it matches exp 1's performance.
  This confirms token-level top-k routing is the winning approach.
- **Exp 16 (Free NSA)**: 0% at 4K. Block-mean routing dilutes the needle signal — the needle
  is only a few tokens in a 64-token block, so the block mean is dominated by filler.
  Three-branch combination (window + compressed + selected) with fixed gates doesn't help
  because none of the branches can find the needle.
- **Exp 17 (Coarse-to-fine)**: 43.3% at 4K. Two-stage routing (block selection + token top-k
  within blocks) shows partial promise. At 4K with block_size=128, all 32 blocks are selected,
  so the coarse stage doesn't filter — the fine stage does token-level top-k=512, which should
  match exp 1 but gets 43.3% instead of 100%. Possible numerical precision issue in gather.
- **Exp 15 (BiggerBird proper, tuned)**: 46.7% at 4K. With globals_per_head=32, the global
  tokens cover the entire 4K sequence, but duplicate indices in the routed set distort the
  softmax. Need to deduplicate indices before passing to causal_sparse_attention.
- **Exp 4 (PBS, tuned)**: 0% at 4K with block_size=128, num_blocks=8. Block routing still
  fails because block-mean QK doesn't distinguish the needle's block.
- **Key insight confirmed**: Token-level content-based routing (exp 1, exp 10) is the ONLY
  approach that works for NIAH. Block-level routing fails because the needle is a tiny
  fraction of any block. The solution is to increase k, not to use block-level routing.
- **Slurm jobs**: 54774271 (full sweep, 12h — exp 1 at 128K with k=1024), 54808873 (follow-up
  sweep — exp 10 at 8K-128K, exp 17 with smaller blocks).

### Sparse-Only Attention Audit
- `exp_0` is the only permitted dense baseline.
- Experiments `exp_1`–`exp_15` now use sparse implementations in both causal/generative and
  bidirectional/classification paths. Short sequences use sparse gather/top-k paths too; they do
  not call `dense_self_attention`.
- Exp 9's training-only full-QK verifier was removed because it violated the sparse-only contract.
- Exp 12's optional dense layer was removed; passing non-empty `dense_layers` now raises an error.
- The audit is enforced by `archive/scripts/build_dashboard.py` and recorded in
  `archive/benchmarks/dashboard_build.log` and `archive/benchmarks/dashboard_build_report.json`.
- Current audit result: PASS (only exp 0 contains `dense_self_attention`).
- Dashboard analysis excludes R1 observations timestamped before `20260813_000000`, because those
  historical runs may have used the now-removed dense causal fallback. They remain visible in the
  source-run table with `pre_sparse_fix` validity.

### Causal Sparse Attention Patterns
- Pattern A (top-k): exp_1, 7, 10, 14 — last-query_topk_indices + causal_sparse_attention
- Pattern B (block): exp_4, 6 — last_query_block_topk_indices + causal_sparse_attention
- Pattern C (gate/anchor): exp_3, 5, 9 — gate/anchor selection + causal_sparse_attention
- Pattern D (linear/local): exp_2 — causal local window + content-routed global keys
- Pattern E (multi-branch): exp_11 (NSA) — causal 3-branch, exp_12 (S2-HHST) — causal strided
- Pattern F (token budget): exp_8, 13, 15 — bounded token selection + sparse attention
- Key utilities: causal_sparse_attention, last_query_topk_indices, last_query_block_topk_indices,
  causal_linear_attention, causal_sparse_attention_with_indices (all in bigger_bird/attention/sparse_attn_utils.py)
- `causal_sparse_attention` gathers routed K/V once per call ([BH, k, d]) and scores the local
 window as a contiguous slice, instead of gathering [BH, chunk, W+k, d] per query chunk. Output is
 identical to the old version for seq_len >= window (verified to 1e-14 in fp64); measured ~22x less
 peak memory and ~17x faster at 32K/k=2048. Old version duplicated the last token when
 seq_len < window — fixed. Optional `routed_mask` / `dedupe_local` args (used by exp 13).
- Triton: `bigger_bird/kernels/routed_window_flash.py` is a tiled (BLOCK_M=64 queries) tensor-core kernel for
 the same local-window + routed attention, with token_mask / routed_mask / dedupe_local, runtime
 route_k (no recompiles when the budget changes), causal prefix skipping over sorted routed keys,
 and optional un-expanded GQA K/V. Opt-in via `causal_sparse_attention(..., use_triton=True)`
 (exp 13: `--attn-kwargs '{"use_triton": true}'`); dispatch only uses it on sm_80+ because Triton
 lowers `tl.dot` to FMA on older GPUs (on a GTX 1660 it is ~4.5x slower than the PyTorch path).
 H100 speed is not yet measured: `sbatch bigger_bird/kernels/bench_routed_window_slurm.sh`.
- The older per-query kernels (`online_softmax.py`, `routed_window_fast.py`) use one program per
 query and no `tl.dot`; `routed_window_fast` is ~3x slower than the PyTorch path. The
 `online_softmax`/`routed_window_autograd` kernels did not compile on Triton 3.x (non-constexpr
 globals inside `@triton.jit`) — fixed; all kernel tests pass.
- **Tokenizer bug on transformers 5.x**: `AutoTokenizer` loads R1-Llama's tokenizer as the
 SentencePiece-style `LlamaTokenizer`, which drops spaces/newlines and changes token ids (dense
 exp 0 fell to 20% at 4K on transformers 5.18). All R1 entry points now use
 `bigger_bird.patches.llama.tokenizer.load_llama_tokenizer` (PreTrainedTokenizerFast + BOS post-processor).
 With it, exp 0 / 1 / 13 (torch and Triton) are 5/5 at 4K on Trillium.
- **Documents that quote control tokens**: a plain tokenizer call turns `<|eot_id|>` inside a document into the real
 end-of-turn token. In LongBench v2 this hits positions 86, 94, 352 and 375 of Exp 20's shuffled order.
 `experiments/search/lbv2_build.py` (`spell_out`) keeps them as text. Exp 20's `Prompter` does not yet.
- RULER answers may contain digit-group commas ("2,940,341"); `parse_prediction` and the early
 stop treat comma-separated digit groups as one number.
- Trillium: repo at `$SCRATCH/bigger-bird-r1`, model at `$SCRATCH/models/DeepSeek-R1-Distill-Llama-8B`.
 `sbatch` forces `--export=NONE` (use script arguments, not env vars), `$HOME` is read-only on
 compute nodes (set `TRITON_CACHE_DIR`), and `debug` allows one job per user.
 `sbatch bigger_bird/runtime/ruler_generative_trillium.sbatch EXP SEQS [MAX_EXAMPLES] [ATTN_KWARGS_JSON]`.
- `bigger_bird/eval/ruler_llama/run_generative.py` stops generation once the first number is complete
 (`--no-early-stop` to disable). Predictions are unchanged since only the first number is parsed;
 latency numbers from earlier runs (always 10 new tokens) are not directly comparable to new runs.

### LRA Evaluation
- **LRA text (IMDb)**: Works with classification head (55-89% accuracy).
- **LRA listops**: Cannot be learned by classification head (stays at random ~10% even with
  2000 train samples / 10 epochs). Few-shot generative eval also fails (16% with 3-10 shots).
  Listops requires recursive computation that a frozen Llama model can't learn from limited data.

### Model Config
- Model: DeepSeek-R1-Distill-Llama-8B
- `max_position_embeddings`: 131072 (128K)
- `original_max_position_embeddings`: 8192
- `rope_scaling`: factor 8.0, llama3 type
- GPU: H100 40GB MIG partition
- Dense attention works through 128K (no OOM, 100% accuracy)

## Build & Run Commands
```bash
# Activate environment
source /scratch/$USER/r1-venv/bin/activate
export HF_HOME=/scratch/$USER/hf-cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# RULER generative eval (zero-shot)
python -m bigger_bird.eval.ruler_llama.run_generative --task niah --exp 0 --seq 4096 --depth 0.5 --eval-samples 128 --max-examples 30

# LRA classification eval
python -m bigger_bird.eval.lra_llama.run --task listops --exp 0 --seq 1024 --size lra-report

# LRA listops generative eval (few-shot)
python -m bigger_bird.eval.lra_llama.run_generative_listops --exp 0 --seq 1024 --shots 5 --eval-samples 128 --max-examples 30

# Rebuild dashboard and durable diagnostics
python archive/scripts/build_dashboard.py
cat archive/benchmarks/dashboard_build.log
```

## Slurm
- Partitions: `gpubase_bygpu_b1` (3h), `gpubase_bygpu_b5` (7h), `gpubase_bygpu_b2` (12h)
- GPU: `nvidia_h100_80gb_hbm3_3g.40gb:1`
- Account: `def-guerzhoy`

## Modal (full H100) R&D harness — `bigger_bird/runtime/app.py`
- Workspace profile: activate the appropriate Modal workspace (`modal profile activate ...`). GPU functions need a payment method on file (credits are used first).
- Volume `bb-vol`: weights at `/vol/models/DeepSeek-R1-Distill-Llama-8B` (`modal run bigger_bird/runtime/app.py::download`), results at `/vol/results/<tag>.json`.
- Run any module on an H100: `modal run [--detach] bigger_bird/runtime/app.py --module bigger_bird.eval.eval_niah --args "--arm vs --attn '{...}' --bytes 512000 --n 6 --tag x"`.
  CPU-only (no GPU billing needed): `BB_GPU=none modal run bigger_bird/runtime/app.py::run_cpu --module experiments.prefill.check_prompts`.
- Verify before long runs: `experiments.prefill.selfcheck` (kernel vs exact attention, wrapper parity), `experiments.prefill.kernelcheck` (128K, large budgets).
- `bigger_bird/eval/niah.py` reproduces the CCDB Round 4 prompts token-for-token (checked against `bigger_bird/eval/manifests/`).
- Pull results + rebuild charts/tables: `python experiments/prefill/report.py` → `experiments/prefill/RESULTS.md`, `experiments/prefill/figures/`; deck in `docs/deck/`.
- CUDA-graph decode (Llama, batch 1, greedy): `bigger_bird/attention/graph_decode.py`; `--graph` in `bigger_bird.eval.eval_niah` and
  `experiments/exp_20_sota_long_context/run.py`. Prefill is unchanged; decode replays a captured one-token step
  over fixed buffers (v3 at ~128K on an H100: 25.5 -> 15.1 ms/token; v3 + eviction 11.4 ms/token, 32.6 GB peak).
  Tokens match HF `generate`; check with `experiments.prefill.graphcheck` (dense_rd / vs / vs + eviction, `--cpu-embed` ok).
  Not with `--kv-int8`. Without eviction, prefill writes straight into the decode buffers (no second cache copy).
- Manual decode loops after `kv_evict` must pass `position_ids`: the evicted cache is shorter than the prompt, so
  HF's default (cache length) gives decoded tokens wrong RoPE positions. exp 20's loop did not until Oct 30 2026:
  earlier `bb_v3_evict` rows have wrong `gen_ids` (accuracy and decode timing are unaffected; letters come from the
  prefill logits). HF `generate` (eval_niah) and `--graph` are correct.
- Cross-layer route reuse (exp 21) and per-layer KV eviction cannot be combined: eviction keeps a different token
  set in every layer and KV head, so a cache slot means a different token in each, and route indices shared across
  layers / remapped heads read the wrong tokens (H100, 128K: 0/6). Any layer-sharing idea needs every layer's
  cache to hold the same tokens at the same slots (e.g. one kept set chosen once for all layers).
- The first read of a file on `bb-vol` can take 2 to 3 s. In Stage W that was half the wall time of a GPU run over 2,000 small prompt
  files. Read the next prompts ahead in a second thread or process, so that the GPU does not wait.
- Do not write logs inside the repo tree while `modal run` builds (mount changes abort the build); `.local/logs` is excluded from the image.
- Default kernel (Dec 13 2026): `kernel_impl="v8"` (`bigger_bird/kernels/bigger_bird_flash_v8.py`): FlashAttention-3 runs the window
  band (causal, window_size=(W-1,0), query chunks of 256K so 4M fits), a Triton kernel runs sink + routed keys (v7's
  compacted loop) and merges both softmaxes exactly into Q's buffer. Equal to v7 to BF16 rounding (max 0.0039).
  H100 attention per layer vs v7: 128K 1.74x, 1M 1.65x (fixed) / 1.51x (sqrt), 4M 1.62x / 1.70x. Prefill vs v7:
  ~127K 6.59 -> 5.66 s (1.16x), 1M UltraLong 51.3 -> 44.2 s fixed (1.16x), 83.5 -> 65.6 s sqrt(n) (1.27x), same text.
  FA3 = prebuilt kernels-hub build `kernels-community/flash-attn3` (torch stable ABI, CUDA 13), imported straight from
  the HF cache; without Hopper + FA3, v8
  runs v7 with a warning. Earlier default:
  `kernel_impl="v7"` (`bigger_bird/kernels/bigger_bird_flash_v7.py`: v6 + routed K/V compacted per head,
  routed tiles past each query tile's window skipped; bit-identical to v6), block_m 64, no TMA. H100 (Trillium):
  ~127K end to end 8.20 -> 6.61 s prefill (1.24x over v3, same tokens); 1M UltraLong-4M lean prefill + eviction, 2 prompts:
  fixed v3 61.9 -> 51.3 s (1.21x), sqrt(n) 115.5 -> 82.6 s (1.40x), same generated text, peak 43 / 47 GB.
  bm128 + TMA is slower than bm64 on the H100 (it was the B200 choice). Trillium 1M run:
  `sbatch --partition=compute experiments/prefill/scale_1m_trillium.sbatch` (model at `$SCRATCH/models/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct`).
- Prefill profile + fused kernels + FP8 prefill (Dec 19 2026, Trillium H100, ~127K tokens, default memory config).
  `experiments/prefill/prefill_profile.py` (`experiments/prefill/prefill_profile_trillium.sbatch`): v8 prefill 5.73 s = GEMMs 2.42 s (~730
  TFLOP/s) + sparse attention 1.59 s (FA3 band 1.45) + norms/RoPE/SiLU/other elementwise 1.26 s + routing/eviction 0.18 s
  + CPU embedding 0.17 s; dense_rd 16.65 s. MLP chunk 8192 costs only 0.15 s vs unchunked (24.1 vs 32.6 GB).
  `--fused` (`bigger_bird/kernels/fused_ops.py`, `bigger_bird/runtime/fused.py`: Triton RMSNorm, in-place RoPE, SiLU*up; HF's BF16 rounding,
  rounding done on the bits since a `.to(bf16).to(fp32)` round trip gets folded away): elementwise 1.26 -> 0.28 s,
  prefill 5.74 -> 4.90 s (1.17x), NIAH 5/5 exact, 4/5 identical tokens (RMSNorm sum order). `--fp8 w8a8`
  (`bigger_bird/runtime/fp8.py`: per-token FP8 activations x per-row FP8 weights, `torch._scaled_mm`): + 4.08 s (1.41x over v8),
  peak 24.1 -> 17.2 GB; `w8a8_fast` (fast accumulation) 3.89 s. Accuracy vs BF16 (`experiments/prefill/fp8_accuracy.py`, paired,
  218 items): w8a8 61.0 -> 62.4% (lcqa128k +2.2, lcqa64k 0, niah +3.3, multikey 0; 9 gains / 6 losses), w8a8_fast
  59.6% (multikey -5.0, lcqa128k -2.2): use w8a8 without fast accumulation. Profiler caveat: a reference cycle keeps
  ~9 GB (about one full-length K per layer) alive after a ~127K forward until Python's GC runs; the profiler now calls
  `gc.collect()` after each forward. eval_niah / exp 20 do not, so back-to-back prompts can carry it.
- Best all-sparse config (Oct 2026): `{"sink":64,"window":16384,"vertical":512,"exact_tail":256}` — 30/30 @~127K (depth .5 and .1)
  vs dense 28/30, 1.9x faster prefill. Exact tail and a small routed budget (256-512) are essential; larger budgets hurt.
- Default memory config (Oct 2026, `experiments/prefill/MEMORY_DEFAULTS.md`): that attention config plus
  `"kv_evict":true,"evict_pool":8,"evict_keep":16384` and `--mlp-chunk 8192 --cpu-embed --inplace-residual`; `--kv-int8` only if it doesn't fit.
  ~127K on a 40 GB A100: 20/20 single NIAH, peak 26.3 GB (38.1 GB without eviction).

### Decode speed (exp 22, Dec 2026, local RTX 3080 only)
- Stock graph decode (`bigger_bird/attention/graph_decode.StaticDecoder`) launches ~53 kernels per layer. Fused Triton step
  (`experiments/exp_22_decode_speed/`, 6 kernels/layer, every kernel at 92-95% of bandwidth on the 3080): 32-layer
  ms/token 36.1 → 31.5 (BF16, eviction cache), 29.7 → 22.4 (FP8). Lossless tree speculation (Token Recycling + prompt
  lookup, one CUDA graph): 21.1 ms/token BF16 (1.71x vs stock), 1.87-2.45 tokens/step measured with the real model.
  H100 effect is projected (8.8 → ~5 ms fused, ~2.5-2.9 ms with trees), not measured. Opt-in via
  `bigger_bird.attention.graph_decode.set_decoder_class`. Details: `experiments/exp_22_decode_speed/README.md`.
- Triton folds `x.to(bf16).to(fp32)` into neighbouring FMAs, dropping the BF16 rounding HF does (RoPE outputs then
  differ from HF in the last bit). Round with inline PTX `cvt.rn.bf16.f32` (`fused_kernels._bf`) when matching HF.
- FP8 E4M3 without FP8 hardware: `(b & 0x7F) << 7 | (b & 0x80) << 8` read as FP16 is exactly value / 256 for every
  finite code; fold the 256 into the row scale (FP8 GEMV 440 → 615-690 GB/s on sm86).

## Sparse Attention Experiments
- exp 0: Dense baseline (SDPA, causal)
- exp 1: DeepSeek top-k (head-shared top-k selection, TUNED: k=512, low_rank_dim=128) — PROMISING
- exp 2: Lightning Hybrid (local window + ELU linear attention, block_size=128)
- exp 3: Dynamic Globals (local window + learned gate global tokens, window=64, globals=16)
- exp 4: PBS (block-level top-k, block_size=64, num_blocks=2)
- exp 5: BiggerBird v1 (local MMR + global gate + teleports, window=64, local_k=32, globals=16)
- exp 6: DeepSeek PBS (block routing + top-k refinement, block_size=32, num_blocks=4, top_k=64)
- exp 7: Layer Adaptive (layer-adaptive top-k: k_early=192, k_mid=64, k_late=32)
- exp 8: Token drop (drop 30% of tokens after layer 3)
- exp 9: Attention Speculation (local window + anchors, window=64, anchors=4)
- exp 10: GQA Sparse (top-k with low-rank proxy, top_k=64)
- exp 11: NSA (3-branch: compressed + selected + sliding window, block_size=32, topk_blocks=4)
- exp 12: S2-HHST (strided block-sparse, shard_size=32, local_blocks=2, stride=16)
- exp 13: Dynamic context — input-adaptive routed budget. RULER default `budget_mode="length"`:
 k = clamp(N // tokens_per_key, 512, 4096) with N in tokens. RULER `--seq` counts characters
 (~3.6 chars/token), so "128K" is ~36K tokens and the default tokens_per_key=64 keeps k=512
 (10% at 128K); tokens_per_key=16 gives k≈2250 and 97%. `budget_mode="mass"`
 keeps per-head keys covering `mass` of the routing softmax. Always routes the first 4 tokens
 (attention sinks), dedupes routed keys inside the 256-token local window, and
 `num_route_queries` (default 1) routes on the max over the last N queries.
 tokens_per_key=16 is not yet swept at 4K-64K.
- exp 14: Token drop + DeepSeek top-k
- exp 15: BiggerBird (block-mean routing, fragment_size=64, max_k=512, globals=8)
- exp 18: Confidence-gated multi-resolution attention (local window + low-rank causal linear branch + head-shared routed global correction; optimized Triton inference kernels, validation in progress)
- exp 20: Real long-context benchmarks (`experiments/exp_20_sota_long_context/`): LongBench v2 (503, incl. code repo QA),
 InfiniteBench Code.Debug (394), LongCodeBench LongCodeQA 32K/64K/128K (281). Arms run paired in one process:
 `dense` (HF SDPA), `bb_v3` (the final `vs` config), `bb_v3_evict` (+ PR #19 KV eviction; same answer letter as
 bb_v3, lower memory). No-CoT letter scoring after an empty think block; tracks acc, letter probs, prefill s,
 decode ms/tok, peak GB. Short code benchmarks (LCC, RepoBench, HumanEval) are pointless here: < 16K tokens means
 bb_v3 == dense by construction (window 16384). A100 40GB fits 120K prompts with `--mlp-chunk 8192` (dense peak
 ~39 GB); without eviction both arms peak equally (full KV cache). `bigger_bird/kernels/bigger_bird_flash.py` lengths/strides/window are
 runtime args since exp 20 (previously every new prompt length recompiled, ~2 s, incl. the exact tail which passes
 window=n); outputs bit-identical, speed within ±5%.
 STATUS (2026-10-12): A100 pilot only (481 paired: all LongCodeQA + 100 Code.Debug + 100 LongBench v2; no significant
 acc change, 1.47x prefill at ~117K, -30% peak with eviction). NOT done: 294 Code.Debug + 403 LongBench v2 items.
 Plan: full rerun on Modal H100 via `experiments/exp_20_sota_long_context/run_h100.sh h100_130k` (~10-12 H100-h);
 see the exp 20 README "What is left to run".
