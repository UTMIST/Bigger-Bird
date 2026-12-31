# Exp 22: decode speed per token (batch 1, frozen config)

Goal: find the decode bottleneck of the frozen config (`{"sink":64,"window":16384,"vertical":512,"exact_tail":256}`,
dense decode over the cache, with and without KV eviction) and make decode faster without changing outputs.

All measurements are local (RTX 3080 10 GB, WSL, shared with the Windows desktop), no Modal. Status: Dec 5 2026.

## Summary

| Change | What it does | Effect (RTX 3080, 32 layers) | Exact? |
|---|---|---|---|
| Fused decode step (`fused_kernels.py`, `fused_decode.py`) | 6 Triton kernels per layer instead of ~53 | BF16: 36.1 → 31.5 ms/token (eviction cache), 57.5 → 52.3 (full 128K). FP8: 29.7 → 22.4, 50.4 → 42.9 | Greedy tokens = stock / HF `generate` (tests) |
| Exact software FP8 decode | E4M3 bits shifted into an FP16 pattern = value / 256 (exact for every code) | FP8 GEMVs 440 → 615-690 GB/s on sm80/86 (no FP8 hardware) | Bit-exact dequantization |
| Tree speculative decoding (`tree_kernels.py`, `tree_decode.py`) | Verifies a 16-40 node draft tree per step; drafts from Token Recycling + prompt lookup, all on the GPU in one CUDA graph | BF16: 31.5 → **21.1 ms/token** (eviction), 52.3 → **34.8** (full 128K): **1.71x / 1.65x vs stock** | Lossless greedy (teacher-forced check: every token is the reference argmax or a BF16 near-tie) |

Measured acceptance with the real model (R1-Distill-Llama-8B, greedy, local 4-bit): 1.87 tokens per verify step
(16-node tree), 2.16 (24 nodes), 2.45 (40 nodes) on reasoning / code / document prompts.

Projected on the H100 (not measured, see "H100 projection"): v3 + eviction 8.8 → ~4.7-5.4 ms/token with the fused
step, ~2.5-2.9 ms/token with tree speculation; v3 full cache 12.5 → ~7.9-9.1 and ~4.4-5.3 ms/token.

## 1. Where the time goes (stock graph decode)

`bigger_bird/attention/graph_decode.StaticDecoder` (CUDA graph over HF modules). Per-kernel microbenchmark of one layer at
Llama-8B shapes, each op captured alone in a CUDA graph, min of 5 trials (`bench_kernels.py`, RTX 3080, 760 GB/s spec):

| One layer, BF16, 32,832 cached tokens | stock | fused |
|---|---|---|
| RMSNorm + q/k/v + RoPE + cache write | 131.9 us (382 GB/s) | 75.6 us (666 GB/s) |
| attention (split-K + merge) | 220.3 us | 197.2 us (682 GB/s) |
| o_proj + residual | 56.4 us | 50.1 us |
| MLP (norm, gate/up, SiLU, down, residual) | 548.6 us | 334.3 + 168.8 us (~700 GB/s) |
| **layer total** | **957 us** | **826 us** |
| lm_head + argmax (once per token) | 1565 us | 1568 us |
| kernels per layer | 53 | 6 |

At 131,072 cached tokens: layer 1517 → 1388 us (attention 784 → 759 us). FP8 weights: layer 766 → 536 us.

Findings:
1. The stock step launches ~53 kernels per layer (~1,700 per token). HF RMSNorm is 7 kernels, RoPE ~12, the split-K
   merge ~10, plus casts and residual adds. In a CUDA graph each still costs ~2-3 us, independent of GPU speed. On the
   3080 that is ~15% of a layer. On the H100, where a layer's bytes take only ~120 us, it is about half the step: the
   measured stock H100 numbers (8.8 / 12.5 ms/token) imply ~120 us of non-bandwidth time per layer (see projection).
2. cuBLAS runs the small q/k/v GEMVs at 1/3 of bandwidth (k/v have only 1,024 rows).
3. After fusion every kernel runs at 92-95% of the 3080's bandwidth: the step is at the memory roofline. Further
   gains need fewer bytes per token (FP8 / INT4 weights, smaller KV) or more tokens per pass over the weights
   (speculation).
4. lm_head (1.05 GB in BF16) is 5-8% of the step. It is read once per step, so speculation amortizes it too.

## 2. Fused decode step

`FusedDecoder` has the same interface and state as `StaticDecoder` (load / feed / capture / run / generate / rewind).
Per layer: `qkv_rope` (RMSNorm recomputed per program from the residual stream, [q;k;v] GEMV, RoPE, q to a buffer,
k/v straight into the cache slot), `attn_partial` (split-K flash-decoding, contiguous vectorized K/V loads, 4 query
heads per K/V tile), `attn_merge`, `o_residual`, `gate_up` (RMSNorm, both GEMVs, SiLU*up), `down_residual`. Then
`head_argmax` + `finish` (global argmax, step bookkeeping, next token's embedding into the residual buffer, so
replays need no host work). q/k/v and gate/up weights are concatenated once and the HF modules become views:
no extra weight memory.

Rounding follows HF at every BF16 rounding point (norm output, RoPE products, SiLU, gated product, residual adds).
Triton folds `.to(bf16).to(fp32)` into neighbouring FMAs, which silently dropped HF's roundings in RoPE. The kernels
round with an opaque `cvt.rn.bf16.f32` instead (`_bf`). Layer-0 K/V are now bit-identical to HF. Logit error vs an
FP32 reference equals the stock path's (~0.1).

FP8 (`bigger_bird.runtime.fp8` weights, one scale per row): on GPUs without FP8 hardware (A100, RTX 30xx) the old decode
was ALU-bound. `(b & 0x7F) << 7 | (b & 0x80) << 8` reinterpreted as FP16 is exactly value / 256 for every finite
E4M3 code, subnormals included, and the 256 folds into the row scale. On H100 the hardware conversion is used.

## 3. Speculative decoding (lossless, model-free)

A step feeds the current token plus a draft tree (T nodes) in one forward. Each node attends to the cache and its
tree ancestors (64-bit ancestor masks). The step accepts the longest root path whose tokens equal the model's own
greedy predictions and emits it plus one more token. Accepted k/v are compacted into place across all layers by one
kernel, and the next tree is drafted, all inside one CUDA graph. The host only reads the output every few steps
(EOS check).

Drafters (no training, no draft model):
- **Token Recycling** (Luo et al. 2024): `A[v]` = top-8 tokens the model predicted after its latest verified
  occurrence of `v`. Every verified node is recycled, accepted or not, and `A` persists across prompts. Top-8 per node
  comes from the lm_head kernel itself (per-program top-k + reduction), so no logits are written. The tree expands
  `A` along a static template, best-first by measured rank probabilities.
- **Prompt lookup** (on the GPU): longest suffix match (<= 4 tokens) of the history against the prompt + output,
  latest occurrence. Found by a parallel search with an atomic max over (match length, position); the 8 following
  tokens become a chain branch. When siblings duplicate, acceptance takes the deepest branch.

Acceptance, measured with the real model (`spec_hf_eval.py`: HF + 4D tree mask, local NF4, greedy, same algorithm),
10 prompts (4 math, 3 code, 3 document QA/summaries of ~6K tokens), 512 tokens each:

| Draft tree | Nodes | math | code | doc | all |
|---|---|---|---|---|---|
| Token Recycling | 16 | 1.96 | 1.78 | 1.83 | **1.87** |
| TR (8) + prompt lookup (8) | 16 | 1.92 | 1.72 | 1.93 | 1.86 |
| TR (16) + prompt lookup (8) | 24 | 2.20 | 1.96 | 2.36 | **2.16** |
| TR (32) + prompt lookup (8) | 40 | 2.53 | 2.28 | 2.56 | **2.45** |

Prompt lookup alone, replayed offline on exp 21's logged ~103K-token summaries (H100, Nemotron): 1.28 tokens/step
(`spec_sim.py`). Summaries paraphrase more than they copy.

Cost of a verify step relative to the one-token fused step (RTX 3080, per layer): 16 nodes 1.19x (32K cache) /
1.33x (128K), 24 nodes 1.64x / 2.16x, 40 nodes 2.47x / 3.86x. With 16 query rows per K/V tile x 4 heads, attention
becomes compute-bound on the 3080 (~30 TFLOPS BF16 with FP32 accumulation). So 16 nodes is best there. An H100 has ~5x
more tensor throughput per byte of bandwidth, so 24-40 node trees should be close to free there (not measured).

## 4. Frozen config: decode ms/token

RTX 3080, measured on real-weight layer slices (`e2e_estimate.py`): t(L) = fixed + L * per_layer fitted over
L = 1, 2, 4 layers (min over repeats), evaluated at 32 layers. A full 8B model does not fit 10 GB in BF16. Every layer
has the same shapes and work per token, so this extrapolation is exact up to timing noise. Cache lengths for a ~128K
prompt: 32,832 = v3 + eviction (sink 64 + 16,384 kept + 16,384 window, the default memory config), 131,072 = v3
without eviction.

| Weights, cache | stock | fused | fused + tree (16 nodes, 1.87 tok/step) |
|---|---|---|---|
| BF16, eviction (32.8K) | 36.1 ms | 31.5 ms (1.15x) | **21.1 ms (1.71x)** |
| BF16, full (131K) | 57.5 ms | 52.3 ms (1.10x) | **34.8 ms (1.65x)** |
| FP8, eviction (32.8K) | 29.7 ms | 22.4 ms (1.33x) | 22.6 ms (1.31x) |
| FP8, full (131K) | 50.4 ms | 42.9 ms (1.17x) | 37.3 ms (1.35x) |

FP8 + tree is slow on sm80/86: the software-converted weight tiles go through registers before the tensor-core dot,
which defeats the load pipelining (1.27 ms/layer vs 0.65 for the one-token FP8 step). With native FP8 (H100) this
path is the same as BF16. On a 3080 / A100, use BF16 + tree or FP8 + fused.

## 5. H100 projection (not measured)

Calibration on the measured stock H100 numbers (exp 21 summary, graphs + FP8, same architecture, ~103.5K-token
prompts): 8.8 ms/token with eviction (32.8K kept) and 12.5 ms/token without. The difference (290 MB more KV per
layer) gives ~2.5 TB/s effective. What remains is ~123 us per layer not explained by bytes (~53 kernels x ~2.3 us),
the overhead the fused step removes.

Fused step: bytes at 2.5-2.9 TB/s (75-87% of 3.35 TB/s; these kernels reach 92% on the 3080) plus ~6 x 2.5 us per
layer, plus lm_head:
- v3 + eviction: 8.8 → **~4.7-5.4 ms/token** (1.6-1.9x)
- v3 full cache (~103K): 12.5 → **~7.9-9.1 ms/token** (1.4-1.6x)

Tree speculation (24 nodes, 2.16 tok/step measured; verify step assumed 1.15-1.25x the one-token step since the
H100 has the compute headroom): v3 + eviction **~2.5-2.9 ms/token** (3.0-3.5x vs stock), full cache
**~4.4-5.3 ms/token** (2.4-2.8x).

Validating this needs an H100 run (`bench_step.py`, `e2e_estimate.py`, `check_tree.py` on Modal, ~15 min).
Not run: Modal credits need approval.

## 6. Opt-in EAGLE-3 hybrid drafter: measured, shelved for long context

**Verdict (Dec 17 2026, 1x H100 on Fir, BF16, v3 + eviction, 3 prompts per length, 256 new tokens):** not worth it
for Bigger Bird's long-context target, so it stays off by default. Tokens per verify step (totals over prompts;
results and log in `experiments/exp_22_decode_speed/results/fir_h100/`):

| Context | TR + PLD | EAGLE-3 | Hybrid | EAGLE-3, drafter KV capped at 2048 | Hybrid, capped |
|---|---|---|---|---|---|
| short | 2.74 | 4.13 | 4.59 | 4.13 | 4.59 |
| 8K | 3.49 / 2.79 | 1.73 | 4.30 | 3.49 | 5.24 |
| 32K | 3.02 | 1.14 | 4.27 | 3.48 | 4.90 |
| 128K | 5.28 / 4.97 | 1.18 | 4.47 | 4.09 | 4.90 |

(TR + PLD was run in both jobs; where they differ, both are shown.)

- Uncapped, the EAGLE-3 head collapses beyond its 2K training window (1.1-1.7 tok/step), as OWL (arXiv 2510.07535)
  reported. Capping its KV to 2048 tokens (`--eagle-max-kv 2048`) restores 3.5-4.2.
- Even capped, it only helps at <= 32K (hybrid ~1.5-1.9x the tokens/step of TR + PLD). At 128K, prompt lookup alone
  already reaches ~5 and the hybrid adds nothing. 1M was not run.
- Lossless check (`diag_lossless.py`, `fir_h100/diag_lossless.json`): every divergence from token-by-token greedy
  sits at an exact BF16 logit tie (margin 0) or one BF16 step (0.125), and TR + PLD diverges at the same positions.
  So these are near-ties from batched verification shapes, not a verification bug.
- Long-context drafting is pursued instead with self-speculation from a sparse view of the target's own cache
  (`experiments/exp_25_self_spec/`).

`eagle3.py` integrates a pretrained EAGLE-3 draft head (`yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B`: 1 Llama
layer, `fc` from `3 * 4096 -> 4096`, `draft_vocab_size = 32000` with additive `d2t` mapping, tapping target hidden
states immediately before layers `(2, L // 2, L - 3)` = `(2, 16, 29)` per SafeAILab/EAGLE `cnets.py` and
`modeling_llama_kv.py`) as an opt-in drafter in `TreeDecoder(..., eagle=drafter)`.

- **Hybrid tree (SuffixDecoding / HOWL style)**: the EAGLE-3 dynamic draft tree is merged with the existing Token
  Recycling template and prompt-lookup chain into a single deduplicated trie (`<= 64` nodes, `build_hybrid_tree`),
  reserving slots for Token Recycling and prompt lookup so a weak EAGLE draft cannot fall below the model-free
  baseline. Greedy target verification stays lossless.
- **CUDA graph + prefill tapping**: when `eagle=None` (default), `TreeDecoder` is unchanged. When `eagle` is passed,
  the target verify pass (including the 3-layer hidden-state copies into `tap_h`) stays captured as one CUDA graph,
  and EAGLE-3 + TR + PLD drafting updates the tree tensors between verify replays. Prefill tapping uses forward
  pre-hooks (`HiddenStateTap`, streaming through `fc` slices so `bigger_bird.runtime.inplace_residual` cannot alias and 128K
  prefill does not retain all 32 layers); for `kv_evict=True` with `graph_prefill`, wrap prefill in
  `eagle_prefill_tap(model, eagle)`.
- **Decision depends on long-context GPU measurement (do not assume 5–6 tok/step)**:
  OWL (arXiv 2510.07535) measured the Llama-3.1-8B EAGLE-3 drafter at only **1.28 tokens/step** on 4K–64K inputs
  because the checkpoint was trained on 2K windows (`max_position_embeddings = 2048`, `rope_theta = 10000`), and
  independent short-context re-runs report ~2.8–4.7 rather than the 6+ in the paper. Whether EAGLE-3 adds net speed
  at 8K / 32K / 128K over Token Recycling + prompt lookup (~2.16 tok/step, zero draft-model cost) — and whether
  capping the drafter's KV window (`--eagle-max-kv 2048`) helps — must be measured first with `spec_eagle3_eval.py`:
  - **Keep / invest further** (e.g. fused Triton EAGLE-3 step) only if `hybrid` beats `tr_pld` at 32K–128K by enough
    to pay for the extra 1-layer draft rollouts (~5–10% of a verify step).
  - **Otherwise** stay on model-free Token Recycling + prompt lookup (or pivot to multi-query `turbo_decode.py` /
    self-speculation).

Run the paired 8K / 32K / 128K acceptance check on Modal H100 (not yet run; requires GPU approval):

```bash
modal run bigger_bird/runtime/app.py --module experiments.exp_22_decode_speed.spec_eagle3_eval \
    --args "--lengths 8k,32k,128k --include-short --n-docs 3 --max-new 256 --v3 --evict --verify-lossless --out /vol/results/exp_22_decode_speed/eagle3_accept.json"
```

## 7. Correctness

- `tests/test_exp22_eagle3.py` (tiny random 8-layer Llama, **CPU**): verifies `(2, L // 2, L - 3)` hidden-state
  tapping vs HF `output_hidden_states=True` (including streaming `fc` projection and `inplace_residual` safety),
  additive `d2t` token mapping and `pytorch_model.bin` / `model.safetensors` loading, EAGLE-3 draft-tree parent /
  ancestor-mask invariants (including tied logits and dynamic RoPE beyond `max_position_embeddings`), hybrid trie
  deduplication/fallback, and exact bit-identical greedy output vs HF `model.generate(do_sample=False)` for `tr_pld`,
  `eagle`, `hybrid`, weak/adversarial EAGLE, and sliding KV caps.
- `tests/test_exp22_decode.py` (tiny random Llama, CUDA): fused and tree decoders (BF16 and FP8) are greedy, checked
  by teacher-forcing the stock step along their output. `graph_generate` through the `set_decoder_class` hook
  reproduces HF `generate` exactly for stock, fused, tree, and `tree_eagle3` decoders.
- `check_fused.py` (real weights): layer-0 K/V bit-identical to HF; logit error vs FP32 equal to the stock path's.
- `check_tree.py` (real weights, 128 tokens): every emitted token is the reference argmax, apart from 2-3 BF16
  near-ties (logit gap 0.062). Free-running streams agree until the first near-tie.
- Bug found and fixed on the way: recycling an empty prompt-lookup slot (token -1) wrote 8 values before the start of
  `A`, into a neighbouring allocation.

## Files

| File | What |
|---|---|
| `model_slice.py` | First L layers of the real checkpoint, BF16, straight from safetensors |
| `bench_step.py` | Stock vs fused graph step per layer count + profile, fit to 32 layers |
| `bench_kernels.py` | Per-kernel microbenchmark (stock vs fused, BF16 / FP8), block-size tuning (`--tune`) |
| `fused_kernels.py`, `fused_decode.py` | Fused one-token step, `FusedDecoder` |
| `eagle3.py` | Pure-PyTorch EAGLE-3 drafter, 3-layer hidden-state tap, `d2t` mapping, hybrid trie, CPU/GPU HF verifier |
| `tree_kernels.py`, `tree_decode.py` | Tree verification, acceptance, compaction, Token Recycling + prompt lookup + opt-in EAGLE-3, `TreeDecoder` |
| `check_fused.py`, `check_tree.py` | Parity / speed checks on real-weight slices |
| `gen_traces.py`, `spec_sim.py`, `spec_tree_sim.py` | Greedy traces with top-k; offline drafter simulation |
| `spec_hf_eval.py` | Measured tree acceptance with the real model (HF, NF4) |
| `spec_eagle3_eval.py` | GPU acceptance benchmark: EAGLE-3 vs Token Recycling + prompt lookup vs Hybrid at 8K / 32K / 128K |
| `e2e_estimate.py` | 32-layer ms/token table |
| `experiments/exp_22_decode_speed/results/` | All result JSONs |

Use in the existing harness: `bigger_bird.attention.graph_decode.set_decoder_class(FusedDecoder)` (or a `TreeDecoder` factory)
before `graph_prefill` / `graph_generate`. Default behaviour is unchanged.

```bash
SCRATCH=~/scratch python -m experiments.exp_22_decode_speed.bench_kernels --n 32832,131072 [--fp8]
SCRATCH=~/scratch python -m experiments.exp_22_decode_speed.e2e_estimate --out e2e.json
SCRATCH=~/scratch python -m experiments.exp_22_decode_speed.check_tree --layers 2 --n 4096 --tokens 128 --sizes 7,15,31
SCRATCH=~/scratch BB_QUANT=nf4 python -m experiments.exp_22_decode_speed.spec_hf_eval --size 15 --pld --out x.json
python3 -m pytest tests/test_exp22_eagle3.py
pytest tests/test_exp22_decode.py
```

## Limits and next steps

- **H100 numbers are projections.** Run the three scripts above on an H100 before relying on them. That needs
  approval to use Modal credits.
- Not supported by the new decoders: exp 21 sparse decode layers (route reuse), the compressed (turbo) cache, INT8 KV.
  The tree decoder also needs the embedding table on the GPU (no `--cpu-embed`).
- Acceptance depends on the output: 1.9-2.5 tokens/step on reasoning / code / document answers. Paraphrasing
  summaries copy less from the prompt. Short no-CoT answers (letters) gain nothing.
- H100 next steps: autotune block sizes per GPU (the defaults are 3080-tuned), Programmatic Dependent Launch to
  overlap kernel tails, larger trees (40-64 nodes).
- FP8 + tree on sm80/86 needs a different GEMM path. INT4 weights would cut bytes again, but they are lossy.
