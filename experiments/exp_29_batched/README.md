# Exp 29: batched decode for long-context throughput

Batch-1 decode reads all ~8-16 GB of weights for every token, so it is capped at a few hundred tokens/s on any GPU.
Aggregate throughput only grows by sharing one weight read across many sequences. This experiment adds a batched
fused decode step, where B independent sequences each have their own ragged KV cache (BF16 or 4-bit TurboKV), and a
planner for one H100. The planner answers how many sequences fit and what aggregate tokens/s they reach. Status:
Dec 17 2026. Measured on an RTX 3080 (10 GB, shared). No H100 run.

## Summary

- **Batched step** (`batched_kernels.py`, `batched_decode.py`). The batch-1 step is exp 22's fused step with every
  GEMV turned into a tensor-core dot over all B rows. Each weight tile is loaded once per step. Attention is split-K
  per sequence, with that sequence's own length and split size, over BF16 K/V or 4-bit codes. It runs as one CUDA
  graph for a fixed (B, capacity). The step uses 8 kernels per layer for BF16 and 10 for 4-bit.
- **Exact.** Batch 4 with ragged lengths gives bit-identical tokens, caches and residual streams to 4 separate
  batch-1 decoders. Graph replay equals eager. The PyTorch backend equals HF `generate` token for token. Triton tokens
  are the reference argmax or a BF16 near-tie (13 tests, below).
- **Weight streaming is flat in B.** Every GEMM kernel runs at 680-710 GB/s (~92% of the 3080's peak) at B = 1, 4 and
  16 alike. Batch 1 equals exp 22's fused step (0.651 vs 0.652 ms/layer).
- **3080, 32 layers (extrapolated), B = 1 → 16:** at 4K tokens per sequence, BF16 KV 45 → 473 tok/s (10.5x) and
  4-bit 44 → 588 tok/s (13.4x). At 16K, BF16 41 → 230 tok/s (5.7x) and 4-bit 42 → 419 tok/s (9.9x). Step time
  follows a bytes model within 7% in all 20 configurations.
- **H100 projection** (bytes model, FP8 weights, not measured). Batch-1 and batched figures use the same fused step.

  | Setting | B=1 tok/s | B_max | Throughput at B_max | x vs B=1 |
  |---|---|---|---|---|
  | 128K evicted (32.8K kept), BF16 | 189 | 16 | 531 | 2.8x |
  | 128K evicted, 4-bit | 232 | 62 | 1,348 | 5.8x |
  | 128K evicted, 4-bit + landmark sparse* | 268 | 58 | 6,156 | 23x |
  | 128K full, BF16 | 99 | 4 | 136 | 1.4x |
  | 128K full, 4-bit | 159 | 16 | 346 | 2.2x |
  | 128K full, landmark* | 260 | 15 | 2,160 | 8.3x |
  | 1M, BF16 | (137 GB per sequence: does not fit) | | | |
  | 1M, 4-bit | 40 | 2 | 43 | 1.1x |
  | 1M, landmark* | 201 | 1 | 201 | 1.0x |

  \*Landmark sparse (exp 24) is in the planner only. These kernels do not implement its selection yet.

  Against the measured stock H100 batch-1 decode (8.8 ms/token = 114 tok/s, exp 21, 128K evicted), the best
  configurations are about **12x** (evicted, 4-bit, B=62) and about **54x** (evicted + landmark, B=58). **100x is
  not reachable on one 80 GB H100 with these KV formats.** At B_max, KV memory caps B, and the KV read per step costs
  more than the weight read. Throughput rises with B all the way to B_max, so the best B is always B_max.

## Why throughput saturates

A step reads the weights once (8 GB in FP8) plus every sequence's KV. The "knee" is the B at which KV reads equal the
weight read. Above it, adding sequences barely raises tokens/s.

| Per sequence (H100) | KV stored | KV read per step | knee B |
|---|---|---|---|
| 128K evicted, BF16 | 4.6 GB | 4.4 GB | 1.8 |
| 128K evicted, 4-bit | 1.2 GB | 1.1 GB | 7 |
| 128K evicted, landmark | 1.25 GB | 0.17 GB | 48 |
| 128K full, 4-bit | 4.5 GB | 4.4 GB | 1.8 |
| 1M, 4-bit | 35.5 GB | 35 GB | 0.2 |

Dense attention at long context is KV-bound from B=1 or 2 onward, so batching alone buys little. It pays off once the
per-sequence read is small (landmark / sparse selection), and the memory cap then decides B. This is the
MagicDec / ShadowKV regime. With the cache stored in 4-bit and read sparsely, the remaining limit is HBM capacity.
Beyond that, KV would have to move off the GPU (ShadowKV keeps it on the CPU and fetches selected chunks).

Speculation (16-node tree, 1.87 tokens per step from exp 22) helps when B is small (1M: 1.9-2x). At large B it hurts
in this model. B x T rows of attention over 33K tokens become compute-bound (16 x 62 rows: ~36 ms of attention FLOPs per
step at 50% MFU), and the weight read is already amortized. A smaller tree, or none, is best at large B. Batched
tree verification is not implemented here.

## 3080 measurements

`bench.py`: real 8B layer shapes (random weights; timing does not depend on values), 1, 2 and 4 layers per CUDA-graph
step. ms/step = fixed + L x per_layer is fitted and evaluated at 32 layers. Each sequence holds n tokens. Min over 5x20
replays.

n = 4,096 tokens per sequence (`experiments/exp_29_batched/results/bench_4k.json`):

| KV | B | ms/layer | ms/step (32 L) | tok/s | x vs B=1 | bytes model |
|---|---|---|---|---|---|---|
| exp 22 fused (batch 1) | 1 | 0.652 | 22.3 | 45 | | |
| BF16 | 1 | 0.651 | 22.3 | 45 | 1.00 | 1.00x |
| BF16 | 2 | 0.676 | 23.1 | 87 | 1.93 | 1.01x |
| BF16 | 4 | 0.724 | 24.6 | 162 | 3.62 | 1.01x |
| BF16 | 8 | 0.825 | 27.9 | 287 | 6.40 | 1.01x |
| BF16 | 16 | 1.012 | 33.8 | 473 | 10.54 | 1.00x |
| 4-bit | 1 | 0.664 | 22.7 | 44 | 1.00 | 1.05x |
| 4-bit | 2 | 0.678 | 23.1 | 86 | 1.96 | 1.05x |
| 4-bit | 4 | 0.693 | 23.7 | 169 | 3.84 | 1.05x |
| 4-bit | 8 | 0.732 | 24.9 | 321 | 7.30 | 1.05x |
| 4-bit | 16 | 0.804 | 27.2 | 588 | 13.36 | 1.04x |

"bytes model" = measured / predicted per-layer time, with weights and BF16 KV at 92% of 760 GB/s and 4-bit KV at 60%
(`planner.py --bench`). The fixed part (1.47 ms) is mostly lm_head (1.05 GB in BF16, 1.53 ms at B=1 and B=16 alike).

n = 16,384 tokens per sequence (`experiments/exp_29_batched/results/bench_16k.json`):

| KV | B | ms/layer | ms/step (32 L) | tok/s | x vs B=1 | bytes model |
|---|---|---|---|---|---|---|
| exp 22 fused (batch 1) | 1 | 0.722 | 24.6 | 41 | | |
| BF16 | 1 | 0.722 | 24.6 | 41 | 1.00 | 1.00x |
| BF16 | 2 | 0.816 | 27.6 | 73 | 1.78 | 1.00x |
| BF16 | 4 | 1.023 | 34.2 | 117 | 2.87 | 1.02x |
| BF16 | 8 | 1.394 | 46.1 | 174 | 4.27 | 1.00x |
| BF16 | 16 | 2.127 | 69.5 | 230 | 5.66 | 0.98x |
| 4-bit | 1 | 0.692 | 23.6 | 42 | 1.00 | 1.05x |
| 4-bit | 2 | 0.722 | 24.6 | 81 | 1.92 | 1.03x |
| 4-bit | 4 | 0.786 | 26.6 | 150 | 3.55 | 1.01x |
| 4-bit | 8 | 0.915 | 30.7 | 260 | 6.14 | 0.99x |
| 4-bit | 16 | 1.148 | 38.2 | 419 | 9.89 | 0.93x |

At 16K the BF16 KV read (67 MB per sequence and layer) overtakes the weights (436 MB per layer) at B ≈ 7, so BF16
gains only 5.7x by B=16. 4-bit reads 4x fewer KV bytes and keeps scaling (9.9x). This is the knee effect the planner
predicts for the H100.

## Kernels

Per layer: `rmsnorm` → `qkv_rope` → attention → `o_residual` → `rmsnorm` → `gate_up` → `down_residual`. Head:
`rmsnorm` → `head_argmax` → `finish`.

- **GEMMs.** A program owns BN output rows and loops over K. It loads a [BN, BK] weight tile once and multiplies it
  against the [BP, BK] activations of all sequences with `tl.dot`, where BP = max(16, next_pow2(B)) pads the
  tensor-core M dimension. Products of BF16 weights and BF16 activations are exact in FP32, so results differ from
  exp 22's FMA GEMV only in summation order. The batch dimension adds nothing to the per-row summation order, which is
  why batch B equals batch 1 bit for bit. FP8 E4M3 weights convert exactly to BF16 tiles (exp 22's bit trick on
  sm80/86, hardware conversion on sm89+). The row scale applies after the dot.
- **RMSNorm** is a separate kernel (one program per sequence). Exp 22 recomputes it inside every GEMV program, which
  would re-read B x K activations per program. This costs 2 extra launches per layer (~13 us on the 3080 at B=1).
- **Attention (BF16).** One program per (sequence, KV head, split). The G = 4 query heads of the KV head are the
  dot's rows. The split length is ceil((len_b + 1) / SPLITS), rounded up to BN, so a 1K and a 16K sequence both use
  every split and the kernel reads only each sequence's own length. SPLITS is fixed per (B, capacity) at enough
  programs for ~4 per SM.
- **Attention (4-bit).** `_turbo_prep`, one program per (sequence, KV head), rotates the 4 query rows and quantizes the
  new k and v (y = x·R, norm, count of codebook edges below, nibble packing; the same codes as
  `TurboQuantizer.encode` up to FP32 summation order). `_turbo_partial` is exp 23's prefix kernel (FP16 magic-number
  unpack, codebook folded into per-key scalars) with a batch dimension and per-sequence length. The merge is followed
  by `_unrot` (o·R^T, chunked over K to keep the 128x128 rotation out of registers).
- **State** (lengths, positions, tokens, step counters, outputs, the residual stream) is per row in GPU tensors.
  `finish` writes each row's next embedding into the residual buffer, so graph replays need no host work.

Pitfall found on the way: `torch.linalg.qr` returns a column-major Q. A kernel indexing `rot` as row-major silently used
R^T. Attention is invariant to any orthogonal rotation applied consistently, so the decode tests could not catch it.
Only the direct encode-vs-`TurboQuantizer` test did. `Quantizer.rot` is now made contiguous and `turbo_prep` asserts it.

## Files

| File | What |
|---|---|
| `batched_kernels.py` | Triton kernels and launch helpers; `Launch` holds block sizes from the 3080 sweep |
| `batched_decode.py` | `BatchedDecoder(model, B, capacity, kv="bf16" or "turbo4", backend="triton" or "torch")`: `load(b, cache, prompt_len, first_token)`, `fill_random`, `step`, `capture`, `run`, `generated(b)`; `Quantizer` (TurboKV 4-bit without the Triton import) |
| `planner.py` | H100 memory planner and bytes/FLOPs model; `--bench` checks it against `bench.py` output |
| `bench.py` | tok/s vs B on layer slices; `--tune` sweeps GEMM block sizes inside CUDA graphs |
| `tests/test_exp29_batched.py` | 7 CPU tests + 6 CUDA tests |
| `experiments/exp_29_batched/results/` | `bench_4k.json` / `bench_16k.json` (+ `.log`), `tune2.log`, `planner.json` |

```
python3 -m pytest tests/test_exp29_batched.py -q                     # CPU: torch backend, planner; CUDA: all 13
python -m experiments.exp_29_batched.bench --kv fused1,bf16,turbo4 --n 4096 --batches 1,2,4,8,16 --out x.json
python -m experiments.exp_29_batched.bench --tune
python3 -m experiments.exp_29_batched.planner --out experiments/exp_29_batched/results/planner.json
python3 -m experiments.exp_29_batched.planner --bench experiments/exp_29_batched/results/bench_4k.json
```

## Not done / open

- **No H100 run.** Every H100 number is the bytes model. The 3080 validates the model's shape (0-5%), not the H100
  constants: 80% bandwidth for weights and BF16 KV, 50% for 4-bit KV, 2.5 us per launch, FP8 weights read at 8 GB.
  The decisive H100 checks are the 4-bit attention efficiency at large B and whether the FP8 dot path keeps ~80% of
  3.35 TB/s.
- **Landmark-sparse selection** is not in the batched kernels. The planner shows it is the only path to more than
  ~10x at 128K, so a batched gather-attention over selected chunks (exp 24) is the next step.
- **Batched tree verification** (B x T rows) is not implemented. The planner suggests it matters only at small B.
- **Serving pieces**: no continuous batching (finished rows keep stepping), no paged KV (each row has a fixed
  capacity), no batched prefill. Prefill is per sequence (an HF forward) followed by `load`.
- **FP8 on Hopper**: the FP8 tile is converted to BF16 before the dot. A native FP8 x FP8 dot would need FP8
  activations, which changes numerics. Not needed while weight streaming stays memory-bound (B << ~300).
- The 4-bit attention kernel reaches ~60% of bandwidth on the 3080 against ~92% for BF16. The unpack ALU work is
  the likely cause (not profiled further).
