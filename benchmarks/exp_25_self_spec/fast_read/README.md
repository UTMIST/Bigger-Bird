# Exp 25: faster row-invariant causal read of the 4-bit TurboKV cache (H100)

Code: `experiments/exp_25_self_spec/fast_read.py` (`fast_causal_decode`, same contract as
`causal_kernel.causal_decode`). It is opt-in through `TurboSelfSpec(read_kernel="cuda")` or
`bench_turbo_self_spec.py --read-kernel cuda`. The default is still the Triton `causal_decode`.

Setup: Nemotron-8B-UltraLong-1M, FP8 weights, 32 layers, 32 query heads and 8 KV heads, head dim 128, one H100 80GB
HBM3 (Fir). Each microbench call is timed as a CUDA graph replay. Bytes counted = codes + norms of all 8 KV heads,
read once.

## Where the old kernel lost bandwidth

ncu, job 11572542, Triton `_causal_partial`, 1M tokens, T = 1 (`logs/fr-prof-11572542.out`):

- **Time and bandwidth.** 572 µs per layer, DRAM throughput 58% (1.94 TB/s).
- **Occupancy.** 254 registers per thread and 77.8 KB of dynamic shared memory per program. That allows 2 blocks
  per SM, 7.75 active warps per SM, and 12% achieved occupancy. 41.5% of issue cycles find no eligible warp.
- **Instruction count.** 312M warp instructions, about 37 per key per KV head. Triton moves the unpacked FP16
  tiles through shared memory into MMA operand layouts.
- **Wasted bandwidth.** Global loads use 16 of the 32 bytes in each sector, and shared stores have bank conflicts.
- **T = 5 to 8.** Each 16-row block re-reads the cache, so the call costs about 2x T = 1: 1168 µs at 1M.
- **Wrapper.** The graph-timed call is 598–602 µs, about 30 µs above the kernel.

## What changed (CUDA C++, mma.sync m16n8k16, sm_80+)

- **Copy pipeline.** cp.async in 3 stages of 128 keys each, with linear 16-byte copies. V is stored in shared
  memory in a layout that avoids bank conflicts on reads, and copies write it linearly from an
  inverse-permuted source.
- **Unpacking.** The 4-bit codes are unpacked directly into MMA B-operand registers using lop3 and the
  magic-number FP16 trick. The dimension orders are folded into `rot[:, qperm]` and `rot.T[operm]`, so there is no
  in-kernel permute and no shared-memory round trip.
- **KFOLD (default on).** Keys skip the magic-number fix-ups entirely. The k ≥ 8 half of each query MMA step is
  stored ÷16, and the per-row offset absorbs 1024·Σq. This saves 32 of about 370 instructions per 16-key group.
  Error is unchanged: ratio to the old kernel against FP32 is 0.79 to 1.03 over q scales 1, 4 and 16.
- **Softmax.** One online-softmax update per 32 keys. The ×1.0 rescale is skipped by a warp vote, masking runs
  only on boundary tiles, and psum comes from a ones-B MMA.
- **Occupancy.** 4 warps per 128-thread program, launch bounds (128, 3): 168 registers, no spills, 3 programs per
  SM. Splits = 2 waves, which is 99 splits on the H100. MINB = 4 was measured and is 1.4x slower (job 11581854).
- **More than 16 rows (T ≥ 5 at 4 query heads per KV head).** These run as extra 16-row programs launched next to
  each other. Their repeated reads of a split mostly hit L2: at 1M and T = 5, ncu shows 1.11 GB of DRAM reads,
  the same as T = 1, with a 50% L2 hit rate. This is 779 µs, against 979 µs for the 2-m-tile 256-thread program,
  which fits only one per SM.
- **Glue kernels.** The query rotation and the split merge plus un-rotation are two small CUDA kernels with
  chunked fixed-order sums: 4.5 µs and 8.6 µs at 1M, T = 1. The first version of these glue kernels cost about
  50 µs.
- **Row invariance by construction.**
  - Splits depend only on the cache capacity and the SM count.
  - The key partition is fixed, and every row runs the same instruction sequence whatever T is.
  - All FP32 operations use explicitly rounded intrinsics and the build uses `-fmad=false`.
  - Fully masked tiles are exact no-ops.

## Microbench: µs per layer (and GB/s), old Triton vs new CUDA (default build v8)

Source: `fast_read_microbench_h100_v8.json`, job 11592387. GB/s counts the cache bytes once. For T ≥ 5, each
16-row program re-reads its split, mostly from L2.

| context | T | old µs | old GB/s | new µs | new GB/s | speedup |
|---|---|---|---|---|---|---|
| 128K | 1 | 114.7 | 1207 | 90.8 | 1525 | 1.26x |
| 128K | 2 | 116.9 | 1184 | 93.1 | 1487 | 1.26x |
| 128K | 3 | 117.6 | 1177 | 94.6 | 1463 | 1.24x |
| 128K | 4 | 117.7 | 1176 | 96.3 | 1437 | 1.22x |
| 128K | 5 | 194.3 | 712 | 146.1 | 948 | 1.33x |
| 128K | 6 | 196.3 | 705 | 147.9 | 936 | 1.33x |
| 128K | 7 | 196.9 | 703 | 149.5 | 926 | 1.32x |
| 128K | 8 | 197.3 | 702 | 151.2 | 915 | 1.30x |
| 128K | 12 | 272.4 | 508 | 209.0 | 662 | 1.30x |
| 128K | 16 | 347.9 | 398 | 274.8 | 504 | 1.27x |
| 512K | 1 | 329.9 | 1678 | 242.1 | 2287 | 1.36x |
| 512K | 2 | 333.8 | 1658 | 244.5 | 2264 | 1.37x |
| 512K | 3 | 333.7 | 1659 | 246.6 | 2245 | 1.35x |
| 512K | 4 | 334.4 | 1656 | 248.3 | 2230 | 1.35x |
| 512K | 5 | 624.2 | 887 | 421.4 | 1314 | 1.48x |
| 512K | 6 | 625.9 | 885 | 423.4 | 1308 | 1.48x |
| 512K | 7 | 625.6 | 885 | 425.7 | 1301 | 1.47x |
| 512K | 8 | 624.6 | 886 | 427.9 | 1294 | 1.46x |
| 512K | 12 | 912.6 | 607 | 621.8 | 890 | 1.47x |
| 512K | 16 | 1198.5 | 462 | 822.4 | 673 | 1.46x |
| 1M | 1 | 608.7 | 1819 | 447.3 | 2475 | 1.36x |
| 1M | 2 | 611.3 | 1811 | 449.1 | 2466 | 1.36x |
| 1M | 3 | 610.5 | 1814 | 450.1 | 2460 | 1.36x |
| 1M | 4 | 611.1 | 1812 | 451.3 | 2454 | 1.35x |
| 1M | 5 | 1176.0 | 942 | 784.7 | 1411 | 1.50x |
| 1M | 6 | 1177.9 | 940 | 787.7 | 1406 | 1.50x |
| 1M | 7 | 1177.3 | 941 | 790.7 | 1400 | 1.49x |
| 1M | 8 | 1178.3 | 940 | 792.2 | 1398 | 1.49x |
| 1M | 12 | 1740.0 | 636 | 1155.6 | 958 | 1.51x |
| 1M | 16 | 2277.7 | 486 | 1512.2 | 732 | 1.51x |

The 2-m-tile build (FAST_READ_MT_MAX=2, `fast_read_microbench_h100_v7.json`, job 11580482) is the same for T ≤ 4 but
slower at T = 5 to 8: 979 µs at 1M, T = 5, against 785 µs for v8 (job 11586366).

At 1M and T = 1, ncu puts the kernel at 425 µs, 78% of DRAM peak. It is issue- and latency-bound: 45% issue-active,
11.7 warps per SM, and long-scoreboard and wait stalls dominate.

## End to end: `bench_turbo_self_spec.py --fp8 --gamma 2 3 4`

Two prompts per length, 256 new tokens, means over the 2 prompts. Prefill is dense at 128K and `vs` at 512K and 1M.

- **plain**: the one-token greedy step through the causal read at T = 1. Its ms/token comes from the generate loop.
- **plain_tree, verifyN, draft**: CUDA-graph ms of one step.
- **match**: every self-spec run produced exactly the plain run's tokens, for every gamma and prompt. The
  committed key codes also equal the plain run's (0 mismatches).

| context | read | plain ms/tok | plain step | verify3 | verify4 | verify5 | draft step | spec g2 ms/tok | g3 | g4 | match |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128K | triton | 9.70 | 9.37 | 9.91 | 9.86 | 12.63 | 8.31 | 10.19 | 10.24 | 10.40 | yes |
| 128K | cuda | 8.69 | 8.60 | 9.13 | 9.22 | 11.00 | 8.31 | 9.85 | 10.32 | 11.66 | yes |
| 512K | triton | 16.85 | 16.27 | 16.86 | 16.94 | 26.41 | 8.83 | 14.03 | 13.48 | 17.02 | yes |
| 512K | cuda | 13.65 | 13.45 | 14.01 | 14.07 | 19.79 | 8.80 | 12.88 | 13.27 | 14.86 | yes |
| 1M | triton | 26.57 | 25.89 | 26.35 | 26.39 | 45.15 | 9.46 | 17.06 | 16.11 | 20.17 | yes |
| 1M | cuda | **20.43** | 19.90 | 20.54 | 20.60 | 31.54 | 9.52 | **15.56** | **15.57** | 18.44 | yes |

Files and jobs:

- 128K and 512K: `turbo_selfspec_v8_{triton,cuda}_{131072,524288}_fp8.json`, job 11588270.
- 1M CUDA: `turbo_selfspec_v8_cuda_1048576_fp8.json`, job 11589949.
- 1M Triton: `turbo_selfspec_v7_triton_1048576_fp8.json`, job 11586110. The Triton arm does not use fast_read.
- `turbo_selfspec_v7_cuda_1048576_fp8.json` is the 2-m-tile build: verify5 37.7 ms, g4 20.06 ms/tok, and the
  rest within 1% of v8.

The plain greedy runs differ in where they stop between the two read kernels: 148/172 tokens on CUDA against
179/219 on Triton at 1M. The kernels are not bit-identical to each other, so near-ties go differently. Only the
"spec == plain under the same kernel" property is guaranteed.

## Takeaways

- At 1M, plain decode improves from 26.6 to 20.4 ms/token (1.30x). The best self-spec improves from 16.1 to
  15.6 ms/token. Self-spec now gains less over plain (1.31x instead of 1.65x) because a round is dominated by the
  draft steps: 9.5 ms each, landmark sparse, unchanged here.
- At 128K, self-spec is now slower than plain on either kernel. The draft step (8.3 ms) costs nearly as much as a
  plain step (8.6 ms).
- The remaining read cost is instruction issue. The unpack is about 40% of the loop. T > 4 doubles the
  instructions because each 16-row program unpacks the same codes again. A program that shares the unpacked B
  operands across several m-tiles, or a swap-AB formulation with keys as the MMA M dimension, could recover most
  of that, but needs more registers or a restructure.

## Logs (`logs/`)

| file | content |
|---|---|
| fr-prof-11572542 | ncu of the old Triton read |
| fr-bench-11574661, fr-bench2-11576375 | earlier versions v1 and v3 |
| fr-var-11581854 | MINB 3 vs 4 × KFOLD 0 vs 1, with ncu stall reasons |
| fr-v7-11584015 | H100 pytest and per-kernel ncu times for v7 |
| fr-mt-11586366 | MT_MAX 1 vs 2 |
| fr-v8-11592387 | H100 pytest and the full microbench for v8 |
| frss-test-11580482 | 69 tests on v6, the v7 microbench, and a failed 128K end-to-end run (missing `eval/` in the job's repo copy) |
| frss-1m-11586110, frss-short-11588270, frss-1m-v8-11589949 | the end-to-end runs |
