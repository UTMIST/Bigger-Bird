# Exp 30: launch and bubble overhead of the fused decode step

Goal: measure the fixed per-kernel cost of the exp 22 fused step (6 Triton kernels per layer in one CUDA graph), then cut
it with Programmatic Dependent Launch (PDL) and fewer kernels, without changing outputs. Measured on an RTX 3080
(sm86, Triton 3.7.1, torch 2.13+cu130, WSL, shared GPU). The PDL path itself needs sm90 and has not been run.

## 1. Measured overhead on the RTX 3080 (`bench_launch.py`, `results/3080_bf16.json`)

32-layer step, BF16. All layers share layer 0's weights and each has its own KV cache, so the DRAM traffic is the same
as a 32-layer model's. A layer's weights (436 MB) are far larger than L2. Random weights; timing does not depend on
the values. The CUPTI kernel timestamps come from one graph replay (`torch.profiler` sees kernels inside graphs). nsys
is not installed on the PC.

| Measurement | Result |
|---|---|
| Empty graph kernel node, 1 / 256 programs | **0.93 / 1.14 us** per kernel |
| GEMV fixed cost (intercept of time vs bytes, 6 sizes, 20 launches per graph) | **4.8 us** per kernel (slope 711 GB/s) |
| Attention partial + merge fixed cost (4 cache lengths) | **4.7 us** per pair (slope 703 GB/s) |
| Idle gap between consecutive kernels inside the graph | **~0** (CUPTI median -0.06 us, i.e. back to back) |
| exp 22 step, n = 4,096: graph replay vs bytes / 719 GB/s | 22.33 ms vs 21.62 ms: **0.71 ms (3.2%) overhead, 3.7 us x 194 kernels** |
| exp 22 step, n = 32,832 (v3 + eviction) | 27.60 ms vs 26.86 ms: **0.75 ms (2.7%), 3.8 us per kernel** |

Per kernel at n = 32,832 (median us, with the bytes / 719 GB/s floor): qkv 75.4 (70.0), attention 191.5 (187.0),
merge 3.2, o/down GEMV 107.9 (105.0), gate_up 330.8 (326.7), lm_head 1458 (1461), finish 4.1.

Findings:
1. In a CUDA graph the 3080 shows no idle gap between kernels. The fixed cost sits inside each kernel: launch and drain
   (~1 us, the empty-node cost), CTA ramp-up and the first DRAM round trips (the RMSNorm prologue reads the residual
   before any weight bytes stream), and the last-wave tail. Together that is **~3.8-4.8 us per kernel**, ~3% of a
   3080 step (194 kernels per token).
2. The "~15% of a layer" figure in the exp 22 README is for the stock 53-kernel step. The fused step is already
   within ~3% of the bandwidth floor on the 3080.
3. These costs are latency, not bandwidth, so they do not shrink on an H100, while the bytes take ~4-5x less time
   there. That is where they matter (section 4).

## 2. PDL variants (`pdl_kernels.py`, `pdl_decode.LaunchDecoder`)

Each exp 22 kernel is copied with three constexpr switches. The math is unchanged and the jit helpers are imported
from exp 22.
- `PDL`: `gdc_wait()` runs first in every program, unconditionally, before the first read of an activation and before
  any store. `gdc_launch_dependents()` follows it. Launch uses `launch_pdl=True`, which stream capture turns into a
  programmatic graph edge. Because every kernel waits, the chain is transitive: kernel N+2 cannot see kernel N's data
  before it has landed.
- `EARLY`: trigger before the wait, so several kernels' programs can become resident and wait in hardware.
- `PF`: before the wait, prefetch each program's first weight tile to L2 (`prefetch.global.L2`, one per 128-byte
  line). Weights are never written during decode, so this is safe. It is the only real work that can overlap the
  previous kernel.

Fallback: on sm86, `griddepcontrol` fails in ptxas ("requires .target sm_90"). With `PDL=False` the kernels compile to
the exp 22 code and launch without the attribute. `LaunchDecoder(pdl=None)` picks PDL automatically on sm90+ with
Triton griddepcontrol, and `pdl=True` on older GPUs warns and falls back. On sm86, `launch_pdl=True` with no
griddepcontrol inside was accepted, including in graph capture (probe), but the fallback does not use it.

## 3. Fewer kernels: two exact fusions, both slower on the 3080

- `fuse_attn` (6 → 5 kernels per layer): split-K attention and merge in one kernel. The last split program of each
  KV head to finish (atomic ticket, acq_rel at gpu scope, `.cg` loads) merges that head's 4 query heads, then resets
  the counter. Optional deferred stores (`defer=True`).
- `fuse_head` (2 → 1 kernel per token): lm_head and argmax, with the global argmax, step bookkeeping and next
  embedding done by the last program.

Both are bit-identical to exp 22 (tests). Graph microbenchmark, us per call (`results/3080_fusions.log`):

| Cache n | exp 22 partial + merge | partial alone | fused | fused, deferred stores |
|---|---|---|---|---|
| 4,096 | 31.99 | 29.93 | 36.20 | 35.77 |
| 32,832 | 194.80 | 191.86 | 201.57 | 200.96 |
| 131,072 | 750.33 | 747.45 | 756.44 | 755.36 |

Full step at n = 32,832: exp 22 27.60 ms, `fuse_attn` 27.82, `fuse_attn` + `fuse_head` 27.85; the same pattern holds
at n = 4,096. The merge kernel costs only 2-3 us inside a graph. The serial last-program tail costs ~6 us: the ticket,
4 dependent L2 merges, and probably lower occupancy, since the merge tile adds registers to every program. Both
fusions are kept for the H100 experiment and are off by default. Prefetch without PDL is also slower (+0.3-0.5 ms per
step), as expected, because it only adds traffic.

The other suggested fusions are already in exp 22. RMSNorm is recomputed in the prologue of qkv and gate_up, and
QKV + RoPE + KV append is one kernel. Fusing the residual add into the next GEMV, or o_proj into the MLP, needs a
grid-wide barrier, because every program needs the whole residual vector. That is a persistent or cooperative
megakernel, not a fusion of two launches.

## 4. H100 estimate (not measured)

Assume the per-kernel fixed cost stays ~3.8-4.8 us, since it is latency-bound. For 194 kernels that is
**0.74-0.93 ms per token**. That is 14-20% of the exp 22 projection of ~4.7-5.4 ms per token (v3 + eviction, FP8).
The exp 22 projection only budgeted 6 x 2.5 us per layer (0.48 ms).

PDL can hide the launch and drain (~1 us measured on the 3080). With `PF` it can also hide part of the
first-DRAM-latency ramp. It cannot hide the tail of a kernel's last wave or the activation-dependent prologue. That
gives an estimated **1-3 us per kernel, 0.2-0.6 ms per token: v3 + eviction 4.7-5.4 → ~4.3-5.1 ms per token (4-12%)**.
With tree speculation, a verify step has the same kernel count. The saving per step divided by 2.16 tokens per step
gives ~0.1-0.27 ms per token on ~2.5-2.9 ms per token (4-10%). The full 128K cache gains proportionally less (2-7%).

The fusions would save another 32-33 kernels per token, but with PDL the merge kernel's launch is already
overlapped. Use them only if H100 numbers show a win.

**To measure on the H100** (~15 min):
1. `pytest tests/test_exp30_launch.py`: the PDL-active tests (`test_pdl_active_bit_identical`) run only on sm90.
2. `python -m experiments.exp_30_launch.bench_launch --layers 32 --n 4096,32832,131072 [--fp8] --out h100.json`. This
   gives the per-kernel fixed cost (empty node, intercepts), CUPTI gaps, and ms per token for exp22, pdl, pdl_pf,
   pdl_early, pdl_early_pf, pdl_fused and the fused-only variants.
3. Check that a CUDA graph captured with `launch_pdl=True` keeps programmatic edges (pdl vs exp22 time). This needs
   CUDA 12.3+ and a driver that supports programmatic edges in captured graphs. Then compare Triton 3.9's
   griddepcontrol codegen with 3.7.

## Files

| File | What |
|---|---|
| `launch_policy.py` | `pdl_supported`, `resolve_pdl` (fallback), `Opts`, with no Triton import (CPU-testable) |
| `pdl_kernels.py` | exp 22 kernels with PDL / EARLY / PF switches; `_attn_fused`, `_head_finish` |
| `pdl_decode.py` | `LaunchDecoder` (FusedDecoder interface); `replicate_layers` benchmark helper |
| `bench_launch.py` | Empty-node, intercept, fusion and 32-layer step measurements, with a CUPTI gap profile |
| `results/` | RTX 3080 results |
