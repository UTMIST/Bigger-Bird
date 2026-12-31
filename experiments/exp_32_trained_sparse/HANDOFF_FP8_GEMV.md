# Handoff to exp 31: exp 32's row-invariant split-K FP8 GEMV (`fp8_gemv.py`)

Exp 32 does not edit exp 31 files. This note is the drop-in recipe; numbers are in `RESULTS.md` sections 11 and 14.

## What it is

`experiments/exp_32_trained_sparse/fp8_gemv.py`, Triton, W8A16 (FP8 E4M3 weights with per-row fp32 scales, BF16
activations), M = T = 1..16 rows.

- **Same math and epilogue as exp 31's `fused_rows`:**
  - `y = bf16(scale * sum_k x * w)`, with an optional residual added in fp32
  - gate_up: `bf16(bf16(silu(bf16(g))) * bf16(u))`
- **Split-K:**
  - each column tile's K range is split over SPLIT CTAs
  - each split writes an fp32 partial; the CTA that arrives last sums the partials in fixed order 0..SPLIT-1, then runs the epilogue
  - deterministic, and one launch per call
- **Row-invariant:**
  - rows are padded to one 16-row MMA tile
  - the tile config is a fixed function of (kind, N, K), never of T
  - so row t of a T-row call is bit-identical to the 1-row call for T = 1..16
- **Tuned for H100** at Nemotron-8B shapes (`CONFIGS`). Per forward, T = 1, 32 layers + lm_head: **3.50 ms (exp 31) → 3.15 ms**.

| shape | exp 31 µs (T=1) | split-K µs (T=1) | TB/s |
|---|---|---|---|
| qkv 6144×4096 | 13.8 | 11.8 | 2.13 |
| o 4096×4096 | 10.0 | 8.9 | 1.88 |
| gate_up 2×14336×4096 | 48.3 | 46.7 | 2.51 |
| down 4096×14336 | 32.0 | 25.5 | 2.30 |
| lm_head 128256×4096 | 173.8 | 173.7 | 3.02 |

## Interface

```python
from experiments.exp_32_trained_sparse.fp8_gemv import SplitKCounters, fp8_linear, fp8_gate_up_silu

cnt = SplitKCounters(device)          # one per decoder (per concurrent user); allocate before graph capture
y   = fp8_linear(x, w_u8, scale, res=None, counters=cnt)                 # == fused_linear(x, w, scale, res=res)
mid = fp8_gate_up_silu(x, wg_u8, sg, wu_u8, su, counters=cnt)            # == fused_gate_up_silu(...)
# fused LlamaRMSNorm prologue: correct and row-invariant, but SLOWER on H100 (-1.0 ms/forward, RESULTS section 14). Don't use it.
qkv = fp8_linear(h, w_qkv, s_qkv, counters=cnt, norm=(norm.weight, norm.variance_epsilon))
```

Requirements:
- x is BF16 [T ≤ 16, K], contiguous in K
- w is uint8 FP8 bits [N, K], contiguous in K
- scale is fp32 [N]
- BF16 weights (scale None) are not handled: keep `fused_rows` for those, as exp 32's `decoder.set_linear("splitk")` does

**Numerics differ from `fused_rows`** by the K summation order. Mean error vs an FP32 reference is identical to 4 digits in the microbench, but the tokens are not bit-identical to exp 31's kernels. Any lossless pairing must use this kernel on both sides: plain decode and verify. Mixing the two kernels breaks the match guarantee.

## Counter contract (review item, fixed)

The split-K semaphores (one int32 per column tile) live in a `SplitKCounters`.

**Safe:**
- Launches sharing one `SplitKCounters` must be stream-ordered (one stream, or one linear chain of graph nodes). Every launch leaves the counters at zero.
- The default without `counters=` is one instance per (device, current stream), so launches on different streams never share.

**Pass your own `SplitKCounters` per decoder** when:
- graphs captured on the same capture stream can replay concurrently. `torch.cuda.graph`'s default capture stream is shared by all captures.
- you want explicit ownership

**Grow before capture.** `get()` refuses to grow the buffer during graph capture.

**Recovery:**
- `clean()` checks the counters and `reset()` zeroes them, for recovery after a host-side abort between launches.
- A kernel that dies mid-flight leaves a sticky CUDA error, so the context is gone anyway.

## Tests

`tests/test_exp32_fp8_gemv.py` covers:
- T = 1..16 row invariance and determinism over 4 configs and uneven shapes
- error vs FP32 ≤ 1.05× exp 31
- the gate_up epilogue
- CUDA-graph replay
- concurrent streams with per-stream and per-caller counters
- the fused-RMSNorm prologue: row-invariant, and no less accurate than `rms_rows` + GEMV
- a decoder-level test: chain spec == direct with `linear="splitk"`

Results: H100 12 passed (before the counter and norm tests); 3080 17 passed (all).

## Adopting it in exp 31

1. In the fused step, replace `fused_linear` / `fused_gate_up_silu` for FP8 weights with the calls above, passing one `SplitKCounters` owned by the decoder. Do this for the target forward; the draft side is optional.
2. Re-run exp 31's lossless match tests: verify == plain. The reference tokens change once, because of the summation order.
3. `CONFIGS` holds the Nemotron-8B shapes. Other shapes fall back to `DEFAULT_LIN` / `DEFAULT_GU` with auto split. Re-tune with `bench_fp8_gemv.py` (about 25 min on an H100).
