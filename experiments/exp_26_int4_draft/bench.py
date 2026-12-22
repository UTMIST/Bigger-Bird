"""Bandwidth of the W4A16 kernel vs exp 22's fused BF16 and software-FP8 GEMVs at Llama-8B shapes (one GPU).

Each kernel is captured alone in a CUDA graph of `reps` launches (exp 22's graph_time, min over trials). GB/s = bytes
of weights (+ scales) read / time. Weights are random (timing does not depend on values).
Also reports the M = 2..64 row GEMM (draft tree widths) and cuBLAS BF16 F.linear at the same M for reference, and the
linear-layer time of one whole drafter step (32 layers x 7 projections + INT4 lm_head) per M.

  python -m experiments.exp_26_int4_draft.bench [--tune] [--out bench.json]
"""
import argparse
import itertools
import json

import torch
import torch.nn.functional as F

from experiments.exp_22_decode_speed import fused_kernels as fk
from experiments.exp_22_decode_speed.bench_kernels import graph_time
from experiments.exp_26_int4_draft import kernel as K
from experiments.exp_26_int4_draft.quant import GROUP, Int4Weight

SHAPES = {                       # name: (N, K, count per layer as separate launches in the drafter)
    "qkv": (6144, 4096),
    "o": (4096, 4096),
    "gate_up": (28672, 4096),
    "down": (4096, 14336),
    "lm_head": (128256, 4096),
}
LAYERS = 32


def rand_int4(n, k, device="cuda"):
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
    scale = (torch.rand(n, k // GROUP, device=device) * 1e-3 + 1e-4).half()
    zero = torch.randint(0, 16, (n, k // GROUP), device=device).half()
    return Int4Weight(codes, scale, zero, (n, k))


def int4_time(qw, m, **cfg):
    x = torch.randn(m, qw.shape[1], device="cuda", dtype=torch.bfloat16)
    return graph_time(lambda: K.w4_matmul(x, qw, **cfg))


def bf16_fp8_gemv(n, k):
    """exp 22 fused GEMV (+ residual) at M = 1: BF16 and software FP8 (sm < 89) / native FP8."""
    x = torch.randn(k, device="cuda", dtype=torch.bfloat16)
    h = torch.zeros(n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    t_bf = graph_time(lambda: fk.gemv_residual(x, w, None, h, "o"))
    w8 = w.to(torch.float8_e4m3fn).view(torch.uint8)
    s = torch.ones(n, device="cuda")
    del w
    t_f8 = graph_time(lambda: fk.gemv_residual(x, w8, s, h, "o", fp8=True))
    return t_bf, t_f8


def cublas_time(n, k, m):
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    t = graph_time(lambda: F.linear(x, w))
    del w
    return t


def tune(qw, m):
    best = (float("inf"), None)
    if m == 1:
        space = [dict(BN=bn, GB=gb, num_warps=w) for bn, gb, w in itertools.product((8, 16, 32, 64), (1, 2, 4, 8),
                                                                                     (2, 4, 8))]
    else:
        space = [dict(BN=bn, num_warps=w, STAGES=s)
                 for bn, w, s in itertools.product((32, 64, 128), (2, 4, 8), (2, 3, 4))]
    for cfg in space:
        for sk in (None, 1):
            try:
                t = int4_time(qw, m, split_k=sk, **cfg)
            except Exception:                     # noqa: BLE001  (out of shared memory / registers)
                continue
            if t < best[0]:
                best = (t, {**cfg, "split_k": sk})
    return best


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ms", default="1,2,4,8,16,32,64")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--out")
    a = p.parse_args(argv)
    ms = [int(v) for v in a.ms.split(",")]
    dev = torch.cuda.get_device_name()
    res = {"device": dev, "shapes": {}}
    print(dev)
    for name in a.shapes.split(","):
        n, k = SHAPES[name]
        qw = rand_int4(n, k)
        r = {"N": n, "K": k, "int4_bytes": qw.nbytes, "bf16_bytes": n * k * 2, "fp8_bytes": n * k + 4 * n}
        if name != "lm_head":
            t_bf, t_f8 = bf16_fp8_gemv(n, k)
            r["bf16_gemv_us"], r["fp8_gemv_us"] = t_bf * 1e3, t_f8 * 1e3
            r["bf16_gemv_gbs"] = r["bf16_bytes"] / t_bf / 1e6
            r["fp8_gemv_gbs"] = r["fp8_bytes"] / t_f8 / 1e6
        for m in ms:
            t = int4_time(qw, m, path="gemv" if m == 1 else "gemm")
            row = {"int4_us": t * 1e3, "int4_gbs": qw.nbytes / t / 1e6}
            if 1 < m <= 8:                         # CUDA-core multi-row GEMV vs the tensor-core GEMM
                tg = int4_time(qw, m, path="gemv")
                row.update(gemv_us=tg * 1e3, gemv_gbs=qw.nbytes / tg / 1e6)
            if a.tune:
                tt, cfg = tune(qw, m)
                row.update(tuned_us=tt * 1e3, tuned_gbs=qw.nbytes / tt / 1e6, tuned_cfg=cfg)
            if name != "lm_head" and m in (1, 16, 64):
                row["cublas_bf16_us"] = cublas_time(n, k, m) * 1e3
            r[f"M{m}"] = row
            print(f"{name:8s} N={n:6d} K={k:5d} M={m:2d}: int4 {row['int4_us']:7.1f} us {row['int4_gbs']:6.0f} GB/s"
                  + (f" | tuned {row['tuned_us']:7.1f} us {row['tuned_gbs']:6.0f} GB/s {row['tuned_cfg']}"
                     if a.tune else "")
                  + (f" | gemv-path {row['gemv_us']:7.1f} us {row['gemv_gbs']:4.0f} GB/s" if "gemv_us" in row else "")
                  + (f" | cuBLAS bf16 {row['cublas_bf16_us']:7.1f} us" if "cublas_bf16_us" in row else ""),
                  flush=True)
        if "bf16_gemv_us" in r:
            print(f"{name:8s} M=1 exp22 BF16 GEMV {r['bf16_gemv_us']:.1f} us ({r['bf16_gemv_gbs']:.0f} GB/s), "
                  f"FP8 {r['fp8_gemv_us']:.1f} us ({r['fp8_gemv_gbs']:.0f} GB/s)", flush=True)
        res["shapes"][name] = r
        del qw
        torch.cuda.empty_cache()
    if len(res["shapes"]) < len(SHAPES):
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        return
    # one drafter step's linear layers: 32 x (qkv + o + gate_up + down) + lm_head
    step = {}
    for m in ms:
        key = "tuned_us" if a.tune else "int4_us"
        best = lambda r: min(r[key], r.get("gemv_us", float("inf")))
        per_layer = sum(best(res["shapes"][s][f"M{m}"]) for s in ("qkv", "o", "gate_up", "down"))
        head = best(res["shapes"]["lm_head"][f"M{m}"])
        step[m] = {"layer_us": per_layer, "lm_head_us": head, "step_ms": (LAYERS * per_layer + head) / 1e3}
    bf = sum(res["shapes"][s]["bf16_gemv_us"] for s in ("qkv", "o", "gate_up", "down"))
    f8 = sum(res["shapes"][s]["fp8_gemv_us"] for s in ("qkv", "o", "gate_up", "down"))
    res["drafter_step_linear"] = step
    res["target_layer_linear_us"] = {"bf16": bf, "fp8": f8}
    print("drafter step, linear layers only (ms):", {m: round(v["step_ms"], 3) for m, v in step.items()})
    print(f"per layer linears at M=1: int4 {step[ms[0]]['layer_us']:.0f} us, bf16 {bf:.0f} us, fp8 {f8:.0f} us")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
