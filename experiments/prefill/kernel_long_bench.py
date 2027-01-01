"""Sparse-prefill attention time per layer at 1M / 4M tokens: kernels v3, v6, v7, v8 on the budgets of experiments/prefill/scale_1m.py.

  python -m experiments.prefill.kernel_long_bench --tag klong_h100        # Trillium: see experiments/prefill/kernel_v7_trillium.sbatch notes

Budgets: fixed v3 (window 16384, 512 routed keys) and sqrt(n) (`v3sqrt_evict`: window and routed keys scale with
sqrt(n / 131072), equal to v3 at 128K). Llama-8B shapes (32 query / 8 KV heads, d = 128), BF16, random Q/K/V and
random sorted routes. Every kernel writes into Q's buffer (`out=q`, as RDAttention does), so 4M fits on an 80 GB H100
(Q 34 GB + K, V 8.6 GB each); Q is refilled from a fixed seed before every call. Timing covers one call per layer,
including v7's route compaction; multiply by 32 for a whole prefill's sparse attention. v7 is checked against v6 at
the same block sizes (torch.equal) up to 2M tokens (the reference copy of the output does not fit at 4M), and v8
(FA3 band + Triton far keys) against v7 by max |diff| (BF16 rounding expected). --kernels picks a subset.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from bigger_bird.kernels.bigger_bird_flash import bigger_bird_flash
from bigger_bird.kernels.bigger_bird_flash_v6 import bigger_bird_flash_v6
from bigger_bird.kernels.bigger_bird_flash_v7 import bigger_bird_flash_v7
from bigger_bird.kernels.bigger_bird_flash_v8 import bigger_bird_flash_v8

RESULTS = Path(os.environ.get("BB_RESULTS", "/vol/results")) / "kernels"
H, HK, D, S = 32, 8, 128, 64
KERNELS = {  # name: (fn, block_m, block_n, num_warps, num_stages, tma)
    "v3_bm64": (bigger_bird_flash, 64, 64, 4, 2, None),
    "v6_bm64": (bigger_bird_flash_v6, 64, 64, 4, 2, False),
    "v7_bm64": (bigger_bird_flash_v7, 64, 64, 4, 2, False),
    "v6_bm128_tma": (bigger_bird_flash_v6, 128, 64, 4, 2, True),
    "v7_bm128_tma": (bigger_bird_flash_v7, 128, 64, 4, 2, True),
    "v8_bm64": (bigger_bird_flash_v8, 64, 64, 4, 2, False),
}


def budgets(n):
    f = math.sqrt(n / 131072)
    return {"fixed": (16384, 512),
            "sqrt": (int(math.ceil(16384 * f / 64) * 64), int(math.ceil(512 * f / 64) * 64))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--lengths", default="1048576,4194304")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--kernels", default=",".join(KERNELS))
    a = p.parse_args()
    use = a.kernels.split(",")
    rep = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    for n in map(int, a.lengths.split(",")):
        g = torch.Generator(device="cuda").manual_seed(0)
        k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
        v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
        q = torch.empty(n, H, D, device="cuda", dtype=torch.bfloat16).transpose(0, 1)   # q_proj layout
        for budget, (W, R) in budgets(n).items():
            far = n - W - S
            idx = torch.stack([torch.randperm(far, device="cuda", generator=g)[:R] + S for _ in range(H)])
            idx = idx.sort(-1).values.to(torch.int32)[:, None, :]
            ref = ref7 = None
            for name in use:
                fn, bm, bn, nw, ns, tma = KERNELS[name]
                kw = dict(front=S, window=W, num_heads=H, kv_groups=H // HK, scale=D ** -0.5, block_m=bm, block_n=bn,
                          num_warps=nw, num_stages=ns)
                if tma is not None:
                    kw["tma"] = tma
                else:
                    kw["token_mask"] = None

                def call():
                    return fn(q, k, v, idx, out=q, **kw)

                row = {"n": n, "budget": budget, "window": W, "routed": R, "kernel": name}
                try:
                    best = float("inf")
                    for _ in range(a.reps + 1):                # first call compiles / warms up
                        q.normal_(generator=torch.Generator(device="cuda").manual_seed(1))
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        call()
                        torch.cuda.synchronize()
                        best = min(best, time.perf_counter() - t0)
                    row["s_per_layer"] = best
                    row["s_32_layers"] = 32 * best
                    if name == "v6_bm64" and n <= 2097152:
                        ref = q.clone()
                    elif name == "v7_bm64" and ref is not None:
                        row["identical_to_v6_bm64"] = bool(torch.equal(q, ref))
                    if name == "v7_bm64" and n <= 2097152:
                        ref7 = q.clone() if ref is None else ref
                    elif name == "v8_bm64" and ref7 is not None:
                        row["max_abs_vs_v7_bm64"] = float((q.float() - ref7.float()).abs().max())
                except Exception as exc:
                    row["error"] = str(exc).splitlines()[0][:200]
                rep["rows"].append(row)
                print("LONG", json.dumps(row), flush=True)
            del ref, ref7
            torch.cuda.empty_cache()
        del q, k, v
        torch.cuda.empty_cache()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps(rep, indent=2))
    print("WROTE", RESULTS / f"{a.tag}.json", flush=True)


if __name__ == "__main__":
    main()
