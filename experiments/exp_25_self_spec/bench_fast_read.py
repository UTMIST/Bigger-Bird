"""Per-layer microbench of the causal full-cache read: causal_kernel.causal_decode (Triton, old) vs
fast_read.fast_causal_decode (CUDA mma, new), one layer of Nemotron-8B / Llama-8B shapes (32 query / 8 KV heads,
d = 128), 4-bit evenly spaced codes, T = 1..8 query tokens (the plain step is T = 1, a verify of gamma is
T = gamma + 1). Each call is timed as a captured CUDA graph (as the decoder runs it), whole call: rotation GEMM,
partial kernel, merge, un-rotation. GB/s = bytes of codes + norms read for [0, n + T) / time.

  python -m experiments.exp_25_self_spec.bench_fast_read --n 131072 524288 1048576 --t 1 2 3 4 5 6 7 8 \
      --out experiments/exp_25_self_spec/results/fast_read_h100.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from triton.testing import do_bench

from experiments.exp_25_self_spec.causal_kernel import causal_decode
from experiments.exp_25_self_spec.fast_read import fast_causal_decode
from bigger_bird.attention.turbo_kv import TurboQuantizer


def graphed(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--t", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--heads", type=int, nargs=2, default=[32, 8])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--rep", type=int, default=200, help="do_bench rep (ms)")
    ap.add_argument("--arms", nargs="+", default=["old", "new"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    h, hk = a.heads
    d = a.d
    quant = TurboQuantizer(d, 4, "cuda")
    rot = quant.rot.float().contiguous()
    fns = {"old": causal_decode, "new": fast_causal_decode}
    rows = []
    for n in a.n:
        torch.manual_seed(0)
        cap = n + 64
        kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        kn = (torch.rand(hk, cap, device="cuda") * 20 + 5).half()
        vn = (torch.rand(hk, cap, device="cuda") * 3 + 0.5).half()
        length = torch.tensor([n], device="cuda")
        for t in a.t:
            q = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
            mb = hk * (n + t) * (2 * (d // 2) + 4) / 1e6
            row = {"n": n, "T": t, "MB": mb}
            outs = {}
            for arm in a.arms:
                f = lambda arm=arm: fns[arm](q, kc, kn, vc, vn, quant.c_list, rot, scale=d ** -0.5, length=length)
                outs[arm] = f().float()
                g = graphed(f)
                us = do_bench(g.replay, warmup=25, rep=a.rep) * 1e3
                row[f"{arm}_us"] = us
                row[f"{arm}_GBps"] = mb / us * 1e3
                del g
            if "old" in outs and "new" in outs:
                row["max_abs_diff_old_new"] = float((outs["old"] - outs["new"]).abs().max())
                row["speedup"] = row["old_us"] / row["new_us"]
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        del kc, vc, kn, vn
        torch.cuda.empty_cache()
    out = {"gpu": torch.cuda.get_device_name(0), "args": vars(a), "time": time.strftime("%Y-%m-%d %H:%M"),
           "rows": rows}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
