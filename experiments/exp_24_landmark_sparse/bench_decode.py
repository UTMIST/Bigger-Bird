"""Per-layer decode attention time: dense TurboKV (bigger_bird/kernels/turbo_decode.turbo_decode) vs landmark sparse decode
(turbo_decode_landmark), one layer of Llama-8B shapes (32 query / 8 KV heads, d = 128), 4-bit evenly spaced codes.

Every arm is timed as a captured CUDA graph (as in bigger_bird/attention/graph_decode.py; n read from a GPU tensor), so launch
overhead is what a graphed decode step pays. The landmark arm includes the per-step summary refresh. Also times its
pieces in isolation (eager, so they include launch latency) to show where the time goes.

  python -m experiments.exp_24_landmark_sparse.bench_decode --n 131072 524288 --budget 4096 8192
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from triton.testing import do_bench

from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode, turbo_decode_landmark
from bigger_bird.attention.turbo_kv import TurboQuantizer

OUT = Path(__file__).parent / "results"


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


def bench(fn, reps=200):
    g = graphed(fn)
    return do_bench(g.replay, warmup=25, rep=reps) * 1e3          # us


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[131072, 524288])
    p.add_argument("--budget", type=int, nargs="+", default=[4096, 8192])
    p.add_argument("--window", type=int, default=4096)
    p.add_argument("--sink", type=int, default=64)
    p.add_argument("--C", type=int, default=32)
    p.add_argument("--tag", default="bench_3080")
    a = p.parse_args()
    h, hk, d, C = 32, 8, 128, a.C
    quant = TurboQuantizer(d, 4, "cuda")
    rows = []
    for n in a.n:
        torch.manual_seed(0)
        cap = n + 512
        kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        kn = (torch.rand(hk, cap, device="cuda") * 20 + 5).half()
        vn = (torch.rand(hk, cap, device="cuda") * 3 + 0.5).half()
        nc = -(-cap // C)
        mk = torch.zeros(hk, nc, d, dtype=torch.uint8, device="cuda")
        mv = torch.zeros_like(mk)
        landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, C, lo=0, hi=n)
        q = torch.randn(h, d, device="cuda", dtype=torch.bfloat16)
        nt = torch.tensor([n], device="cuda")
        scale = d ** -0.5
        res = {"n": n}
        for v in ("dot", "fma"):
            res[f"dense_{v}_us"] = bench(lambda: turbo_decode(q, kc, kn, vc, vn, quant.c_list, quant.rot, scale=scale,
                                                              n=nt, variant=v))
        res["dense_us"] = min(res["dense_dot_us"], res["dense_fma_us"])
        for b in a.budget:
            for v in ("dot", "fma"):
                def step(b=b, v=v):
                    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, C, n=nt)
                    return turbo_decode_landmark(q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=scale,
                                                 C=C, budget=b, sink=a.sink, window=a.window, n=nt, variant=v)
                res[f"landmark{b}_{v}_us"] = bench(step)
            res[f"landmark{b}_us"] = min(res[f"landmark{b}_dot_us"], res[f"landmark{b}_fma_us"])
            res[f"speedup{b}"] = res["dense_us"] / res[f"landmark{b}_us"]
            # bytes one step reads per layer (codes + norms of the attended tokens, fp8 key + value summaries)
            tok = 2 * (d // 2 + 2)
            attended = min(n, a.sink + a.window + C + b)
            res[f"landmark{b}_MB"] = hk * (attended * tok + math.ceil(n / C) * 2 * d) / 1e6
        res["dense_MB"] = hk * n * 2 * (d // 2 + 2) / 1e6
        # pieces of the landmark step (budget = last), each graphed alone
        b = a.budget[-1]
        res["piece_summary_refresh_us"] = bench(lambda: landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, C,
                                                                           n=nt))
        res["piece_flat_topk_us"] = bench(lambda: turbo_decode_landmark(         # one torch.topk over all chunks
            q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=scale, C=C, budget=b, sink=a.sink,
            window=a.window, n=nt, seg=0))
        res["piece_no_tail_us"] = bench(lambda: turbo_decode_landmark(
            q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=scale, C=C, budget=b, sink=a.sink,
            window=a.window, n=nt, tail=False))
        res["piece_budget_32_us"] = bench(lambda: turbo_decode_landmark(        # scan + always + 1 chunk + glue
            q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=scale, C=C, budget=C, sink=a.sink,
            window=a.window, n=nt))
        nw = torch.tensor([a.window], device="cuda")
        res["piece_short_context_us"] = bench(lambda: turbo_decode_landmark(    # no scan work: launch + glue floor
            q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=scale, C=C, budget=C, sink=a.sink,
            window=a.window, n=nw))
        rows.append(res)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
        del kc, vc, kn, vn, mk, mv
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"gpu": torch.cuda.get_device_name(0), "args": vars(a), "time": time.strftime("%Y-%m-%d %H:%M"),
           "rows": rows}
    (OUT / f"{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
