"""Time the certified int4 shortlist head against exp 22's full BF16 head on real hidden states (one GPU).

Real R1-Distill-Llama-8B lm_head (BF16, from the checkpoint) and real lm_head inputs (capture.py `hidden`). Each
variant is captured in a CUDA graph; per-step time is measured with CUDA events over a rotation of real hidden
states (copied into the static input first, outside the timed region). Also checks the token on every timed step
against the torch reference argmax.

  SCRATCH=~/scratch python -m experiments.exp_27_lm_head.bench --hidden ~/scratch/bb-a5/out/hidden.pt \
      --out ~/scratch/bb-a5/out/bench.json
"""
import argparse
import json
import os

import torch
import triton

from experiments.exp_27_lm_head.analyze import load_head
from experiments.exp_27_lm_head.kernels import _rescore, _scan, Shortlist
from experiments.exp_27_lm_head.shortlist import argmax_lowest, quantize, rbf


def timed(graph, feed, steps):
    ts = []
    for i in range(steps):
        feed(i)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    ts = torch.tensor(ts)
    return {"median_us": ts.median().item(), "mean_us": ts.mean().item(), "p90_us": ts.quantile(0.9).item()}


def graph_of(fn):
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


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--model", default=os.path.expanduser("~/scratch/models/DeepSeek-R1-Distill-Llama-8B"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--tree", default="1,4,16")
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = torch.load(os.path.expanduser(a.hidden))
    hs = d["h"].cuda()
    w = load_head(a.model)
    v, k = w.shape
    dev = w.device
    gen = torch.Generator().manual_seed(0)
    order = torch.randperm(len(hs), generator=gen)
    qh = quantize(w, bits=4, group=a.group)
    res = {"gpu": torch.cuda.get_device_name(), "V": v, "K": k, "full_bf16_bytes": v * k * 2, "group": a.group}
    nmax = max(map(int, a.tree.split(",")))
    ones = torch.ones(k, device=dev, dtype=torch.bfloat16)
    sl = Shortlist(w, ones, 1e-5, qh=qh, n_max=nmax, norm=False)
    res["scan_bytes"] = sl.bytes_scan()
    del qh
    torch.cuda.empty_cache()

    # full BF16 head: GEMV + argmax (exp 22 `_head_argmax` structure without the norm; torch for N > 1)
    from experiments.exp_22_decode_speed.fused_kernels import Launch, _head_argmax
    c = Launch.head
    p = triton.cdiv(v, c["BN"])
    pv = torch.empty(p, device=dev)
    pi = torch.empty(p, device=dev, dtype=torch.int32)
    wf = w.float()

    for n in map(int, a.tree.split(",")):
        x = torch.empty(n, k, device=dev, dtype=torch.bfloat16)
        steps = a.steps if n == 1 else a.steps // 4

        def feed(i, x=x, n=n):
            idx = order[(i * n + torch.arange(n)) % len(hs)]
            x.copy_(hs[idx])

        feed(0)
        sl.probe = False
        r = {"shortlist_noprobe": timed(graph_of(lambda: sl.launch(x)), feed, steps)}
        sl.probe = True
        g_sl = graph_of(lambda: sl.launch(x))
        r["shortlist"] = timed(g_sl, feed, steps)

        # split: scan alone, rescore alone
        def scan_only(x=x, n=n):
            b = sl.scan_cfg
            _scan[(n, sl.p)](x, ones, sl.c, sl.s, sl.coef, sl.u, sl.pl, sl.pq, sl.pi, sl.key, sl.cnt, v, sl.p, k,
                             1e-5, sl.group, b["BN"], b["BKH"], False, num_warps=b["num_warps"])
        r["scan"] = timed(graph_of(scan_only), feed, steps)

        if n == 1:
            def full():
                _head_argmax[(p,)](x, ones, w, pv, pi, v, k, 1e-5, c["BN"], c["BK"], num_warps=c["num_warps"])
            # _head_argmax normalizes: compare times only (bytes identical), exactness is checked below vs torch
            r["full_bf16_head_argmax_kernel"] = timed(graph_of(full), feed, steps)
        else:
            def full_mm(x=x):
                torch.matmul(x, w.T).argmax(-1)
            r["full_bf16_torch_mm_argmax"] = timed(graph_of(full_mm), feed, steps)

        # exactness on every step of a fresh pass + survivor counts
        bad, cnts = 0, []
        for i in range(min(len(hs) // n, 600 if n == 1 else 150)):
            feed(i)
            g_sl.replay()
            got = sl.tokens(n)
            want = argmax_lowest(rbf(x.float() @ wf.T))
            bad += (got != want).sum().item()
            cnts.append(sl.cnt[:n].float())
        cnts = torch.cat(cnts)
        r.update(mismatches=bad, checked=len(cnts), survivors_mean=cnts.mean().item(),
                 survivors_p99=cnts.quantile(0.99).item(), survivors_max=cnts.max().item())
        res[f"N={n}"] = r
        print(n, json.dumps(r), flush=True)
    json.dump(res, open(os.path.expanduser(a.out), "w"), indent=1)


if __name__ == "__main__":
    main()
