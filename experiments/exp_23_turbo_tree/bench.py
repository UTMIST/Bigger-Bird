"""Microbenchmark: turbo_tree_decode (exp 23) vs bigger_bird/kernels/turbo_decode.py over a TurboKV 4-bit cache, one layer.

Llama-8B shapes (32 query heads, 8 KV heads, d = 128), evenly spaced 4-bit codebook, random codes. For each context
length n and node count T:
  - old:  turbo_decode, one token (variant "auto"); "old x T" = T separate calls (verifying T nodes without the new kernel)
  - new:  turbo_tree_decode with T query tokens (+ a T-node BF16 tree block when T > 1)
Times: whole call in a CUDA graph (triton.testing.do_bench_cudagraph, includes rotate / merge / un-rotate) and the
split-K partial kernel alone (torch.profiler). GB/s counts the prefix bytes read once (codes + norms of K and V).

    python -m experiments.exp_23_turbo_tree.bench --n 32768,131072,524288 --t 1,4,16,32 [--peak 760] [--out x.json]
"""
import argparse
import json

import torch
from triton.testing import do_bench_cudagraph

from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
from experiments.exp_23_turbo_tree.reference import ancestor_mask, make_quantizer, mask_to_bits, random_tree
from bigger_bird.kernels.turbo_decode import turbo_decode

H, HK, D = 32, 8, 128


def kernel_us(fn, name, reps=20):
    """Mean CUDA time per call of the kernels whose name starts with `name`."""
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    tot = sum(e.device_time_total for e in prof.key_averages() if e.key.startswith(name))
    return tot / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="32768,131072,524288")
    ap.add_argument("--t", default="1,4,16,32")
    ap.add_argument("--peak", type=float, default=760.0, help="GPU memory bandwidth, GB/s (RTX 3080: 760)")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    tq = make_quantizer(D, 4, dev)
    scale = D ** -0.5
    rows = []
    print(f"{torch.cuda.get_device_name()}  peak {a.peak:.0f} GB/s")
    print(f"{'n':>8} {'T':>3} | {'old us':>8} {'old xT us':>9} {'old GB/s':>8} | {'new us':>8} {'new GB/s':>8} {'%peak':>6} "
          f"| {'old krn':>8} {'new krn':>8} {'krn GB/s':>8} {'%peak':>6} | {'speedup vs old xT':>17}")
    for n in map(int, a.n.split(",")):
        g = torch.Generator(device=dev).manual_seed(0)
        kc = torch.randint(0, 256, (HK, n, D // 2), dtype=torch.uint8, device=dev, generator=g)
        vc = torch.randint(0, 256, (HK, n, D // 2), dtype=torch.uint8, device=dev, generator=g)
        kn = (torch.rand(HK, n, device=dev, generator=g) * 20 + 5).half()
        vn = (torch.rand(HK, n, device=dev, generator=g) * 5 + 1).half()
        nbytes = kc.numel() * 2 + kn.numel() * 2 * 2
        q1 = torch.randn(H, D, device=dev, dtype=torch.bfloat16)
        old = lambda: turbo_decode(q1, kc, kn, vc, vn, tq.c_list, tq.rot, scale=scale)
        old()                                                       # picks dot / fma outside the graph
        t_old = do_bench_cudagraph(old, rep=200)
        k_old = kernel_us(old, "_partial")
        for t in map(int, a.t.split(",")):
            q = torch.randn(t, H, D, device=dev, dtype=torch.bfloat16)
            kw = dict(scale=scale)
            if t > 1:
                kw.update(tree_k=torch.randn(HK, t, D, device=dev, dtype=torch.bfloat16),
                          tree_v=torch.randn(HK, t, D, device=dev, dtype=torch.bfloat16),
                          anc=mask_to_bits(ancestor_mask(random_tree(t)).to(dev)))
            new = lambda: turbo_tree_decode(q, kc, kn, vc, vn, tq.c_list, tq.rot, **kw)
            new()                                                   # autotune outside the graph
            t_new = do_bench_cudagraph(new, rep=200)
            k_new = kernel_us(new, "_prefix_partial")
            r = dict(n=n, t=t, bytes=nbytes, old_us=t_old * 1e3, old_x_t_us=t_old * 1e3 * t, new_us=t_new * 1e3,
                     old_kernel_us=k_old, new_kernel_us=k_new,
                     old_gbs=nbytes / (t_old * 1e-3) / 1e9, new_gbs=nbytes / (t_new * 1e-3) / 1e9,
                     new_kernel_gbs=nbytes / (k_new * 1e-6) / 1e9)
            rows.append(r)
            print(f"{n:>8} {t:>3} | {r['old_us']:8.1f} {r['old_x_t_us']:9.1f} {r['old_gbs']:8.0f} | {r['new_us']:8.1f} "
                  f"{r['new_gbs']:8.0f} {100 * r['new_gbs'] / a.peak:5.0f}% | {k_old:8.1f} {k_new:8.1f} "
                  f"{r['new_kernel_gbs']:8.0f} {100 * r['new_kernel_gbs'] / a.peak:5.0f}% | "
                  f"{r['old_x_t_us'] / r['new_us']:16.2f}x", flush=True)
        del kc, vc, kn, vn
        torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(gpu=torch.cuda.get_device_name(), peak_gbs=a.peak, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
