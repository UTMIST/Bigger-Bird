"""Microbenchmark: bit-plane decode reading the hi plane only (2-bit draft view) vs both planes (4-bit) vs exp 23's
packed 4-bit kernel and bigger_bird/kernels/turbo_decode.py, one layer, Llama-8B shapes (32 query / 8 KV heads, d = 128).

Random codes and norms (speed does not depend on values). Times: whole call in a CUDA graph (do_bench_cudagraph:
rotate + partial + merge + un-rotate) and the split-K partial kernel alone (torch.profiler). GB/s counts the bytes the
call must read (codes of the planes it touches + FP16 norms, K and V).

    python -m experiments.exp_28_kv_bitplane.bench --n 131072,524288 --t 1,5 --out bench.json
"""
import argparse
import json

import torch
from triton.testing import do_bench_cudagraph

from experiments.exp_23_turbo_tree.kernel import turbo_tree_decode
from experiments.exp_23_turbo_tree.reference import make_quantizer
from experiments.exp_28_kv_bitplane.bitplane import NestedCodebook
from experiments.exp_28_kv_bitplane.kernel import bitplane_decode
from bigger_bird.kernels.turbo_decode import turbo_decode

H, HK, D = 32, 8, 128


def kernel_us(fn, names, reps=20):
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    return sum(e.device_time_total for e in prof.key_averages() if e.key.startswith(names)) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="131072,524288")
    ap.add_argument("--t", default="1,5")
    ap.add_argument("--peak", type=float, default=760.0, help="GB/s (RTX 3080: 760)")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    tq = make_quantizer(D, 4, dev)
    cb = NestedCodebook("uniform")
    scale = D ** -0.5
    rows = []
    print(f"{torch.cuda.get_device_name()}  peak {a.peak:.0f} GB/s")
    print(f"{'n':>8} {'T':>2} {'arm':>28} | {'call us':>8} {'GB/s':>6} | {'kernel us':>9} {'GB/s':>6} {'%peak':>6}")
    for n in map(int, a.n.split(",")):
        g = torch.Generator(device=dev).manual_seed(0)
        rnd = lambda w: torch.randint(0, 256, (HK, n, w), dtype=torch.uint8, device=dev, generator=g)
        kc, vc = rnd(D // 2), rnd(D // 2)                       # packed 4-bit (exp 21 / 23 layout)
        khi, klo, vhi, vlo = rnd(D // 4), rnd(D // 4), rnd(D // 4), rnd(D // 4)
        kn = (torch.rand(HK, n, device=dev, generator=g) * 20 + 5).half()
        vn = (torch.rand(HK, n, device=dev, generator=g) * 5 + 1).half()
        norms = 2 * HK * n * 2
        b4, b2 = 2 * HK * n * D // 2 + norms, 2 * HK * n * D // 4 + norms
        for t in map(int, a.t.split(",")):
            q = torch.randn(t, H, D, device=dev, dtype=torch.bfloat16)
            two = lambda biased: (lambda: bitplane_decode(q, khi, None, kn, vhi, None, vn, cb, tq.rot, bits=2,
                                                          scale=scale, biased=biased))
            arms = {
                "planes 2-bit (hi, biased K)": (two("k"), "_plane_partial", b2),
                "planes 2-bit (hi, plain)": (two(""), "_plane_partial", b2),
                "planes 2-bit (hi, biased KV)": (two("kv"), "_plane_partial", b2),
                "planes 4-bit (hi + lo)": (lambda: bitplane_decode(q, khi, klo, kn, vhi, vlo, vn, cb, tq.rot, bits=4,
                                                                   scale=scale), "_plane_partial", b4),
                "exp23 packed 4-bit": (lambda: turbo_tree_decode(q, kc, kn, vc, vn, tq.c_list, tq.rot, scale=scale),
                                       "_prefix_partial", b4),
            }
            if t == 1:
                arms["turbo_decode packed 4-bit"] = (lambda: turbo_decode(q[0], kc, kn, vc, vn, tq.c_list, tq.rot,
                                                                          scale=scale), "_partial", b4)
            for name, (fn, kname, nbytes) in arms.items():
                fn()                                            # autotune / variant pick outside the graph
                t_call = do_bench_cudagraph(fn, rep=200) * 1e3
                t_k = kernel_us(fn, kname)
                r = dict(n=n, t=t, arm=name, bytes=nbytes, call_us=t_call, kernel_us=t_k,
                         call_gbs=nbytes / t_call / 1e3, kernel_gbs=nbytes / t_k / 1e3)
                rows.append(r)
                print(f"{n:>8} {t:>2} {name:>28} | {t_call:8.1f} {r['call_gbs']:6.0f} | {t_k:9.1f} "
                      f"{r['kernel_gbs']:6.0f} {100 * r['kernel_gbs'] / a.peak:5.0f}%", flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"gpu": torch.cuda.get_device_name(), "peak_gbs": a.peak, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
