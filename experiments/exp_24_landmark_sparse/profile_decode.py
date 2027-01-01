"""Kernel-level profile of one landmark decode step (torch.profiler, CUDA time per kernel), random 4-bit cache.

  python -m experiments.exp_24_landmark_sparse.profile_decode --n 524288 --budget 8192
"""
import argparse

import torch

from bigger_bird.kernels.turbo_decode import landmark_summarize, turbo_decode_landmark
from bigger_bird.attention.turbo_kv import TurboQuantizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=524288)
    p.add_argument("--budget", type=int, default=8192)
    a = p.parse_args()
    h, hk, d, C, n = 32, 8, 128, 32, a.n
    quant = TurboQuantizer(d, 4, "cuda")
    cap = n + 512
    kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
    kn = (torch.rand(hk, cap, device="cuda") * 20 + 5).half()
    vn = (torch.rand(hk, cap, device="cuda") * 3 + 0.5).half()
    mk = torch.zeros(hk, -(-cap // C), d, dtype=torch.uint8, device="cuda")
    mv = torch.zeros_like(mk)
    landmark_summarize(kc, kn, vc, vn, mk, mv, quant.c_list, C, lo=0, hi=n)
    q = torch.randn(h, d, device="cuda", dtype=torch.bfloat16)
    nt = torch.tensor([n], device="cuda")
    f = lambda: turbo_decode_landmark(q, kc, kn, vc, vn, mk, mv, quant.c_list, quant.rot, scale=d ** -0.5, C=C,
                                      budget=a.budget, n=nt)
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            f()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=60))


if __name__ == "__main__":
    main()
