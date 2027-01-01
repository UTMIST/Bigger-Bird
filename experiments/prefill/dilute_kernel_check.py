"""GPU check of `lean_prefill.diluted_attention` (stage F.2) before spending B200 hours on it.

    BB_GPU=B200 modal run bigger_bird/runtime/app.py --module experiments.prefill.dilute_kernel_check

1. each fused LSE backend of `attn_lse` against FP32 math (causal square and a rectangular no-mask block);
2. `diluted_attention` against a brute-force FP32 softmax (n 3000, window 256, GQA 8/2, BF16) for every row mode,
   with a sink, a needle span and single protected tokens (runs of length 1);
3. seconds per layer at 1M tokens (32 query / 8 KV heads, d 128, sink + 4 needle spans): dense SDPA, all rows diluted,
   a 303-row tail diluted.
"""
import math
import time

import torch
import torch.nn.functional as F

from bigger_bird.attention import lean_prefill as lp


def ref(q, k, v, scale, factor, window, protect, rows):
    H, Hk, n = q.shape[1], k.shape[1], q.shape[2]
    kk, vv = k[0].repeat_interleave(H // Hk, 0).float(), v[0].repeat_interleave(H // Hk, 0).float()
    s = torch.einsum("hqd,hkd->hqk", q[0].float(), kk) * scale
    qi, ki = torch.arange(n, device=q.device)[:, None], torch.arange(n, device=q.device)[None]
    far = (qi - ki > window) & ~protect[None] & (qi >= rows[0]) & (qi < rows[1])
    s = (s + far.float() * math.log(factor)).masked_fill(ki > qi, float("-inf"))
    return torch.einsum("hqk,hkd->hqd", s.softmax(-1), vv)[None]


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, time.perf_counter() - t


@torch.inference_mode()
def main():
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    for causal, lq, lk in ((True, 1000, 1000), (False, 1000, 37), (False, 700, 1)):
        q = torch.randn(2, 4, lq, 128, device=dev, dtype=dt)
        k, v = (torch.randn(2, 4, lk, 128, device=dev, dtype=dt) for _ in range(2))
        s = (q.float() @ k.float().transpose(-1, -2)) * 0.09
        if causal:
            s = s.masked_fill(torch.ones(lq, lk, dtype=torch.bool, device=dev).triu(1), float("-inf"))
        lse_ref, o_ref = s.logsumexp(-1), s.softmax(-1) @ v.float()
        for name in ("cudnn", "flash", "efficient"):
            lp._LSE["backend"] = name
            try:
                o, lse = lp.attn_lse(q, k, v, 0.09, causal)
                print("BACKEND", name, "causal", causal, lq, lk, "used", lp._LSE["backend"], "out err",
                      round((o.float() - o_ref).abs().max().item(), 4),
                      "lse err", round((lse - lse_ref).abs().max().item(), 5), flush=True)
            except Exception as e:                                               # noqa: BLE001 - report and go on
                print("BACKEND", name, causal, lq, lk, "FAILED", str(e).splitlines()[0][:160], flush=True)
    lp._LSE.clear()
    n, W = 3000, 256
    q = torch.randn(1, 8, n, 128, device=dev, dtype=dt)
    k, v = (torch.randn(1, 2, n, 128, device=dev, dtype=dt) for _ in range(2))
    protect = torch.zeros(n, dtype=torch.bool, device=dev)
    protect[:64] = True
    protect[1200:1230] = True
    protect[[700, 702, 2100]] = True
    for factor, rows in ((4.0, (0, n)), (4.0, (n - 303, n)), (4.0, (0, n - 303)), (1.0, (0, n)), (8.0, (0, n))):
        dil = {"factor": factor, "window": W, "protect": protect, "rows": rows}
        got = lp.diluted_attention(q, k, v, 128 ** -0.5, dil)
        err = (got.float() - ref(q, k, v, 128 ** -0.5, factor, W, protect, rows)).abs().max().item()
        print("DILUTE", "factor", factor, "rows", rows, "max err", round(err, 4), "OK" if err < 0.03 else "WRONG",
              "backend", lp._LSE.get("backend"), flush=True)
    n = 1 << 20
    q = torch.randn(1, 32, n, 128, device=dev, dtype=dt)
    k, v = (torch.randn(1, 8, n, 128, device=dev, dtype=dt) for _ in range(2))
    protect = torch.zeros(n, dtype=torch.bool, device=dev)
    protect[:64] = True
    for p in (0.1, 0.35, 0.6, 0.85):
        protect[int(p * n):int(p * n) + 24] = True
    sdpa = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=128 ** -0.5, enable_gqa=True)
    sdpa()
    _, t_sdpa = timed(sdpa)
    for rows in ((0, n), (n - 303, n)):
        dil = {"factor": 4.0, "window": 16384, "protect": protect, "rows": rows}
        _, t0 = timed(lambda: lp.diluted_attention(q, k, v, 128 ** -0.5, dil))
        _, t = timed(lambda: lp.diluted_attention(q, k, v, 128 ** -0.5, dil))
        print("TIMING n", n, "rows", rows, "diluted s/layer first", round(t0, 2), "then", round(t, 2),
              "sdpa s/layer", round(t_sdpa, 2), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1),
              flush=True)


if __name__ == "__main__":
    main()
