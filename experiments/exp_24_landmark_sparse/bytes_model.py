"""Bytes read per decode step: chunk-summary selection vs dense attention over the 4-bit TurboKV cache.

Llama-8B / Nemotron-8B shapes: head_dim 128, 8 KV heads, 32 layers. One K or V vector in the cache is 64 bytes of
packed 4-bit codes + an fp16 norm (66 B). Per layer and KV head a sparse step reads
  scan      all chunk summaries (N / C of them), or with two levels the group summaries + the kept groups' chunks;
  always    sink + window keys and values;
  selected  keys of rescore * B tokens (the chosen chunks, rescored exactly) + values of the B kept tokens.
"Full-scan top-k" is finding 6's approach: score every 4-bit key, then read the values of the kept tokens.

H100 time = bytes / (3.35 TB/s * efficiency). The dense 4-bit kernel reaches ~34% of peak at 1M (0.98 ms/layer
measured vs 0.33 ms at peak, exp_21 SUMMARY), so the projection uses 34% for everything and adds a fixed
per-layer overhead for the extra kernels (scan, top-k, gather-attention: ~4 launches, `--launch-us` each, inside
a CUDA graph). Both are assumptions, not measurements.

  python -m experiments.exp_24_landmark_sparse.bytes_model
"""
import argparse
import json
import os

from experiments.exp_24_landmark_sparse.landmark import step_bytes, token_bytes

D, HK, LAYERS = 128, 8, 32
SINK, WINDOW = 64, 256
CANDIDATES = [
    dict(name="mean-fp8 C=32 B=1024 rescore x4", C=32, variant="mean", store="fp8", budget=1024, rescore=4),
    dict(name="mean-fp8 C=32 B=1024 rescore x4 +tail (e2e 37/40)", C=32, variant="mean", store="fp8", budget=1024,
         rescore=4, tail=True),
    dict(name="mean-fp8 C=64 B=1024 rescore x16 +tail", C=64, variant="mean", store="fp8", budget=1024, rescore=16,
         tail=True),
    dict(name="mean-fp8 C=32, 8192 chunk tokens, no rescore, +tail, window 4096", C=32, variant="mean",
         store="fp8", budget=8192, rescore=1, tail=True, window=4096),
    dict(name="mean-fp8 C=64 B=2048 rescore x16 +tail, window 4096", C=64, variant="mean", store="fp8", budget=2048,
         rescore=16, tail=True, window=4096),
    dict(name="lowrank-r2 fp8 C=64 B=1024 rescore x4 +tail", C=64, variant="lowrank", rank=2, store="fp8",
         budget=1024, rescore=4, tail=True),
    dict(name="bound-fp8 C=64 B=1024 rescore x4", C=64, variant="bound", store="fp8", budget=1024, rescore=4),
    dict(name="mean-fp8 C=128 B=1024 rescore x4", C=128, variant="mean", store="fp8", budget=1024, rescore=4),
    dict(name="mean-fp8 C=32 B=1024 rescore x4, 2 levels (S=16, keep 64)", C=32, variant="mean", store="fp8",
         budget=1024, rescore=4, group=16, group_keep=64),
]


def full_scan_topk(N, budget=512):
    tb = token_bytes(D)
    return N * tb + (SINK + WINDOW) * 2 * tb + budget * tb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eff", type=float, default=0.34, help="fraction of 3.35 TB/s achieved")
    ap.add_argument("--launch-us", type=float, default=4.0, help="per extra kernel per layer")
    ap.add_argument("--out", default="experiments/exp_24_landmark_sparse/results/bytes_model.json")
    a = ap.parse_args()
    bw = 3.35e12 * a.eff
    rows = []
    for N in (32768, 131072, 1048576):
        dense = N * 2 * token_bytes(D)
        fs = full_scan_topk(N)
        rows.append({"N": N, "config": "dense 4-bit", "bytes_head_layer": dense, "reduction": 1.0,
                     "ms_per_token_attention": dense * HK * LAYERS / bw * 1e3})
        rows.append({"N": N, "config": "full-scan top-512 (finding 6)", "bytes_head_layer": fs,
                     "reduction": dense / fs, "ms_per_token_attention": fs * HK * LAYERS / bw * 1e3})
        for c in CANDIDATES:
            kw = {"sink": SINK, "window": WINDOW, **{k: v for k, v in c.items() if k != "name"}}
            b = step_bytes(N, D, **kw)
            ms = b["total"] * HK * LAYERS / bw * 1e3 + LAYERS * 3 * a.launch_us / 1e3
            rows.append({"N": N, "config": c["name"], "bytes_head_layer": b["total"], "scan": b["scan"],
                         "selected": b["selected"] + b["always"], "reduction": b["reduction"],
                         "ms_per_token_attention": ms})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"assumptions": {"head_dim": D, "kv_heads": HK, "layers": LAYERS, "sink": SINK, "window": WINDOW,
                                   "hbm_TBps": 3.35, "efficiency": a.eff, "extra_kernels_per_layer": 3,
                                   "launch_us": a.launch_us}, "rows": rows}, f, indent=1)
    print(f"{'config':62s} {'N':>8s} {'KB/head/layer':>14s} {'vs dense':>9s} {'ms/token (32 layers)':>21s}")
    for r in rows:
        print(f"{r['config']:62s} {r['N']:8d} {r['bytes_head_layer'] / 1024:14.1f} {r['reduction']:8.1f}x "
              f"{r['ms_per_token_attention']:21.2f}")


if __name__ == "__main__":
    main()
