"""Correctness and speed of bigger_bird/kernels/bigger_bird_flash_v7.py (compacted, causally skipped routed keys) against v6.

  python -m experiments.prefill.kernel_v7_check --tag k7_h100                 # Trillium: experiments/prefill/kernel_v7_trillium.sbatch

Correctness: v7 must equal v6 bit for bit (torch.equal) for the same block sizes, on sorted shared routes with the
edge cases (ragged lengths, window < block, exact tail, window > n, t < n); with -1 padded routes the slot order
differs, so only BF16-rounding agreement is required there. Speed: v6 and v7
(including v7's per-call compaction, also timed alone) at 128K and 1M tokens, over window / routed budgets.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from bigger_bird.kernels.bigger_bird_flash import bigger_bird_flash
from bigger_bird.kernels.bigger_bird_flash_v6 import bigger_bird_flash_v6
from bigger_bird.kernels.bigger_bird_flash_v7 import bigger_bird_flash_v7, compact_routes

RESULTS = Path(os.environ.get("BB_RESULTS", "/vol/results")) / "kernels"
H, HK, D = 32, 8, 128
CFGS = ((64, 64, 4, 2, 0), (128, 64, 4, 2, 0), (128, 64, 4, 2, 1), (128, 128, 8, 2, 1), (64, 64, 4, 3, 1))


def qkv(n, t=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = t or n
    q = torch.randn(t, H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    k = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    v = torch.randn(n, HK, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
    return q, k, v


def shared_routes(n, front, window, r, seed=0, empty=0):
    """Sorted unique routes per head before the last window; `empty` > 0 sets that many leading slots of every
    other head to -1 (as a head with fewer candidates would have)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    far = max(n - window - front, 1)
    r = min(r, far)
    idx = torch.stack([torch.randperm(far, device="cuda", generator=g)[:r] + front for _ in range(H)]).sort(-1).values
    idx = idx.to(torch.int32)
    if empty:
        idx[::2, :empty] = -1
    return idx[:, None, :]


def kw(front, window):
    return dict(front=front, window=window, route_chunk=None, num_heads=H, kv_groups=H // HK, scale=D ** -0.5)


def compare(name, q, k, v, idx, front, window, exact=True):
    """exact=False: same keys, different routed slot order (-1 slots), so only BF16-rounding agreement is expected."""
    row = {"case": name, "identical": True, "max_abs_vs_v6": 0.0, "max_abs_vs_v3": 0.0, "errors": []}
    ref = bigger_bird_flash(q, k, v, idx, token_mask=None, **kw(front, window))
    for bm, bn, nw, ns, tma in CFGS:
        c = dict(block_m=bm, block_n=bn, num_warps=nw, num_stages=ns, tma=bool(tma), **kw(front, window))
        try:
            a = bigger_bird_flash_v6(q, k, v, idx, **c)
            b = bigger_bird_flash_v7(q, k, v, idx, **c)
        except Exception as exc:                                    # e.g. TMA on a GPU without it
            row["errors"].append([[bm, bn, nw, ns, tma], str(exc).splitlines()[0][:160]])
            continue
        diff = float((a.float() - b.float()).abs().max())
        row["max_abs_vs_v6"] = max(row["max_abs_vs_v6"], diff)
        same = torch.equal(a, b) if exact else diff <= 2e-3
        row["identical"] &= same
        row["max_abs_vs_v3"] = max(row["max_abs_vs_v3"], float((b.float() - ref.float()).abs().max()))
        if not same:
            row.setdefault("mismatch", []).append([[bm, bn, nw, ns, tma], diff])
    print("CHECK", json.dumps(row), flush=True)
    return row


def bench(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def checks():
    S = 64
    out = []
    n = 70001
    q, k, v = qkv(n)
    out.append(compare("v3 W16K R512 n=70001", q, k, v, shared_routes(n, S, 16384, 512), S, 16384))
    # -1 slots: v6 reads them first, v7 sorts them last, so routed tiles sum in a different order (not bit-identical).
    out.append(compare("R512 with -1 slots", q, k, v, shared_routes(n, S, 16384, 512, empty=100), S, 16384,
                       exact=False))
    out.append(compare("t<n: last 3000 queries", q[:, -3000:], k, v, shared_routes(n, S, 16384, 512), S, 16384))
    none = torch.full((H, 1, 1), -1, dtype=torch.int32, device="cuda")
    out.append(compare("exact tail 256 of 70001", q[:, -256:], k, v, none, 0, n))
    out.append(compare("window > n", q[:, :5000], k[:, :5000], v[:, :5000], none, S, 16384))
    n2 = 40000
    q2, k2, v2 = qkv(n2, seed=1)
    out.append(compare("W4K R2K n=40000", q2, k2, v2, shared_routes(n2, S, 4096, 2048), S, 4096))
    out.append(compare("W=100 R=300 (window < block)", q2, k2, v2, shared_routes(n2, S, 100, 300), S, 100))
    out.append(compare("R=37 (not a tile multiple)", q2, k2, v2, shared_routes(n2, S, 4096, 37), S, 4096))
    return out


def speed(n, budgets):
    q, k, v = qkv(n)
    rows = []
    for W, R in budgets:
        idx = shared_routes(n, 64, W, R)
        for bm, bn, nw, ns, tma in ((64, 64, 4, 2, 0), (128, 64, 4, 2, 0), (128, 64, 4, 2, 1)):
            c = dict(block_m=bm, block_n=bn, num_warps=nw, num_stages=ns, tma=bool(tma), **kw(64, W))
            row = {"n": n, "window": W, "routed": R, "cfg": [bm, bn, nw, ns, tma]}
            try:
                row["v6_s"] = bench(lambda: bigger_bird_flash_v6(q, k, v, idx, **c))
                row["v7_s"] = bench(lambda: bigger_bird_flash_v7(q, k, v, idx, **c))
                row["compact_s"] = bench(lambda: compact_routes(k, v, idx, n=n, t=n, num_heads=H, kv_groups=H // HK,
                                                                window=W, block_m=bm, block_n=bn))
                row["speedup"] = row["v6_s"] / row["v7_s"]
            except Exception as exc:
                row["error"] = str(exc).splitlines()[0][:160]
            rows.append(row)
            print("SPEED", json.dumps(row), flush=True)
    del q, k, v
    torch.cuda.empty_cache()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--lengths", default="131072,1048576")
    p.add_argument("--budgets", default="16384:512,16384:4096,4096:512,4096:2048,4096:8192",
                   help="window:routed pairs")
    a = p.parse_args()
    rep = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "checks": checks(), "speed": []}
    budgets = [tuple(map(int, b.split(":"))) for b in a.budgets.split(",")]
    for n in map(int, a.lengths.split(",")):
        rep["speed"] += speed(n, budgets)
    ok = all(c["identical"] for c in rep["checks"])
    print("V7_IDENTICAL_TO_V6" if ok else "V7_MISMATCH", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps(rep, indent=2))
    print("WROTE", RESULTS / f"{a.tag}.json", flush=True)


if __name__ == "__main__":
    main()
