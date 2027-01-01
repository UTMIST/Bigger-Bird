"""Batched decode tokens/s vs batch size on a small GPU, extrapolated to 32 layers from layer slices.

Like exp 22's e2e_estimate.py: for L = 1, 2, 4 decoder layers of the 8B (model_slice.load_slice; random weights by
default since timing does not depend on the values, `--real` loads the checkpoint), one CUDA-graph step of
BatchedDecoder is timed (min over repeats) for each batch size B, KV format and cache length; t = fixed + L * per_layer
is fitted and evaluated at 32 layers. tok/s = B / t(32). Every sequence of a batch holds n tokens (`--ragged`: lengths
spread evenly over [n/2, n]). exp 22's batch-1 FusedDecoder is timed as the reference (`fused1`).

  python -m experiments.exp_29_batched.bench --kv bf16 --n 4096,16384 --batches 1,2,4,8,16 --out x.json
"""
import argparse
import json
import os

import torch

from experiments.exp_22_decode_speed.bench_step import make_decoder, time_replay
from experiments.exp_22_decode_speed.model_slice import load_slice
from experiments.exp_29_batched.batched_decode import BatchedDecoder


def step_ms(model, kv, n, B, ragged, reps=5, iters=20, splits=None):
    if kv == "fused1":
        from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
        dec = make_decoder(model, n, FusedDecoder)
    else:
        dec = BatchedDecoder(model, B, n + 64, kv=kv, splits=splits)
        lens = [n - (n // 2) * b // max(1, B - 1) for b in range(B)] if ragged and B > 1 else [n] * B
        dec.fill_random(lens)
    with torch.inference_mode():
        s = dec._state()
        dec.capture()
        best = float("inf")
        for _ in range(reps):
            dec._restore(s)
            best = min(best, time_replay(dec.graph.replay, iters))
    dec.graph = None
    del dec
    torch.cuda.empty_cache()
    return best


def tune(batches=(1, 4, 16), iters=30):
    """Sweep block sizes of the weight-streaming kernels at Llama-8B shapes; print the best per kernel (by the sum of
    times over `batches`). Copy the winners into batched_kernels.Launch."""
    import itertools
    from experiments.exp_29_batched import batched_kernels as bk
    dev, K, I, V = "cuda", 4096, 14336, 128256
    w_qkv = torch.randn(6144, K, device=dev, dtype=torch.bfloat16)
    w_o = torch.randn(K, K, device=dev, dtype=torch.bfloat16)
    w_gu = torch.randn(2 * I, K, device=dev, dtype=torch.bfloat16)
    w_dn = torch.randn(K, I, device=dev, dtype=torch.bfloat16)
    w_head = torch.randn(V, K, device=dev, dtype=torch.bfloat16)
    inv = torch.rand(64, device=dev)
    res = {}
    for name, keys in (("qkv", dict(BH=(16, 32), BK=(128, 256, 512))), ("o", dict(BN=(16, 32, 64), BK=(128, 256, 512))),
                       ("gate_up", dict(BN=(16, 32, 64), BK=(128, 256, 512))),
                       ("down", dict(BN=(16, 32, 64), BK=(128, 256, 512))), ("head", dict(BN=(32, 64, 128), BK=(128, 256)))):
        best = None
        for vals in itertools.product(*keys.values(), (4, 8), (2, 3, 4)):
            cfg = dict(zip(keys, vals[:-2]), num_warps=vals[-2], num_stages=vals[-1])
            setattr(bk.Launch, name, cfg)
            tot, per = 0.0, []
            try:
                for B in batches:
                    x = torch.randn(B, K, device=dev, dtype=torch.bfloat16)
                    if name == "qkv":
                        q = torch.empty(B, 4096, device=dev, dtype=torch.bfloat16)
                        kc = torch.empty(B, 8, 4, 128, device=dev, dtype=torch.bfloat16)
                        pos = torch.zeros(B, dtype=torch.long, device=dev)
                        fn = lambda: bk.qkv_rope(x, w_qkv, None, inv, pos, pos, q, kc, kc, nq=32, nkv=8, d=128)
                    elif name == "o":
                        h = torch.zeros(B, K, device=dev, dtype=torch.bfloat16)
                        fn = lambda: bk.gemm_residual(x, w_o, None, h, "o")
                    elif name == "gate_up":
                        act = torch.empty(B, I, device=dev, dtype=torch.bfloat16)
                        fn = lambda: bk.gate_up(x, w_gu, None, act)
                    elif name == "down":
                        xa = torch.randn(B, I, device=dev, dtype=torch.bfloat16)
                        h = torch.zeros(B, K, device=dev, dtype=torch.bfloat16)
                        fn = lambda: bk.gemm_residual(xa, w_dn, None, h, "down")
                    else:
                        npg = triton_cdiv(V, cfg["BN"])
                        pv = torch.empty(npg, bk.bp(B), device=dev)
                        pi = torch.empty(npg, bk.bp(B), device=dev, dtype=torch.int32)
                        fn = lambda: bk.head_argmax(x, w_head, pv, pi)
                    fn()
                    g = torch.cuda.CUDAGraph()          # time inside a graph: no host launch overhead
                    with torch.cuda.graph(g):
                        for _ in range(10):
                            fn()
                    us = min(time_replay(g.replay, max(1, iters // 10)) for _ in range(5)) * 1e3 / 10
                    del g
                    per.append(us)
                    tot += us
            except Exception as e:                  # shared memory / register limits
                print(f"{name} {cfg}: {type(e).__name__}", flush=True)
                continue
            print(f"{name} {cfg}: " + " ".join(f"B={b}:{u:.0f}us" for b, u in zip(batches, per)), flush=True)
            if best is None or tot < best[0]:
                best = (tot, cfg, per)
        res[name] = best
        setattr(bk.Launch, name, best[1])
    for name, (tot, cfg, per) in res.items():
        print(f"BEST {name}: {cfg} " + " ".join(f"B={b}:{u:.0f}us" for b, u in zip(batches, per)), flush=True)
    return res


def triton_cdiv(a, b):
    return -(-a // b)


def fit(pts):
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return slope, my - slope * mx


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kv", default="bf16", help="comma list of bf16, turbo4, fused1 (exp 22 batch 1)")
    p.add_argument("--n", default="4096,16384")
    p.add_argument("--batches", default="1,2,4,8,16")
    p.add_argument("--layers", default="1,2,4")
    p.add_argument("--ragged", action="store_true")
    p.add_argument("--real", action="store_true", help="real checkpoint weights instead of random")
    p.add_argument("--quant", default="bf16", choices=["bf16", "fp8"])
    p.add_argument("--tune", action="store_true", help="block-size sweep of the GEMM kernels, then exit")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if a.tune:
        tune()
        return
    rows = []
    for L in map(int, a.layers.split(",")):
        model = load_slice(L, random=not a.real)
        if a.quant == "fp8":
            from bigger_bird.runtime.fp8 import install_fp8
            install_fp8(model)
        for kv in a.kv.split(","):
            for n in map(int, a.n.split(",")):
                for B in (map(int, a.batches.split(",")) if kv != "fused1" else [1]):
                    try:
                        ms = step_ms(model, kv, n, B, a.ragged)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        print(f"L={L} {kv} n={n} B={B}: OOM", flush=True)
                        continue
                    rows.append({"layers": L, "kv": kv, "n": n, "B": B, "ms": ms})
                    print(f"L={L} {kv:6s} n={n:6d} B={B:3d}: {ms:.3f} ms/step", flush=True)
        model._exp29_weights = None
        del model
        torch.cuda.empty_cache()
    summary = []
    for kv in a.kv.split(","):
        for n in map(int, a.n.split(",")):
            for B in sorted({r["B"] for r in rows if (r["kv"], r["n"]) == (kv, n)}):
                pts = [(r["layers"], r["ms"]) for r in rows if (r["kv"], r["n"], r["B"]) == (kv, n, B)]
                if len(pts) < 2:
                    continue
                slope, fixed = fit(pts)
                t32 = fixed + 32 * slope
                summary.append({"kv": kv, "n": n, "B": B, "per_layer_ms": slope, "fixed_ms": fixed,
                                "step_ms_32": t32, "tok_s": 1e3 * B / t32})
    for s in summary:
        one = next((t for t in summary if (t["kv"], t["n"], t["B"]) == (s["kv"], s["n"], 1)), None)
        s["x_vs_B1"] = s["tok_s"] / one["tok_s"] if one else None
        print(f"{s['kv']:6s} n={s['n']:6d} B={s['B']:3d}: {s['per_layer_ms']:.3f} ms/layer + {s['fixed_ms']:.2f} "
              f"-> {s['step_ms_32']:.1f} ms/step (32 layers), {s['tok_s']:.0f} tok/s"
              + (f" ({s['x_vs_B1']:.2f}x vs B=1)" if s["x_vs_B1"] else ""), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"gpu": torch.cuda.get_device_name(), "rows": rows, "summary": summary, "args": vars(a)},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
