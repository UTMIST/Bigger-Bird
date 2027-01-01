"""Decode-step benchmark on a layer slice of the real model (see model_slice.py), with a per-kernel profile.

For each layer count L and cache length n: build bigger_bird.attention.graph_decode.StaticDecoder (the production decode path:
dense flash-decoding over the cache, as in v3 and v3 + eviction), fill the cache to n tokens, capture the CUDA graph
and time replays. Fits  t = fixed + L * per_layer  over the L values and reports the 32-layer estimate next to the
memory roofline (bytes read per token / measured copy bandwidth).

  python -m experiments.exp_22_decode_speed.bench_step --layers 1,2,4 --n 32832,131072 --profile
"""
import argparse
import json
import time

import torch

from experiments.exp_22_decode_speed.model_slice import load_slice

FULL_LAYERS = 32


def bandwidth_gbs(nbytes=1 << 30):
    """Achievable DRAM bandwidth: a read-heavy reduction over a 1 GB buffer (GB/s)."""
    x = torch.empty(nbytes // 2, dtype=torch.bfloat16, device="cuda").normal_()
    for _ in range(3):
        x.sum()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        x.sum()
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / 20
    del x
    torch.cuda.empty_cache()
    return nbytes / ms / 1e6


def time_replay(fn, iters):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def make_decoder(model, n, decoder_cls=None, **kw):
    from bigger_bird.attention.graph_decode import StaticDecoder
    cls = decoder_cls or StaticDecoder
    dec = cls(model, n + 512, **kw)
    with torch.inference_mode():
        for k, v in zip(dec.k, dec.v):
            k[:, :n].normal_(0, 1)
            v[:, :n].normal_(0, 1)
        dec.length.fill_(n)
        dec.position.fill_(n)
        dec.step_i.zero_()
        dec.feed(1000)
    return dec


def profile_step(dec, top=40):
    """Kernel list of one eager step (GPU times from CUPTI)."""
    from torch.profiler import ProfilerActivity, profile
    saved = dec._state()
    with torch.inference_mode():
        dec.step(); torch.cuda.synchronize()
        dec._restore(saved)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            dec.step()
            torch.cuda.synchronize()
        dec._restore(saved)
    rows = []
    for e in prof.key_averages():
        if e.device_type.name == "CUDA" and e.device_time_total > 0:
            rows.append({"name": e.key[:90], "calls": e.count, "us": e.device_time_total})
    rows.sort(key=lambda r: -r["us"])
    kernels = sum(r["calls"] for r in rows)
    return {"kernels": kernels, "gpu_us": sum(r["us"] for r in rows), "top": rows[:top]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--layers", default="1,2,4")
    p.add_argument("--n", default="32832,131072")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--random", action="store_true", help="random weights (no checkpoint read)")
    p.add_argument("--impl", default="static", help="static (bigger_bird.attention.graph_decode) or fused")
    p.add_argument("--fp8", action="store_true", help="weight-only FP8 (bigger_bird.runtime.fp8) for the decoder layers")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    bw = bandwidth_gbs()
    print(f"GPU {torch.cuda.get_device_name()}  copy bandwidth {bw:.0f} GB/s", flush=True)
    rows = []
    for L in map(int, a.layers.split(",")):
        model = load_slice(L, random=a.random)
        if a.fp8:
            from bigger_bird.runtime.fp8 import install_fp8
            install_fp8(model)
        layer_bytes = sum(t.numel() * t.element_size() for t in [*model.model.layers[0].parameters(),
                                                                   *model.model.layers[0].buffers()])
        head_bytes = model.lm_head.weight.numel() * model.lm_head.weight.element_size()
        for n in map(int, a.n.split(",")):
            if a.impl == "fused":
                from experiments.exp_22_decode_speed.fused_decode import FusedDecoder as cls
            else:
                cls = None
            dec = make_decoder(model, n, cls)
            row = {"layers": L, "n": n, "impl": a.impl}
            with torch.inference_mode():
                saved = dec._state()
                t0 = time.perf_counter()
                for _ in range(5):
                    dec.step()
                torch.cuda.synchronize()
                dec._restore(saved)
                row["eager_ms"] = time_replay(dec.step, 10)
                dec._restore(saved)
                dec.capture()
                dec.graph.replay()
                row["graph_ms"] = time_replay(dec.graph.replay, a.iters)
                dec._restore(saved)
            kv_bytes = n * dec.hk * dec.d * 2 * 2       # K and V, BF16, per layer
            row["bytes_per_layer"] = layer_bytes + kv_bytes
            row["bytes_fixed"] = head_bytes
            if a.profile:
                row["profile"] = profile_step(dec)
            rows.append(row)
            print(f"L={L} n={n:>7}  eager {row['eager_ms']:.3f} ms  graph {row['graph_ms']:.3f} ms"
                  + (f"  kernels {row['profile']['kernels']}" if a.profile else ""), flush=True)
            dec.graph = None
            del dec
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    # fit t = fixed + L * per_layer per n (least squares over the L values)
    fits = {}
    for n in sorted({r["n"] for r in rows}):
        pts = [(r["layers"], r["graph_ms"]) for r in rows if r["n"] == n]
        if len(pts) < 2:
            continue
        mx = sum(x for x, _ in pts) / len(pts)
        my = sum(y for _, y in pts) / len(pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
        fixed = my - slope * mx
        r0 = next(r for r in rows if r["n"] == n)
        roof_layer = r0["bytes_per_layer"] / bw / 1e6
        roof_fixed = r0["bytes_fixed"] / bw / 1e6
        fits[n] = {"per_layer_ms": slope, "fixed_ms": fixed, "est_32_ms": fixed + FULL_LAYERS * slope,
                   "roof_per_layer_ms": roof_layer, "roof_fixed_ms": roof_fixed,
                   "roof_32_ms": roof_fixed + FULL_LAYERS * roof_layer}
        f = fits[n]
        print(f"n={n:>7}: per layer {slope:.3f} ms (roofline {roof_layer:.3f}, {roof_layer / slope:.0%}), "
              f"fixed {fixed:.3f} ms (roofline {roof_fixed:.3f}); 32 layers ~{f['est_32_ms']:.2f} ms/token "
              f"(roofline {f['roof_32_ms']:.2f})", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(), "bandwidth_gbs": bw, "rows": rows, "fits": fits}, f,
                      indent=1)


if __name__ == "__main__":
    main()
