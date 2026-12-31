"""Launch / bubble overhead of the fused decode step, and what PDL + fewer kernels buy (exp 30).

Three measurements, all inside CUDA graphs (the production decode path):

  empty    a graph of K back-to-back trivial kernels (1 program, or 256 programs): the floor cost of one graph
           kernel node (launch + drain), per kernel.
  fit      one fused kernel at several sizes, 20 back-to-back launches per graph: time = fixed + bytes / bw. The
           intercept is the per-kernel fixed cost of a real kernel (launch, CTA ramp-up, tail, gap), the slope its
           streaming bandwidth. Done for the o_proj-style GEMV (vary rows) and attention (vary cache length).
  step     a full L-layer decode step (layers share layer 0's weights, each with its own KV cache: the same DRAM
           traffic as an L-layer model; see pdl_decode.replicate_layers) for exp 22 FusedDecoder and the exp 30
           LaunchDecoder variants: graph replay ms/token, plus one profiled replay (CUPTI kernel timestamps inside
           the graph): busy time, inter-kernel gaps, per-kernel durations vs the bytes each one must read.

  python -m experiments.exp_30_launch.bench_launch --layers 32 --n 4096,32832 --out results/3080.json
"""
import argparse
import json
import statistics

import torch
import triton
import triton.language as tl

from experiments.exp_22_decode_speed import fused_kernels as fk
from experiments.exp_22_decode_speed.bench_step import bandwidth_gbs, make_decoder
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
from experiments.exp_22_decode_speed.model_slice import load_slice
from experiments.exp_30_launch.pdl_decode import LaunchDecoder, replicate_layers


@triton.jit
def _nop(X, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(X + i, tl.load(X + i) + 1)


def graph_time_ms(fn, reps=5, iters=20):
    """Capture fn() once into a graph; min over reps of the mean replay time (ms)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / iters)
    return best


def bench_empty(k=200):
    out = {}
    for progs in (1, 256):
        x = torch.zeros(progs * 128, device="cuda")

        def fn():
            for _ in range(k):
                _nop[(progs,)](x, 128, num_warps=4)
        out[f"programs_{progs}_us_per_kernel"] = graph_time_ms(fn) * 1e3 / k
    print(f"empty kernels in a graph: {out}", flush=True)
    return out


def _fit(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def bench_fit(reps=20):
    """Per-kernel fixed cost: intercept of time vs bytes for a GEMV and for attention (+ merge)."""
    dev = "cuda"
    res = {}
    k = 4096
    pts = []
    for n in (512, 1024, 2048, 4096, 8192, 14336):
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        x = torch.randn(k, device=dev, dtype=torch.bfloat16)
        h = torch.zeros(n, device=dev, dtype=torch.bfloat16)

        def fn():
            for _ in range(reps):
                fk.gemv_residual(x, w, None, h, "o")
        t = graph_time_ms(fn) * 1e3 / reps
        pts.append((n * k * 2, t))
        del w
    a, b = _fit([p[0] for p in pts], [p[1] for p in pts])
    res["gemv"] = {"points_bytes_us": pts, "fixed_us": a, "gbs": 1e-3 / b}
    hk, g, d = 8, 4, 128
    pts = []
    for n in (1024, 4096, 16384, 32768):
        cap = n + 512
        q = torch.randn(hk * g * d, device=dev, dtype=torch.bfloat16)
        kc = torch.randn(hk, cap, d, device=dev, dtype=torch.bfloat16)
        vc = torch.randn_like(kc)
        length = torch.tensor([n - 1], device=dev)
        splits, split_len = fk.attn_splits(cap, hk, q.device)
        pm = torch.empty(hk * splits * g, device=dev)
        pl = torch.empty_like(pm)
        po = torch.empty(hk * splits * g, d, device=dev)
        o = torch.empty_like(q)

        def fn():
            for _ in range(reps):
                fk.attention(q, kc, vc, length, pm, pl, po, o, splits=splits, split_len=split_len, groups=g,
                             scale=0.088)
        t = graph_time_ms(fn) * 1e3 / reps
        pts.append((n * hk * d * 2 * 2, t))
        del kc, vc
    a, b = _fit([p[0] for p in pts], [p[1] for p in pts])
    res["attention_2kernels"] = {"points_bytes_us": pts, "fixed_us": a, "gbs": 1e-3 / b}
    print(f"fixed cost per kernel (intercept): GEMV {res['gemv']['fixed_us']:.2f} us at {res['gemv']['gbs']:.0f} GB/s;"
          f" attention partial+merge {a:.2f} us at {1e-3 / b:.0f} GB/s", flush=True)
    torch.cuda.empty_cache()
    return res


def bench_fusions(ns=(4096, 32832, 131072), reps=20):
    """Fused attention (last-split merge) vs exp 22 partial + merge, each in a graph of `reps` launches (us/call)."""
    from experiments.exp_30_launch import pdl_kernels as pk
    dev, hk, g, d = "cuda", 8, 4, 128
    out = []
    for n in ns:
        cap = n + 512
        q = torch.randn(hk * g * d, device=dev, dtype=torch.bfloat16)
        kc = torch.randn(hk, cap, d, device=dev, dtype=torch.bfloat16)
        vc = torch.randn_like(kc)
        length = torch.tensor([n - 1], device=dev)
        splits, split_len = fk.attn_splits(cap, hk, q.device)
        pm = torch.empty(hk * splits * g, device=dev)
        pl = torch.empty_like(pm)
        po = torch.empty(hk * splits * g, d, device=dev)
        o = torch.empty_like(q)
        cnt = torch.zeros(hk, device=dev, dtype=torch.int32)
        kw = dict(splits=splits, split_len=split_len, groups=g, scale=0.088)
        row = {"n": n, "splits": splits}
        row["exp22_us"] = graph_time_ms(lambda: [fk.attention(q, kc, vc, length, pm, pl, po, o, **kw)
                                                 for _ in range(reps)]) * 1e3 / reps
        row["partial_only_us"] = graph_time_ms(lambda: [pk._attn_partial[(hk, splits)](
            q, kc, vc, length, pm, pl, po, kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), split_len, splits,
            g, 16, d, fk.Launch.attn["BN"], 0.088, False, False, num_warps=4, num_stages=2)
            for _ in range(reps)]) * 1e3 / reps
        for defer in (False, True):
            row[f"fused_defer{int(defer)}_us"] = graph_time_ms(lambda: [pk.attention(
                q, kc, vc, length, pm, pl, po, o, cnt=cnt, defer=defer, **kw) for _ in range(reps)]) * 1e3 / reps
        out.append(row)
        print("attention  " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                        for k, v in row.items()), flush=True)
        del kc, vc
        torch.cuda.empty_cache()
    return out


SHORT = {"_qkv_rope": "qkv", "_attn_partial": "attn", "_attn_merge": "merge", "_attn_fused": "attn+merge",
         "_gemv_residual": "gemv_res", "_gate_up": "gate_up", "_head_argmax": "head", "_finish": "finish",
         "_head_finish": "head+finish"}


def profile_replay(graph, reps=3):
    """Kernel timestamps of one graph replay (best of reps by span): busy, gaps, per-name durations (us)."""
    from torch.profiler import ProfilerActivity, profile
    best = None
    for _ in range(reps):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            graph.replay()
            torch.cuda.synchronize()
        ev = sorted((e for e in prof.events() if e.device_type.name == "CUDA" and "Memcpy" not in e.name
                     and "Memset" not in e.name), key=lambda e: e.time_range.start)
        span = ev[-1].time_range.end - ev[0].time_range.start
        if best is None or span < best[0]:
            best = (span, ev)
    span, ev = best
    gaps = [b.time_range.start - a.time_range.end for a, b in zip(ev, ev[1:])]
    by = {}
    for e in ev:
        by.setdefault(SHORT.get(e.name, e.name[:40]), []).append(e.time_range.end - e.time_range.start)
    return {"kernels": len(ev), "span_us": span, "busy_us": sum(e.time_range.end - e.time_range.start for e in ev),
            "gap_total_us": sum(gaps), "gap_median_us": statistics.median(gaps), "gap_max_us": max(gaps),
            "per_kernel_us": {k: {"count": len(v), "median": statistics.median(v), "total": sum(v)}
                              for k, v in by.items()}}


def kernel_bytes(dec, n):
    """Bytes each kernel must read per call (weights + KV), for the roofline column."""
    w = dec.w[0]
    nb = lambda t: t.numel() * t.element_size()
    kv = n * dec.hk * dec.d * 2 * 2
    return {"qkv": nb(w["qkv"]), "attn": kv, "attn+merge": kv, "gemv_res": (nb(w["o"]) + nb(w["dn"])) / 2,
            "gate_up": nb(w["gu"]), "head": nb(dec.head_w), "head+finish": nb(dec.head_w)}


VARIANTS = {
    "exp22": (FusedDecoder, {}),
    "fuse_attn": (LaunchDecoder, dict(fuse_attn=True, fuse_head=False)),
    "fuse_attn_head": (LaunchDecoder, dict(fuse_attn=True, fuse_head=True)),
    "fuse_attn_head_pf": (LaunchDecoder, dict(fuse_attn=True, fuse_head=True, prefetch=True)),
    # sm90+ only (skipped elsewhere: they would fall back to the variants above)
    "pdl": (LaunchDecoder, dict(pdl=True, fuse_attn=False, fuse_head=False)),
    "pdl_pf": (LaunchDecoder, dict(pdl=True, fuse_attn=False, fuse_head=False, prefetch=True)),
    "pdl_early": (LaunchDecoder, dict(pdl=True, fuse_attn=False, fuse_head=False, early=True)),
    "pdl_early_pf": (LaunchDecoder, dict(pdl=True, fuse_attn=False, fuse_head=False, early=True, prefetch=True)),
    "pdl_fused": (LaunchDecoder, dict(pdl=True, fuse_attn=True, fuse_head=True)),
}


def bench_step(model, layers, n, variants, bw, iters=30, reps=5):
    rows = []
    from experiments.exp_30_launch.launch_policy import pdl_supported
    for name in variants:
        cls, kw = VARIANTS[name]
        if kw.get("pdl") and not pdl_supported():
            print(f"{name:>18}  skipped (no PDL on this GPU)", flush=True)
            continue
        dec = replicate_layers(make_decoder(model, n, cls, **kw), layers)
        with torch.inference_mode():
            for k, v in zip(dec.k, dec.v):
                k[:, :n].normal_(0, 1)
                v[:, :n].normal_(0, 1)
            dec.length.fill_(n)
            dec.position.fill_(n)
            saved = dec._state()
            dec.capture()
            dec.graph.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            best = float("inf")
            for _ in range(reps):
                dec._restore(saved)
                e0.record()
                for _ in range(iters):
                    dec.graph.replay()
                e1.record()
                torch.cuda.synchronize()
                best = min(best, e0.elapsed_time(e1) / iters)
            dec._restore(saved)
            prof = profile_replay(dec.graph)
            dec._restore(saved)
        kb = kernel_bytes(dec, n)
        for k, v in prof["per_kernel_us"].items():
            if k in kb:
                v["roofline_us"] = kb[k] / bw / 1e3
        total_bytes = layers * (sum(kb[k] for k in ("qkv", "attn", "gate_up")) + 2 * kb["gemv_res"]) + kb["head"]
        row = {"variant": name, "layers": layers, "n": n, "graph_ms": best, "roofline_ms": total_bytes / bw / 1e6,
               "profile": prof}
        rows.append(row)
        print(f"{name:>18}  L={layers} n={n:>6}  graph {best:.3f} ms  kernels {prof['kernels']}  "
              f"profiled span {prof['span_us'] / 1e3:.3f} ms busy {prof['busy_us'] / 1e3:.3f} ms "
              f"gaps {prof['gap_total_us']:.0f} us (median {prof['gap_median_us']:.2f})  "
              f"roofline {row['roofline_ms']:.3f} ms", flush=True)
        for k, v in prof["per_kernel_us"].items():
            print(f"      {k:>12} x{v['count']:<4} median {v['median']:8.2f} us"
                  + (f"  roofline {v['roofline_us']:8.2f} us  excess {v['median'] - v['roofline_us']:6.2f}"
                     if "roofline_us" in v else ""), flush=True)
        dec.graph = None
        del dec
        torch.cuda.empty_cache()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--n", default="4096,32832")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--skip", default="", help="comma list of: empty,fit,fusions,step")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    skip = set(a.skip.split(","))
    bw = bandwidth_gbs()
    cap = torch.cuda.get_device_capability()
    print(f"GPU {torch.cuda.get_device_name()} sm{cap[0]}{cap[1]}  bandwidth {bw:.0f} GB/s  triton {triton.__version__}",
          flush=True)
    res = {"gpu": torch.cuda.get_device_name(), "sm": cap, "bandwidth_gbs": bw, "triton": triton.__version__}
    if "empty" not in skip:
        res["empty"] = bench_empty()
    if "fit" not in skip:
        res["fit"] = bench_fit()
    if "fusions" not in skip:
        res["fusions"] = bench_fusions()
    if "step" not in skip:
        model = load_slice(1, random=True)
        if a.fp8:
            from bigger_bird.runtime.fp8 import install_fp8
            install_fp8(model)
        res["step"] = []
        for n in map(int, a.n.split(",")):
            res["step"] += bench_step(model, a.layers, n, a.variants.split(","), bw)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
