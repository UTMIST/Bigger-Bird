"""Microbench + config sweep: exp 32 split-K FP8 skinny GEMM (fp8_gemv.py) vs exp 31 fused_rows at Nemotron-8B shapes.

For each shape (qkv, o, gate_up, down, lm_head) and T in --ts: CUDA-graph time of the exp 31 kernel (its own
autotuned config) and of every fp8_gemv config in the sweep; picks the fastest config at T=1 (also must be fastest-ish
at T=4: ranked by the mean over --ts), checks its row invariance over T = 1..16 and its error vs an FP32 reference,
and prints the CONFIGS table to paste into fp8_gemv.py. Weights are random FP8 E4M3 with per-row scales.

  python -m experiments.exp_32_trained_sparse.bench_fp8_gemv --out /scratch/dwjj/results/exp_32/fp8_gemv_bench.json
"""
import argparse
import itertools
import json
from pathlib import Path

import torch

SHAPES = {                       # name: (kind, N, K) for Nemotron-8B (hidden 4096, inter 14336, 32q/8kv x 128, vocab 128256)
    "qkv": ("lin", 6144, 4096),
    "o": ("lin", 4096, 4096),
    "gate_up": ("gate_up", 14336, 4096),
    "down": ("lin", 4096, 14336),
    "lm_head": ("lin", 128256, 4096),
}
PER_LAYER = {"qkv": 32, "o": 32, "gate_up": 32, "down": 32, "lm_head": 1}


def graph_us(fn, iters=50, inner=10):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (iters * inner)


def make_w(n, k, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8).to(dev).contiguous()
    s = (torch.rand(n, generator=g) * 0.02 + 0.005).float().to(dev)
    return w, s


def cfg_of(bn, bk, split, warps, stages, k):
    kch = -(-(-(-k // split)) // bk) * bk
    return (bn, bk, -(-k // kch), warps, stages, kch)


@torch.inference_mode()
def main(argv=None):
    from experiments.exp_31_fast_spec.fused_rows import fused_gate_up_silu, fused_linear
    from experiments.exp_32_trained_sparse.fp8_gemv import TP, fp8_gate_up_silu, fp8_linear

    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES))
    ap.add_argument("--ts", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--bns", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--bks", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    ap.add_argument("--warps", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--stages", type=int, nargs="+", default=[3, 4, 6])
    ap.add_argument("--out", default="/scratch/dwjj/results/exp_32/fp8_gemv_bench.json")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    report = {"gpu": torch.cuda.get_device_name(0), "shapes": {}}
    best_cfgs = {}
    for name in a.shapes:
        kind, n, k = SHAPES[name]
        w, s = make_w(n, k, dev, 1)
        w2, s2 = make_w(n, k, dev, 2) if kind == "gate_up" else (None, None)
        nbytes = w.numel() * (2 if kind == "gate_up" else 1)
        xs = {t: torch.randn(t, k, device=dev, dtype=torch.bfloat16) for t in range(1, TP + 1)}
        if kind == "gate_up":
            old = lambda x: fused_gate_up_silu(x, w, s, w2, s2)
            new = lambda x, c: fp8_gate_up_silu(x, w, s, w2, s2, cfg=c)
        else:
            old = lambda x: fused_linear(x, w, s)
            new = lambda x, c: fp8_linear(x, w, s, cfg=c)
        rec = {"kind": kind, "N": n, "K": k, "weight_MB": round(nbytes / 1e6, 1), "old_us": {}, "sweep": []}
        for t in a.ts:
            rec["old_us"][t] = round(graph_us(lambda: old(xs[t])), 2)
        tiles_ok = lambda bn: n // bn >= 1
        for bn, bk, split, warps, stages in itertools.product(a.bns, a.bks, a.splits, a.warps, a.stages):
            if not tiles_ok(bn) or split * bk > k or (kind == "gate_up" and bn * bk > 64 * 256):
                continue
            c = cfg_of(bn, bk, split, warps, stages, k)
            try:
                us = {t: round(graph_us(lambda: new(xs[t], c), iters=20), 2) for t in a.ts}
            except Exception as e:                     # out of shared memory etc.
                rec["sweep"].append({"cfg": [bn, bk, split, warps, stages], "error": repr(e)[:120]})
                continue
            rec["sweep"].append({"cfg": [bn, bk, split, warps, stages], "us": us})
        ok = [r for r in rec["sweep"] if "us" in r]
        best = min(ok, key=lambda r: sum(r["us"].values()) / len(r["us"]))
        bc = cfg_of(*best["cfg"], k)
        # re-time the winner and the old kernel with more iterations
        rec["new_us"] = {t: round(graph_us(lambda: new(xs[t], bc), iters=200), 2) for t in a.ts}
        rec["old_us"] = {t: round(graph_us(lambda: old(xs[t]), iters=200), 2) for t in a.ts}
        rec["best_cfg"] = best["cfg"]
        rec["new_TBps"] = {t: round(nbytes / (u * 1e-6) / 1e12, 2) for t, u in rec["new_us"].items()}
        rec["old_TBps"] = {t: round(nbytes / (u * 1e-6) / 1e12, 2) for t, u in rec["old_us"].items()}
        # row invariance of the winner over T = 1..16 and error vs FP32 (both kernels) at T = 16
        full = new(xs[TP], bc)
        rec["row_invariant"] = all(torch.equal(new(xs[TP][:t], bc), full[:t]) for t in range(1, TP + 1))
        x = xs[TP]
        wf = w.view(torch.float8_e4m3fn).float() * s[:, None]
        if kind == "gate_up":
            wf2 = w2.view(torch.float8_e4m3fn).float() * s2[:, None]
            gr, ur = x.float() @ wf.T, x.float() @ wf2.T
            ref = torch.nn.functional.silu(gr) * ur
        else:
            ref = x.float() @ wf.T
        o = old(x)
        rec["err_vs_fp32"] = {"new_mean": (full.float() - ref).abs().mean().item(),
                              "old_mean": (o.float() - ref).abs().mean().item(),
                              "new_max": (full.float() - ref).abs().max().item(),
                              "old_max": (o.float() - ref).abs().max().item()}
        best_cfgs[(kind, n, k)] = tuple(best["cfg"])
        report["shapes"][name] = rec
        print(f"{name:8s} N={n} K={k} {rec['weight_MB']:7.1f} MB  old {rec['old_us']} us ({rec['old_TBps']} TB/s)  "
              f"new {rec['new_us']} us ({rec['new_TBps']} TB/s) cfg={best['cfg']} invariant={rec['row_invariant']} "
              f"err mean new/old {rec['err_vs_fp32']['new_mean']:.3e}/{rec['err_vs_fp32']['old_mean']:.3e}",
              flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1))
    # per-forward projection (T=1): 32 x (qkv + o + gate_up + down) + lm_head
    for key in ("old_us", "new_us"):
        tot = sum(PER_LAYER[nm] * report["shapes"][nm][key][a.ts[0]] for nm in report["shapes"])
        report[f"forward_{key}_T{a.ts[0]}"] = round(tot, 1)
    print(f"per forward (T={a.ts[0]}): old {report.get('forward_old_us_T' + str(a.ts[0]))} us, "
          f"new {report.get('forward_new_us_T' + str(a.ts[0]))} us", flush=True)
    print("CONFIGS = {" + ", ".join(f"{k!r}: {v!r}" for k, v in best_cfgs.items()) + "}", flush=True)
    report["configs"] = {str(k): v for k, v in best_cfgs.items()}
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
