"""Offline budget for the lossless verify/plain step's non-attention work (H100, synthetic weights, CUDA graphs).

What one forward's linear + small-kernel time is made of, and how much a fused / persistent path could remove:
  A  fixed cost vs bandwidth: split-K fp8_linear over a grid of (N, K) at T = 1 and 16, fitted as
     t = a + bytes / B (a = per-kernel fixed cost in a graph, B = streaming bandwidth); plus an empty-kernel floor
  B  gate_up vs one linear of the same bytes (N = 2 x 14336): is gate_up's 2.5 TB/s the two-stream kernel or the
     shape? (best of a small config sweep for each)
  C  one layer's non-attention chain x 32 in one graph (rms -> qkv -> rope -> o+res -> rms -> gate_up -> down+res),
     exp 31 vs split-K linears, against the sum of the same kernels timed alone and against the cost model
     sum(a + bytes / B) -> predicted vs measured ms per forward

  python -m experiments.exp_32_trained_sparse.bench_linear_floor --out /scratch/dwjj/results/exp_32/linear_floor.json
"""
import argparse
import itertools
import json
from pathlib import Path

import torch

from experiments.exp_32_trained_sparse.bench_fp8_gemv import cfg_of, graph_us, make_w

H, INTER, NQ, NKV, D, VOCAB, LAYERS = 4096, 14336, 32, 8, 128, 128256, 32


class _Norm(torch.nn.Module):
    def __init__(self, dev):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(H, device=dev, dtype=torch.bfloat16) + 0.5, requires_grad=False)
        self.variance_epsilon = 1e-5


def fit(points):
    """Least squares t = a + bytes / B over [(bytes, us)] -> (a_us, B_TBps)."""
    xs, ys = torch.tensor([p[0] for p in points], dtype=torch.float64), torch.tensor([p[1] for p in points],
                                                                                    dtype=torch.float64)
    A = torch.stack([torch.ones_like(xs), xs], 1)
    sol = torch.linalg.lstsq(A, ys[:, None]).solution[:, 0]
    a, inv_b = sol.tolist()
    return round(a, 2), round(1.0 / inv_b / 1e6, 3)


@torch.inference_mode()
def main(argv=None):
    import triton
    import triton.language as tl
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    from experiments.exp_31_fast_spec.fused_rows import fused_gate_up_silu, fused_linear, fused_rope_split
    from experiments.exp_32_trained_sparse.fp8_gemv import (CONFIGS, SplitKCounters, fp8_gate_up_silu, fp8_linear)

    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--out", default="/scratch/dwjj/results/exp_32/linear_floor.json")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    cnt = SplitKCounters(dev)
    rep = {"gpu": torch.cuda.get_device_name(0)}

    @triton.jit
    def _empty(X):
        tl.store(X + tl.program_id(0), 0)

    buf = torch.zeros(1024, device=dev, dtype=torch.int32)
    rep["empty_kernel_us"] = {g: round(graph_us(lambda: _empty[(g,)](buf)), 2) for g in (1, 132, 1024)}
    print("empty kernel", rep["empty_kernel_us"], flush=True)

    # A: fixed cost vs bandwidth (default plan, split auto) for linears of many sizes
    pts = {t: [] for t in (1, 16)}
    grid = []
    for n, k in itertools.product((1024, 2048, 4096, 8192, 16384, 32768), (1024, 4096, 14336)):
        w, s = make_w(n, k, dev, 0)
        for t in (1, 16):
            x = torch.randn(t, k, device=dev, dtype=torch.bfloat16)
            us = graph_us(lambda: fp8_linear(x, w, s, counters=cnt))
            pts[t].append((n * k, us))
            grid.append({"N": n, "K": k, "T": t, "us": round(us, 2), "TBps": round(n * k / us / 1e6, 2)})
        del w, s
    rep["grid"] = grid
    rep["fit"] = {t: dict(zip(("a_us", "B_TBps"), fit(p))) for t, p in pts.items()}
    print("fit t = a + bytes/B:", rep["fit"], flush=True)

    # B: gate_up (two weight streams, N = 14336) vs one linear over the same bytes (N = 28672)
    wg, sg = make_w(INTER, H, dev, 1)
    wu, su = make_w(INTER, H, dev, 2)
    w2, s2 = make_w(2 * INTER, H, dev, 3)
    x = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
    best = {}
    for name, fn, cfgs in (
            ("gate_up_N14336", lambda c: fp8_gate_up_silu(x, wg, sg, wu, su, cfg=c, counters=cnt),
             [(bn, bk, sp, 4, st) for bn in (32, 64) for bk in (128, 256) for sp in (1, 2) for st in (3, 4)]),
            ("linear_N28672", lambda c: fp8_linear(x, w2, s2, cfg=c, counters=cnt),
             [(bn, bk, sp, w, st) for bn in (32, 64, 128) for bk in (128, 256) for sp in (1, 2) for w in (4, 8)
              for st in (3, 4)])):
        res = []
        for c in cfgs:
            try:
                res.append((graph_us(lambda: fn(cfg_of(*c, H)), iters=30), c))
            except Exception:
                continue
        us, c = min(res)
        us = graph_us(lambda: fn(cfg_of(*c, H)), iters=200)
        best[name] = {"us": round(us, 2), "cfg": c, "TBps": round(2 * INTER * H / us / 1e6, 2)}
    best["exp31_gate_up"] = {"us": round(graph_us(lambda: fused_gate_up_silu(x, wg, sg, wu, su), iters=200), 2)}
    rep["gate_up_vs_linear"] = best
    print("gate_up vs same-bytes linear:", best, flush=True)
    del w2, s2

    # C: one layer's non-attention chain x LAYERS in a graph, exp 31 vs split-K, vs parts alone and the cost model
    ws = {"qkv": make_w((NQ + 2 * NKV) * D, H, dev, 4), "o": make_w(H, NQ * D, dev, 5),
          "g": (wg, sg), "u": (wu, su), "down": make_w(H, INTER, dev, 6)}
    lm = make_w(VOCAB, H, dev, 7)
    n1, n2 = _Norm(dev), _Norm(dev)
    rep["chain"] = {}
    for t in a.ts:
        h0 = torch.randn(t, H, device=dev, dtype=torch.bfloat16)
        cos = torch.randn(t, D, device=dev, dtype=torch.bfloat16)
        sin = torch.randn(t, D, device=dev, dtype=torch.bfloat16)
        for lin_name in ("exp31", "splitk"):
            if lin_name == "exp31":
                lin, gu = (lambda xx, w, res=None: fused_linear(xx, *w, res=res)), \
                    (lambda xx: fused_gate_up_silu(xx, *ws["g"], *ws["u"]))
            else:
                lin = lambda xx, w, res=None: fp8_linear(xx, *w, res=res, counters=cnt)
                gu = lambda xx: fp8_gate_up_silu(xx, *ws["g"], *ws["u"], counters=cnt)
            xs = rms_rows(n1, h0)
            qkv = lin(xs, ws["qkv"])
            q, k, v = fused_rope_split(qkv, cos, sin, NQ, NKV, D)
            o_in = q.reshape(t, -1).contiguous()
            mid = gu(xs)
            parts = {"rms": graph_us(lambda: rms_rows(n1, h0)),
                     "qkv": graph_us(lambda: lin(xs, ws["qkv"])),
                     "rope": graph_us(lambda: fused_rope_split(qkv, cos, sin, NQ, NKV, D)),
                     "o_res": graph_us(lambda: lin(o_in, ws["o"], res=h0)),
                     "gate_up": graph_us(lambda: gu(xs)),
                     "down_res": graph_us(lambda: lin(mid, ws["down"], res=h0))}
            parts["rms"] *= 2                                    # two norms per layer

            def layer_chain():
                h = h0
                for _ in range(LAYERS):
                    xx = rms_rows(n1, h)
                    qq, _, _ = fused_rope_split(lin(xx, ws["qkv"]), cos, sin, NQ, NKV, D)
                    h = lin(qq.reshape(t, -1), ws["o"], res=h)
                    h = lin(gu(rms_rows(n2, h)), ws["down"], res=h)
                return lin(rms_rows(n1, h), lm)

            def gemm_chain():
                h = h0
                for _ in range(LAYERS):
                    lin(h, ws["qkv"])
                    h = lin(h, ws["o"], res=h)
                    h = lin(gu(h), ws["down"], res=h)
                return lin(h, lm)

            lm_us = graph_us(lambda: lin(xs, lm))
            measured = graph_us(layer_chain, iters=20, inner=1) / 1000
            gemm_only = graph_us(gemm_chain, iters=20, inner=1) / 1000
            parts_sum = (LAYERS * sum(parts.values()) + lm_us) / 1000
            rec = {"parts_us": {k2: round(v2, 2) for k2, v2 in parts.items()}, "lm_head_us": round(lm_us, 2),
                   "sum_parts_ms": round(parts_sum, 3), "measured_chain_ms": round(measured, 3),
                   "measured_gemm_only_ms": round(gemm_only, 3)}
            if lin_name == "splitk":
                f = rep["fit"][1 if t < 8 else 16]
                by = {"qkv": (NQ + 2 * NKV) * D * H, "o": H * NQ * D, "gate_up": 2 * INTER * H, "down": H * INTER}
                rec["model_gemm_ms"] = round((LAYERS * sum(f["a_us"] + b / f["B_TBps"] / 1e6 for b in by.values())
                                              + f["a_us"] + VOCAB * H / f["B_TBps"] / 1e6) / 1000, 3)
                rec["floor_3TBps_ms"] = round((LAYERS * sum(by.values()) + VOCAB * H) / 3.0e12 * 1000, 3)
                rec["floor_zero_fixed_ms"] = round((LAYERS * sum(by.values()) + VOCAB * H) / f["B_TBps"] / 1e9, 3)
            rep["chain"][f"T{t}_{lin_name}"] = rec
            print(f"T={t} {lin_name}: {rec}", flush=True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rep, indent=1))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"Saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
