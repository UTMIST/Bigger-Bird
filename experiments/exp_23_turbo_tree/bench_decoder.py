"""32-layer decode ms/token over a TurboKV 4-bit cache: one-token decoders vs TreeDecoder(turbo=...) (exp 22 + 23).

Same method as exp 22's e2e_estimate.py: one CUDA-graph step is timed (min over repeats) on L = 1, 2, 4 layers of a
Llama-8B slice (model_slice.py; random weights by default since the time does not depend on the values, `--real` for
the checkpoint), t = fixed + L * per_layer is fitted and evaluated at 32 layers. ms/token = ms/step / tokens per step
(1 for one-token decoders; the acceptance measured with the real model for trees, exp 22 README section 3:
16 nodes (Token Recycling 15) 1.87, 24 nodes (TR 15 + prompt lookup 8) 2.16 -- measured on the BF16 cache).

  stock    bigger_bird.attention.graph_decode.StaticDecoder(turbo=...): HF modules + bigger_bird/kernels/turbo_decode (today's turbo decode)
  fused1   TreeDecoder(turbo=..., tree=[], pld=0): exp 22 fused kernels + exp 23 attention, one token per step
  treeT    TreeDecoder(turbo=..., default_template(T - 1 - pld), pld): verify T nodes per step

  python -m experiments.exp_23_turbo_tree.bench_decoder --n 32832,131072 --out ~/scratch/logs/exp23/decoder.json
"""
import argparse
import json

import torch

from experiments.exp_22_decode_speed.bench_step import time_replay
from experiments.exp_22_decode_speed.model_slice import load_slice
from experiments.exp_22_decode_speed.tree_decode import TreeDecoder, default_template
from bigger_bird.attention.graph_decode import StaticDecoder
from bigger_bird.attention.turbo_kv import TurboQuantizer

ACCEPT = {16: 1.87, 24: 2.16, 40: 2.45}         # tokens / verify step, exp 22 README (real model, greedy)


def build(model, impl, n, tq):
    if impl == "stock":
        dec = StaticDecoder(model, n + 64, turbo=tq)
        codes, norms = dec.kc + dec.vc, dec.kn + dec.vn
    else:
        if impl == "fused1":
            kw = dict(tree=[], pld=0)
        else:
            t, pld = {"tree16": (16, 0), "tree24": (24, 8), "tree40": (40, 8)}[impl]
            kw = dict(tree=default_template(t - 1 - pld), pld=pld)
        dec = TreeDecoder(model, n + 4096, turbo=tq, hist_capacity=1 << 16, **kw)
        codes, norms = [dec.codes], [dec.norms]
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.inference_mode():
        for c in codes:
            c.random_(0, 256, generator=g)
        for x in norms:
            x.uniform_(1, 20, generator=g)
        dec.length.fill_(n)
        dec.position.fill_(n)
        dec.step_i.zero_()
        if impl != "stock":
            dec.set_history(torch.randint(0, 1000, (4096,), generator=g, device="cuda"))
        dec.feed(1000)
    return dec


def step_ms(model, impl, n, tq, reps=5, iters=20):
    dec = build(model, impl, n, tq)
    with torch.inference_mode():
        s = dec._state()
        dec.capture()
        best = float("inf")
        for _ in range(reps):
            dec._restore(s)
            best = min(best, time_replay(dec.graph.replay, iters))
    t = getattr(dec, "T", 1)
    dec.graph = None
    del dec
    torch.cuda.empty_cache()
    return best, t


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", default="32832,131072")
    p.add_argument("--layers", default="1,2,4")
    p.add_argument("--impls", default="stock,fused1,tree16,tree24")
    p.add_argument("--real", action="store_true", help="real checkpoint weights (default: random, same timing)")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    rows = []
    for L in map(int, a.layers.split(",")):
        model = load_slice(L, random=not a.real)
        cfg = model.config
        tq = TurboQuantizer(cfg.hidden_size // cfg.num_attention_heads, 4, "cuda")
        for n in map(int, a.n.split(",")):
            for impl in a.impls.split(","):
                ms, t = step_ms(model, impl, n, tq)
                rows.append({"layers": L, "n": n, "impl": impl, "nodes": t, "ms": ms})
                print(f"L={L} n={n} {impl:7s} ({t:2d} nodes): {ms:.3f} ms/step", flush=True)
        del model
        torch.cuda.empty_cache()
    summary = []
    for n in map(int, a.n.split(",")):
        for impl in a.impls.split(","):
            pts = [(r["layers"], r["ms"]) for r in rows if (r["n"], r["impl"]) == (n, impl)]
            mx = sum(x for x, _ in pts) / len(pts)
            my = sum(y for _, y in pts) / len(pts)
            slope = sum((x - mx) * (y - my) for x, y in pts) / max(sum((x - mx) ** 2 for x, _ in pts), 1e-9)
            fixed = my - slope * mx
            nodes = next(r["nodes"] for r in rows if r["impl"] == impl)
            tps = ACCEPT.get(nodes, 1.0) if impl.startswith("tree") else 1.0
            step32 = fixed + 32 * slope
            summary.append({"n": n, "impl": impl, "nodes": nodes, "per_layer_ms": slope, "fixed_ms": fixed,
                            "step_ms_32": step32, "tokens_per_step": tps, "ms_per_token": step32 / tps})
    for n in map(int, a.n.split(",")):
        base = next((s for s in summary if (s["n"], s["impl"]) == (n, "stock")), None)
        for s in summary:
            if s["n"] == n:
                s["speedup_vs_stock"] = base["ms_per_token"] / s["ms_per_token"] if base else None
                sp = f" ({s['speedup_vs_stock']:.2f}x vs stock)" if base else ""
                print(f"n={n:>6} {s['impl']:7s}: {s['per_layer_ms']:.3f} ms/layer + {s['fixed_ms']:.2f} fixed -> "
                      f"{s['step_ms_32']:.1f} ms/step, {s['tokens_per_step']:.2f} tok/step, "
                      f"{s['ms_per_token']:.1f} ms/token{sp}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(), "rows": rows, "summary": summary, "args": vars(a)}, f,
                      indent=1)


if __name__ == "__main__":
    main()
