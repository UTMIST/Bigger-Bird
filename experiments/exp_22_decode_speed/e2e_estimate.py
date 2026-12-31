"""32-layer decode ms/token for the frozen config, measured on real-weight layer slices (see model_slice.py).

For each decoder (stock StaticDecoder, FusedDecoder, TreeDecoder), weight format (BF16 / FP8) and cache length,
one CUDA-graph step is timed (min over repeats) on L = 1, 2, 4 layers; t = fixed + L * per_layer is fitted and
evaluated at 32 layers. ms/token = ms/step / tokens per step, where tokens per step is 1 for the one-token decoders
and the acceptance measured with the real model for the tree (spec_hf_eval.py, `--tree-tokens`).

Cache lengths for the frozen config `{"sink":64,"window":16384,"vertical":512,"exact_tail":256}` on a ~128K prompt:
  32832  = v3 + KV eviction (sink 64 + 16384 kept + 16384 window), the default memory config
  131072 = v3 without eviction (decode is exact over the full cache)

  python -m experiments.exp_22_decode_speed.e2e_estimate --out ~/scratch/logs/exp22/e2e.json
"""
import argparse
import json

import torch

from experiments.exp_22_decode_speed.bench_step import make_decoder, time_replay
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
from experiments.exp_22_decode_speed.model_slice import load_slice
from experiments.exp_22_decode_speed.tree_decode import TreeDecoder, default_template
from bigger_bird.attention.graph_decode import StaticDecoder


def step_ms(model, impl, n, tree_size, pld, reps=5, iters=20):
    if impl == "tree":
        dec = TreeDecoder(model, n + 4096, tree=default_template(tree_size), pld=pld)
        with torch.inference_mode():
            for k, v in zip(dec.k, dec.v):
                k[:, :n].normal_()
                v[:, :n].normal_()
            dec.length.fill_(n)
            dec.position.fill_(n)
            dec.feed(1000)
    else:
        dec = make_decoder(model, n, StaticDecoder if impl == "stock" else FusedDecoder)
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
    p.add_argument("--impls", default="stock,fused,tree")
    p.add_argument("--quant", default="bf16,fp8")
    p.add_argument("--tree-size", type=int, default=15)
    p.add_argument("--pld", type=int, default=0)
    p.add_argument("--tree-tokens", type=float, default=1.87, help="measured tokens per verify step")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    rows = []
    for quant in a.quant.split(","):
        for L in map(int, a.layers.split(",")):
            model = load_slice(L, random=True)          # timing does not depend on the weight values
            if quant == "fp8":
                from bigger_bird.runtime.fp8 import install_fp8
                install_fp8(model)
            for n in map(int, a.n.split(",")):
                for impl in a.impls.split(","):
                    ms, t = step_ms(model, impl, n, a.tree_size, a.pld)
                    rows.append({"quant": quant, "layers": L, "n": n, "impl": impl, "nodes": t, "ms": ms})
                    print(f"{quant} L={L} n={n} {impl:5s} ({t} nodes): {ms:.3f} ms/step", flush=True)
            del model
            torch.cuda.empty_cache()
    summary = []
    for quant in a.quant.split(","):
        for n in map(int, a.n.split(",")):
            for impl in a.impls.split(","):
                pts = [(r["layers"], r["ms"]) for r in rows if (r["quant"], r["n"], r["impl"]) == (quant, n, impl)]
                mx = sum(x for x, _ in pts) / len(pts)
                my = sum(y for _, y in pts) / len(pts)
                slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
                fixed = my - slope * mx
                step32 = fixed + 32 * slope
                tps = a.tree_tokens if impl == "tree" else 1.0
                summary.append({"quant": quant, "n": n, "impl": impl, "per_layer_ms": slope, "fixed_ms": fixed,
                                "step_ms_32": step32, "tokens_per_step": tps, "ms_per_token": step32 / tps})
    for quant in a.quant.split(","):
        for n in map(int, a.n.split(",")):
            base = next(s for s in summary if (s["quant"], s["n"], s["impl"]) == (quant, n, "stock"))
            for s in summary:
                if (s["quant"], s["n"]) == (quant, n):
                    s["speedup_vs_stock"] = base["ms_per_token"] / s["ms_per_token"]
                    print(f"{quant} n={n:>6} {s['impl']:5s}: {s['per_layer_ms']:.3f} ms/layer + {s['fixed_ms']:.2f} fixed"
                          f" -> {s['step_ms_32']:.1f} ms/step, {s['ms_per_token']:.1f} ms/token "
                          f"({s['speedup_vs_stock']:.2f}x vs stock)", flush=True)
    if a.out:
        json.dump({"gpu": torch.cuda.get_device_name(), "rows": rows, "summary": summary, "args": vars(a)},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
