"""Memory planner and bytes model for batched long-context decode on one H100 (80 GB).

How many sequences fit, and what aggregate tokens/s a batched decode step can reach, for Llama-8B shapes (32 layers,
8 KV heads, head_dim 128) with FP8 weights, at three context settings x three KV formats:

  contexts   "128K evicted": Bigger Bird's frozen config keeps sink 64 + 16,384 + window 16,384 = 32,832 tokens
             "128K": 131,072 tokens, no eviction
             "1M":   1,048,576 tokens, no eviction
  formats    bf16      K / V in BF16: 2 * 8 * 128 * 2 B = 4 KiB per token per layer
             turbo4    4-bit TurboKV: 2 * 8 * (64 B codes + 2 B norm) = 1,056 B per token per layer
             landmark  turbo4 storage + exp 24 chunk summaries (fp8 mean key + mean value per 32 tokens, +6%);
                       a step reads the summaries, sink + window, and the selected chunks (exp 24's e2e config:
                       C=32, budget 1024, rescore x4, landmark tail), not the whole cache

Step time for B sequences (T query rows each: T = 1, or a speculation tree of T nodes):
  bytes   = weights (read once per step, shared by all B * T rows) + sum over sequences of KV bytes read
  flops   = 2 * params * B * T  +  attention (4 * H * D * kv_tokens_read * T per sequence and layer)
  t(B)    = max(bytes / (HBM * eff), flops / (peak * mfu)) + launches * launch_us
  tok/s   = B * tokens_per_step / t(B)
The KV read per sequence is taken at the middle of generation (context + gen / 2 tokens). Memory: weights + workspace
+ B * KV capacity (context + gen) <= HBM. The "x" factor compares the best B with B = 1 under the same model. Every
constant is an assumption (listed in the output); the 3080 measurement (bench.py) checks the shape of t(B), not the
H100 constants.

  python -m experiments.exp_29_batched.planner [--out experiments/exp_29_batched/results/planner.json]
"""
import argparse
import json
import math
import os

LAYERS, HK, H, D = 32, 8, 32, 128
PARAMS = 8.03e9                      # Llama-3.1-8B / R1-Distill-Llama-8B
CONTEXTS = {"128K evicted": 32832, "128K": 131072, "1M": 1048576}
FORMATS = ("bf16", "turbo4", "landmark")

# exp 24 landmark config that kept 37/40 answers at 32K (experiments/exp_24_landmark_sparse/README.md)
LANDMARK = dict(C=32, budget=1024, rescore=4, sink=64, window=256, summary_bytes=D + 2 + D)   # fp8 mean k + norm + mean v


def token_bytes(fmt):
    """KV bytes stored per token (all layers, K and V)."""
    if fmt == "bf16":
        return LAYERS * HK * 2 * D * 2
    per = LAYERS * HK * 2 * (D // 2 + 2)
    if fmt == "landmark":
        per += LAYERS * HK * LANDMARK["summary_bytes"] / LANDMARK["C"]
    return per


def read_bytes(fmt, n):
    """KV bytes one decode step reads for one sequence with n cached tokens (all layers)."""
    if fmt != "landmark":
        return n * token_bytes(fmt)
    c = LANDMARK
    tb = D // 2 + 2                                                # one 4-bit K or V vector
    scan = math.ceil(n / c["C"]) * c["summary_bytes"]
    always = (c["sink"] + c["window"]) * 2 * tb
    sel = c["budget"] * c["rescore"] * tb + c["budget"] * tb
    return min(scan + always + sel, n * token_bytes("turbo4") / (LAYERS * HK)) * LAYERS * HK


def read_tokens(fmt, n):
    """Tokens each query row attends over (for the attention FLOPs)."""
    if fmt != "landmark":
        return n
    c = LANDMARK
    return min(n, c["budget"] * c["rescore"] + c["sink"] + c["window"]) + math.ceil(n / c["C"])


class H100:
    hbm_bytes = 80 * 2 ** 30         # 80 GiB
    bw = 3.35e12
    eff = 0.80                       # fraction of HBM bandwidth the fused kernels reach (exp 22: 92% on a 3080)
    eff_turbo = 0.50                 # 4-bit attention (unpack ALU work): 60% measured on the 3080 (bench.py), 34% for
                                     # the older kernel on the H100 at 1M (exp 21); 0.5 assumed
    peak_flops = 989e12              # dense BF16 tensor cores (attention, and FP8 weights upcast to BF16 in the dot)
    mfu = 0.5
    weight_bytes = 8.0e9             # FP8 weights read per step (lm_head included)
    weight_resident = 8.6e9          # FP8 weights + BF16 embedding table
    workspace = 4e9                  # CUDA context, activations, partial buffers, graph pool
    launch_us = 2.5
    launches = 8 * LAYERS + 3        # batched_kernels.py: 8 kernels per layer + head


def step_time(B, fmt, n, gpu=H100, tree=1, tree_cost=None):
    """Seconds for one batched step (B sequences, `tree` query rows each, n cached tokens per sequence)."""
    eff_kv = gpu.eff if fmt == "bf16" else gpu.eff_turbo
    t_bytes = gpu.weight_bytes / (gpu.bw * gpu.eff) + B * read_bytes(fmt, n) / (gpu.bw * eff_kv)
    flops = 2 * PARAMS * B * tree + B * tree * LAYERS * 4 * H * D * read_tokens(fmt, n)
    return max(t_bytes, flops / (gpu.peak_flops * gpu.mfu)) + gpu.launches * gpu.launch_us * 1e-6


def max_batch(fmt, ctx, gen, gpu=H100):
    free = gpu.hbm_bytes - gpu.weight_resident - gpu.workspace
    return max(0, int(free // ((ctx + gen) * token_bytes(fmt))))


def plan(ctx_name, fmt, gen=2048, gpu=H100, tree=1, tokens_per_step=1.0, batches=None):
    ctx = CONTEXTS[ctx_name]
    bmax = max_batch(fmt, ctx, gen, gpu)
    n = ctx + gen // 2
    rows = []
    if bmax >= 1:
        cand = sorted(set([b for b in (batches or [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]) if b <= bmax] + [bmax]))
        for b in cand:
            t = step_time(b, fmt, n, gpu, tree)
            rows.append({"B": b, "step_ms": t * 1e3, "tok_s": b * tokens_per_step / t})
    best = max(rows, key=lambda r: r["tok_s"]) if rows else None
    one = rows[0] if rows and rows[0]["B"] == 1 else None
    kv_read = read_bytes(fmt, n)
    knee = gpu.weight_bytes / kv_read           # B at which KV reads equal the weight read
    return {"context": ctx_name, "tokens": ctx, "format": fmt, "gen": gen, "tree": tree,
            "tokens_per_step": tokens_per_step, "kv_gb_per_seq": (ctx + gen) * token_bytes(fmt) / 1e9,
            "kv_read_gb_per_step_per_seq": kv_read / 1e9, "max_batch": bmax, "knee_batch": knee,
            "rows": rows, "best": best, "batch1": one,
            "x_vs_batch1": best["tok_s"] / one["tok_s"] if best and one else None}


class RTX3080(H100):
    """For checking the model against bench.py (BF16 weights, no FP8): per-layer bytes only."""
    bw = 760e9
    eff = 0.92
    eff_turbo = 0.60
    layer_weight_bytes = 218.1e6 * 2       # q/k/v/o + MLP of one Llama-8B layer in BF16


def check_bench(path, gpu=RTX3080):
    """Predicted vs measured ms per layer for bench.py's fitted per-layer slopes."""
    with open(path) as f:
        summary = json.load(f)["summary"]
    out = []
    for s in summary:
        if s["kv"] == "fused1":
            continue
        n = s["n"] + 1
        kv = s["B"] * n * token_bytes(s["kv"]) / LAYERS
        eff_kv = gpu.eff if s["kv"] == "bf16" else gpu.eff_turbo
        pred = (gpu.layer_weight_bytes / (gpu.bw * gpu.eff) + kv / (gpu.bw * eff_kv)) * 1e3
        out.append({**s, "pred_ms_per_layer": pred, "ratio": s["per_layer_ms"] / pred})
        print(f"{s['kv']:6s} n={s['n']:6d} B={s['B']:3d}: measured {s['per_layer_ms']:.3f} ms/layer, "
              f"bytes model {pred:.3f} ({s['per_layer_ms'] / pred:.2f}x)")
    return out


def assumptions(gpu=H100):
    return {k: getattr(gpu, k) for k in dir(gpu) if not k.startswith("_") and not callable(getattr(gpu, k))} | {
        "params": PARAMS, "layers": LAYERS, "kv_heads": HK, "heads": H, "head_dim": D, "landmark": LANDMARK}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=2048, help="generated tokens per sequence (capacity = context + gen)")
    ap.add_argument("--tree", type=int, default=16, help="speculation tree nodes for the tree rows")
    ap.add_argument("--tree-tokens", type=float, default=1.87, help="accepted tokens per verify step (exp 22)")
    ap.add_argument("--bench", default="", help="bench.py JSON: compare its per-layer times with the bytes model")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.bench:
        return check_bench(a.bench)
    out = {"assumptions": assumptions(), "plans": []}
    print(f"{'context':13s} {'format':9s} {'GB/seq':>7s} {'Bmax':>5s} {'knee':>6s} {'B=1 tok/s':>10s} "
          f"{'best B':>6s} {'best tok/s':>10s} {'x':>6s} | {'tree best tok/s':>15s} {'x vs B=1':>8s}")
    for ctx in CONTEXTS:
        for fmt in FORMATS:
            p = plan(ctx, fmt, a.gen)
            pt = plan(ctx, fmt, a.gen, tree=a.tree, tokens_per_step=a.tree_tokens)
            out["plans"] += [p, pt]
            if not p["rows"]:
                print(f"{ctx:13s} {fmt:9s} {p['kv_gb_per_seq']:7.1f} {0:5d}   (does not fit)")
                continue
            xt = pt["best"]["tok_s"] / p["batch1"]["tok_s"]
            print(f"{ctx:13s} {fmt:9s} {p['kv_gb_per_seq']:7.2f} {p['max_batch']:5d} {p['knee_batch']:6.1f} "
                  f"{p['batch1']['tok_s']:10.1f} {p['best']['B']:6d} {p['best']['tok_s']:10.0f} "
                  f"{p['x_vs_batch1']:5.1f}x | {pt['best']['tok_s']:10.0f} (B={pt['best']['B']}) {xt:7.1f}x")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    main()
