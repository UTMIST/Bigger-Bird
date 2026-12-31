"""Bytes / latency model: H100 ms per token for sparse-KV self-speculation, alone and combined with tree verification.

Batch 1, Llama-8B shapes (32 layers, 8 KV heads, head_dim 128), FP8 weights, CUDA-graphed fused step (exp 22).

Per forward over T query tokens (verify: full cache; draft: sparse view of the same cache, same weights):
  t_fwd = t_weights * f_w(T) + t_attn * f_a(T) + t_fixed
  t_weights   W / (HBM * eff_lin). W = 8.0 GB read per token (FP8 linears + lm_head; "~3 ms/token", exp 21
              finding 5), eff_lin 0.80 (exp 22: fused kernels reach 92% on the 3080, H100 projection used 75-87%).
  t_fixed     32 layers * 6 fused kernels * 2.5 us (exp 22).
  f_w(T)      1 + w_slope * (T - 1): T-row GEMV/GEMM stays bandwidth-bound on an H100 (2T FLOP per FP8 byte << ridge);
              w_slope 0.005 gives 1.12x at 24 nodes, 1.2x at 40 (exp 22 assumed 1.15-1.25x for the verify step).
  t_attn      verify, full 4-bit TurboKV cache: measured dense kernel per layer x 32 (exp 21: 0.17 ms/layer at 128K,
              0.98 ms at 1M, evenly spaced codebook). Eviction caches (BF16, exp 21 / 22 defaults: 32.8K kept at
              128K, ~82K at 1M with keep 64K): bytes / (HBM * eff_lin).
              draft: exp 24 `step_bytes` (fp8 mean-key summaries, C = 32, sink 64, window 256, budget B) at
              eff_sparse = 0.34 plus 3 extra kernels x 4 us per layer (exp 24's assumptions). With refresh="round" the
              summary scan + top-k runs once per round; the selected + sink/window tokens are read every draft
              forward; the landmark tail (mean keys + mean values of every chunk) is read every forward if enabled.
  f_a(T)      1 + a_slope * (T - 1): exp 23's multi-query kernel reads each code tile once for all T nodes x 4 heads,
              so extra nodes cost ALU / tensor work, not bytes. a_slope 0.01 (1.4x at 40 nodes) is an assumption;
              `--a-slope 0.03` is the pessimistic case. Not measured on an H100.

One round = D draft forwards (T_d nodes each) + one verify (T_v nodes), emitting `a` tokens (measured):
  ms/token = (D * t_draft(T_d) + t_verify(T_v)) / a

Acceptance comes from `eval_accept.py` JSONs (8B NF4 at 8-16K on the 3080, or the 1B stand-in at 32K) and is
assumed to carry over to 128K / 1M. That is the largest assumption: attention is more diffuse at 1M and a fixed budget
is a smaller fraction of the context, so draft agreement can only be equal or lower (exp 24: B/N 32x smaller at 1M).

  python -m experiments.exp_25_self_spec.cost_model --accept experiments/exp_25_self_spec/results/accept_8b_*.json
"""
import argparse
import glob
import json
import os
from statistics import mean

from experiments.exp_24_landmark_sparse.landmark import step_bytes

LAYERS, HK, D = 32, 8, 128
HBM = 3.35e12
CTX = {
    "128K full 4-bit": dict(N=131072, fmt="turbo4", dense_ms_layer=0.17),
    "128K eviction (32.8K kept, BF16)": dict(N=32832, fmt="bf16"),
    "1M full 4-bit": dict(N=1048576, fmt="turbo4", dense_ms_layer=0.98),
    "1M eviction (keep 64K, ~82K kept, BF16)": dict(N=82000, fmt="bf16"),
}
# Acceptance used when no measured JSON is given (exp 22: TR + PLD 24 nodes 2.16 tok/verify).
DEFAULT_ACCEPT = {"tr24": dict(a=2.16, D=0, Td=0, Tv=24)}


class Model:
    def __init__(self, eff_lin=0.80, eff_sparse=0.34, weights_gb=8.0, w_slope=0.005, a_slope=0.01, launch_us=2.5,
                 sparse_launch_us=4.0, draft_weight_frac=1.0):
        self.eff_lin, self.eff_sparse, self.W = eff_lin, eff_sparse, weights_gb * 1e9
        self.w_slope, self.a_slope = w_slope, a_slope
        self.launch_us, self.sparse_launch_us = launch_us, sparse_launch_us
        self.draft_weight_frac = draft_weight_frac          # 0.5: draft runs a separate INT4 weight copy (QuantSpec)

    def f_w(self, T):
        return 1 + self.w_slope * (T - 1)

    def f_a(self, T):
        return 1 + self.a_slope * (T - 1)

    def t_weights(self):
        return self.W / (HBM * self.eff_lin) * 1e3

    def t_fixed(self):
        return LAYERS * 6 * self.launch_us / 1e3

    def t_attn_dense(self, ctx):
        if ctx["fmt"] == "turbo4":
            return ctx["dense_ms_layer"] * LAYERS
        return ctx["N"] * HK * 2 * D * 2 * LAYERS / (HBM * self.eff_lin) * 1e3

    def draft_bytes(self, ctx, budget, tail, C=32, sink=64, window=256):
        """(once-per-round bytes, every-forward bytes) per layer and KV head."""
        tb = D // 2 + 2 if ctx["fmt"] == "turbo4" else 2 * D
        b = step_bytes(ctx["N"], D, C, "mean", 0, "fp8", budget, sink, window, 1, tail=False)
        scan = b["scan"] if budget else 0
        every = (sink + window) * 2 * tb + budget * 2 * tb
        if tail:                                            # summaries read every forward; selection reuses that pass
            scan = 0
            every += step_bytes(ctx["N"], D, C, "mean", 0, "fp8", budget, sink, window, 1, tail=True)["scan"]
        return scan, every

    def t_verify(self, ctx, T):
        return self.t_weights() * self.f_w(T) + self.t_attn_dense(ctx) * self.f_a(T) + self.t_fixed()

    def t_round(self, ctx, a, D_fwd, Td, Tv, budget=1024, tail=False):
        """ms per emitted token for one round (D_fwd draft forwards of Td nodes + one verify of Tv nodes)."""
        scan, every = self.draft_bytes(ctx, budget, tail)
        bw = HBM * self.eff_sparse
        t_scan = scan * HK * LAYERS / bw * 1e3 + LAYERS * 2 * self.sparse_launch_us / 1e3   # scan + top-k kernels
        t_every = every * HK * LAYERS / bw * 1e3 + LAYERS * self.sparse_launch_us / 1e3      # gather-attention
        t_d = 0.0
        if D_fwd:
            t_d = (D_fwd * (self.t_weights() * self.draft_weight_frac * self.f_w(Td) + t_every * self.f_a(Td)
                            + self.t_fixed()) + t_scan)
        return (t_d + self.t_verify(ctx, Tv)) / a, t_d, self.t_verify(ctx, Tv)


def load_accept(paths, view):
    """Average measured acceptance over prompts. -> {arm: dict(a, D, Td, Tv, budget, tail)}."""
    rows = [r for p in paths for r in json.load(open(p))["results"]]
    if not rows:
        return dict(DEFAULT_ACCEPT), 0
    out = {}
    for g in range(2, 9):
        vals = [r["views"][view]["tokens_per_verify"][str(g)] for r in rows if view in r.get("views", {})]
        if vals:
            cfg = rows[0]["views"][view]["cfg"]
            out[f"self chain g={g} ({view})"] = dict(a=mean(vals), D=g, Td=1, Tv=g + 1, budget=cfg["budget"],
                                                     tail=cfg["tail"])
    for v in rows[0].get("views", {}):
        if v != view:
            vals = [r["views"][v]["tokens_per_verify"]["6"] for r in rows if v in r["views"]]
            cfg = rows[0]["views"][v]["cfg"]
            out[f"self chain g=6 ({v})"] = dict(a=mean(vals), D=6, Td=1, Tv=7, budget=cfg["budget"], tail=cfg["tail"])
    for name in rows[0].get("runs", {}):
        rs = [r["runs"][name] for r in rows if name in r.get("runs", {})]
        kw = rs[0]["kw"]
        dfw = mean(x["draft_forwards_per_step"] for x in rs)
        vcfg = rows[0]["views"].get(rs[0]["view"], {}).get("cfg", {"budget": 1024, "tail": True})
        out[name] = dict(a=mean(x["tokens_per_step"] for x in rs), D=dfw,
                         Td=kw.get("draft_tree") or 1, Tv=mean(x["avg_nodes"] for x in rs),
                         budget=vcfg["budget"], tail=vcfg["tail"], match=all(x["match"] for x in rs))
    return out, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept", nargs="*", default=[])
    ap.add_argument("--view", default="landmark B=1024")
    ap.add_argument("--a-slope", type=float, default=0.01)
    ap.add_argument("--w-slope", type=float, default=0.005)
    ap.add_argument("--eff-sparse", type=float, default=0.34)
    ap.add_argument("--draft-weight-frac", type=float, default=1.0)
    ap.add_argument("--no-tail", action="store_true",
                    help="cost every draft without the landmark tail (acceptance as measured; the profiles show "
                         "tail / no tail within noise at B=1024)")
    ap.add_argument("--out")
    a = ap.parse_args()
    paths = [p for g in a.accept for p in sorted(glob.glob(g))]
    acc, n = load_accept(paths, a.view)
    if a.no_tail:
        for v in acc.values():
            v["tail"] = False
    m = Model(a_slope=a.a_slope, w_slope=a.w_slope, eff_sparse=a.eff_sparse, draft_weight_frac=a.draft_weight_frac)
    table = []
    print(f"acceptance from {n} prompts ({', '.join(os.path.basename(p) for p in paths) or 'defaults'})")
    print(f"weights {m.t_weights():.2f} ms, fixed {m.t_fixed():.2f} ms per forward")
    for cname, ctx in CTX.items():
        base = m.t_verify(ctx, 1)
        print(f"\n{cname}: plain step {base:.2f} ms/token (attention {m.t_attn_dense(ctx):.2f} ms)")
        rows = [("plain greedy", 1.0, 0, 1, 1, 1024, False)] + [
            (k, v["a"], v["D"], v["Td"], v["Tv"], v.get("budget", 1024), v.get("tail", False)) for k, v in acc.items()]
        for name, acc_a, dfw, td, tv, budget, tail in rows:
            if name == "plain greedy":
                ms, td_ms, tv_ms = base, 0.0, base
            else:
                ms, td_ms, tv_ms = m.t_round(ctx, acc_a, dfw, td, tv, budget, tail)
            print(f"  {name:48s} tok/verify {acc_a:5.2f}  draft fwd {dfw:4.1f}  verify nodes {tv:4.1f}  "
                  f"round {td_ms + tv_ms:6.2f} ms  -> {ms:6.2f} ms/token  ({base / ms:4.2f}x)")
            table.append({"context": cname, "arm": name, "tokens_per_verify": acc_a, "draft_forwards": dfw,
                          "draft_nodes": td, "verify_nodes": tv, "budget": budget, "tail": tail,
                          "draft_ms": td_ms, "verify_ms": tv_ms, "ms_per_token": ms, "speedup_vs_plain": base / ms})
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"assumptions": {**vars(m), "weights_ms": m.t_weights(), "fixed_ms": m.t_fixed(),
                                       "contexts": CTX, "view": a.view, "accept_files": paths},
                       "rows": table}, f, indent=1)


if __name__ == "__main__":
    main()
