"""Exp 33: offline check of adaptive-depth draft trees with this repo's own simulator (drafter.tree_accept(stop=)),
independent of dyn_tree.py's traces. Same split as dyn_tree.split_trajs: per context length, the eval v2 documents in
load order, odd slots (arxiv, wiki, pg19#2) = held-out test half, even slots = dev half.

Arms: "fixed:k,D,T" (the static-depth beam) and "adapt:k,Dmax,T,tau,dmin" (stop rule of drafter.tree_accept). For each
(length, arm): pooled tpv over the half's documents (rounds_tpv, i.e. visited rounds only), mean tree depth over
visited rounds, and with --bench the cost.py ms/token (draft time at each visited round's own depth).

  python -m experiments.exp_33_long_drafter.adaptive_sim --drafter R/ckpt/final --eval 'R/evalv2/*.pt' \
      --lengths 131072 524288 1048576 --bench R/bench_zs.json,R/bench_fused.json --out R/adaptive_sim.json
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from experiments.exp_33_long_drafter.sim import drafter_accept, rounds_tpv


def parse_arms(s):
    out = []
    for a in s.split(";"):
        if not a:
            continue
        kind, v = a.split(":")
        x = v.split(",")
        if kind == "fixed":
            k, D, T = (int(y) for y in x)
            out.append((f"fixed_k{k}_D{D}_T{T}", k, D, T, None))
        else:
            k, D, T, tau, dmin = int(x[0]), int(x[1]), int(x[2]), float(x[3]), int(x[4])
            out.append((f"adapt_k{k}_tau{tau:.2f}_D{D}_T{T}_dmin{dmin}", k, D, T, (tau, dmin)))
    return out


def visited(A, Dp, i0, i_last):
    """Rounds walked like sim.rounds_tpv; returns the depth of every visited round."""
    p, out = i0, []
    while p <= i_last:
        out.append(Dp[p - i0])
        p += min(A[p - i0], i_last - p) + 1
    return out


def split(trajs, half):
    by_L = defaultdict(list)
    for t in trajs:
        by_L[int(t["meta"]["L"])].append(t)
    keep = []
    for L in sorted(by_L):
        keep += [t for i, t in enumerate(by_L[L]) if (i % 2 == 1) == (half == "test") or half == "all"]
    return keep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--eval", required=True, help="glob of eval v2 trajectory files")
    ap.add_argument("--lengths", type=int, nargs="*", default=[131072, 524288, 1048576])
    ap.add_argument("--half", default="test", choices=["test", "dev", "all"])
    ap.add_argument("--arms", default="fixed:8,6,15;adapt:8,15,15,0.2,2")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N generated tokens (0 = all)")
    ap.add_argument("--bench", default="", help="comma list of bench json (cost.py ms/token, fused and unfused)")
    ap.add_argument("--target", default="/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from experiments.exp_33_long_drafter.drafter import LongDrafter, load_target_embedding
    from experiments.exp_33_long_drafter.eval_accept import load_trajs
    trajs = [t for t in split(load_trajs(a.eval), a.half) if int(t["meta"]["L"]) in a.lengths]
    embed = load_target_embedding(a.target, device=a.device, dtype=torch.bfloat16)
    m = LongDrafter.from_eagle(a.drafter, embed=embed, device=a.device, dtype=torch.bfloat16).eval()
    arms = parse_arms(a.arms)
    docs = []
    t0 = time.time()
    for t in trajs:
        i0, i_last = t["segs"][0]
        if a.limit:
            i_last = min(i_last, i0 + a.limit - 1)
        row = {"L": int(t["meta"]["L"]), "source": t["meta"]["source"], "seg": [int(i0), int(i_last)], "arms": {}}
        stable = None
        for name, k, D, T, stop in arms:
            A, stable = drafter_accept(m, t, (i0, i_last), window=a.window, top_k=k, depth=D, total=T,
                                       stable=stable, stop=stop)
            if stop is None:
                Dp = [D] * len(A)
            else:
                A, Dp = [x for x, _ in A], [y for _, y in A]
            gen, rd = rounds_tpv(A, i0, i_last)
            row["arms"][name] = {"gen": gen, "rounds": rd, "depths": visited(A, Dp, i0, i_last)}
        docs.append(row)
        print(f"[{time.time() - t0:6.1f}s] L={row['L']:7d} {row['source']:9s} " +
              " ".join(f"{n}={v['gen'] / v['rounds']:.3f}(d{sum(v['depths']) / len(v['depths']):.2f})"
                       for n, v in row["arms"].items()), flush=True)
        del stable
    costs = []
    if a.bench:
        from experiments.exp_33_long_drafter.cost import Cost
        bench = {}
        for f in a.bench.split(","):
            for key, v in json.loads(Path(f).read_text()).items():
                bench[key] = bench.get(key, []) + v if isinstance(v, list) else v
        costs = [(fu, Cost(bench, kernel="wg", fp8=True, window=a.window, fused=fu)) for fu in (False, True)]
    pooled = {}
    for L in a.lengths:
        rows = [r for r in docs if r["L"] == L]
        if not rows:
            continue
        pooled[L] = {}
        for name, k, D, T, stop in arms:
            gen = sum(r["arms"][name]["gen"] for r in rows)
            rd = sum(r["arms"][name]["rounds"] for r in rows)
            deps = [d for r in rows for d in r["arms"][name]["depths"]]
            e = {"n_docs": len(rows), "gen": gen, "rounds": rd, "tpv": round(gen / rd, 3),
                 "mean_depth": round(sum(deps) / len(deps), 2)}
            for fu, c in costs:
                draft = sum(c.draft_ms(k, d) for d in deps)
                ms = (draft + rd * (c.verify_ms(L, 16) + c.overhead)) / gen
                e["ms_per_token_fused" if fu else "ms_per_token"] = round(ms, 3)
            pooled[L][name] = e
            print(L, name, e, flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "pooled": pooled, "docs": docs}, indent=1))


if __name__ == "__main__":
    main()
