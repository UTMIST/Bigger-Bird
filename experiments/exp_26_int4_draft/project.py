"""Acceptance tables and the H100 cost projection for the INT4 self-drafter (no GPU needed).

Inputs: accept.py's ranks (BF16 target vs INT4 drafter, R1-Distill-Llama-8B), bench.py's RTX 3080 kernel timings,
exp 22's traces (for the Token Recycling hybrid).

Acceptance (exact for greedy, see sim.py): chain gamma = 1..8 and best-first trees of 4..32 nodes built from the
drafter's measured rank distribution; plus a hybrid "INT4 tree + Token Recycling tree" whose accepted length per step
is max(INT4 path, TR path) (a lower bound on the union trie; TR from exp 22's simulator, on the trace tokens).

H100 cost model (per decode step, batch 1, everything in one CUDA graph):
  target one-token step    t_T = (W_target + KV(cache)) / BW + L * k_T * launch
  verify of n nodes        t_V(n) = t_T * f(n)       f = 1.15-1.25 at 16-24 nodes (exp 22 README assumption), 1.05 at <= 8
  draft step, M rows       t_D(M) = (W_int4 * g(M) + KV(window)) / BW_int4 + L * k_D * launch
                           g(M) = measured INT4 time(M) / time(1) on the 3080 (kernel efficiency at M rows)
  one spec step            sum over draft depths of t_D(M_d) + t_V(nodes + 1)
  speedup vs fused one-token decode = tokens_per_step * t_T / step time.
"""
import argparse
import json
import os

from experiments.exp_26_int4_draft import sim

GB = 1e9
LAYERS = 32
W_BF16 = 32 * 218.1e6 * 2 + 128256 * 4096 * 2          # decoder linears + lm_head, bytes
W_FP8 = 32 * 218.1e6 * 1 + 128256 * 4096 * 2            # FP8 linears (row scales ~0), BF16 lm_head
W_INT4 = 32 * 218.1e6 * 4.25 / 8 + 128256 * 4096 * 4.25 / 8


def kv_bytes(tokens, bits=16):
    return LAYERS * 8 * 128 * 2 * tokens * bits / 8


def accept_tables(res, traces=None):
    seqs = res["seqs"]
    out = {}
    for v in res["variants"]:
        ranks = [s[v] for s in seqs]
        flat = [x for r in ranks for x in r]
        p = sim.rank_probs(ranks, 8)
        row = {"top1": p[0], "top4": sum(p[:4]), "top8": sum(p), "rank_probs": p, "chain": {}, "tree": {},
               "by_kind": {}}
        for g in (1, 2, 3, 4, 5, 6, 8):
            row["chain"][g] = sim.simulate(ranks, sim.chain_template(g))[0]
        for n in (4, 8, 16, 24, 32):
            t = sim.best_first_template(p, n)
            row["tree"][n] = {"tokens_per_step": sim.simulate(ranks, t)[0], "widths": sim.widths(t)}
        kinds = sorted({k for k in res.get("kinds", [])}) if res.get("kinds") else []
        for k in kinds:
            sub = [s[v] for s, kk in zip(seqs, res["kinds"]) if kk == k]
            row["by_kind"][k] = {"top1": sum(x == 0 for r in sub for x in r) / sum(len(r) for r in sub),
                                 "chain4": sim.simulate(sub, sim.chain_template(4))[0],
                                 "tree16": sim.simulate(sub, sim.best_first_template(p, 16))[0]}
        row["n"] = len(flat)
        out[v] = row
    return out


def tr_accepts(traces, size=16):
    """Per (trace, position i) accepted length of exp 22's Token Recycling tree (TR only, carried table)."""
    from experiments.exp_22_decode_speed.spec_tree_sim import rank_probs, template, tr_tree
    tmpl = template(rank_probs(traces, 8), size)
    out = []
    A = {}
    for tr in traces:
        gen, tops = tr["gen_ids"], tr["topk"]
        A[tr["prompt_ids"][-1]] = tops[0]
        acc = [0] * len(gen)
        for i in range(1, len(gen)):                # A as of emitted prefix (updated per position: upper side)
            trie, a = tr_tree(A, gen[i - 1], tmpl), 0
            node = trie
            while i + a < len(gen) and gen[i + a] in node:
                node = node[gen[i + a]]
                a += 1
            acc[i] = a
            A[gen[i - 1]] = tops[i]
        out.append(acc)
    return out


def hybrid(ranks, tr_acc, template):
    ps = sim.paths(template)
    dmax = max(len(x) for x in ps)
    steps = tokens = 0
    for r, ta in zip(ranks, tr_acc):
        n, i = len(r), 1
        while i < n:
            a = 0
            while a < dmax and i + a < n and tuple(r[i:i + a + 1]) in ps:
                a += 1
            a = max(a, ta[i])
            e = min(a + 1, n - i)
            i += e
            tokens += e
            steps += 1
    return tokens / steps


def h100(tokens_per_step, widths, verify_nodes, *, target="fp8", cache=32832, window=2048, kv_bits=16,
         bw=3.35e12, eff=0.8, eff_int4=0.7, launch=2.5e-6, g=None, f_verify=None):
    """ms per token (spec) and ms per token (fused one-token baseline) on an H100 under the cost model above."""
    w_t = W_FP8 if target == "fp8" else W_BF16
    t_T = (w_t + kv_bytes(cache, kv_bits)) / (bw * eff) + LAYERS * 6 * launch
    g = g or {}
    draft = 0.0
    for m in [1] + list(widths[:-1]) if widths else []:
        gm = g.get(m, g.get(min(g, key=lambda k: abs(k - m)), 1.0) if g else 1.0)
        draft += (W_INT4 * gm + kv_bytes(window, kv_bits)) / (bw * eff_int4) + LAYERS * 6 * launch
    n = verify_nodes
    fv = f_verify if f_verify is not None else (1.0 if n <= 1 else 1.05 if n <= 8 else 1.15 if n <= 16 else 1.25)
    step = draft + t_T * fv
    return step / tokens_per_step * 1e3, t_T * 1e3, draft * 1e3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--traces", default=os.path.expanduser("~/scratch/logs/exp22/traces.json"))
    ap.add_argument("--bench", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = json.load(open(a.ranks))
    traces = json.load(open(a.traces)) if os.path.exists(a.traces) else None
    if traces:
        res["kinds"] = [t["kind"] for t in traces][:len(res["seqs"])]
    tables = accept_tables(res)
    same = [int(x == y) for s in res["seqs"] for x, y in zip(s["trace"], s["target"])]
    print(f"positions {len(same)}; NF4 trace token == BF16 target token at {sum(same) / len(same):.4f}")
    print("NF4 (bitsandbytes, the trace model) as a drafter: top-1 agreement = the line above\n")
    for v, row in tables.items():
        print(f"{v:10s} top1 {row['top1']:.4f} top4 {row['top4']:.4f} top8 {row['top8']:.4f} | chain tokens/step "
              + " ".join(f"g{g}:{x:.2f}" for g, x in row["chain"].items())
              + " | tree " + " ".join(f"{n}:{x['tokens_per_step']:.2f}" for n, x in row["tree"].items()))
        for k, kr in row["by_kind"].items():
            print(f"    {k:5s} top1 {kr['top1']:.4f} chain4 {kr['chain4']:.2f} tree16 {kr['tree16']:.2f}")
    g = None
    if a.bench and os.path.exists(a.bench):
        b = json.load(open(a.bench))
        tm = lambda r: min(r["int4_us"], r.get("gemv_us", float("inf")))     # faster of the two paths
        t1 = sum(tm(b["shapes"][s]["M1"]) for s in b["shapes"])
        g = {int(k[1:]): sum(tm(b["shapes"][s][k]) for s in b["shapes"]) / t1
             for k in b["shapes"]["qkv"] if k.startswith("M")}
        print("\nINT4 kernel time(M) / time(1), 3080, all shapes:", {m: round(x, 2) for m, x in g.items()})
    proj = {}
    best = max(tables, key=lambda v: tables[v]["chain"][4])
    row = tables[best]
    ranks = [s[best] for s in res["seqs"]]
    tr = tr_accepts(traces) if traces else None
    tr_only = hybrid([[99] * len(r) for r in ranks], tr, sim.chain_template(1)) if tr else None
    # candidate drafts: chains, and best-first trees with a depth limit (each depth = one drafter forward)
    cands = {f"chain{gm}": (sim.chain_template(gm), False) for gm in (2, 3, 4, 5, 6, 8)}
    for d in (2, 3, 4, 5, 6):
        for n in (8, 12, 16, 24):
            t = sim.best_first_template(row["rank_probs"], n, max_depth=d)
            if len(t) == n:
                cands[f"tree{n}_d{d}"] = (t, False)
                if tr and n <= 16:
                    cands[f"tree{n}_d{d}+TR16"] = (t, True)
    acc = {k: (hybrid(ranks, tr, t) if h else sim.simulate(ranks, t)[0]) for k, (t, h) in cands.items()}
    print(f"\nH100 projection, drafter {best}, INT4 kernel g(M) {'from the 3080 bench' if g else '= 1'} (ms/token)")
    for target in ("fp8", "bf16"):
        for cache in (32832, 131072):
            for kv_bits in (16, 4):
                base = h100(1, [], 1, target=target, cache=cache, kv_bits=kv_bits)[1]
                lines = {}
                for k, (t, h) in cands.items():
                    nodes = len(t) + (16 if h else 0)
                    ms, _, dr = h100(acc[k], sim.widths(t), nodes + 1, target=target, cache=cache, kv_bits=kv_bits,
                                     g=g)
                    lines[k] = {"ms": ms, "tokens_per_step": acc[k], "draft_ms": dr, "nodes": nodes}
                top = sorted(lines.items(), key=lambda kv: kv[1]["ms"])[:4]
                tr_ms = base * 1.15 / tr_only if tr_only else None
                proj[f"{target}_{cache}_kv{kv_bits}"] = {"baseline_ms": base, "tr16_only_ms": tr_ms, "drafts": lines}
                print(f"  {target:4s} cache {cache:6d} KV {kv_bits:2d}-bit: fused {base:5.2f} | TR16 only "
                      f"{tr_ms:5.2f} | best: " + "; ".join(
                          f"{k} {v['ms']:.2f} ({v['tokens_per_step']:.2f} tok/step, draft {v['draft_ms']:.1f} ms, "
                          f"{base / v['ms']:.2f}x)" for k, v in top))
    print(f"  tokens/step: TR16 only {tr_only:.2f}; " + ", ".join(f"{k} {v:.2f}" for k, v in acc.items()))
    if a.out:
        json.dump({"acceptance": tables, "h100": proj, "int4_g": g, "drafter": best}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
