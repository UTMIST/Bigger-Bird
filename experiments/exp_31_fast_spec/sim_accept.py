"""Exp 31 offline acceptance: replay FastSpecDecoder's chain / hierarchical / tree rounds along a recorded greedy
trajectory on a CPU, from FastSpecDecoder.dump_draft dumps (bench_honest.py --dump).

Greedy verification is lossless, so the emitted text is the plain trajectory whatever is drafted; a round's accepted
length only depends on where its drafts first leave the trajectory. With the draft's top-1 / top-2 / margin dumped at
every trajectory position (given the true prefix), a round rooted at position p is replayed exactly as the decoder
runs it:
  * hierarchical drafting: each of n_dfwd draft forwards takes the lookup chain (exp 33 sim.Lookup mirrors the GPU
    trigram / bigram / Token Recycling tables, indexed from the prompt) and advances by its matched prefix + 1;
  * the verify accepts drafts while they equal the trajectory, capped by the drafted count and gamma;
  * tree: siblings (the draft's 2nd-best) at the tree_sib smallest-margin drafted depths; one is accepted when it sits
    at the first rejected depth and equals the trajectory token there;
  * the lookup tables learn the accepted rows after each round.
Approximations (checked against measured runs, sim vs measured per prompt): draft K/V inside a round is the chunked
dump's (bench_honest.DUMP_VIEWS chunk, not the round's own; the fixed view is dumped at chunk 1, 4 and 16), rejected rows' Token Recycling updates are skipped (their target
predictions are not in the trajectory), and margins of depths drafted past a draft error are taken on the trajectory.

python -m experiments.exp_31_fast_spec.sim_accept --dumps DIR [--honest exp31_honest_A.json ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.exp_33_long_drafter.sim import Lookup


def simulate(prompt_ids, seq, top1, top2=None, margin=None, *, gamma, n_dfwd=None, hier_k=4, tree_sib=0,
             n_tokens=None, vocab=1 << 17):
    """Accepted counts per round (as FastSpecDecoder.acc_log: n_acc - 1) and sibling hits for generating
    seq[1:1 + n_tokens]. seq[0] is the pending token after the prompt; top1[i] etc. are the draft's outputs after
    seq[i]."""
    seq = [int(x) for x in seq]
    top1 = np.asarray(top1)
    top2 = None if top2 is None else np.asarray(top2)
    margin = None if margin is None else np.asarray(margin, dtype=np.float64)
    n = len(seq) - 1 if n_tokens is None else min(n_tokens, len(seq) - 1)
    pr = [int(x) for x in prompt_ids[-2:]]
    ctx = pr + seq                                                      # S(i) = ctx[i + 2]
    S = lambda i: ctx[i + 2]
    lk = Lookup(vocab)
    lk.index(np.asarray(prompt_ids, dtype=np.int64))

    def sib_hit(p, a, drafted):
        if not tree_sib or a >= gamma or a >= drafted or p + a + 1 > n:
            return 0
        d = np.arange(drafted)
        mg = np.where(p + d < len(margin), margin[np.minimum(p + d, len(margin) - 1)], np.inf)
        sel = np.argsort(mg, kind="stable")[:tree_sib]
        return int(a in sel and int(top2[p + a]) == seq[p + a + 1])

    def round_at(p):
        if n_dfwd is None:                                              # chain: gamma one-token draft steps
            i = p
            while i - p < gamma and i < n and int(top1[i]) == seq[i + 1]:
                i += 1
            return i - p, 0
        q, produced = p, 0
        for f in range(n_dfwd):
            ch = lk.chain(S(q - 2), S(q - 1), S(q), hier_k - 1)
            j = 0
            while True:
                i = q + j
                if i >= n:                                              # past the recorded trajectory
                    return min(i - p, gamma), 0
                if int(top1[i]) != seq[i + 1]:                          # draft leaves the trajectory at depth i-p+1
                    a = min(i - p, gamma)
                    return a, sib_hit(p, a, min(gamma, produced + j + 1 + (n_dfwd - f - 1)))
                if j == hier_k - 1 or ch[j] != seq[i + 1]:
                    break
                j += 1
            q += j + 1
            produced += j + 1
            if produced >= gamma:
                break
        return min(produced, gamma), 0

    p, acc, hits = 0, [], 0
    while p < n:
        a, hit = round_at(p)
        a = min(a, n - p - 1) if p + a + 1 > n else a
        for j in range(a + 1):                                          # verified rows: (input, prediction)
            i = p + j
            if i + 1 <= len(seq) - 1:
                lk.add(S(i - 2), S(i - 1), S(i), seq[i + 1])
        if hit and p + a + 2 <= len(seq) - 1:
            lk.tr[int(top2[p + a])] = seq[p + a + 2]
        acc.append(a + hit)
        hits += hit
        p += a + 1 + hit
    return acc, hits


def tpv(acc):
    return sum(a + 1 for a in acc) / max(len(acc), 1)


ARMS = {  # name -> simulate kwargs
    "tree_g12_d4_s3": dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3),
    "tree_g11_d3_s4": dict(gamma=11, n_dfwd=3, hier_k=4, tree_sib=4),
    "tree_g15_d5_s0": dict(gamma=15, n_dfwd=5, hier_k=4, tree_sib=0),
    "hier_g12_d4": dict(gamma=12, n_dfwd=4, hier_k=4),
    "hier_g11_d3": dict(gamma=11, n_dfwd=3, hier_k=4),
    "hier_g15_d5": dict(gamma=15, n_dfwd=5, hier_k=4),
    "hier_g7_d2": dict(gamma=7, n_dfwd=2, hier_k=4),
    "chain_g3": dict(gamma=3),
    "chain_g7": dict(gamma=7),
}


def split_labels(labels):
    """(select, report) halves of one length's prompt labels: alternate in sorted order. Choose views / arms on
    the select half; report (and confirm on the H100: bench_honest --labels) on the report half."""
    lb = sorted(labels)
    return lb[0::2], lb[1::2]


def round_ms(parts, kw):
    """Cost model: ms of one round of arm kw from graph-timed parts of the same view (FastSpecDecoder.time_parts,
    rounds=[the fixed tree g12_d4_s3]). The wg verify is flat in T up to 16 rows, so a round differs from the timed
    tree round only in its draft forwards: hier/tree arms add (n_dfwd - 4) hierarchical draft forwards, chain arms
    swap the 4 for gamma one-token draft steps."""
    rk = next((k for k in parts if k.startswith("round_tree")), None)
    if rk is None or "draft_hier4" not in parts:
        return None
    base = parts[rk] - 4 * parts["draft_hier4"]                         # verify + commit (+ harvest / ws update)
    if kw.get("n_dfwd") is None:
        return base + kw["gamma"] * parts["draft"]
    return base + kw["n_dfwd"] * parts["draft_hier4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--honest", nargs="*", default=[], help="bench_honest JSONs (measured arms + round parts)")
    ap.add_argument("--n-tokens", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    measured = {}
    for f in a.honest:
        for r in json.load(open(f))["rows"]:
            measured[(r["length"], r["label"])] = r
    res = []
    for f in sorted(Path(a.dumps).glob("dump_*.pt")):
        d = torch.load(f)
        m = measured.get((d["length"], d["label"]))
        for vname, v in d["views"].items():
            parts = v.get("parts") or d["views"].get(vname.split("@")[0], {}).get("parts")
            if parts is None and m is not None and vname.split("@")[0] == "ev8k_gen":
                parts = m.get("parts")                                  # the fixed view's own timed parts
            for name, kw in ARMS.items():
                for nt in a.n_tokens:
                    acc, hits = simulate(d["prompt_ids"].tolist(), d["seq"], v["top1"], v["top2"], v["margin"],
                                         n_tokens=nt, **kw)
                    row = {"length": d["length"], "label": d["label"], "view": vname, "arm": name, "n_tokens": nt,
                           "tokens_sim": sum(x + 1 for x in acc), "rounds_sim": len(acc),
                           "tpv_sim": round(tpv(acc), 3), "sib_hits_sim": hits,
                           "draft_top1_acc": round(float(v["top1"][:nt].eq(torch.tensor(d["seq"][1:nt + 1])).float()
                                                         .mean()), 4)}
                    rms = round_ms(parts, kw) if parts else None
                    if rms is not None:
                        row["round_ms"] = round(rms, 3)
                        row["ms_pred"] = round(rms / row["tpv_sim"], 3)
                    if m is not None and vname.split("@")[0] == "ev8k_gen" and name == "tree_g12_d4_s3" \
                            and f"fixed_{nt}" in m["arms"]:
                        x = m["arms"][f"fixed_{nt}"]
                        row.update(tpv_meas=x["tokens_per_verify"], sib_hits_meas=x["sib_hits"],
                                   ms_meas=x["ms_per_token"])
                    res.append(row)
    print("== predicted vs measured (fixed view ev8k_gen, tree g12_d4_s3; dump chunk after @, default 4)")
    for r in res:
        if "tpv_meas" in r:
            print(f"{r['length']:8d} {r['label']:12s} {r['view']:12s} n={r['n_tokens']:5d} tpv sim {r['tpv_sim']:5.2f} "
                  f"meas {r['tpv_meas']:5.2f} ({100 * (r['tpv_sim'] / r['tpv_meas'] - 1):+5.1f}%) | sib sim "
                  f"{r['sib_hits_sim']} meas {r['sib_hits_meas']} | ms pred {r.get('ms_pred', float('nan')):6.2f} "
                  f"meas {r['ms_meas']:6.2f}")
    select = {(L, lb) for L in {r["length"] for r in res} for lb in split_labels(
        {r["label"] for r in res if r["length"] == L})[0]}
    for L in sorted({r["length"] for r in res}):
        sl, rp = split_labels({r["label"] for r in res if r["length"] == L})
        print(f"\n== {L}: choose on {sl}, report on {rp}")

    def table(rows):
        groups = {}
        for r in rows:
            if "round_ms" in r and "@" not in r["view"]:
                groups.setdefault((r["length"], r["n_tokens"], r["view"], r["arm"]), []).append(r)
        out = {}
        for (L, nt, vw, arm), rs in groups.items():
            ms = sum(x["round_ms"] * x["rounds_sim"] for x in rs) / sum(x["tokens_sim"] for x in rs)
            tp = sum(x["tokens_sim"] for x in rs) / sum(x["rounds_sim"] for x in rs)
            out.setdefault((L, nt), {})[(vw, arm)] = (ms, tp, len(rs))
        return out

    sel = table([r for r in res if (r["length"], r["label"]) in select])
    rep = table([r for r in res if (r["length"], r["label"]) not in select])
    print("== cost model (ms = sum round ms / sum tokens). Top arms on the selection half; the pick and the fixed"
          " config (ev8k_gen/tree_g12_d4_s3) on the report half")
    picks = {}
    for (L, nt), d in sorted(sel.items()):
        ranked = sorted(d.items(), key=lambda kv: kv[1][0])
        pick = ranked[0][0]
        picks[(L, nt)] = pick
        print(f"{L:8d} n={nt:5d} select: " + " | ".join(f"{vw}/{arm} {ms:.2f} (tpv {tp:.2f})"
                                                         for (vw, arm), (ms, tp, _) in ranked[:5]))
        r = rep.get((L, nt), {})
        for name, key in (("pick", pick), ("fixed", ("ev8k_gen", "tree_g12_d4_s3"))):
            if key in r:
                ms, tp, k = r[key]
                print(f"{'':16s} report {name:5s} {key[0]}/{key[1]}: {ms:.2f} ms/token predicted (tpv {tp:.2f}, {k}p)")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
