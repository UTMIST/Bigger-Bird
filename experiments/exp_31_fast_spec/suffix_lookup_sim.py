"""Exp 31 review item 5, offline step 1: does a hit-gated suffix-match lookup beat the trigram-hash lookup chain?

Scored on held-out bench_honest dumps (prompt ids + the greedy trajectory `seq`; seq[0] = the pending token after the
prompt, seq[i + 1] = the greedy token after seq[i]). For a round rooted at seq[p] (context = prompt ++ seq[:p + 1]),
a lookup proposes n tokens; A[p] = how many of them equal seq[p + 1 ..]. Greedy verify is lossless, so A alone fixes
the rounds (exp 33 sim.rounds_tpv).

Arms:
  chain_n{n}: the GPU trigram -> bigram -> unigram hash chain (exp 33 sim.Lookup: prompt-indexed, verified rows
              recycled; rejected-node recycling is not in the trace, a slight under-estimate).
  sfx_g{g}_n{n}: the longest suffix of the context (>= g tokens, orders up to MAX_ORDER, then extended backwards)
              that occurred earlier; propose the n tokens that followed its most recent occurrence. No match >= g:
              no proposal (A = 0, the round falls back to the drafter alone). Contiguous copy, not a per-token chain.

Standalone only: the drafter's per-root acceptance (exp 33 drafter_accept, GPU) is what the branch adds to, so the
combined round (A = max(drafter, lookup)) is step 2. Reported here: standalone tokens/verify, hit rate, and mean
accepted tokens when the branch fires (the precision a hit gate buys).

python -m experiments.exp_31_fast_spec.suffix_lookup_sim --dumps /scratch/dwjj/results/exp_31/dumps   (Fir; not kept on the Mac)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.exp_33_long_drafter.sim import Lookup, rounds_tpv

ORDERS = (32, 16, 12, 8, 6, 5, 4, 3, 2)
MAX_EXTEND = 4096


class SuffixIndex:
    """Most recent earlier occurrence of the context's longest suffix (>= 2 tokens): per order k a sorted
    (rolling hash, end position) table over the prompt, plus a brute-force scan of the generated tail."""

    def __init__(self, prompt):
        self.x = np.asarray(prompt, dtype=np.int64)
        self.np = len(self.x)
        self.tab = {}
        for k in ORDERS:
            h = self._hash(self.x, k)                                   # h[e] = hash of x[e - k + 1 .. e]
            ends = np.arange(k - 1, self.np, dtype=np.int64)
            o = np.lexsort((ends, h))
            self.tab[k] = (h[o], ends[o])

    @staticmethod
    def _hash(x, k):
        m = np.uint64((1 << 61) - 1)
        acc = np.zeros(len(x) - k + 1, dtype=np.uint64)
        for j in range(k):
            acc = acc * np.uint64(1000003) + (x[j:len(x) - k + 1 + j].astype(np.uint64) + np.uint64(7))
        return (acc % m).astype(np.int64)

    def longest(self, ctx, gen_start):
        """(match length, end position e of the earlier occurrence) for ctx's suffix; e < len(ctx) - 1."""
        c = np.asarray(ctx, dtype=np.int64)
        n = len(c)
        for k in ORDERS:
            if n < k + 1:
                continue
            suf = c[n - k:]
            best = -1
            for e in range(n - 2, max(gen_start - 1, k - 2), -1):        # generated part (and its prompt overlap)
                if e >= self.np and np.array_equal(c[e - k + 1:e + 1], suf):
                    best = e
                    break
            if best < 0:
                hs, es = self.tab[k]
                hq = self._hash(suf, k)[0]
                lo, hi = np.searchsorted(hs, hq, "left"), np.searchsorted(hs, hq, "right")
                for i in range(hi - 1, lo - 1, -1):                     # most recent first; verify (collisions)
                    e = int(es[i])
                    if e < n - 1 and np.array_equal(c[e - k + 1:e + 1], suf):
                        best = e
                        break
            if best >= 0:
                m = k
                while m < MAX_EXTEND and best - m >= 0 and n - 1 - m > best and c[best - m] == c[n - 1 - m]:
                    m += 1
                return m, best
        return 0, -1


def score_dump(d, ns=(3, 8, 16), gates=(2, 3, 4, 6, 8, 16), max_tokens=None):
    prompt = [int(x) for x in d["prompt_ids"].tolist()]
    seq = [int(x) for x in d["seq"]]
    if max_tokens:
        seq = seq[:max_tokens + 1]
    full = prompt + seq
    P, last = len(prompt), len(seq) - 2                                  # roots p = 0 .. last (seq index)
    truth = lambda p, n: [seq[p + 1 + i] if p + 1 + i <= last + 1 else -1 for i in range(n)]
    A = {}
    lk = Lookup()
    lk.index(prompt)
    ch = {n: [] for n in ns}
    for p in range(last + 1):
        if p >= 1:                                                       # verified transition into seq[p]
            a, b, c = full[P + p - 3], full[P + p - 2], full[P + p - 1]
            lk.add(a, b, c, seq[p])
        a, b, c = full[P + p - 2], full[P + p - 1], full[P + p]
        for n in ns:
            ch[n].append(_matched(lk.chain(a, b, c, n), truth(p, n)))
    for n in ns:
        A[f"chain_n{n}"] = ch[n]
    si = SuffixIndex(prompt)
    mlen, prop = [], []
    for p in range(last + 1):
        ctx = full[:P + p + 1]
        m, e = si.longest(ctx, P)
        mlen.append(m)
        prop.append(full[e + 1:e + 1 + max(ns)] if m else [])
    for g in gates:
        for n in ns:
            A[f"sfx_g{g}_n{n}"] = [_matched(prop[p][:n], truth(p, n)) if mlen[p] >= g else 0
                                   for p in range(last + 1)]
            A[f"sfx_g{g}_n{n}_fires"] = [int(mlen[p] >= g) for p in range(last + 1)]
    return A, mlen


def _matched(chain, tr):
    k = 0
    for x, y in zip(chain, tr):
        if y < 0 or x != y:
            break
        k += 1
    return k


def summarize(A):
    out = {}
    for arm, a in A.items():
        if arm.endswith("_fires"):
            continue
        g, r = rounds_tpv(a, 0, len(a) - 1)
        row = {"tpv": round(g / r, 3), "mean_A": round(float(np.mean(a)), 3)}
        fires = A.get(arm + "_fires")
        if fires is not None:
            f = np.asarray(fires, bool)
            row["fire_rate"] = round(float(f.mean()), 3)
            row["A_when_fired"] = round(float(np.asarray(a)[f].mean()), 3) if f.any() else None
            row["miss_when_fired"] = round(float((np.asarray(a)[f] == 0).mean()), 3) if f.any() else None
        out[arm] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    per, pooled = {}, {}
    for f in sorted(Path(a.dumps).glob("dump_*.pt")):
        d = torch.load(f, weights_only=False)
        A, mlen = score_dump(d, max_tokens=a.max_tokens or None)
        key = f"{d['length']}_{d['label']}"
        per[key] = {"summary": summarize(A), "match_len_median": int(np.median(mlen)),
                    "gen": len(next(iter(A.values())))}
        for arm, v in A.items():
            pooled.setdefault(arm, []).append(v)
        print(key, "gen", per[key]["gen"], "median match", per[key]["match_len_median"],
              {k: v["tpv"] for k, v in per[key]["summary"].items() if k in ("chain_n3", "sfx_g4_n3", "sfx_g8_n16")},
              flush=True)
    # pooled: rounds per doc summed (tokens / verify over all docs)
    tab = {}
    for arm, lists in pooled.items():
        if arm.endswith("_fires"):
            continue
        g = r = 0
        for a_ in lists:
            gg, rr = rounds_tpv(a_, 0, len(a_) - 1)
            g, r = g + gg, r + rr
        flat = np.concatenate([np.asarray(x) for x in lists])
        row = {"tpv": round(g / r, 3), "mean_A": round(float(flat.mean()), 3)}
        if arm + "_fires" in pooled:
            f = np.concatenate([np.asarray(x, bool) for x in pooled[arm + "_fires"]])
            row["fire_rate"] = round(float(f.mean()), 3)
            row["A_when_fired"] = round(float(flat[f].mean()), 3) if f.any() else None
            row["miss_when_fired"] = round(float((flat[f] == 0).mean()), 3) if f.any() else None
        tab[arm] = row
    print("\npooled (standalone lookup, tokens/verify incl. the root's own token):")
    for arm, row in sorted(tab.items(), key=lambda kv: -kv[1]["tpv"]):
        print(f"  {arm:16s} {row}")
    if a.out:
        Path(a.out).write_text(json.dumps({"pooled": tab, "per_doc": per}, indent=1))


if __name__ == "__main__":
    main()
