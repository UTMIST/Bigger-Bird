"""Exp 31 follow-up A: a hit-gated lookup branch for the drafter round (offline, CPU).

Today's default drafter round (k4 D8 T12 + lookup 3) always gives 3 of its 16 verify rows to the trigram / bigram /
Token Recycling chain. The alternative per round is to give those 3 rows to the drafter tree instead (k4 D8 T15).
Both fill the same 16 rows, so the verify (flat in T up to 16) and the drafter's own cost are the same. Only the
accepted length changes, and a gate that picks per round can only win on tokens per verify.

Data: exp 33's per-root drafter traces (`dyn_tree collect`: beam_k4 accepted length at T = 12 and 15 for every root
of the eval v2 trajectories, plus the lookup chain's accepted length and hit level) and the eval v2 trajectories
themselves (prompt ids + greedy continuation), for the suffix-match features. Split: exp 33's (dyn_tree.split_trajs
"even_dev"): per length, even document slots (pg19 #1, govreport, code) = dev, odd (arxiv, wiki, pg19 #2) = test.
Gates are fitted on dev only and reported unchanged on test. The eval_facts set is not used.

Every gate uses only what the round knows before its verify: the lookup chain's hit level for the current
(a, b, c), the context's longest earlier-seen suffix (a GPU suffix-match kernel would compute it; here offline), the
drafter tree's own expected acceptance (exp_acc, from its node probabilities), and an EMA of how often the lookup
branch's first token was right over the rounds visited so far.

Arms (A[p] = accepted length of the round rooted at p; round walk = sim.rounds_tpv):
  base        max(A_T12, A_chain3)                       today's default
  t15         A_T15                                      lookup never
  hit{h}      hit >= h ? base : A_T15
  sfx{g}      suffix match >= g ? max(A_T12, A_sfx3) : A_T15          (suffix copy replaces the chain)
  sfxc{g}h{h} match >= g ? max(A_T12, A_sfx3) : hit >= h ? base : A_T15
  conf{t}h{h} (drafter exp_acc(T12) < t and hit >= h) ? base : A_T15
  ema{q}h{h}  (EMA of chain first-token hits > q and hit >= h) ? base : A_T15
  long{g}n{n} match >= g ? max(A_T{15-n}, A_sfx{n}) : base           (n = 3..5: T budgets 12 / 11 / 10 in the traces)
  lsfx{g}n{n}s{g2}  match >= g ? max(A_T{15-n}, A_sfx{n}) : sfx{g2}

Cost: ms/token = round_ms(L) / tpv with the same round for every arm (16 rows each). Two round models: the measured
end-to-end drafter round (v3 bench, includes the real per-round overhead) and graph-timed parts + 1 ms.

  python -m experiments.exp_31_fast_spec.lookup_gate_sim --traces T/traces.pt --eval 'E/evalv2_*.pt' --out J.json
"""
import argparse
import glob
import json
import time
from collections import defaultdict

import numpy as np
import torch

from experiments.exp_31_fast_spec.suffix_lookup_sim import SuffixIndex, _matched
from experiments.exp_33_long_drafter.sim import rounds_tpv

LENGTHS = (131072, 524288, 1048576)
# v3 bench (stackS5 11888599, stackM3 11866243; 8 prompts each): drafter round, ms
ROUND_E2E = {131072: 10.22, 524288: 19.05, 1048576: 31.29}
ROUND_PARTS = {131072: 10.36, 524288: 18.62, 1048576: 30.95}
D_STEP = 7                                   # k4 D8: beam step index 7 (dyn_tree._choose_stop_step, policy fixed)
N_MAX = 15


def periodic_copy(ctx, e, n):
    """The n tokens after an earlier occurrence ending at e, as an online copy would propose them: positions past the
    context's end repeat with period len(ctx) - 1 - e (the overlap), never read the future."""
    L = len(ctx)
    per = L - 1 - e
    out = []
    for i in range(n):
        j = e + 1 + i
        while j >= L:
            j -= per
        out.append(int(ctx[j]))
    return out


def suffix_features(traj, n_max=N_MAX):
    """Per root of traj's segment: (longest earlier-seen suffix length, its n_max-token periodic copy)."""
    prompt = traj["prompt_ids"].tolist()
    fed = traj["fed"].tolist()
    i0, i_last = traj["segs"][0]
    start = len(prompt) - int(traj["pos0"])                         # fed index of the first generated token
    if start != i0:
        raise ValueError(f"segment starts at {i0}, generated tokens at {start}")
    si = SuffixIndex(prompt)
    mlen, prop = [], []
    for p in range(i0, i_last + 1):
        ctx = prompt + fed[i0:p + 1]
        m, e = si.longest(ctx, len(prompt))
        mlen.append(m)
        prop.append(periodic_copy(ctx, e, n_max) if m else [])
    return mlen, prop


def online_features(traj, bits, n_max=N_MAX):
    """suffix_features with the decoder's online index (suffix_lookup.SuffixIndex: hashed per-order tables, most
    recent end, verified on query; a collision is a miss): per root, (matched order, copy). The gate thresholds are
    orders, so order >= g <=> the exact match length >= g whenever the index finds the match."""
    from experiments.exp_31_fast_spec import suffix_lookup as S
    prompt = traj["prompt_ids"].tolist()
    fed = traj["fed"].tolist()
    i0, i_last = traj["segs"][0]
    sfx = S.SuffixIndex(1, "cpu", bits=bits)
    sfx.ctx = torch.tensor(prompt, dtype=torch.int32)
    sfx.append(sfx.ctx.clone(), 0)
    tabs = sfx.tabs
    seq = list(prompt)
    mask = (1 << bits) - 1

    def hsh(e, k):
        return (sum((seq[e - j] + 7) * S._PW[j] for j in range(k)) % S.HP) & mask
    order, prop = [], []
    for p in range(i0, i_last + 1):
        if p > i0:                                                  # fed[p - 1] committed: insert its windows
            seq.append(fed[p - 1])
            e = len(seq) - 1
            for o, k in enumerate(S.ORDERS):
                if e >= k - 1:
                    tabs[o, hsh(e, k)] = e
        P = len(seq)
        seq.append(fed[p])                                          # the root (slot P), popped after the query
        kb, eb = 0, -1
        for o, k in enumerate(S.ORDERS):
            if k > P + 1:
                continue
            e = int(tabs[o, hsh(P, k)])
            if k - 1 <= e < P and seq[e - k + 1:e + 1] == seq[P - k + 1:P + 1]:
                kb, eb = k, e
                break
        order.append(kb)
        prop.append(periodic_copy(seq, eb, n_max) if kb else [])
        seq.pop()
    return order, prop


def root_table(rec, traj, online_bits=0):
    """Per-root arrays for one trajectory."""
    i0, i_last = rec["seg"]
    R = i_last - i0 + 1
    pred = traj["pred"].tolist()
    truth = lambda p, n: [pred[p + d] if p + d <= i_last else -1 for d in range(n)]
    bk = rec["beam_k4"]
    acc = {T: bk["acc"][T][:R, D_STEP].long().numpy() for T in (10, 11, 12, 15)}
    mlen, prop = online_features(traj, online_bits) if online_bits else suffix_features(traj)
    sfx = {n: np.array([_matched(prop[r][:n], truth(i0 + r, n)) if prop[r] else 0 for r in range(R)])
           for n in (1, 3, 4, 5, 15)}
    return {
        "L": int(rec["L"]), "source": rec["source"], "R": R,
        "A": acc, "chain3": np.asarray(rec["lookup"][3]["acc"][:R]), "hit": np.asarray(rec["lookup"][3]["hits"][:R]),
        "exp12": bk["exp_acc"][12][:R, D_STEP].float().numpy(), "mlen": np.asarray(mlen), "sfx": sfx,
        "chain1": (np.asarray(rec["lookup"][3]["acc"][:R]) > 0).astype(np.int64),
    }


def arm_A(t, arm):
    """Per-root accepted length for a (non-EMA) arm."""
    A12, A15 = t["A"][12], t["A"][15]
    base = np.maximum(A12, t["chain3"])
    kind = arm[0]
    if kind == "base":
        return base
    if kind == "t15":
        return A15
    if kind == "hit":
        return np.where(t["hit"] >= arm[1], base, A15)
    if kind == "sfx":
        return np.where(t["mlen"] >= arm[1], np.maximum(A12, t["sfx"][3]), A15)
    if kind == "sfxc":
        g, h = arm[1], arm[2]
        return np.where(t["mlen"] >= g, np.maximum(A12, t["sfx"][3]), np.where(t["hit"] >= h, base, A15))
    if kind == "conf":
        return np.where((t["exp12"] < arm[1]) & (t["hit"] >= arm[2]), base, A15)
    if kind == "long":
        g, n = arm[1], arm[2]
        return np.where(t["mlen"] >= g, np.maximum(t["A"][15 - n], t["sfx"][n]), base)
    if kind == "lsfx":                                            # long copy on a long match, else sfx{g2}
        g, n, g2 = arm[1], arm[2], arm[3]
        short = np.where(t["mlen"] >= g2, np.maximum(A12, t["sfx"][3]), A15)
        return np.where(t["mlen"] >= g, np.maximum(t["A"][15 - n], t["sfx"][n]), short)
    raise ValueError(arm)


def tpv_arm(t, arm):
    """(generated, rounds) for one trajectory."""
    if arm[0] != "ema":
        A = arm_A(t, arm)
        return rounds_tpv(A, 0, len(A) - 1)
    q, h = arm[1], arm[2]                                         # online: EMA over visited rounds only
    A12, A15 = t["A"][12], t["A"][15]
    base = np.maximum(A12, t["chain3"])
    p, r, ema, last = 0, 0, 0.5, len(A12) - 1
    while p <= last:
        use = ema > q and t["hit"][p] >= h
        a = base[p] if use else A15[p]
        ema = 0.8 * ema + 0.2 * float(t["chain1"][p])            # known after the verify either way
        p += min(int(a), last - p) + 1
        r += 1
    return last + 1, r


def arms():
    out = [("base",), ("t15",)] + [("hit", h) for h in (1, 2, 3)]
    out += [("sfx", g) for g in (2, 3, 4, 6, 8, 12, 16)]
    out += [("sfxc", g, h) for g in (4, 6, 8, 12, 16) for h in (2, 3)]
    out += [("conf", c, h) for c in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0) for h in (1, 2, 3)]
    out += [("ema", q, h) for q in (0.1, 0.2, 0.3, 0.4, 0.5) for h in (1, 2, 3)]
    out += [("long", g, n) for g in (4, 6, 8, 12, 16, 24, 32) for n in (3, 4, 5)]
    out += [("lsfx", g, n, g2) for g in (4, 6, 8, 12, 16) for n in (4, 5) for g2 in (2, 3, 4)]
    return out


def name(arm):
    return "_".join(str(x) for x in arm)


def pooled(tabs, arm, L):
    g = r = 0
    for t in tabs:
        if t["L"] == L:
            gg, rr = tpv_arm(t, arm)
            g, r = g + gg, r + rr
    return g / max(r, 1)


def score(tabs, arm, lengths=LENGTHS):
    """Per length: tpv, ms/token (e2e round), ms/token (parts + 1 ms)."""
    out = {}
    for L in lengths:
        tpv = pooled(tabs, arm, L)
        out[L] = {"tpv": round(tpv, 3), "ms_e2e": round(ROUND_E2E[L] / tpv, 3),
                  "ms_parts_1ms": round((ROUND_PARTS[L] + 1.0) / tpv, 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--eval", required=True, help="glob of eval v2 trajectory files (dyn_tree collect's input)")
    ap.add_argument("--out", default="")
    ap.add_argument("--online-bits", type=int, default=0,
                    help="features from the decoder's online hashed index (suffix_lookup.py) with 2^bits buckets")
    ap.add_argument("--facts", action="store_true",
                    help="facts_dev.py trajectories (all dev): score every arm, report the dev-picked gate and the "
                         "best arm on these (refit), no split")
    a = ap.parse_args()
    t0 = time.time()
    recs = torch.load(a.traces, weights_only=False)["records"]
    trajs = []
    for f in sorted(glob.glob(a.eval)):
        trajs += [{k: x[k] for k in ("fed", "pred", "segs", "pos0", "meta", "prompt_ids")}
                  for x in torch.load(f, weights_only=False, mmap=True)]
    by_L = defaultdict(list)
    for rec in recs:
        by_L[int(rec["L"])].append(rec)
    if a.facts:
        return facts_report(a, recs, trajs, by_L, t0)
    tabs = {"dev": [], "test": []}
    for L in LENGTHS:
        for slot, rec in enumerate(by_L[L]):
            tr = trajs[rec["orig_idx"]]
            assert int(tr["meta"]["L"]) == L and tr["meta"]["source"] == rec["source"], (L, rec["source"])
            tab = root_table(rec, tr, a.online_bits)
            tabs["test" if slot % 2 else "dev"].append(tab)
            print(f"{L} {rec['source']} roots {tab['R']} match>=8 {np.mean(tab['mlen'] >= 8):.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    res = {"dev": {}, "test": {}, "all": {}}
    allt = tabs["dev"] + tabs["test"]
    for arm in arms():
        n = name(arm)
        res["dev"][n] = score(tabs["dev"], arm)
        res["test"][n] = score(tabs["test"], arm)
        res["all"][n] = score(allt, arm)
    # selection on dev only: mean over lengths of ms/token relative to base
    rel = lambda part, n: np.mean([res[part][n][L]["ms_e2e"] / res[part]["base"][L]["ms_e2e"] for L in LENGTHS])
    fams = defaultdict(list)
    for arm in arms():
        fams[arm[0]].append(name(arm))
    picked = {f: min(ns, key=lambda n: rel("dev", n)) for f, ns in fams.items()}
    overall = min(picked.values(), key=lambda n: rel("dev", n))
    print(f"\noverall pick on dev: {overall} (dev {rel('dev', overall):.3f}, test {rel('test', overall):.3f})")
    print("\nfamily  picked-on-dev  dev(rel)  test(rel)  | test tpv / ms_e2e per length")
    for f, n in picked.items():
        row = " ".join(f"{L // 1024}K {res['test'][n][L]['tpv']:.2f}/{res['test'][n][L]['ms_e2e']:.2f}"
                       for L in LENGTHS)
        print(f"{f:6s} {n:16s} {rel('dev', n):.3f} {rel('test', n):.3f} | {row}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"picked_on_dev": picked, "overall_pick_on_dev": overall, "round_e2e": ROUND_E2E, "round_parts": ROUND_PARTS,
                       "dev_docs": [(t["L"], t["source"]) for t in tabs["dev"]],
                       "test_docs": [(t["L"], t["source"]) for t in tabs["test"]],
                       "match_ge8_rate": {f"{t['L']}_{t['source']}_{i}": round(float(np.mean(t['mlen'] >= 8)), 3)
                                          for i, t in enumerate(allt)},
                       "res": {p: {n: {str(L): v for L, v in d.items()} for n, d in r.items()}
                               for p, r in res.items()}}, fh, indent=1)


def facts_report(a, recs, trajs, by_L, t0, keep=("base", "t15", "sfx_2", "lsfx_6_5_2")):
    lengths = tuple(L for L in sorted(by_L) if L in ROUND_E2E)
    tabs = []
    for L in lengths:
        for rec in by_L[L]:
            tr = trajs[rec["orig_idx"]]
            assert int(tr["meta"]["L"]) == L and tr["meta"]["source"] == rec["source"], (L, rec["source"])
            tabs.append(root_table(rec, tr, a.online_bits))
            print(f"{L} {rec['source']} roots {tabs[-1]['R']} order>=6 {np.mean(tabs[-1]['mlen'] >= 6):.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    res = {name(arm): score(tabs, arm, lengths) for arm in arms()}
    rel = lambda n: np.mean([res[n][L]["ms_e2e"] / res["base"][L]["ms_e2e"] for L in lengths])
    best = sorted(res, key=rel)[:5]
    print("\nfacts-dev (all trajectories): arm  rel-to-base | tpv / ms_e2e per length")
    for n in list(keep) + [b for b in best if b not in keep]:
        row = " ".join(f"{L // 1024}K {res[n][L]['tpv']:.2f}/{res[n][L]['ms_e2e']:.2f}" for L in lengths)
        print(f"  {n:16s} {rel(n):.3f} | {row}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"facts": True, "lengths": lengths, "best5": best, "docs": [(t["L"], t["source"]) for t in tabs],
                       "round_e2e": ROUND_E2E, "res": {n: {str(L): v for L, v in d.items()} for n, d in res.items()}},
                      fh, indent=1)


if __name__ == "__main__":
    main()
