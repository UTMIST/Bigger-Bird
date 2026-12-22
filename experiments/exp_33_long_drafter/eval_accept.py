"""Exp 33: tokens per verify on the held-out long-document trajectories, per context length and arm.

Arms (all lossless greedy verification of <= 16 rows = root + 15 draft nodes, as exp 31's wg verify):
  lookup_n{n}           exp 31's prompt-lookup / Token Recycling chain alone (n tokens)
  {drafter}_W{w}_k{k}_D{D}_T{T}   EAGLE-3 dynamic tree (top-k beams, depth D, T nodes), drafter own-KV window w
  {tree}+lookup_n{n}    tree with T = 15 - n nodes plus the lookup chain as a separate branch (max of both); every
                        arm verifies <= 16 rows (root + 15 nodes), the wg single-pass limit
  dflash_W{w}_B10[+lookup_n{n}]  zero-shot DFlash block draft (9 tokens, one forward; dflash_sim.py), context
                        window w rows (0 = all recorded rows), optionally with the lookup chain (10 + n rows)
  ref hier_g11_d4 / hier_g7_d2   exp 31's lossless self-draft, measured online on the same prompts (gen_data.py)

  python -m experiments.exp_33_long_drafter.eval_accept --eval R/eval \
      --drafter zs=/scratch/dwjj/models/EAGLE3-LLaMA3.1-Instruct-8B --drafter ft=R/ckpt/final --out R/accept.json
"""
import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from experiments.exp_33_long_drafter.drafter import LongDrafter, load_target_embedding
from experiments.exp_33_long_drafter.sim import drafter_accept, lookup_accept, rounds_tpv

TARGET = "/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"
TREES = [(8, 6, 15), (8, 8, 15), (4, 8, 15), (4, 10, 15), (2, 12, 15), (1, 15, 15)]
MERGES = [((4, 8), 3), ((4, 8), 5), ((8, 8), 4), ((4, 10), 4), ((2, 10), 5)]
LOOKUPS = (3, 4, 5, 7, 15)


def load_trajs(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        out += torch.load(f, weights_only=False)
    return out


def group_of(t):
    m = t["meta"]
    return ("niah" if m["source"] == "niah_doc" else "doc", int(m["L"]))


def aggregate(per, lims, sel_groups, names):
    """Pooled tokens / verify per (generation limit, group, arm); arm choice per drafter on the dev groups only."""
    def gname(r):
        return f"{r['group'][0]}_{r['group'][1]}"

    def ref_key(arm, lim, r):
        """exp 31 reference recorded at this generation limit (arm names end in _n{lim} unless full length)."""
        for k, v in r["ref"].items():
            base = k.split("_n")[0] if "_n" in k else k
            if base == arm and (v.get("n_max", r["gen"]) == r["gen_at"][lim] or
                                (lim == 0 and "_n" not in k)):
                return v
        return None

    tables, ref_match = {}, {}
    for lim in lims:
        agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for r in per:
            g = gname(r)
            for arm, rd in r["rounds_at"][lim].items():
                agg[g][arm][0] += r["gen_at"][lim]
                agg[g][arm][1] += rd
            for arm in {k.split("_n")[0] if "_n" in k else k for k in r["ref"]}:
                v = ref_key(arm, lim, r)
                if v is not None:
                    agg[g]["ref_" + arm][0] += v["emitted"]
                    agg[g]["ref_" + arm][1] += v["rounds"]
                    ref_match.setdefault(f"{lim}:{g}", []).append(bool(v["match"]))
            agg[g]["_n"][0] += 1
        order = sorted(agg, key=lambda k: (k.split("_")[0], int(k.split("_")[1])))
        tables[str(lim)] = {g: {arm: round(x[0] / max(x[1], 1), 3) for arm, x in agg[g].items() if arm != "_n"} |
                            {"n_traj": agg[g]["_n"][0]} for g in order}
    ref_match = {k: all(v) for k, v in ref_match.items()}
    # arm selection on the dev groups only (full-length table), then reported unchanged everywhere
    full = tables[str(lims[-1])]
    selected = {}
    for name in names:
        for kind, pred in (("tree", lambda arm: "lookup" not in arm), ("tree+lookup", lambda arm: "lookup" in arm)):
            if name == "lookup" and kind == "tree":
                continue
            cands = {arm for g in sel_groups if g in full for arm in full[g]
                     if arm.startswith(name + "_" if name != "lookup" else "lookup_") and
                     (name == "lookup" or pred(arm))}
            if not cands:
                continue
            def dev_score(arm):
                num = sum(agg_g for agg_g in (full[g].get(arm, 0) * full[g]["n_traj"] for g in sel_groups if g in full))
                return num
            best = max(sorted(cands), key=dev_score)
            selected[f"{name}:{'chain' if name == 'lookup' else kind}"] = best
    return tables, selected, ref_match


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="", help="dir with eval*.pt (or a glob)")
    ap.add_argument("--merge", default="", help="comma-separated eval_accept JSONs (e.g. per-shard runs) to pool")
    ap.add_argument("--drafter", action="append", default=[], help="name=path (EAGLE-3 format dir)")
    ap.add_argument("--windows", default="2048:zs,1024", help="window[:only-for-name] list")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--trees", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gen-limits", default="256,0", help="score the first n generated tokens (0 = all)")
    ap.add_argument("--select-on", default="doc_8192,doc_32768",
                    help="groups used to pick each drafter's arm (reported unchanged on every other group)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dflash", default="", help="DFlash drafter dir (needs trajectories with --extra-taps 9,23,30)")
    ap.add_argument("--dflash-windows", default="1024,0", help="context rows the DFlash drafter sees (0 = all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.merge:
        return merge(a)
    pat = a.eval if any(c in a.eval for c in "*?") else str(Path(a.eval) / "eval*.pt")
    trajs = load_trajs(pat)
    if a.limit:
        trajs = trajs[:a.limit]
    trees = [tuple(int(x) for x in s.split(",")) for s in a.trees.split(";")] if a.trees else TREES
    dt = torch.bfloat16 if a.device == "cuda" else torch.float32
    embed = load_target_embedding(a.target, device=a.device, dtype=dt)
    drafters = {}
    for spec in a.drafter:
        name, path = spec.split("=", 1)
        drafters[name] = LongDrafter.from_eagle(path, embed=embed, device=a.device,
                                                dtype=dt)
    dfl = None
    if a.dflash:
        from experiments.exp_33_long_drafter.dflash_sim import DFlashDrafter, load_lm_head
        dfl = DFlashDrafter.load(a.dflash, embed, load_lm_head(a.target, device=a.device, dtype=dt),
                                 device=a.device, dtype=dt)
    windows = []
    for w in a.windows.split(","):
        ww, _, only = w.partition(":")
        windows.append((int(ww), only or None))

    per = []
    for ti, t in enumerate(trajs):
        seg = t["segs"][0]
        i0, i_last = seg
        lims = [int(x) for x in a.gen_limits.split(",")]
        row = {"group": group_of(t), "source": t["meta"]["source"], "gen": i_last - i0 + 1,
               "gen_at": {}, "rounds_at": {}, "ref": {k: v for k, v in t.get("ref", {}).items()}}
        row["_A"] = {}
        Alk = {}
        for n in LOOKUPS:
            Alk[n] = lookup_accept(t["prompt_ids"].tolist(), t["fed"], t["pred"], seg, n)
            row["_A"][f"lookup_n{n}"] = Alk[n]
        for name, m in drafters.items():
            for w, only in windows:
                if only and only != name:
                    continue
                stable = None
                cache = {}
                for k, D, T in trees + [(k, D, 15 - n) for (k, D), n in MERGES]:
                    if (k, D, T) in cache:
                        continue
                    A, stable = drafter_accept(m, t, seg, window=w, top_k=k, depth=D, total=T, stable=stable)
                    cache[(k, D, T)] = A
                    if (k, D, T) in trees:
                        row["_A"][f"{name}_W{w}_k{k}_D{D}_T{T}"] = A
                for (k, D), n in MERGES:
                    A = [max(x, y) for x, y in zip(cache[(k, D, 15 - n)], Alk[n])]
                    row["_A"][f"{name}_W{w}_k{k}_D{D}_T{15 - n}+lookup_n{n}"] = A
        if dfl is not None and "tap_layers" in t:
            from experiments.exp_33_long_drafter.dflash_sim import dflash_accept
            ctx = None
            for w in (int(x) for x in a.dflash_windows.split(",")):
                A, ctx = dflash_accept(dfl, t, seg, window=w, ctx=ctx)
                row["_A"][f"dflash_W{w}_B10"] = A
                for n in (3, 5):                                    # 10 + n <= 16 verify rows
                    row["_A"][f"dflash_W{w}_B10+lookup_n{n}"] = [max(x, y) for x, y in zip(A, Alk[n])]
        A_all = row.pop("_A")
        row.pop("rounds", None)
        for lim in lims:
            il = i_last if lim == 0 else min(i_last, i0 + lim - 1)
            row["gen_at"][lim] = il - i0 + 1
            row["rounds_at"][lim] = {arm: rounds_tpv(A[:il - i0 + 1], i0, il)[1] for arm, A in A_all.items()}
        per.append(row)
        full = row["rounds_at"][lims[-1]]
        g_full = row["gen_at"][lims[-1]]
        best = max(full.items(), key=lambda kv: g_full / kv[1]) if full else ("-", 1)
        print(f"[{ti + 1}/{len(trajs)} {time.time() - t0:.0f}s] {row['group']} {row['source']} gen={row['gen']} "
              f"best={best[0]} tpv={g_full / best[1]:.2f} ref={ {k: v['tpv'] for k, v in row['ref'].items()} }",
              flush=True)

    names = list(drafters) + (["dflash"] if dfl is not None else []) + ["lookup"]
    sel_groups = [g for g in a.select_on.split(",") if g]
    tables, selected, ref_match = aggregate(per, lims, sel_groups, names)
    report(a, per, tables, selected, ref_match, sel_groups,
           {"trees": trees, "merges": MERGES, "seconds": round(time.time() - t0, 1)})


def merge(a):
    """Pool per-trajectory rounds from several eval_accept JSONs (same arms) and redo tables / selection."""
    per, lims = [], [int(x) for x in a.gen_limits.split(",")]
    for f in a.merge.split(","):
        for r in json.loads(Path(f).read_text())["per_traj"]:
            r["group"] = tuple(r["group"])
            r["gen_at"] = {int(k): v for k, v in r["gen_at"].items()}
            r["rounds_at"] = {int(k): v for k, v in r["rounds_at"].items()}
            per.append(r)
    arms = set(per[0]["rounds_at"][lims[-1]])
    names = sorted({x.split("_W")[0] for x in arms if "_W" in x}) + ["lookup"]
    sel_groups = [g for g in a.select_on.split(",") if g]
    tables, selected, ref_match = aggregate(per, lims, sel_groups, names)
    report(a, per, tables, selected, ref_match, sel_groups, {"merged_from": a.merge.split(",")})


def report(a, per, tables, selected, ref_match, sel_groups, extra):
    out = {"tables": tables, "selected_on": sel_groups, "selected": selected, "ref_match": ref_match,
           "per_traj": per, "args": vars(a)} | extra
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    refs = sorted({arm for t in tables.values() for g in t.values() for arm in g if arm.startswith("ref_")})
    for lim, tab in tables.items():
        print(f"\n#### first {lim or 'all'} generated tokens: arms selected on {sel_groups} "
              f"(drafter / lookup arms fixed before looking at other groups)")
        cols = list(selected.values()) + refs
        print("group".ljust(14) + "n".rjust(4) + "".join(c[-34:].rjust(36) for c in cols))
        for g, row in tab.items():
            print(g.ljust(14) + str(row["n_traj"]).rjust(4) + "".join(
                (f"{row[c]:.3f}" if c in row else "-").rjust(36) for c in cols))
    print("\nselected:", json.dumps(selected), "\nref match:", json.dumps(ref_match))




if __name__ == "__main__":
    main()
