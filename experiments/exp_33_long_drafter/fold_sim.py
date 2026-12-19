"""Exp 33: FOLD far memory scored offline (no target model): replays far_dump.py's per-document dumps (trajectory +
the drafter's K / V of every prompt row) through far.fold_accept.

Variants (name -> window, prompt keys, own rows that left the window):
  W{W}_none          the plain window-capped drafter (same float32 path; equals far_dump's W{W}_none)
  W{W}_fold          FOLD: all prompt rows + own old rows at one virtual position below the window
  W{W}_fold_prompt   prompt rows only
  W{W}_fold_own      own old rows only

  python -m experiments.exp_33_long_drafter.fold_sim --dumps R/far --drafter CKPT --out R/fold_sim.json
"""
import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from experiments.exp_33_long_drafter.drafter import LongDrafter, load_target_embedding

TARGET = "/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"
KINDS = {"none": (False, False), "fold": (True, True), "fold_prompt": (True, False), "fold_own": (False, True)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="1024:none,1024:fold,1024:fold_prompt,1024:fold_own,512:none,512:fold")
    ap.add_argument("--tree", default="8,6,15")
    ap.add_argument("--lims", default="256,0")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from experiments.exp_33_long_drafter.far import fold_accept
    from experiments.exp_33_long_drafter.sim import rounds_tpv
    embed = load_target_embedding(a.target, device=a.device)
    m = LongDrafter.from_eagle(a.drafter, embed=embed, device=a.device, dtype=torch.bfloat16)
    k, D, T = (int(x) for x in a.tree.split(","))
    lims = [int(x) for x in a.lims.split(",")]
    variants = [(int(v.split(":")[0]), v.split(":")[1]) for v in a.variants.split(",")]
    files = sorted(f for f in glob.glob(f"{a.dumps}/far_*.pt") if not f.endswith("_kv.pt"))
    files.sort(key=lambda f: (int(Path(f).stem.split("_")[1]), int(Path(f).stem.split("_")[2])))
    log = {"args": vars(a), "docs": []}
    t_start = time.time()
    for f in files:
        tr = torch.load(f, weights_only=False)
        kv = torch.load(f.replace(".pt", "_kv.pt"), weights_only=False)
        kf, vf = kv["k"].to(a.device), kv["v"].to(a.device)
        seg = tr["segs"][0]
        i0, il = seg
        res = {}
        t0 = time.time()
        for w, kind in variants:
            up, uo = KINDS[kind]
            A = fold_accept(m, tr, seg, kf, vf, window=w, top_k=k, depth=D, total=T, use_prompt=up, use_own=uo)
            res[f"W{w}_{kind}"] = {str(lim): rounds_tpv(A[:(il if lim == 0 else min(il, i0 + lim - 1)) - i0 + 1], i0,
                                                        il if lim == 0 else min(il, i0 + lim - 1)) for lim in lims}
        meta = tr["meta"]
        log["docs"].append({**meta, "gen": il - i0 + 1, "sim_s": round(time.time() - t0, 1), "res": res})
        print(f"[{(time.time() - t_start) / 60:5.1f} min] L={meta['L']} doc={meta['doc']} {meta['source']} "
              f"gen={il - i0 + 1} " + " ".join(f"{n}={v['0'][0] / v['0'][1]:.3f}" for n, v in res.items()),
              flush=True)
        del kf, vf, kv
        torch.cuda.empty_cache()
    pooled = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in log["docs"]:
        for v, row in d["res"].items():
            for lim, (g, r) in row.items():
                pooled[f"{lim}:{d['L']}"][v][0] += g
                pooled[f"{lim}:{d['L']}"][v][1] += r
    log["pooled"] = {key: {v: round(x[0] / max(x[1], 1), 3) for v, x in vs.items()} for key, vs in pooled.items()}
    Path(a.out).write_text(json.dumps(log, indent=1))
    print(json.dumps(log["pooled"], indent=1))


if __name__ == "__main__":
    main()
