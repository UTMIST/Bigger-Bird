"""Attention fidelity of chunk-summary selection on real queries and 4-bit caches captured by capture.py.

For every captured decode-like query (last prompt positions + greedy answer steps), layer and KV head, each config
selects tokens (landmark.select) and attends exactly over them; the reference is dense attention over the same
4-bit cache. Metrics (per query head, pooled): output cosine and relative L2 error, softmax mass captured, recall of
the dense top-32 tokens, and for "needle heads" (>= 5% of dense mass on the needle's digits) the fraction of that
needle mass kept. Sink 64 + window 256 tokens are always kept; the budget B counts only selected tokens beyond them.

  python -m experiments.exp_24_landmark_sparse.eval_fidelity --caps <dir> --out experiments/exp_24_landmark_sparse/results
"""
import argparse
import glob
import json
import os
import time
from collections import defaultdict

import torch

from experiments.exp_24_landmark_sparse.landmark import (attend_tail, build_summaries, fidelity, select, step_bytes,
                                                         value_means)
from experiments.exp_24_landmark_sparse.quant import quantizer, rotated

SINK, WINDOW = 64, 256
BUDGETS = (512, 1024, 2048, 4096)
SUMMARIES = [("mean", 0, "fp16"), ("bound", 0, "fp16"), ("bound", 0, "fp8"),
             ("lowrank", 2, "fp16"), ("lowrank", 4, "fp16"), ("lowrank", 8, "fp16")]


def extra_configs():
    """Second pass: fp8 summaries, fp8 tail, larger rescore factors, a two-level hierarchy sized for 32K."""
    cs = []
    for C in (32, 64):
        for B in BUDGETS:
            for rescore in (4, 8, 16):
                for tail in (False, True):
                    cs.append(dict(variant="mean", rank=0, store="fp8", C=C, budget=B, rescore=rescore, tail=tail))
    for B in BUDGETS:
        for tail in (False, True):
            cs.append(dict(variant="lowrank", rank=2, store="fp8", C=64, budget=B, rescore=4, tail=tail))
    for B, keeps in ((1024, (32, 64)), (2048, (64, 128))):             # groups of 4 chunks = 128 tokens
        for gk in keeps:
            for tail in (False, True):
                cs.append(dict(variant="mean", rank=0, store="fp8", C=32, budget=B, rescore=4, tail=tail, group=4,
                               group_keep=gk))
    return cs


def configs(quick=False):
    cs = []
    for C in (32, 64, 128):
        for variant, rank, store in SUMMARIES:
            for B in BUDGETS:
                for rescore in (1, 4):
                    cs.append(dict(variant=variant, rank=rank, store=store, C=C, budget=B, rescore=rescore))
        for B in BUDGETS:
            cs.append(dict(variant="oracle_chunk", rank=0, store="-", C=C, budget=B, rescore=1))
    for B in BUDGETS:
        cs.append(dict(variant="oracle_token", rank=0, store="-", C=1, budget=B, rescore=1))
        cs.append(dict(variant="bound", rank=0, store="fp16", C=64, budget=B, rescore=1, agg="max"))
        cs.append(dict(variant="mean", rank=0, store="fp16", C=64, budget=B, rescore=1, agg="max"))
    for C in (32, 64, 128):                                   # landmark tail correction for unselected chunks
        for variant, rank in (("mean", 0), ("bound", 0), ("lowrank", 2), ("lowrank", 4)):
            for B in BUDGETS:
                cs.append(dict(variant=variant, rank=rank, store="fp16", C=C, budget=B, rescore=4, tail=True))
    for p in (0.9, 0.95, 0.99):
        for variant in ("mean", "bound"):
            cs.append(dict(variant=variant, rank=0, store="fp16", C=64, budget=4096, rescore=1, top_p=p))
    for B, gk in ((1024, 8), (1024, 16), (2048, 16), (2048, 32), (4096, 32), (4096, 64)):
        for rescore in (1, 4):
            cs.append(dict(variant="bound", rank=0, store="fp16", C=64, budget=B, rescore=rescore, group=16,
                           group_keep=gk * rescore))
    if quick:
        cs = [c for c in cs if c["C"] in (1, 64) and c["budget"] in (1024,)]
    return cs


def name(c):
    s = f"{c['variant']}" + (f"-r{c['rank']}" if c["rank"] else "") + (f"-{c['store']}" if c["store"] not in ("fp16", "-") else "")
    s += f" C={c['C']} B={c['budget']}"
    if c["rescore"] > 1:
        s += f" rescore x{c['rescore']}"
    if c.get("agg"):
        s += f" agg={c['agg']}"
    if c.get("top_p"):
        s += f" top_p={c['top_p']}"
    if c.get("tail"):
        s += " +tail"
    if c.get("group"):
        s += f" groups {c['group']}x keep {c['group_keep']}"
    return s


def run_capture(path, cs, stats, layers=None):
    cap = torch.load(path)
    d = cap["q"][0].shape[-1]
    quant = quantizer(d)
    scale = cap["scale"]
    meta = {k: cap[k] for k in ("tokens", "depth", "needle", "answer", "generated", "correct", "prefill_s",
                                 "quant_err")}
    meta["file"] = os.path.basename(path)
    for li in (layers or range(len(cap["kc"]))):
        yk = rotated(quant, cap["kc"][li], cap["kn"][li])
        yv = rotated(quant, cap["vc"][li], cap["vn"][li])
        hk, ntot, _ = yk.shape
        g = cap["q"][li].shape[0] // hk
        summ = {}
        for c in cs:
            if c["variant"].startswith("oracle"):
                continue
            key = (c["C"], c["rank"], c["store"])
            if key not in summ:
                summ[key] = build_summaries(yk, c["C"], rank=c["rank"], store=c["store"])
            if c.get("group") and (c["C"] * c["group"], 0, c["store"]) not in summ:
                summ[(c["C"] * c["group"], 0, c["store"])] = build_summaries(yk, c["C"] * c["group"], store=c["store"])
            if c.get("tail") and ("v", c["C"], c["store"]) not in summ:
                summ[("v", c["C"], c["store"])] = value_means(yv, c["C"], store=c["store"])
        for t, pos in enumerate(cap["positions"]):
            n = pos + 1
            q = (cap["q"][li][:, t].float() @ quant.rot).view(hk, g, d)
            logits = scale * torch.einsum("hgd,hnd->hgn", q, yk[:, :n])
            dp = torch.softmax(logits, -1)
            dout = torch.einsum("hgn,hnd->hgd", dp, yv[:, :n])
            needle = tuple(cap["needle"])
            for i, c in enumerate(cs):
                s = summ.get((c["C"], c["rank"], c["store"]))
                grp = summ.get((c["C"] * c.get("group", 0), 0, c["store"])) if c.get("group") else None
                keep = select(q, yk, n, s, variant=c["variant"], budget=c["budget"], sink=SINK, window=WINDOW,
                              scale=scale, agg=c.get("agg", "lse"), top_p=c.get("top_p"), rescore=c["rescore"],
                              groups=grp, group_keep=c.get("group_keep"), C=c["C"], logits=logits)
                if c.get("tail"):
                    out = attend_tail(q, yk, yv, keep, s, summ[("v", c["C"], c["store"])], scale=scale,
                                      logits=logits)
                else:
                    p = torch.softmax(logits.masked_fill(~keep[:, None], -float("inf")), -1)
                    out = torch.einsum("hgn,hnd->hgd", p, yv[:, :n])
                m = fidelity(dout, dp, out, keep, needle=needle)
                st = stats[i]
                for k in ("cos", "rel_l2", "mass", "recall", "tokens"):
                    st[k].append(m[k])
                st["needle_mass"].append(m["needle_mass"])
                st["n"].append(torch.full_like(m["cos"], n))
    return meta


def summarize(cs, stats, d_proj=128):
    rows = []
    for c, st in zip(cs, stats):
        cat = {k: torch.cat(v) for k, v in st.items()}
        nm = cat["needle_mass"]
        r = {"config": name(c), **c,
             "cos_mean": cat["cos"].mean().item(),
             "cos_p01": cat["cos"].quantile(0.01).item(),
             "rel_l2_median": cat["rel_l2"].median().item(),
             "rel_l2_p90": cat["rel_l2"].quantile(0.9).item(),
             "mass_mean": cat["mass"].mean().item(),
             "mass_p10": cat["mass"].quantile(0.1).item(),
             "recall_top32": cat["recall"].mean().item(),
             "tokens_mean": cat["tokens"].mean().item(),
             "needle_heads": int(nm.numel()),
             "needle_mass_kept": nm.mean().item() if nm.numel() else None,
             "needle_heads_ge50": (nm >= 0.5).float().mean().item() if nm.numel() else None}
        if not c["variant"].startswith("oracle"):
            r["bytes_1m_d128"] = step_bytes(2 ** 20, d_proj, c["C"], c["variant"], c["rank"], c["store"], c["budget"],
                                            SINK, WINDOW, c["rescore"], c.get("group"), c.get("group_keep"),
                                            c.get("tail", False))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", required=True, help="directory of capture.py .pt files")
    ap.add_argument("--out", default="experiments/exp_24_landmark_sparse/results")
    ap.add_argument("--tag", default="fidelity")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--extra", action="store_true", help="the second-pass config set (extra_configs)")
    ap.add_argument("--layers", type=int, nargs="*")
    a = ap.parse_args()
    cs = extra_configs() if a.extra else configs(a.quick)
    stats = [defaultdict(list) for _ in cs]
    metas = []
    t0 = time.time()
    for f in sorted(glob.glob(os.path.join(a.caps, "*.pt"))):
        metas.append(run_capture(f, cs, stats, a.layers))
        print(f"{f}: done ({time.time() - t0:.0f}s)", flush=True)
    rows = summarize(cs, stats)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{a.tag}.json")
    with open(out, "w") as fh:
        json.dump({"sink": SINK, "window": WINDOW, "captures": metas, "rows": rows,
                   "note": "budget B = selected tokens beyond sink + window; reference = dense attention over the "
                           "same 4-bit cache; Llama-3.2-1B-Instruct (GQA 4, head_dim 64), CPU"}, fh, indent=1)
    print(f"wrote {out} ({len(rows)} configs, {time.time() - t0:.0f}s)")
    for r in rows:
        if r["budget"] == 1024 and (a.extra or r["C"] in (1, 64)):
            print(f"{r['config']:55s} cos {r['cos_mean']:.4f} relL2 {r['rel_l2_median']:.3f}/{r['rel_l2_p90']:.3f} "
                  f"mass {r['mass_mean']:.3f} rec {r['recall_top32']:.3f} needle {r['needle_mass_kept']}")


if __name__ == "__main__":
    main()
