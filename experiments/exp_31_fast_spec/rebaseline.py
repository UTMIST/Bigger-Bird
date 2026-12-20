"""Exp 31 re-baseline table from bench_honest JSONs: per length, arm and prompt group, the per-prompt mean ms/token
AND the pooled (token-weighted) ms/token and tokens/verify, plus drafter vs self-draft per prompt.

Groups: "train-tpl" = exp 33 eval_plan_v2 prompts (held-out documents, the drafter's training question templates),
"ood" = the same documents with bench_honest.OOD_TASKS questions (labels ood_*), "niah" = the two NIAH documents.
The review found per-prompt means and pooled numbers differ by up to 12% (long repetitive generations dominate the
pooled number), so both are reported. Ratios between arms are ratios of means (mean(self) / mean(drafter)), not means
of per-prompt ratios. "default" = the default arm since 2026-12-20 (drafter + gated suffix lookup), "drafter" = the
drafter-only tree + lookup 3 arm (the default before).

python -m experiments.exp_31_fast_spec.rebaseline A.json [B.json ...] [--cluster fir] [--out table.json]

STOCK and BEST_PLAIN (the fastest plain decoder) were measured on Fir; on Fir each arm also gets "x best plain".
Timings are not compared across clusters, so for any other --cluster those columns are left out and each arm is
instead divided by the same run's own plain step ("x plain": the spec decoder with drafting off, gamma 0).
"""
import argparse
import json
from pathlib import Path

STOCK = {131072: 11.7, 524288: 23.8, 1048576: 40.6}             # Fir only
BEST_PLAIN = {131072: 7.05, 524288: 12.03, 1048576: 18.84}       # Fir only
SELF = "fixed"
DRAFTERS = {"default": "ext_k4_D8_T15_lsfx6_5_2_3", "drafter": "ext_k4_D8_T12_l3"}


def group(label):
    if label.startswith("ood_"):
        return "ood"
    if label.startswith("niahdoc"):
        return "niah"
    return "train-tpl"


def agg(rows, arm):
    xs = [r["arms"][arm] for r in rows if arm in r["arms"] and "error" not in r["arms"][arm]]
    if not xs:
        return None
    toks = sum(x["tokens"] for x in xs)
    ms = sum(x["ms_per_token"] * x["tokens"] for x in xs)
    rounds = sum(x.get("rounds") or x["tokens"] for x in xs)      # plain arms (host-check A/B): a step per token
    return {"n": len(xs), "mean_ms": round(sum(x["ms_per_token"] for x in xs) / len(xs), 2),
            "pooled_ms": round(ms / toks, 2), "pooled_tpv": round(toks / rounds, 2), "tokens": toks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--cluster", default="fir", help="where the JSONs were measured; the constants are Fir's")
    a = ap.parse_args()
    fir = a.cluster == "fir"
    rows = [r for f in a.files for r in json.loads(Path(f).read_text())["rows"]]
    out = {"cluster": a.cluster}
    for L in sorted({r["length"] for r in rows}):
        rl = [r for r in rows if r["length"] == L]
        arms = sorted({k for r in rl for k in r["arms"]})
        print(f"\n== {L}  " + (f"(stock {STOCK.get(L)}, best plain {BEST_PLAIN.get(L)} ms/token)" if fir else
                                 f"({a.cluster}: Fir constants not used; x plain = this run's own plain step)"))
        for g in ("train-tpl", "ood", "niah", "all"):
            rg = rl if g == "all" else [r for r in rl if group(r["label"]) == g]
            if not rg:
                continue
            plain = [r["plain_ms_per_token"] for r in rg if r.get("plain_ms_per_token")]
            row = {"plain_mean_ms": round(sum(plain) / len(plain), 2) if plain else None, "arms": {}}
            for arm in arms:
                row["arms"][arm] = agg(rg, arm)
            for kind, dname in DRAFTERS.items():
                for n in ("256", "1024"):
                    s, d = f"{SELF}_{n}", f"{dname}_{n}"
                    pairs = [(r["arms"][s]["ms_per_token"], r["arms"][d]["ms_per_token"], r["label"]) for r in rg
                             if s in r["arms"] and d in r["arms"] and "error" not in r["arms"][d]]
                    if pairs:
                        row[f"{kind}_vs_self_{n}"] = {
                            "mean_ratio": round(sum(x for x, _, _ in pairs) / sum(y for _, y, _ in pairs), 3),
                            "pooled_ratio": round(row["arms"][s]["pooled_ms"] / row["arms"][d]["pooled_ms"], 3),
                            "loses_on": [lb for x, y, lb in pairs if y > x]}
            out.setdefault(str(L), {})[g] = row
            print(f"  [{g}] prompts={len(rg)} plain {row['plain_mean_ms']} ms")
            for arm, v in row["arms"].items():
                if v:
                    st = STOCK.get(L) if fir else None
                    bp = BEST_PLAIN.get(L) if fir else None
                    pl = row["plain_mean_ms"]
                    print(f"    {arm:24s} mean {v['mean_ms']:6.2f}  pooled {v['pooled_ms']:6.2f} ms/tok  "
                          f"tpv {v['pooled_tpv']:5.2f}  n={v['n']}" +
                          (f"  ({st / v['mean_ms']:.2f}x stock mean)" if st else "") +
                          (f"  ({bp / v['mean_ms']:.2f}x best plain mean)" if bp else "") +
                          (f"  ({pl / v['mean_ms']:.2f}x plain mean)" if pl and not fir else ""))
            for kind in DRAFTERS:
                for n in ("256", "1024"):
                    if f"{kind}_vs_self_{n}" in row:
                        print(f"    {kind} vs self-draft @{n}: {row[f'{kind}_vs_self_{n}']}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
