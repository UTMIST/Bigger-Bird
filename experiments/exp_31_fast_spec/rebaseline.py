"""Exp 31 re-baseline table from bench_honest JSONs: per length, arm and prompt group, the per-prompt mean ms/token
AND the pooled (token-weighted) ms/token and tokens/verify, plus drafter vs self-draft per prompt.

Groups: "train-tpl" = exp 33 eval_plan_v2 prompts (held-out documents, the drafter's training question templates),
"ood" = the same documents with bench_honest.OOD_TASKS questions (labels ood_*), "niah" = the two NIAH documents.
The review found per-prompt means and pooled numbers differ by up to 12% (long repetitive generations dominate the
pooled number), so both are reported.

python -m experiments.exp_31_fast_spec.rebaseline A.json [B.json ...] [--out table.json]
"""
import argparse
import json
from pathlib import Path

STOCK = {131072: 11.7, 524288: 23.8, 1048576: 40.6}
BEST_PLAIN = {131072: 7.05, 524288: 12.03, 1048576: 18.84}
SELF, DRAFTER = "fixed", "ext_k4_D8_T12_l3"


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
    a = ap.parse_args()
    rows = [r for f in a.files for r in json.loads(Path(f).read_text())["rows"]]
    out = {}
    for L in sorted({r["length"] for r in rows}):
        rl = [r for r in rows if r["length"] == L]
        arms = sorted({k for r in rl for k in r["arms"]})
        print(f"\n== {L}  (stock {STOCK.get(L)}, best plain {BEST_PLAIN.get(L)} ms/token)")
        for g in ("train-tpl", "ood", "niah", "all"):
            rg = rl if g == "all" else [r for r in rl if group(r["label"]) == g]
            if not rg:
                continue
            plain = [r["plain_ms_per_token"] for r in rg if r.get("plain_ms_per_token")]
            row = {"plain_mean_ms": round(sum(plain) / len(plain), 2) if plain else None, "arms": {}}
            for arm in arms:
                row["arms"][arm] = agg(rg, arm)
            for n in ("256", "1024"):
                s, d = f"{SELF}_{n}", f"{DRAFTER}_{n}"
                pairs = [(r["arms"][s]["ms_per_token"], r["arms"][d]["ms_per_token"], r["label"]) for r in rg
                         if s in r["arms"] and d in r["arms"]]
                if pairs:
                    row[f"drafter_vs_self_{n}"] = {
                        "mean_ratio": round(sum(x / y for x, y, _ in pairs) / len(pairs), 3),
                        "pooled_ratio": round(row["arms"][s]["pooled_ms"] / row["arms"][d]["pooled_ms"], 3),
                        "drafter_loses_on": [lb for x, y, lb in pairs if y > x]}
            out.setdefault(str(L), {})[g] = row
            print(f"  [{g}] prompts={len(rg)} plain {row['plain_mean_ms']} ms")
            for arm, v in row["arms"].items():
                if v:
                    st = STOCK.get(L)
                    print(f"    {arm:24s} mean {v['mean_ms']:6.2f}  pooled {v['pooled_ms']:6.2f} ms/tok  "
                          f"tpv {v['pooled_tpv']:5.2f}  n={v['n']}" +
                          (f"  ({st / v['mean_ms']:.2f}x stock mean)" if st else ""))
            for n in ("256", "1024"):
                if f"drafter_vs_self_{n}" in row:
                    print(f"    drafter vs self-draft @{n}: {row[f'drafter_vs_self_{n}']}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
