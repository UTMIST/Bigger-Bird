"""Stage D / E report (BUDGET_RD.md D.*, E.*): BABILong arms against dense on the same prompts.

  python -m experiments.prefill.stage_d_report <results dir> <tag prefix> [baseline arm | own]

`own` (stage E): each looped arm is tested against its own unlooped arm (dense_loop2 vs dense, v3_evict_loop2 vs
v3_evict).

Per task and overall, for every arm: exact answers (first answer-vocabulary word = gold), agreement with dense's
first token, mean first-token KL(dense || arm), and the exact sign test against the baseline arm (default v3_evict;
prompts where exactly one of the two is right). Only prompts where dense and every arm ran are counted.
"""
import json
import sys
from math import comb
from pathlib import Path
from statistics import mean

NAMES = {"dense": "dense", "v3_evict": "fixed", "v3sqrt_evict": "sqrt(n)", "v3tile_evict": "fixed + tile routes",
         "v3v1k_evict": "fixed, 1K shared routes", "v3s256_evict": "fixed, sink 256",
         "v3sqrttile_evict": "sqrt(n) + tile routes", "dense_loop2": "dense + loop K=2",
         "dense_loop3": "dense + loop K=3", "v3_evict_loop2": "fixed + loop K=2", "v3_evict_loop3": "fixed + loop K=3"}


def base_of(a, base):
    import re
    return re.sub(r"_loop\d+$", "", a) if base == "own" else base


def sign_p(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def rows_of(d, prefix):
    rows, arms = [], None
    for f in sorted(Path(d).glob(f"{prefix}*.json")):
        rep = json.loads(f.read_text())
        arms = arms or list(rep["arms"])
        for r in rep["rows"]:
            if all("exact" in r["results"].get(a, {}) for a in rep["arms"]):
                rows.append({**r, "task": rep["task"].replace("babilong_", "")})
    return rows, arms or []


def table(rows, arms, base):
    head = "its unlooped arm" if base == "own" else NAMES.get(base, base)
    lines = ["| arm | exact | agrees with dense (1st token) | mean KL vs dense | vs " + head + " (+/-, p) |",
             "|---|---|---|---|---|"]
    for a in arms:
        ex = sum(bool(r["results"][a]["exact"]) for r in rows)
        if a == "dense":
            lines.append(f"| dense | {ex}/{len(rows)} | - | - | - |")
            continue
        agree = sum(bool(r["results"][a].get("top1_agree")) for r in rows)
        kl = mean(r["results"][a].get("kl_first", float("nan")) for r in rows)
        ref = base_of(a, base)
        b = sum(bool(r["results"][a]["exact"]) and not r["results"][ref]["exact"] for r in rows)
        c = sum(bool(r["results"][ref]["exact"]) and not r["results"][a]["exact"] for r in rows)
        vs = "-" if a == ref else f"+{b} / -{c}, p={sign_p(b, c):.2f}"
        lines.append(f"| {NAMES.get(a, a)} | {ex}/{len(rows)} | {agree}/{len(rows)} | {kl:.3f} | {vs} |")
    return "\n".join(lines)


def main():
    d, prefix = sys.argv[1], sys.argv[2]
    base = sys.argv[3] if len(sys.argv) > 3 else "v3_evict"
    rows, arms = rows_of(d, prefix)
    for t in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == t]
        print(f"\n## {t} ({len(rs)} prompts, ~{mean(r['tokens'] for r in rs) / 1000:.0f}K tokens)\n")
        print(table(rs, arms, base))
    print(f"\n## all tasks ({len(rows)} prompts)\n")
    print(table(rows, arms, base))
    pre = {a: mean(r["results"][a]["prefill_s"] for r in rows) for a in arms}
    print("\nmean prefill s: " + ", ".join(f"{NAMES.get(a, a)} {pre[a]:.1f}" for a in arms))
    dec = {a: mean(r["results"][a]["decode_ms_per_token"] for r in rows) for a in arms}
    print("mean decode ms/token: " + ", ".join(f"{NAMES.get(a, a)} {dec[a]:.2f}" for a in arms))


if __name__ == "__main__":
    main()
