"""Stage F report (BUDGET_RD.md): stretched RoPE positions at 1M (multikey), dense vs fixed.

  python -m experiments.prefill.stage_f_report <results dir> [tag prefixes, comma-separated, default rope1_]

F.1 (rope1_): stretched positions. F.2 (rope2_): dense with the far filler weighted D x (attention dilution);
`rope1_,rope2_` merges both on the same prompts (by idx).

Per arm: correct answers (sparse: greedy reply; dense: teacher-forced value_correct), which needle the value position
prefers (argmax over the needles' first value tokens, document order: depth 0, 1/3, 1/2 = queried, 2/3), the median
gold-value log p, and from the per-layer probe of the row that predicts the value: attention mass on the queried
needle and on the first needle (mean over heads; mean over layers 16-31 and the max layer), and the effective number
of keys attended (exp entropy, mean over heads and layers 16-31).
"""
import json
import sys
from pathlib import Path
from statistics import mean, median

NAMES = {"dense": "dense, positions x1", "dense_s2": "dense, positions x2", "dense_s4": "dense, positions x4",
         "v3_evict": "fixed, positions x1", "v3_evict_s2": "fixed, positions x2", "v3_evict_s4": "fixed, positions x4",
         "dense_dil2": "dense, far filler x2", "dense_dil4": "dense, far filler x4", "dense_dil8": "dense, far filler x8",
         "dense_dil4_q": "dense, far filler x4 (question rows only)",
         "dense_dil4_ctx": "dense, far filler x4 (context rows only)",
         "dense_dil8_q": "dense, far filler x8 (question rows only)",
         "dense_dil8_ctx": "dense, far filler x8 (context rows only)",
         "dense_s4_dil4": "dense, positions x4 + far filler x4", "dense_s4_dil8": "dense, positions x4 + far filler x8"}


def rows_of(d, prefixes):
    rows, arms = {}, []
    for prefix in prefixes.split(","):
        for f in sorted(Path(d).glob(f"{prefix}*.json")):
            rep = json.loads(f.read_text())
            arms += [a for a in rep["arms"] if a not in arms]
            for r in rep["rows"]:
                if r.get("needles"):
                    if r["idx"] in rows:
                        rows[r["idx"]]["results"].update(r["results"])
                    else:
                        rows[r["idx"]] = r
    return [rows[i] for i in sorted(rows)], arms


def forced(r, a):
    x = r["results"].get(a, {})
    return x.get("forced") or {}


def main():
    d = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else "rope1_"
    rows, arms = rows_of(d, prefix)
    print(f"{len(rows)} prompts, ~{mean(r['tokens'] for r in rows) / 1e6:.2f}M tokens\n")
    print("| arm | correct | value prefers needle at depth 0 / 1/3 / 1/2 (gold) / 2/3 | gold log p (median) | "
          "mass on gold needle (L16-31 mean / max layer) | mass on first needle (L16-31 mean / max) | effective keys "
          "(L16-31) | prefill |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for a in arms:
        rs = [r for r in rows if a in r["results"] and "exact" in r["results"][a]]
        if not rs:
            continue
        dense = a.startswith("dense")
        ok = sum(bool(forced(r, a).get("value_correct")) if dense else bool(r["results"][a]["exact"]) for r in rs)
        pref = [0, 0, 0, 0]
        glp, gold_m, first_m, gold_x, first_x, eff = [], [], [], [], [], []
        for r in rs:
            f = forced(r, a)
            nl = f.get("needle_logp")
            if nl:
                pref[max(range(len(nl)), key=lambda i: nl[i])] += 1
            if "gold_value_logp" in f:
                glp.append(f["gold_value_logp"])
            pr = f.get("probe")
            if pr:
                nn = len(r["needles"])
                qi = next(i for i, nd in enumerate(r["needles"]) if nd["query"])
                late = pr[16:]
                gold_m.append(mean(x[qi] for x in late))
                first_m.append(mean(x[0] for x in late))
                gold_x.append(max(x[qi] for x in pr))
                first_x.append(max(x[0] for x in pr))
                eff.append(mean(x[2 * nn] for x in late))
        pf = " / ".join(map(str, pref)) if sum(pref) else "-"
        g = f"{median(glp):.2f}" if glp else "-"
        pm = (lambda xs, ys: f"{mean(xs):.4f} / {mean(ys):.3f}" if xs else "-")
        e = f"{mean(eff):,.0f}" if eff else "-"
        pre = mean(r["results"][a]["prefill_s"] for r in rs)
        print(f"| {NAMES.get(a, a)} | {ok}/{len(rs)} | {pf} | {g} | {pm(gold_m, gold_x)} | {pm(first_m, first_x)} | {e} | "
              f"{pre:.0f} s |")
    print("\nper prompt (correct?, preferred needle index):")
    for r in rows:
        cells = []
        for a in arms:
            if a not in r["results"] or "exact" not in r["results"][a]:
                continue
            f = forced(r, a)
            ok = f.get("value_correct") if a.startswith("dense") else r["results"][a]["exact"]
            nl = f.get("needle_logp")
            cells.append(f"{a}={'Y' if ok else 'n'}{max(range(len(nl)), key=lambda i: nl[i]) if nl else ''}")
        print(f"  idx {r['idx']:>2}: " + "  ".join(cells))


if __name__ == "__main__":
    main()
