"""Stage D.2 report (BUDGET_RD.md): per-tile routes at 4M, paired with the stage C results on the same seeded prompts.

  python -m modal_rd.stage_d_4m <results dir>

Rows merge per (task, idx, tokens) with modal_rd.stage_c_report.load (first result per arm wins; stage C files first).
Variable tracking: d2_vt_4m_* (fixed + tile routes) and h2_vt_4m_* (fixed, sqrt(n), ...). Multikey: d2_mk_4m_* (tile
routes) and the stage C 4M files (dense teacher-forced answer, fixed, sqrt(n)). Exact answers per arm and the paired
sign test of tile routes against fixed.
"""
import sys
from pathlib import Path
from statistics import mean

from modal_rd.budget_factorial import sign_p
from modal_rd.stage_c_report import bucket, load, value_correct

ARMS = [("dense", "dense"), ("v3_evict", "fixed"), ("v3tile_evict", "fixed + tile routes"),
        ("v3sqrt_evict", "sqrt(n)"), ("v3sqrttile_evict", "sqrt(n) + tile routes")]
FILES = {"vt": ["h2_vt_4m_0", "h2_vt_4m_4"] + [f"d2_vt_4m_{i}" for i in (0, 4, 8, 12)],
         "niah_multikey_1": ["c3_4m_a", "c3_4m_b", "c4_4m_s2", "c4_4m_s5"] + [f"g1_4m_{i}" for i in range(8, 16)]
         + [f"h1_mk_4m_{i}" for i in (0, 4, 8, 12)] + [f"d2_mk_4m_{i}" for i in (0, 4, 8, 12)]}


def ok(res, arm):
    if arm == "dense":
        return value_correct(res["forced"]) if "forced" in res else None
    return bool(res["exact"]) if "exact" in res else None


def main():
    d = Path(sys.argv[1])
    for task, tags in FILES.items():
        rows = [r for r in load([d / f"{t}.json" for t in tags if (d / f"{t}.json").exists()])
                if bucket(r["tokens"]) == "4M" and "v3tile_evict" in r["results"]]
        rows.sort(key=lambda r: r["idx"])
        print(f"\n## {task} at 4M ({len(rows)} prompts with tile routes)\n")
        print("| idx | gold | " + " | ".join(n for _, n in ARMS) + " |")
        print("|---|---|" + "---|" * len(ARMS))
        for r in rows:
            cells = []
            for a, _ in ARMS:
                v = ok(r["results"].get(a, {}), a) if a in r["results"] else None
                cells.append("-" if v is None else ("yes" if v else "no"))
            print(f"| {r['idx']} | {r['answers'][0]} | " + " | ".join(cells) + " |")
        for a, n in ARMS:
            vs = [ok(r["results"][a], a) for r in rows if a in r["results"] and ok(r["results"][a], a) is not None]
            if vs:
                pre = [r["results"][a]["prefill_s"] for r in rows if "prefill_s" in r["results"].get(a, {})]
                print(f"{n}: {sum(vs)}/{len(vs)}" + (f", prefill {mean(pre):.0f} s" if pre else ""))
        for a, b in (("v3tile_evict", "v3_evict"), ("v3sqrttile_evict", "v3sqrt_evict"), ("v3sqrttile_evict", "v3tile_evict")):
            pr = [r for r in rows if "exact" in r["results"].get(a, {}) and "exact" in r["results"].get(b, {})]
            if pr:
                w = sum(r["results"][a]["exact"] and not r["results"][b]["exact"] for r in pr)
                l = sum(r["results"][b]["exact"] and not r["results"][a]["exact"] for r in pr)
                print(f"{a} vs {b} on {len(pr)} prompts: +{w} / -{l}, p={sign_p(w, l):.2f}")


if __name__ == "__main__":
    main()
