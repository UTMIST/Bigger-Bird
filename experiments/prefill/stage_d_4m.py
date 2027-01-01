"""Stage D.2 / E.2 report (BUDGET_RD.md): a new arm at 4M (default per-tile routes; e.g. v3_evict_loop2), paired with
the stage C results on the same seeded prompts.

  python -m experiments.prefill.stage_d_4m <results dir> [arm]

Rows merge per (task, idx, tokens) with experiments.prefill.stage_c_report.load (first result per arm wins; stage C files first).
Variable tracking: d2_vt_4m_* (fixed + tile routes) and h2_vt_4m_* (fixed, sqrt(n), ...). Multikey: d2_mk_4m_* (tile
routes) and the stage C 4M files (dense teacher-forced answer, fixed, sqrt(n)). Exact answers per arm and the paired
sign test of tile routes against fixed.
"""
import sys
from pathlib import Path
from statistics import mean

from experiments.prefill.budget_factorial import sign_p
from experiments.prefill.stage_c_report import bucket, load, value_correct

ARMS = [("dense", "dense"), ("v3_evict", "fixed"), ("v3tile_evict", "fixed + tile routes"),
        ("v3sqrt_evict", "sqrt(n)"), ("v3sqrttile_evict", "sqrt(n) + tile routes"), ("v3_evict_loop2", "fixed + loop K=2")]
FILES = {"vt": ["h2_vt_4m_0", "h2_vt_4m_4"] + [f"d2_vt_4m_{i}" for i in (0, 4, 8, 12)],
         "niah_multikey_1": ["c3_4m_a", "c3_4m_b", "c4_4m_s2", "c4_4m_s5"] + [f"f3_mk_dense_{i}" for i in range(2, 8)]
         + [f"g1_4m_{i}" for i in range(8, 16)] + [f"h1_mk_4m_{i}" for i in (0, 4, 8, 12)]
         + [f"d2_mk_4m_{i}" for i in (0, 4, 8, 12)] + [f"e2_mk_4m_{i}" for i in (0, 4, 8, 12)]}


def ok(res, arm):
    if arm == "dense":
        return value_correct(res["forced"]) if "forced" in res else None
    return bool(res["exact"]) if "exact" in res else None


def main():
    d = Path(sys.argv[1])
    new = sys.argv[2] if len(sys.argv) > 2 else "v3tile_evict"
    shown = [(a, n) for a, n in ARMS if a in ("dense", "v3_evict", "v3sqrt_evict", new)]
    for task, tags in FILES.items():
        rows = [r for r in load([d / f"{t}.json" for t in tags if (d / f"{t}.json").exists()])
                if bucket(r["tokens"]) == "4M" and new in r["results"]]
        if not rows:
            continue
        rows.sort(key=lambda r: r["idx"])
        name = dict(ARMS).get(new, new)
        print(f"\n## {task} at 4M ({len(rows)} prompts with {name})\n")
        print("| idx | gold | " + " | ".join(n for _, n in shown) + " |")
        print("|---|---|" + "---|" * len(shown))
        for r in rows:
            cells = []
            for a, _ in shown:
                v = ok(r["results"].get(a, {}), a) if a in r["results"] else None
                cells.append("-" if v is None else ("yes" if v else "no"))
            print(f"| {r['idx']} | {r['answers'][0]} | " + " | ".join(cells) + " |")
        for a, n in shown:
            vs = [ok(r["results"][a], a) for r in rows if a in r["results"] and ok(r["results"][a], a) is not None]
            if vs:
                res = [r["results"][a] for r in rows if "prefill_s" in r["results"].get(a, {})]
                extra = ""
                if res:
                    extra = f", prefill {mean(x['prefill_s'] for x in res):.0f} s"
                    dec = [x["decode_ms_per_token"] for x in res if x.get("decode_ms_per_token") == x.get("decode_ms_per_token")]
                    if dec:
                        extra += f", decode {mean(dec):.2f} ms/token, peak {mean(x['peak_gb'] for x in res):.0f} GB"
                print(f"{n}: {sum(vs)}/{len(vs)}{extra}")
        for b in ("v3_evict", "dense"):
            pr = [(ok(r["results"][new], new), ok(r["results"][b], b)) for r in rows if b in r["results"]]
            pr = [(x, y) for x, y in pr if x is not None and y is not None]
            if pr:
                w = sum(x and not y for x, y in pr)
                l = sum(y and not x for x, y in pr)
                print(f"{new} vs {b} on {len(pr)} prompts: +{w} / -{l}, p={sign_p(w, l):.2f}")


if __name__ == "__main__":
    main()
