"""Final-model study (BUDGET_RD.md C.6): window x routed-key budget factorial on four tasks at 1M / 2M / 4M.

  python -m experiments.prefill.budget_factorial <results dir>

Arms: fixed (v3_evict: 16K window, 512 routed), routes-sqrt (v3route_evict: 16K window, 512 * sqrt(n / 128K) routed),
window-sqrt (v3win_evict: window 16K * sqrt(n / 128K), 512 routed), sqrt(n) (v3sqrt_evict: both). Only prompts where all
four arms ran are counted (paired). Score: exact (every gold value in the answer) and partial (fraction of gold
values); for multi-value the model lists one value per answer, so partial is the informative score there.
"""
import sys
from math import comb
from pathlib import Path
from statistics import mean

from experiments.prefill.stage_c_report import bucket, load

ARMS = [("v3_evict", "fixed"), ("v3route_evict", "routes-sqrt"), ("v3win_evict", "window-sqrt"),
        ("v3sqrt_evict", "sqrt(n)")]
TASKS = {"niah_multikey_1": ["c1_1m_2m", "c3_4m_a", "c3_4m_b", "c4_4m_s2", "c4_4m_s5", "g1_4m_8", "g1_4m_9",
                             "g1_4m_10", "g1_4m_11", "g1_4m_12", "g1_4m_13", "g1_4m_14", "g1_4m_15", "g2_1m",
                             "g3_2m_a", "g3_2m_b", "h1_mk_1m", "h1_mk_2m", "h1_mk_4m_0", "h1_mk_4m_4", "h1_mk_4m_8",
                             "h1_mk_4m_12"],
         "niah_multivalue": ["h2_multivalue_1m2m", "h2_multivalue_4m_0", "h2_multivalue_4m_4"],
         "niah_multiquery": ["h2_multiquery_1m2m", "h2_multiquery_4m_0", "h2_multiquery_4m_4"],
         "vt": ["h2_vt_1m2m", "h2_vt_4m_0", "h2_vt_4m_4"]}


def sign_p(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main():
    d = Path(sys.argv[1])
    totals = {a: [0, 0, 0.0] for a, _ in ARMS}
    for task, tags in TASKS.items():
        rows = load([d / f"{t}.json" for t in tags if (d / f"{t}.json").exists()])
        print(f"\n## {task}")
        print("| length | prompts | " + " | ".join(n for _, n in ARMS) + " |")
        for L in ("1M", "2M", "4M"):
            rs = [r for r in rows if bucket(r["tokens"]) == L and all("exact" in r["results"].get(a, {}) for a, _ in ARMS)]
            if not rs:
                continue
            cells = []
            for a, _ in ARMS:
                ex = sum(bool(r["results"][a]["exact"]) for r in rs)
                pa = mean(r["results"][a]["partial"] for r in rs)
                cells.append(f"{ex}/{len(rs)} ({pa:.2f})")
                totals[a][0] += ex; totals[a][1] += len(rs); totals[a][2] += sum(r["results"][a]["partial"] for r in rs)
            print(f"| {L} | {len(rs)} | " + " | ".join(cells) + " |")
        cost = {}
        for a, _ in ARMS:
            rs = [r for r in rows if bucket(r["tokens"]) == "4M" and "prefill_s" in r["results"].get(a, {})]
            if rs:
                cost[a] = (mean(r["results"][a]["prefill_s"] for r in rs), mean(r["results"][a]["decode_ms_per_token"] for r in rs),
                           mean(r["results"][a]["decode_cache_len"] for r in rs))
        print("4M cost (prefill s, decode ms/token, cache keys): " +
              "; ".join(f"{n} {cost[a][0]:.0f} s, {cost[a][1]:.1f} ms, {cost[a][2]:,.0f}" for a, n in ARMS if a in cost))
    print("\n## all tasks and lengths (exact, mean partial)")
    for a, n in ARMS:
        ex, m, pa = totals[a]
        print(f"{n}: {ex}/{m} exact, partial {pa / m:.3f}")


if __name__ == "__main__":
    main()
