"""Stage E.3 report (BUDGET_RD.md): the routing loop and the fact-route oracle against dense and fixed (BABILong).

  python -m experiments.prefill.stage_e3_report <results dir> [tag prefix, default e3_]

Per task and overall: exact answers, sign test against fixed, agreement with dense's first token, first-token
KL(dense || arm) (mean / median), the share of fact tokens in the routes (mean over layers; per head / any head),
replies that name a person (a multi-hop question answered with the carrier, i.e. stopped after the first hop),
prefill seconds (all passes) and passes run. "routing loop, 2 passes" is the second pass (the first when the first
reply was empty); "routing loop" is the last pass (at most 3, stopping when a reply repeats).
"""
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

from experiments.prefill.stage_d_report import sign_p

PEOPLE = {"mary", "john", "daniel", "sandra", "fred", "jeff", "bill", "julie", "emily", "winona", "gertrude"}
ARMS = [("dense", "dense"), ("v3_evict", "fixed"), ("v3_evict_oracle", "fixed + fact-route oracle"),
        ("loop2", "routing loop, 2 passes"), ("v3_evict_reroute", "routing loop (until stable, max 3)")]


def rows_of(d, prefix):
    rows = []
    for f in sorted(Path(d).glob(f"{prefix}*.json")):
        rep = json.loads(f.read_text())
        for r in rep["rows"]:
            res = r["results"]
            if not all("exact" in res.get(a, {}) for a in ("dense", "v3_evict", "v3_evict_oracle", "v3_evict_reroute")):
                continue
            ps = res["v3_evict_reroute"]["passes"]
            res["loop2"] = {**ps[min(1, len(ps) - 1)], "prefill_s": sum(p["prefill_s"] for p in ps[:2])}
            rows.append({**r, "task": rep["task"].replace("babilong_", "")})
    return rows


def person(gen):
    w = re.findall(r"[A-Za-z]+", gen)
    return bool(w) and w[0].lower() in PEOPLE


def routed(r):
    t = r.get("route_track")
    return (mean(x[0] for x in t), mean(x[1] for x in t)) if t else None


def table(rows):
    out = ["| arm | exact | vs fixed (+/-, p) | 1st token = dense | KL vs dense mean / median | fact tokens routed "
           "(per head / any head) | names a person | prefill | passes |", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for a, name in ARMS:
        rs = [r["results"][a] for r in rows]
        ex = sum(bool(x["exact"]) for x in rs)
        fx = [r["results"]["v3_evict"] for r in rows]
        if a in ("dense", "v3_evict"):
            vs = "-"
        else:
            b = sum(bool(x["exact"]) and not bool(f["exact"]) for x, f in zip(rs, fx))
            c = sum(bool(f["exact"]) and not bool(x["exact"]) for x, f in zip(rs, fx))
            vs = f"+{b} / -{c}, p = {sign_p(b, c):.2f}"
        if a == "dense":
            agree = kl = "-"
        else:
            agree = f"{sum(bool(x.get('top1_agree')) for x in rs)}/{len(rs)}"
            k = [x["kl_first"] for x in rs if "kl_first" in x]
            kl = f"{mean(k):.3f} / {median(k):.3f}"
        tr = [routed(x) for x in rs]
        tr = [t for t in tr if t]
        fr = f"{mean(t[0] for t in tr):.2f} / {mean(t[1] for t in tr):.2f}" if tr else "-"
        if a == "v3_evict_reroute":
            pr = [routed(x["passes"][-1]) for x in rs]
            pr = [t for t in pr if t]
            fr = f"{mean(t[0] for t in pr):.2f} / {mean(t[1] for t in pr):.2f} (last pass)" if pr else "-"
        ppl = sum(person(x["generated"]) for x in rs)
        npass = f"{mean(len(x['passes']) for x in rs):.2f}" if a == "v3_evict_reroute" else ("2" if a == "loop2" else "1")
        out.append(f"| {name} | {ex}/{len(rs)} | {vs} | {agree} | {kl} | {fr} | {ppl} | "
                   f"{mean(x['prefill_s'] for x in rs):.1f} s | {npass} |")
    return "\n".join(out)


def main():
    d = sys.argv[1]
    prefix = sys.argv[2] if len(sys.argv) > 2 else "e3_"
    rows = rows_of(d, prefix)
    for t in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == t]
        print(f"\n## {t} ({len(rs)} prompts, ~{mean(r['tokens'] for r in rs) / 1000:.0f}K tokens, "
              f"{mean(r.get('fact_tokens', 0) for r in rs):.0f} fact tokens)\n")
        print(table(rs))
    multi = [r for r in rows if r["task"] in ("qa2", "qa3")]
    if multi:
        print(f"\n## qa2 + qa3 ({len(multi)} prompts)\n")
        print(table(multi))
    # Per prompt: how the loop's replies evolve where fixed and dense differ, or the loop changed the reply.
    print("\n## replies by pass (prompts where any arm differs from fixed)\n")
    for r in rows:
        res = r["results"]
        reps = [p["generated"].strip()[:24] for p in res["v3_evict_reroute"]["passes"]]
        if len(set(reps)) > 1 or res["dense"]["exact"] != res["v3_evict"]["exact"] or \
                res["v3_evict_oracle"]["exact"] != res["v3_evict"]["exact"]:
            print(f"{r['task']} {r['idx']:>2} gold={r['answers'][0]:<9} dense={res['dense']['generated'].strip()[:20]!r:<24}"
                  f" oracle={res['v3_evict_oracle']['generated'].strip()[:20]!r:<24} loop: {' -> '.join(map(repr, reps))}")


if __name__ == "__main__":
    main()
