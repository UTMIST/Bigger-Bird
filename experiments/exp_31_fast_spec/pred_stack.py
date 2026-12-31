"""Exp 31 full-stack bench report: predicted vs measured for the exp 33 drafter arms, speedups, and the 128K default.

Prediction per prompt = graph-timed round (time_ext_parts "ext_round_fused", same run) / offline tpv from exp 33's
simulator on its recorded trajectory of the same document and task (accept_v2.json per_traj: the bench_honest exp 33
prompts are eval_plan_v2's, in the same order). The recorded continuation can differ from this run's (another
prefill split), so per-prompt gaps include that; exp 33 saw -12% to +4% from it on chains.

The drafter is the default at every length (David, 2026-12-19), with the gated suffix lookup since 2026-12-20
(drafter_glue.DEFAULT_EXT + DEFAULT_LSFX); each length reports the default arm (the drafter-only LOOKUP_EXT arm for
runs without it) against the self-draft opt-out (fixed_*) on the same prompts and flags a length where it loses.
Simulator predictions exist only for the drafter-only arms (the exp 33 simulator has no suffix round).

    python -m experiments.exp_31_fast_spec.pred_stack S.json M.json --accept experiments/exp_33_long_drafter/results/v2/accept_v2.json
"""
import argparse
import json
from statistics import mean

STOCK = {131072: 11.7, 524288: 23.8, 1048576: 40.6}
BEST_PLAIN = {131072: 7.05, 524288: 12.03, 1048576: 18.84}
LOOKUP_EXT_NAME = "ext_k4_D8_T12_l3"                                # bench_honest's name for drafter_glue.LOOKUP_EXT
DEFAULT_ARM_NAME = "ext_k4_D8_T15_lsfx6_5_2_3"                      # ... for DEFAULT_EXT + DEFAULT_LSFX


def sim_key(name):
    k, d, t, nl = (int(x[1:]) for x in name.split("_")[1:5])
    return f"ft_W1024_k{k}_D{d}_T{t}" + (f"+lookup_n{nl}" if nl else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--accept", default="experiments/exp_33_long_drafter/results/v2/accept_v2.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    acc = json.load(open(a.accept))
    sim = {}
    for L in sorted({t["group"][1] for t in acc["per_traj"]}):
        trs = [t for t in acc["per_traj"] if t["group"] == ["doc", L]]
        for i, t in enumerate(trs):
            sim[(L, f"{t['source']}{i}")] = t
    rows = [r for f in a.runs for r in json.load(open(f))["rows"]]
    lines, out = [], {}
    for L in sorted({r["length"] for r in rows}):
        rs = [r for r in rows if r["length"] == L]
        names = sorted({k for r in rs for k in r["arms"]})
        lines.append(f"\n== {L} ({len(rs)} prompts) plain {mean(r['plain_ms_per_token'] for r in rs):.2f} ms/token; "
                     f"stock {STOCK[L]}, best plain {BEST_PLAIN[L]}")
        for nm in names:
            xs = [(r, r["arms"][nm]) for r in rs if nm in r["arms"]]
            ms = mean(x["ms_per_token"] for _, x in xs)
            tpv = mean(x["tokens_per_verify"] for _, x in xs)
            line = (f"  {nm:28s} {ms:6.2f} ms/tok  tpv {tpv:5.2f}  {STOCK[L] / ms:4.2f}x stock  "
                    f"{BEST_PLAIN[L] / ms:4.2f}x best plain  match {all(x['match'] for _, x in xs)}")
            rec = {"ms": ms, "tpv": tpv, "match": all(x["match"] for _, x in xs), "n": len(xs)}
            if nm.startswith("ext_"):
                base, n_new = nm.rsplit("_", 1)
                at = "256" if n_new == "256" else "0"
                pp, mm, pt, mt = [], [], [], []
                for r, x in xs:
                    t = sim.get((L, r["label"]))
                    rp = r.get("ext_parts", {}).get(base)
                    if t is None or rp is None or sim_key(base) not in t["rounds_at"][at]:
                        continue
                    tsim = t["gen_at"][at] / t["rounds_at"][at][sim_key(base)]
                    pp.append(rp["ext_round_fused"] / tsim)
                    mm.append(x["ms_per_token"])
                    pt.append(tsim)
                    mt.append(x["tokens_per_verify"])
                if pp:
                    line += (f"\n      predicted {mean(pp):6.2f} vs measured {mean(mm):6.2f} ms/tok "
                             f"({mean(pp) / mean(mm) - 1:+.1%}; per-prompt max {max(abs(p / m - 1) for p, m in zip(pp, mm)):.1%})"
                             f"; tpv sim {mean(pt):.2f} vs {mean(mt):.2f} ({mean(pt) / mean(mt) - 1:+.1%}), n={len(pp)}")
                    rec.update(pred_ms=mean(pp), meas_ms_simdocs=mean(mm), tpv_sim=mean(pt), tpv_meas_simdocs=mean(mt))
            lines.append(line)
            out[f"{L}:{nm}"] = rec
        parts = [r["ext_parts"] for r in rs if r.get("ext_parts")]
        for base in sorted({b for p in parts for b in p}):
            ps = [p[base] for p in parts if base in p]
            lines.append(f"  parts {base}: " + ", ".join(f"{k} {mean(p[k] for p in ps):.3f}" for k in ps[0]))
        # the default (the drafter at every length) vs the self-draft opt-out, same prompts, paired
        for n_new in ("256", "1024"):
            self_nm = "fixed_" + n_new
            ext_nm = next((nm + "_" + n_new for nm in (DEFAULT_ARM_NAME, LOOKUP_EXT_NAME)
                           if any(nm + "_" + n_new in r["arms"] for r in rs)), LOOKUP_EXT_NAME + "_" + n_new)
            pair = [(r["arms"][ext_nm], r["arms"][self_nm], r["label"]) for r in rs
                    if ext_nm in r["arms"] and self_nm in r["arms"]]
            if not pair:
                continue
            me, msd = mean(e["ms_per_token"] for e, _, _ in pair), mean(d["ms_per_token"] for _, d, _ in pair)
            lose = [lb for e, d, lb in pair if e["ms_per_token"] > d["ms_per_token"]]
            ok = all(e["match"] for e, _, _ in pair)
            lines.append(f"  {ext_nm} vs self-draft ({n_new}): {me:.2f} vs {msd:.2f} ms/tok ({msd / me:.2f}x), "
                         f"drafter slower on {len(lose)}/{len(pair)} {lose}, drafter match {ok}"
                         + ("  ** DRAFTER LOSES AT THIS LENGTH **" if me > msd or not ok else ""))
            out[f"{L}:drafter_vs_self_{n_new}"] = {"arm": ext_nm, "drafter_ms": me, "self_ms": msd, "slower_on": lose, "match": ok}
    print("\n".join(lines))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
