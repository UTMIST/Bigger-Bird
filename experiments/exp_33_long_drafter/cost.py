"""Exp 33 cost model: predicted ms / token per (context, arm) from the offline acceptance simulation and microbenches.

  ms/token = (t_draft(arm) + t_verify(L, T) + overhead) / tpv(L, arm)

  t_draft    exp 33 drafter round, CUDA graph, from bench_draft.py (`draft`, runtime.py or with --fused 1
             fused_round.py: advance over the accepted rows + the
             tree of k beams x D levels / chain of D). A (k, D) not benched is estimated from the same k's per-level
             cost: advance + D * step(k). Lookup chains (exp 31 GPU tables) cost `lookup_ms`.
  t_verify   tapped 16-row verify on synthetic full-length KV (bench_draft.py `verify`, read kernel `kernel`), at the
             smallest benched T >= the arm's verify rows (tree arms: 1 + 15 nodes; lookup_n{n}: 1 + n).
  overhead   per round host / accept bookkeeping not inside the two graphs (default 0.15 ms; calibrate against an e2e
             run: predicted vs measured gaps > ~10 % are findings).
  tpv        tokens per verify from eval_accept.py (`tables[limit][group][arm]`), group "doc_<L>".

  python -m experiments.exp_33_long_drafter.cost --bench R/bench.json --accept R/accept_ft.json --out R/cost.json
"""
import argparse
import json
import re
from pathlib import Path

ARM = re.compile(r"^(?P<name>\w+?)_W(?P<w>\d+)_k(?P<k>\d+)_D(?P<D>\d+)_T(?P<T>\d+)(?:(?P<sep>[+|])lookup_n(?P<n>\d+))?$")


class Cost:
    def __init__(self, bench, kernel="wg", fp8=True, window=1024, lookup_ms=0.05, overhead_ms=0.15, fused=False):
        self.kernel, self.lookup_ms, self.overhead = kernel, lookup_ms, overhead_ms
        d = [r for r in bench.get("draft", []) if bool(r["fp8"]) == fp8 and r["window"] == window and
             bool(r.get("fused", False)) == fused]
        self.rounds = {(r["k"], r["D"]): r["round_ms"] for r in d}
        self.adv = min((r["advance_ms"] for r in d), default=0.0)
        per = {}
        for r in d:
            per.setdefault(r["k"], []).append((r["round_ms"] - r["advance_ms"]) / r["D"])
        self.step = {k: sum(v) / len(v) for k, v in per.items()}
        dfl = [r["round_ms"] for r in bench.get("dflash", []) if bool(r["fp8"]) == fp8] or \
              [r["round_ms"] for r in bench.get("dflash", [])]
        self.dflash_ms = min(dfl) if dfl else None
        self.verify = {}
        for r in bench.get("verify", []):
            if r["read_kernel"] == kernel and r["ms"]:
                self.verify.setdefault(r["L"], {})[r["T"]] = r["ms"]

    def draft_ms(self, k, D):
        if (k, D) in self.rounds:
            return self.rounds[(k, D)]
        kk = k if k in self.step else min(self.step, key=lambda x: abs(x - k))
        return self.adv + D * self.step[kk]

    def verify_ms(self, L, rows):
        Ls = sorted(self.verify)
        LL = min(Ls, key=lambda x: abs(x - L))
        Ts = sorted(t for t in self.verify[LL] if t >= rows) or [max(self.verify[LL])]
        return self.verify[LL][Ts[0]] * (L / LL if LL != L else 1.0)

    def arm(self, arm, L):
        """(draft ms, verify ms) per round for an eval_accept arm name."""
        md = re.match(r"^dflash_W\d+_B(?P<B>\d+)(?:\+lookup_n(?P<n>\d+))?$", arm)
        if md:
            if self.dflash_ms is None:
                raise ValueError(f"{arm}: no DFlash round time in the bench JSON")
            rows = int(md["B"]) + (int(md["n"]) if md["n"] else 0)
            if rows > 16:
                raise ValueError(f"{arm}: {rows} verify rows > 16")
            return self.dflash_ms + (self.lookup_ms if md["n"] else 0.0), self.verify_ms(L, rows)
        if arm.startswith("lookup_n"):
            n = int(arm[len("lookup_n"):])
            return self.lookup_ms, self.verify_ms(L, 1 + n)
        m = ARM.match(arm)
        if not m:
            raise ValueError(arm)
        k, D = int(m["k"]), int(m["D"])
        rows = 1 + int(m["T"]) + (int(m["n"]) if m["n"] else 0)
        if rows > 16:
            raise ValueError(f"{arm}: {rows} verify rows > 16 (wg single pass); not buildable")
        dk = (0, D) if k == 0 or (k == 1 and int(m["T"]) == D) else (k, D)   # top-1 chain = runtime chain
        t_d = self.draft_ms(*dk) + (self.lookup_ms if m["n"] else 0.0)
        return t_d, self.verify_ms(L, rows)

    def ms_per_token(self, arm, L, tpv):
        t_d, t_v = self.arm(arm, L)
        return (t_d + t_v + self.overhead) / tpv, t_d, t_v


def predict(bench, accept, arms=None, limit=None, **kw):
    c = Cost(bench, **kw)
    tables = accept["tables"]
    lim = limit if limit is not None else list(tables)[-1]
    arms = arms or sorted(set(accept.get("selected", {}).values()))
    out = {}
    for g, row in tables[str(lim)].items():
        kind, L = g.split("_")
        if kind != "doc":
            continue
        L = int(L)
        out[g] = {}
        for arm in arms:
            if arm not in row:
                continue
            try:
                ms, t_d, t_v = c.ms_per_token(arm, L, row[arm])
            except ValueError as e:
                out[g][arm] = {"tpv": row[arm], "feasible": False, "why": str(e)}
                continue
            out[g][arm] = {"tpv": row[arm], "draft_ms": round(t_d, 3), "verify_ms": round(t_v, 3),
                           "ms_per_token": round(ms, 3)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="bench JSON(s), comma-separated; lists are concatenated")
    ap.add_argument("--accept", required=True)
    ap.add_argument("--kernel", default="wg")
    ap.add_argument("--fp8", type=int, default=1)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--overhead-ms", type=float, default=0.15)
    ap.add_argument("--fused", type=int, default=0, help="draft round times of fused_round.py (bench 'fused')")
    ap.add_argument("--limit", default=None)
    ap.add_argument("--arms", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    bench = {}
    for f in a.bench.split(","):                                  # e.g. bench_zs.json,bench_dflash.json
        for key, v in json.loads(Path(f).read_text()).items():
            bench[key] = bench.get(key, []) + v if isinstance(v, list) else v
    acc = json.loads(Path(a.accept).read_text())
    res = predict(bench, acc, arms=[x for x in a.arms.split(",") if x] or None, limit=a.limit, kernel=a.kernel,
                  fp8=bool(a.fp8), window=a.window, overhead_ms=a.overhead_ms, fused=bool(a.fused))
    for g, arms in res.items():
        print(f"== {g}")
        for arm, v in arms.items():
            if not v.get("feasible", True):
                print(f"  {arm:44s} tpv {v['tpv']:6.3f}  NOT FEASIBLE ({v['why']})")
                continue
            print(f"  {arm:44s} tpv {v['tpv']:6.3f}  draft {v['draft_ms']:6.3f}  verify {v['verify_ms']:7.3f}  "
                  f"-> {v['ms_per_token']:7.3f} ms/token")
    if a.out:
        Path(a.out).write_text(json.dumps({"args": vars(a), "predicted": res}, indent=1))


if __name__ == "__main__":
    main()
