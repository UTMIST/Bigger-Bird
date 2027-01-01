"""Stage G report (BUDGET_RD.md): the re-read loop (`zoom` arm) against dense and fixed on the same prompts.

  python -m experiments.prefill.stage_g_report <results dir> [babilong tag prefix, default g1_bl_] [multikey tag prefix, g1_mk_4m_]

BABILong: the zoom rows are paired with D.1 (d1_qa*_0 / _8: dense and fixed at 128K, same seeded prompts). Multikey 4M:
paired with the stage C files (dense teacher-forced answer, fixed). Per variant: exact answers, sign test against dense
and against fixed, what the re-read kept (tokens, share of fact tokens / needles kept whole) and its cost.
"""
import json
import sys
from pathlib import Path
from statistics import mean

from experiments.prefill.budget_factorial import sign_p
from experiments.prefill.stage_c_report import bucket, load, value_correct
from experiments.prefill.stage_d_4m import FILES

VARIANTS = [("fixed", "fixed (pass 1)"), ("z4k", "re-read 4K"), ("z16k", "re-read 16K"),
            ("z16k_pos", "re-read 16K, original positions"), ("z16k_2k", "re-read 16K -> 2K (3 passes)"),
            ("z16k_pos_2k", "re-read 16K -> 2K, original positions"), ("z16k_2k_512", "re-read 16K -> 2K -> 512 (4 passes)"),
            ("z16k_pos_2k_512", "re-read 16K -> 2K -> 512, original positions"),
            ("d16k_2k", "control: dense skim -> 16K -> 2K"), ("b16k_2k", "control: keyword search -> 16K -> 2K"),
            ("b2k", "control: keyword search -> 2K (one read)"),
            ("oracle", "oracle re-read (facts / needles only)")]
ZOOM_ARMS = ("zoom", "zoom2", "zoom3", "zoom4")


def zoom_res(results):
    return next((results[a] for a in ZOOM_ARMS if "passes" in results.get(a, {})), None)


def passes(res):
    return {p["name"]: p for p in res.get("passes", [])}


def paired(a, b):
    """(a right & b wrong, a wrong & b right, sign-test p) over prompts with both."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    w = sum(x and not y for x, y in pairs)
    l = sum(y and not x for x, y in pairs)
    return w, l, sign_p(w, l)


def table(title, rows, ref, cover_key):
    """rows: [(task, idx, {variant: pass dict}, {ref name: bool})]."""
    print(f"\n## {title} ({len(rows)} prompts)\n")
    print("| arm | exact | vs dense (+/-, p) | vs fixed (+/-, p) | tokens re-read | " + cover_key + " | dense prefill + decode s |")
    print("|---|---:|---|---|---:|---:|---:|")
    dense = [r[3].get("dense") for r in rows]
    fixed = [r[3].get("fixed") for r in rows]
    for name, label in [("dense", "dense (stored)"), ("fixed_stored", "fixed (stored)")]:
        vs = [r[3].get(name.replace("_stored", "")) for r in rows]
        got = [v for v in vs if v is not None]
        print(f"| {label} | {sum(got)}/{len(got)} | | | | | |")
    for v, label in VARIANTS:
        ok = [bool(r[2][v]["exact"]) if v in r[2] else None for r in rows]
        got = [x for x in ok if x is not None]
        if not got:
            continue
        wd, ld, pd = paired(ok, dense)
        wf, lf, pf = paired(ok, fixed)
        ps = [r[2][v] for r in rows if v in r[2]]
        toks = mean(p["coverage"]["tokens"] for p in ps)
        cov = [p["coverage"].get(cover_key) for p in ps if p["coverage"].get(cover_key) is not None]
        cost = mean(p["prefill_s"] + p.get("gen_s", 0) for p in ps)
        print(f"| {label} | {sum(got)}/{len(got)} | +{wd} / -{ld}, p = {pd:.3g} | +{wf} / -{lf}, p = {pf:.3g} | "
              f"{toks:,.0f} | {mean(float(c) for c in cov):.2f} | {cost:.1f} |" if cov else
              f"| {label} | {sum(got)}/{len(got)} | +{wd} / -{ld}, p = {pd:.3g} | +{wf} / -{lf}, p = {pf:.3g} | "
              f"{toks:,.0f} | - | {cost:.1f} |")
    repro = [(r[2]["fixed"]["exact"], r[3].get("fixed")) for r in rows if "fixed" in r[2] and r[3].get("fixed") is not None]
    print(f"\npass 1 = stored fixed answer on {sum(bool(a) == b for a, b in repro)}/{len(repro)} prompts")


def babilong(d, prefix):
    stored = {}
    for f in sorted(d.glob("d1_qa*_*.json")) if prefix.startswith("g1_") else []:
        rep = json.loads(f.read_text())
        task = rep["task"].replace("babilong_", "")
        for r in rep["rows"]:
            res = r["results"]
            stored[(task, r["idx"])] = {"dense": bool(res["dense"]["exact"]) if "exact" in res.get("dense", {}) else None,
                                        "fixed": bool(res["v3_evict"]["exact"]) if "exact" in res.get("v3_evict", {}) else None}
    rows, per_task = [], {}
    for f in sorted(d.glob(f"{prefix}*.json")):
        rep = json.loads(f.read_text())
        task = rep["task"].replace("babilong_", "")
        for r in rep["rows"]:
            z = zoom_res(r["results"])
            if z is None:
                continue
            ref = dict(stored.get((task, r["idx"]), {}))
            if "exact" in r["results"].get("dense", {}):           # dense run in the same job (G.2)
                ref["dense"] = bool(r["results"]["dense"]["exact"])
            if not ref.get("fixed") and ref.get("fixed") is None:
                ref["fixed"] = bool(passes(z)["fixed"]["exact"])
            row = (task, r["idx"], passes(z), ref)
            rows.append(row)
            per_task.setdefault(task, []).append(row)
    if not rows:
        return
    table("BABILong qa1-qa5 at 128K", rows, "dense", "fact_recall")
    print("\nPer task (exact):\n")
    names = ["dense", "fixed"] + [v for v, _ in VARIANTS if v != "fixed"]
    print("| task | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for task, rs in sorted(per_task.items()):
        cells = []
        for v in names:
            if v in ("dense", "fixed"):
                got = [r[3].get(v) for r in rs if r[3].get(v) is not None]
            else:
                got = [bool(r[2][v]["exact"]) for r in rs if v in r[2]]
            cells.append(f"{sum(got)}/{len(got)}" if got else "-")
        print(f"| {task} | " + " | ".join(cells) + " |")


def multikey(d, prefix):
    tags = FILES["niah_multikey_1"]
    zoom_files = sorted(d.glob(f"{prefix}*.json"))
    if not zoom_files:
        return
    base = load([d / f"{t}.json" for t in tags if (d / f"{t}.json").exists()])
    stored = {}
    for r in base:
        if bucket(r["tokens"]) != "4M":
            continue
        res = r["results"]
        stored[r["idx"]] = {"dense": value_correct(res["dense"]["forced"]) if "forced" in res.get("dense", {}) else None,
                            "fixed": bool(res["v3_evict"]["exact"]) if "exact" in res.get("v3_evict", {}) else None}
    rows = []
    for f in zoom_files:
        for r in json.loads(f.read_text())["rows"]:
            z = zoom_res(r["results"])
            if z is not None:
                rows.append(("mk", r["idx"], passes(z), stored.get(r["idx"], {})))
    rows.sort(key=lambda r: r[1])
    table("Multikey at 4M", rows, "dense", "query_needle_kept")
    print("\n| idx | dense | fixed | " + " | ".join(v for v, _ in VARIANTS if v != "fixed") + " |")
    print("|---|---|---|" + "---|" * (len(VARIANTS) - 1))
    for _, idx, ps, st in rows:
        yn = lambda x: "-" if x is None else ("yes" if x else "no")
        cells = [yn(st.get("dense")), yn(bool(ps["fixed"]["exact"]) if "fixed" in ps else None)]
        cells += [f"{yn(bool(ps[v]['exact']))} ({ps[v]['generated'][:24]!r})" if v in ps else "-"
                  for v, _ in VARIANTS if v != "fixed"]
        print(f"| {idx} | " + " | ".join(cells) + " |")


def main():
    d = Path(sys.argv[1])
    babilong(d, sys.argv[2] if len(sys.argv) > 2 else "g1_bl_")
    multikey(d, sys.argv[3] if len(sys.argv) > 3 else "g3_mk_4m_")


if __name__ == "__main__":
    main()
