"""Stage C summary (BUDGET_RD.md): merge lean-prefill runs into one table per context length.

  python -m experiments.prefill.stage_c_report <dir with c*.json> [tags...]     # markdown table + per-length JSON

Per length bucket (128K ... 4M): prompts, dense single-pass prefill (mean), each eviction arm's prefill (mean and
speedup over dense on the same prompts), exact answers, mean first-token KL vs dense, decode ms/token, cache keys,
peak GB, and the dense answer from the teacher-forced pass (prompts where dense's argmax is the gold value at every
value position, given the forced answer prefix).
"""
import json
import sys
from pathlib import Path
from statistics import mean

BUCKETS = [(131072, "128K"), (262144, "256K"), (524288, "512K"), (1048576, "1M"), (2097152, "2M"), (4194304, "4M")]
ARMS = ("v3_evict", "v3sqrt_evict")


def bucket(n):
    return min(BUCKETS, key=lambda b: abs(b[0] - n))[1]


def value_correct(f):
    """Teacher-forced dense pass: the argmax at every gold-value position equals the gold token (given the forced
    answer prefix), i.e. dense retrieves the right needle even where it would word the prefix differently."""
    if "value_correct" in f:
        return f["value_correct"]
    a, fz, v = f["argmax"], f["forced"], f["value_pos"]
    return a[v:len(fz) - 1] == fz[v:len(fz) - 1]


def load(paths):
    """Rows from every run, merged per prompt (task, idx, tokens): an arm already measured on a prompt keeps its first
    result, later runs only add arms (e.g. a dense follow-up on prompts whose sparse arms ran earlier), the first-token
    KL that such a run measures for an arm it repeats, and a dense teacher-forced answer missing from the first run."""
    merged = {}
    for p in paths:
        rep = json.loads(Path(p).read_text())
        task = rep.get("task") or rep.get("args", {}).get("task")
        for row in rep.get("rows", []):
            key = (task, row.get("idx"), row["tokens"])
            if key not in merged:
                merged[key] = {**row, "results": dict(row["results"]), "tag": Path(p).stem}
            else:
                for arm, res in row["results"].items():
                    have = merged[key]["results"].setdefault(arm, res)
                    # a later dense pass adds what the first run lacked: the KL it measures for a repeated sparse arm,
                    # or dense's teacher-forced answer where the first run only timed the dense prefill
                    extra = {k: res[k] for k in ("kl_first", "forced") if k in res and k not in have}
                    if extra:
                        merged[key]["results"][arm] = {**have, **extra}
    return list(merged.values())


def summarize(rows):
    out = {}
    for _, name in BUCKETS:
        rs = [r for r in rows if bucket(r["tokens"]) == name]
        if not rs:
            continue
        d = [r["results"]["dense"] for r in rs if "prefill_s" in r["results"].get("dense", {})]
        s = {"prompts": len(rs), "tokens": round(mean(r["tokens"] for r in rs))}
        if d:
            s["dense_prefill_s"] = mean(x["prefill_s"] for x in d)
            forced = [x["forced"] for x in d if "forced" in x]
            if forced:
                s["dense_forced"] = f"{sum(value_correct(f) for f in forced)}/{len(forced)}"
        for arm in ARMS:
            a = [r for r in rs if "prefill_s" in r["results"].get(arm, {})]
            if not a:
                continue
            res = [r["results"][arm] for r in a]
            paired = [(r["results"][arm]["prefill_s"], r["results"]["dense"]["prefill_s"]) for r in a
                      if "prefill_s" in r["results"].get("dense", {})]
            kls = [x["kl_first"] for x in res if "kl_first" in x]
            s[arm] = {"exact": f"{sum(x['exact'] for x in res)}/{len(res)}", "prefill_s": mean(x["prefill_s"] for x in res),
                      "speedup": (sum(dd for _, dd in paired) / sum(aa for aa, _ in paired)) if paired else None,
                      "kl": mean(kls) if kls else None, "decode_ms": mean(x["decode_ms_per_token"] for x in res),
                      "cache": round(mean(x["decode_cache_len"] for x in res)), "peak_gb": max(x["peak_gb"] for x in res)}
        out[name] = s
    return out


def table(summary):
    lines = ["| length | prompts | dense prefill | dense answer (forced) | arm | exact | prefill (speedup) | KL | decode ms/tok (cache) | peak GB |",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for name, s in summary.items():
        for i, arm in enumerate(a for a in ARMS if a in s):
            x = s[arm]
            sp = f" ({x['speedup']:.1f}x)" if x["speedup"] else ""
            kl = f"{x['kl']:.3f}" if x["kl"] is not None else "-"
            head = (f"| {name} ({s['tokens']:,}) | {s['prompts']} | "
                    f"{s['dense_prefill_s']:.0f} s | {s.get('dense_forced', '-')} |" if "dense_prefill_s" in s
                    else f"| {name} ({s['tokens']:,}) | {s['prompts']} | - | - |") if i == 0 else "| | | | |"
            lines.append(f"{head} {'fixed v3' if arm == 'v3_evict' else 'sqrt(n)'} | {x['exact']} | {x['prefill_s']:.0f} s{sp} | "
                         f"{kl} | {x['decode_ms']:.1f} ({x['cache']:,}) | {x['peak_gb']:.0f} |")
    return "\n".join(lines)


def main():
    d = Path(sys.argv[1])
    tags = sys.argv[2:] or [p.stem for p in sorted(d.glob("c*.json"))]
    summary = summarize(load([d / f"{t}.json" for t in tags]))
    print(table(summary))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
