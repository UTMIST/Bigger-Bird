"""Verify Stage U artifacts and recompute task-macro scores without CUDA."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.dual_memory import dual_memory as dm
from bigger_bird.eval import ruler_pieces as rp
from experiments.atlas.atlas_blocks import layout
from experiments.atlas.atlas_report import paired
from experiments.dual_memory.stage_u_run import CHUNK, COMMIT, SAMPLES, TOKENS, arm_order

ROOT = Path(__file__).parent / "results" / "stage_u_20261230"
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
LOOKUP = TASKS[:9] + TASKS[11:]


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def audit_row(row, cap):
    arms, decision, hops = row["arms"], row["decision"], row["hops"]
    assert set(arms) == set(dm.ARMS)
    assert row["order"] == arm_order(row["task"], row["idx"])
    count = decision["response"].strip().upper().startswith("COUNT")
    assert decision["route"] == ("COUNT" if count else "FIND")
    assert (row["memory"] is not None) == count
    assert row["index_s"] > 0 and decision["seconds"] > 0
    assert 0 < decision["new_tokens"] <= 6
    if count:
        memory = row["memory"]
        assert memory["seconds"] >= decision["seconds"]
        counts = [n for _, n in memory["top"]]
        assert len(counts) == min(50, memory["distinct"])
        assert counts == sorted(counts, reverse=True) and min(counts) > 0
        assert sum(counts) <= memory["occurrences"]
    for a in arms.values():
        assert rp.score(row["task"], a["response"], row["outputs"]) == a["score"]
        assert 0 < a["new_tokens"] <= cap and 0 < a["n_read"] <= row["frame"] + dm.READ
        assert a["seconds"] > 0
    for name, source in dm.MEMORY.items():
        ref = row["memory"] if count else arms[source]
        assert all(arms[name][k] == ref[k] for k in ("response", "new_tokens", "n_read", "min_gap"))
        assert np.isclose(arms[name]["seconds"], ref["seconds"] + (0 if count else decision["seconds"]))
    assert arms["full"]["bounds"] == arms["shared"]["bounds"]
    assert len({arms[k]["probe_tokens"] for k in ("r", "full", "shared")}) == 1
    for k in ("r", "full", "shared"):
        probe = arms[k]
        assert probe["seconds"] >= row["index_s"] + probe["probe_s"] + probe["reader_s"]
        n = probe["probe_tokens"]
        assert n <= dm.PROBE + row["frame"]
        if k == "shared":
            assert n - probe["bounds"][-1] >= dm.ROWS
            assert layout(n, probe["bounds"])[1] == probe["edges"]
        else:
            assert n * (n + 1) // 2 == probe["edges"]
    assert len(hops) <= dm.HOPS
    last = arms["shared"]
    used = set(row["prf_words"])
    stable = False
    for step in hops:
        assert not stable, "continued after a stable answer"
        assert last["min_gap"] < dm.GAP
        assert used.isdisjoint(step["words"]) and 0 < len(step["words"]) <= dm.TERMS
        used.update(step["words"])
        assert 0 < step["fresh_tokens"] <= dm.READ
        assert last["n_read"] + step["fresh_tokens"] == step["probe_tokens"]
        assert layout(step["probe_tokens"], step["bounds"])[1] == step["edges"]
        assert 0 < step["new_tokens"] <= cap and 0 < step["n_read"] <= row["frame"] + dm.READ
        stable = step["response"].strip().casefold() == last["response"].strip().casefold()
        last = step
    assert all(arms["loop"][k] == last[k] for k in ("response", "new_tokens", "n_read", "min_gap", "edges"))
    assert arms["loop"]["seconds"] >= arms["shared"]["seconds"]
    if stable:
        expected = "stable"
    elif len(hops) == dm.HOPS:
        expected = "limit"
    else:
        expected = "confident" if last["min_gap"] >= dm.GAP else "no_new_evidence"
    assert row["stop"] == expected, "inconsistent stopping rule"


def audit(run):
    args, rows, checks = run["args"], run["rows"], run["check"]
    assert run["ruler"] == COMMIT and tuple(run["tasks"]) == TASKS
    assert checks["decoder"]["ok"] and all(a < 0.003 and b < 0.035 for a, b in checks["mask_errors"])
    assert all(min(checks[m]) > 0.98 for m in ("dense", "full", "sparse"))
    assert run["seed"] == (42 if args["smoke"] else 42 + CHUNK)
    indices = range(args["start"], args["start"] + args["count"])
    assert [(r["task"], r["idx"]) for r in rows] == [(t, i) for i in indices for t in TASKS], "incomplete run"
    for r in rows:
        assert 0 < r["n"] <= (131072 if args["smoke"] else TOKENS)
        audit_row(r, run["caps"][rp.family(r["task"])])


def validate(smoke, shards):
    audit(smoke)
    assert smoke["args"]["smoke"]
    rows = []
    assert shards, "no validation records"
    for run in sorted(shards, key=lambda x: x["args"]["start"]):
        assert not run["args"]["smoke"]
        audit(run)
        assert run["source"] == shards[0]["source"]
        # Only the CPU exporter's resume path changed after the smoke test.
        assert run["source"].keys() == smoke["source"].keys()
        assert all(run["source"][k] == v for k, v in smoke["source"].items() if k not in {"modal_rd/ruler_data.py", "bigger_bird/eval/ruler_data.py"})
        assert all(run[k] == smoke[k] for k in ("model", "embedding", "gpu", "torch", "caps"))
        rows.extend(run["rows"])
    assert [(r["idx"], r["task"]) for r in rows] == [(i, t) for i in range(SAMPLES) for t in TASKS]
    assert len({r["sha256"] for r in rows}) == len(rows), "repeated prompt"
    return rows


def load_validation(root=ROOT):
    return validate(read(root / "smoke_frame.json.gz"), [read(p) for p in root.glob("validation_*.json.gz")])


def add_full_control(rows):
    """Post-hoc matched control from recorded paths. Never change the seven frozen arms."""
    extended = []
    for r in rows:
        arms = r["arms"]
        if r["decision"]["route"] == "COUNT":
            control = arms["r_mem"].copy()
        else:
            full = arms["full"]
            control = {**full, "seconds": full["seconds"] + r["decision"]["seconds"]}
        extended.append({**r, "arms": {**arms, "full_mem": control}})
    return extended


def check_qa(rows):
    """Cross-check text overlap with earlier RULER and Stage S/T evaluation questions."""
    from experiments.atlas.atlas_report import read as read_s
    from experiments.atlas.atlas_t_report import ROOT as atlas, load_run
    from experiments.search.score_archive import ARCHIVE, load, question_hash

    old = read_s(atlas / "s2p") + read_s(atlas / "s2fresh")
    for tag in ("tfresh1", "tanchor1"):
        old.extend(load_run(atlas / f"{tag}.json.gz")["rows"])
    previous = set(load(ARCHIVE)["qa_hashes"])
    previous.update(question_hash(r["question"]) for r in old)
    return [r["sha256"] for r in rows if rp.family(r["task"]) == "qa"
            and question_hash(r["question"]) in previous]


def task_means(rows, name):
    return {task: mean(r["arms"][name]["score"] for r in rows if r["task"] == task) for task in TASKS}


def diagnostics(rows):
    """Post-hoc checks only. None of these rules feed the scored reader."""
    count = [r for r in rows if r["memory"] is not None]
    find = [r for r in rows if r["memory"] is None]
    phrases = ("most common", "most frequent")

    def top_matches(r):
        # Compare the table to references after generation, including the failed answers.
        refs = r["outputs"]
        return sorted(w for w, _ in r["memory"]["top"][:len(refs)]) == sorted(refs)

    def whole_words(r, arm):
        words = {w.casefold() for w in dm.WORD.findall(r["arms"][arm]["response"])}
        return mean(ref.casefold() in words for ref in r["outputs"])

    return {
        "count_prompts": len(count),
        "count_question_templates": len({r["question"] for r in count}),
        "phrase_agreement": sum(any(p in r["question"].casefold() for p in phrases)
                                == (r["memory"] is not None) for r in rows),
        "top_matches": sum(top_matches(r) for r in count),
        "count_full_credit": sum(r["arms"]["r_mem"]["score"] == 1 for r in count),
        "count_word_score_mismatches": sum(whole_words(r, k) != r["arms"][k]["score"]
                                          for r in count if r["task"] in ("cwe", "fwe") for k in dm.ARMS),
        "find_response_changes": sum(r["arms"]["loop"]["response"] != r["arms"]["shared"]["response"]
                                     for r in find),
        "find_score_changes": sum(r["arms"]["loop"]["score"] != r["arms"]["shared"]["score"]
                                  for r in find),
        "shared_probe_faster": sum(r["arms"]["shared"]["probe_s"] < r["arms"]["full"]["probe_s"]
                                   for r in rows),
    }


def compare(rows, left, right):
    """Resample paired fractional scores within each task, keeping the task mix fixed."""
    rng = np.random.default_rng(20261231)
    draws = np.zeros(50_000)
    for task in TASKS:
        delta = [r["arms"][left]["score"] - r["arms"][right]["score"] for r in rows if r["task"] == task]
        draws += rng.choice(delta, (len(draws), len(delta))).mean(1)
    ci = np.percentile(100 * draws / len(TASKS), [2.5, 97.5])
    win, loss, p = paired(*([r["arms"][k]["score"] for r in rows] for k in (left, right)))
    diff = 100 * (mean(task_means(rows, left).values()) - mean(task_means(rows, right).values()))
    return f"{diff:+.2f} pp [{ci[0]:.2f}, {ci[1]:.2f}] +{win}/-{loss} paired sign p={p:.5g}"


def chart(rows):
    """Paired ablations on a common 0–100 scale; the table below exposes the source of any gain."""
    rows = add_full_control(rows)
    scores = {k: task_means(rows, k) for k in (*dm.ARMS, "full_mem")}
    routes = Counter(r["decision"]["route"] for r in rows)

    def bar(k, color):
        value = 100 * mean(scores[k].values())
        seconds = mean(r["arms"][k]["seconds"] for r in rows)
        mark = "*" if k == "full_mem" else ""
        return (f'<td><span class="measure"><small>{seconds:.2f} s</small><b>{value:.2f}{mark}</b></span><div class="track">'
                f'<i style="width:{value:.4f}%;background:var(--{color})"></i></div></td>')

    pairs = [("Search + Re-read (R)", "r", "r_mem"), ("Full probe control", "full", "full_mem"),
             ("Shared blocks", "shared", "shared_mem"), ("Shared + loop", "loop", "combined")]
    arms = "".join(f'<tr><th>{label}</th>{bar(a, "base")}{bar(b, "count")}</tr>' for label, a, b in pairs)
    groups = [("Needles", TASKS[:8]), ("Variable tracking", ("vt",)), ("Common words", ("cwe",)),
              ("Frequent codes", ("fwe",)), ("Question answering", ("qa_1", "qa_2"))]
    breakdown = []
    for label, tasks in groups:
        cells = "".join(f'<td>{100 * mean(scores[k][t] for t in tasks):.2f}</td>'
                        for k in ("r", "r_mem", "combined"))
        changed = ' class="changed"' if any(scores["r_mem"][t] > scores["r"][t] for t in tasks) else ""
        breakdown.append(f'<tr{changed}><th>{label} <small>({len(tasks) * SAMPLES})</small></th>{cells}</tr>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bigger Bird · RULER at 4M</title>
<style>
:root{{color-scheme:light dark;--base:var(--chart-1,light-dark(#315ea8,#92b9ff));
--count:var(--chart-2,light-dark(#06765e,#60dec0));--rule:var(--border,light-dark(#d7dfe7,#35404e));
--sub:var(--muted-foreground,light-dark(#495b6d,#abbacc))}}
body{{max-width:750px;margin:0 auto;color:var(--foreground,light-dark(#1d2a37,#eff5fa));
font:15px/1.45 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}}
h2{{font-size:19px;letter-spacing:-.02em;margin:0 0 3px}} p{{color:var(--sub);margin:0;font-size:14px}}
table{{width:100%;table-layout:fixed;border-collapse:collapse;margin:12px 0 15px}}
th,td{{font-weight:500;text-align:right;padding:7px 0 7px 12px}}th:first-child{{text-align:left;padding-left:0;width:32%}}
thead th,small{{color:var(--sub);font-size:13px}}tr+tr,tbody{{border-top:1px solid var(--rule)}}
.track{{background:var(--rule);height:8px;margin-top:4px;border-radius:2px;overflow:hidden}}
i{{display:block;height:100%}}.measure{{display:flex;justify-content:space-between;align-items:baseline;gap:3px;flex-wrap:wrap}}
.groups tr.changed td:nth-child(3){{font-weight:700;color:var(--count)}}p+p{{margin-top:5px}}
@media(max-width:490px){{body,p{{font-size:13px}}th,td{{padding:6px 0 6px 6px}}small,thead th{{font-size:12px}}}}
</style></head><body>
<h2>RULER at 4M · Nemotron 8B</h2>
<p>{len(rows)} paired prompts · 13 equally weighted tasks · Mean time and score out of 100</p>
<table aria-label="Mean seconds per prompt and RULER scores"><thead><tr><th>Reader</th><th>Retrieval only</th>
<th>With word counts</th></tr></thead><tbody>{arms}</tbody></table>
<table class="groups" aria-label="Scores by task group"><thead><tr><th>Task (prompts)</th>
<th>Stage R</th><th>R + counts</th><th>Shared + loop + counts</th></tr></thead>
<tbody>{''.join(breakdown)}</tbody></table>
<p>The model chose a word counter on {routes["COUNT"]} prompts and passage retrieval on {routes["FIND"]}.
The tool scans the full text. The model reads selected passages or the count table.
Times include indexing when used and exclude setup. RULER awards partial credit.</p>
<p><small>* Full probe + counts was reconstructed afterward from the recorded route and responses.</small></p>
</body></html>
"""


def report(rows):
    print("prompts", len(rows), "tokens", min(r["n"] for r in rows), max(r["n"] for r in rows),
          "total", sum(r["n"] for r in rows))
    print("post-hoc diagnostics", diagnostics(rows))
    print("COUNT", Counter(r["task"] for r in rows if r["memory"] is not None))
    print("FIND hops", Counter(len(r["hops"]) for r in rows if not r["memory"]),
          "stops", Counter(r["stop"] for r in rows if not r["memory"]))
    print("mean index seconds", round(mean(r["index_s"] for r in rows), 3))
    for route in ("FIND", "COUNT"):
        group = [r for r in rows if r["decision"]["route"] == route]
        if group:
            print(route, "mean seconds", {k: round(mean(r["arms"][k]["seconds"] for r in group), 3)
                                          for k in dm.ARMS})
    print("arm         macro   no frequency    mean seconds  median seconds")
    scores = {arm: task_means(rows, arm) for arm in dm.ARMS}
    for arm, vals in scores.items():
        seconds = [r["arms"][arm]["seconds"] for r in rows]
        print(f"{arm:11s} {100*mean(vals.values()):6.2f} {100*mean(vals[t] for t in LOOKUP):12.2f}"
              f" {mean(seconds):14.3f} {median(seconds):14.3f}")
    print("task", *dm.ARMS)
    for task in TASKS:
        print(task, *[round(100 * scores[k][task], 2) for k in dm.ARMS])
    for a, b in (("combined", "r"), ("r_mem", "r"), ("full", "r"), ("shared", "full"),
                 ("loop", "shared"), ("combined", "r_mem")):
        print(a, "vs", b, compare(rows, a, b))
    control = add_full_control(rows)
    print("post-hoc full_mem", round(100 * mean(task_means(control, "full_mem").values()), 2),
          "mean seconds", round(mean(r["arms"]["full_mem"]["seconds"] for r in control), 3))
    print("shared_mem vs full_mem", compare(control, "shared_mem", "full_mem"))
    for k in ("r", "full", "shared"):
        print(k, "edges", sum(r["arms"][k]["edges"] for r in rows),
              "median probe ms", round(1000 * median(r["arms"][k]["probe_s"] for r in rows), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--chart", type=Path)
    args = p.parse_args()
    root = args.root
    records = load_validation(root)
    print("QA overlap with older runs", check_qa(records))
    report(records)
    if args.chart:
        args.chart.parent.mkdir(exist_ok=True, parents=True)
        args.chart.write_text(chart(records), encoding="utf-8")
