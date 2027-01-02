"""Tables of Stage W, the final benchmark runs of the main method (docs/BUDGET_RD.md), without a GPU.

  python -m experiments.search.final_report                       every table, from the files in results/
  python -m experiments.search.final_report --merge <folder>      results/final_runs.json.gz from the parts of final_run.py
  python -m experiments.search.final_report --published <folder>  results/babilong_published.json from the answers that the
                                                                  BABILong authors published (RMT-team/babilong_evals)

Merging checks that every question ran exactly once with the same code, and keeps answers, evidence, times and memory. The
token positions of every read stay in the parts on the Modal volume.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from bigger_bird.eval import babilong_official as bo
from experiments.atlas.atlas_report import interval, paired
from experiments.search import longmem_judge as lj, reason_run as rr

RESULTS = Path(__file__).parent / "results"
RUNS, PUBLISHED, MARKS = RESULTS / "final_runs.json.gz", RESULTS / "babilong_published.json", RESULTS / "longmem_judged.json"
STAGE_U = [Path(__file__).parents[1] / f"dual_memory/results/stage_u_20261230/validation_{k}.json.gz" for k in "ab"]
SISTER = "nvidia/Llama-3.1-8B-UltraLong-1M-Instruct"        # full attention, the 1M version of our model
LENGTHS = (131072, 262144, 524288, 1048576, 2097152)        # RULER
OURS = "Search + Re-read (ours)"
CHOSEN = range(48, 72)                                      # BABILong stories that chose or first tested the method
REFUSED = "Refused to answer"                               # Gemini 1.5 Pro's service did; the authors leave those questions out
# Averages of qa1 to qa5 that have no published answers, in whole percents, read off the authors' table
# (github.com/booydar/babilong, images/babilong_evals_all.png). The first one searches, the others were trained on each task.
TABLE = {"Llama 3 ChatQA 1.5 8B + RAG": {"128k": 45, "512k": 42, "1M": 39}, "ARMT 137M, trained on the tasks": {"128k": 97, "512k": 95, "1M": 93},
         "RMT 137M, trained on the tasks": {"128k": 59, "512k": 46, "1M": 43}, "Mamba 130M, trained on the tasks": {"128k": 93}}
SIZES = {"128k": "128K", "131072": "128K", "262144": "256K", "524288": "512K", "1048576": "1M", "1M": "1M", "2097152": "2M",
         "4194304": "4M"}
percent = lambda x: 100 * mean(x)


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


def line(name, cells, width=9):
    """One row of a table. With width 0, columns are 9 wide and the last one 28."""
    for k, c in enumerate(cells := list(cells)):
        cells[k] = f"{c if isinstance(c, str) else format(c, '.1f'):>{width or (28 if k == len(cells) - 1 else 9)}s}"
    print(f"{name:47s}" + "".join(cells))


def wanted():
    """Names of the new questions, in the order of the tables. final_run.py shuffles the same list."""
    return [rr.name_of(j) for j in [("official", w, t, i) for w in ("128k", "1M") for t in bo.TASKS for i in range(100)]
            + [("ruler", f"{n}/chunk_200x8", t, i) for n in LENGTHS for t in rr.RULER for i in range(8)]
            + [("longmem", "s", "longmem", i) for i in range(500)]]


def merge(folder):
    parts = [(json.loads(p.read_text()), [json.loads(x) for x in p.with_suffix(".jsonl").read_text().splitlines()])
             for p in sorted(Path(folder).glob("part_*.json"))]
    first, every = parts[0][0], [r for _, x in parts for r in x]
    same = ("model", "embed", "gpu", "torch", "source")
    assert all(p[k] == first[k] for p, _ in parts for k in same), "the parts ran different code or settings"
    rows = {r["name"]: {k: v for k, v in r.items() if k not in ("sel", "pool", "story")} for r in every}
    assert len(rows) == len(every), "a question ran twice"
    names = wanted()
    return dict(**{k: first[k] for k in same}, checks=[p["check"] for p, _ in parts], seconds=[p["seconds"] for p, _ in parts],
                missing=[n for n in names if n not in rows], errors=[e for p, _ in parts for e in p["errors"] if e["name"] not in rows],
                repeated=[r for n, r in rows.items() if n not in set(names)], rows=[rows[n] for n in names if n in rows])


def published(folder):
    """{model: {length: {task: 1, 0 or - for each question}}} with the official scorer, where - is a refusal, and a hash of each
    question list. Gemini 1.5 Pro has one list in another order, so that task cannot be compared question by question."""
    files = defaultdict(dict)
    for f in Path(folder).rglob("qa*.csv"):
        task, length = f.stem.split("_")[:2]
        with f.open() as x:
            files[length, task][f"{f.parts[-3]}/{f.parts[-2]}"] = list(csv.DictReader(x))
    out, asked, reordered = defaultdict(lambda: defaultdict(dict)), {}, set()
    for (length, task), x in sorted(files.items()):
        pairs = {m: [(r["question"].strip(), r["target"].strip()) for r in rows] for m, rows in x.items()}
        assert all(sorted(q) == sorted(pairs[SISTER]) for q in pairs.values()), f"{length} {task}: other questions"
        asked[f"{length} {task}"] = digest(pairs[SISTER])
        reordered |= {f"{m} {length} {task}" for m, q in pairs.items() if q != pairs[SISTER]}
        for m, rows in x.items():
            out[m][length][task] = "".join("-" if r["output"] == REFUSED else str(int(bo.correct(
                task, r["target"], r["output"] or "", r["question"]))) for r in rows)
    return dict(source="huggingface.co/datasets/RMT-team/babilong_evals, revision 0121bf5", asked=asked, reordered=sorted(reordered), models=out,
                table=TABLE)


def score(flags):
    """Percent right of a string of 1, 0 and -, without the refusals."""
    return 100 * flags.count("1") / (len(flags) - flags.count("-"))


def digest(pairs):
    return hashlib.sha256("\n".join(f"{q.strip()}|{a.strip()}" for q, a in pairs).encode()).hexdigest()


def repeats(rows):
    """[(name, same words as the stored answer of the earlier run?)] for every question an earlier run has."""
    old = {r["name"]: r["arms"]["main"]["response"] for f in ("reason_pilot", "longbench_v2") for r in read(RESULTS / f"{f}.json.gz")["rows"]}
    old |= {f"ruler_4194304_chunk_200x8_{r['task']}_{r['idx']}": r["arms"]["r"]["response"] for f in STAGE_U for r in read(f)["rows"]}
    chats = {r["qid"]: x for m, r, x in lj.earlier() if m == "prf16k_u2k"}
    return [(r["name"], r["response"] == x) for r in rows if (x := old.get(r["name"], chats.get(r.get("qid")))) is not None]


def tasks_of(rows, key="task"):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


def babilong(rows, others):
    """Our scores next to the published ones, with an exact paired test against every model on the questions it answered in the
    same order. Returns {length: our tasks, the others' tasks, (better, worse, p) against the sister model, all and unseen}."""
    print("\nBABILong, official prompts and scorer: percent right (average of qa1 to qa5)")
    unseen, out = [i for i in range(100) if i not in CHOSEN], {}
    for where in ("128k", "1M"):
        mine = tasks_of(r for r in rows if r["kind"] == "official" and r["where"] == where)
        if not mine:
            continue
        for t, x in mine.items():
            x.sort(key=lambda r: r["idx"])
            assert digest((r["question"], r["answer"]) for r in x) == others["asked"][f"{where} {t}"], "not the published questions"
        flags = {OURS: {t: "".join(str(int(r["score"])) for r in mine[t]) for t in bo.TASKS}}
        flags |= {m: x[where] for m, x in others["models"].items() if where in x}
        table = {m: [score(x[t]) for t in bo.TASKS] for m, x in flags.items()}

        def test(m, keep):
            pairs = [(flags[OURS][t][i], flags[m][t][i]) for t in bo.TASKS if f"{m} {where} {t}" not in others["reordered"] for i in keep]
            return paired(*zip(*((int(a), int(b)) for a, b in pairs if b != "-")))
        print(f"\n{SIZES[where]} tokens")
        line("", [*bo.TASKS, "average", "ours better / worse, p"], 0)
        for m, x in sorted(table.items(), key=lambda kv: (kv[0] != OURS, -mean(kv[1]))):
            line(m, [*x, mean(x), "" if m == OURS else "{} / {}, {:.2g}".format(*test(m, range(100)))], 0)
        for m, x in others["table"].items():
            if where in x:
                line(f"{m} (rounded)", [*"-----", float(x[where]), ""], 0)
        rest = test(SISTER, unseen)
        print("against {}: {:+.1f} points (95% {:+.1f} to {:+.1f})".format(
            SISTER.split("/")[1], mean(table[OURS]) - mean(table[SISTER]), *interval(*test(SISTER, range(100))[:2], 500)))
        print("without stories {} to {}: {:.1f} against {:.1f}, {} better, {} worse, p = {:.2g}".format(
            CHOSEN[0], CHOSEN[-1], *(mean(score("".join(flags[m][t][i] for i in unseen)) for t in bo.TASKS) for m in (OURS, SISTER)), *rest))
        line("stopped by: search / 2K pick / reading / right", ["{}/{}/{}/{}".format(*lost(mine[t])) for t in bo.TASKS], 13)
        out[where] = dict(tasks=table, paired=test(SISTER, range(100)), unseen=rest)
    return out


def lost(rows):
    """Questions by what stopped them: a deciding sentence not in the first read, not in the final one, read wrong, none."""
    out = [0, 0, 0, 0]
    for r in rows:
        out[3 if r["score"] == 1 else 0 if not all(r["first"]) else 1 if not all(r["final"]) else 2] += 1
    return out


def ruler(rows, longest):
    """`longest`: Stage U's rows, the same 13 tasks at 4M tokens with the same method, seed and chunk."""
    print("\nRULER, official prompts and scorer: percent of the reference answers found (8 questions a task)")
    table = {}
    for r in rows:
        if r["kind"] == "ruler" and r["where"].endswith("chunk_200x8") and not r["where"].startswith("4194304"):
            table.setdefault(r["where"].split("/")[0], defaultdict(list))[r["task"]].append(r["score"])
    table = {k: table[k] for k in sorted(table, key=int)}
    table["4194304"] = defaultdict(list)
    for r in longest:
        table["4194304"][r["task"]].append(r["arms"]["r"]["score"])
    line("", [SIZES[k] for k in table])
    for t in rr.RULER:
        line(t, [percent(x[t]) if x[t] else "-" for x in table.values()])
    every = {k: mean(percent(x[t]) for t in rr.RULER if x[t]) for k, x in table.items()}
    line("average of 13 tasks", every.values())
    line("  95% interval", ["{:.0f}-{:.0f}".format(*spread([x[t] for t in rr.RULER if x[t]])) for x in table.values()])
    line("  without cwe and fwe (counting words)", [mean(percent(x[t]) for t in rr.RULER if x[t] and t not in ("cwe", "fwe")) for x in table.values()])
    line("questions", [str(sum(map(len, x.values()))) for x in table.values()])
    return every


def spread(tasks):
    """95% bootstrap interval of the average over tasks, drawing questions inside each task."""
    rng = np.random.default_rng(0)
    return np.percentile(100 * np.mean([np.array(x)[rng.integers(0, len(x), (4000, len(x)))].mean(1) for x in tasks], axis=0), [2.5, 97.5])


def longmem(rows, marks):
    """The judge's marks: overall, by type, for unanswerable questions, and against the stored earlier answers."""
    rows = [r for r in rows if r["kind"] == "longmem"]
    right = lambda r, answer: lj.yes(marks[lj.key_of(r["qid"], answer)])
    mine = {r["qid"]: right(r, r["response"]) for r in rows}
    types, before = tasks_of(rows, "type"), defaultdict(dict)
    for m, r, x in lj.earlier():
        before[m][r["qid"]] = right(r, x)
    print(f"\nLongMemEval S, official prompts, judge {'/'.join({m['judge'] for m in marks.values()})}: percent right ({len(rows)} questions)")
    for t, x in types.items():
        line(f"{t} ({len(x)})", [percent(mine[r["qid"]] for r in x)])
    seen = set().union(*before.values())
    out = dict(all=percent(mine.values()), types=mean(percent(mine[r["qid"]] for r in x) for x in types.values()),
               abstention=percent(mine[r["qid"]] for r in rows if r["abs"]), new=percent(v for q, v in mine.items() if q not in seen))
    line("all", [out["all"]])
    line("average of the six types", [out["types"]])
    line(f"unanswerable ones only ({sum(r['abs'] for r in rows)})", [out["abstention"]])
    line(f"not used by any earlier run ({len(mine.keys() - seen)})", [out["new"]])
    held = [(r["first"], r["final"]) for r in rows if r["first"] is not None]
    print("share of the evidence in the first read {:.1f}%, in the final read {:.1f}%".format(*(percent(x) for x in zip(*held))))
    print("\nearlier answers, marked in the same batch: questions, percent right, ours on them, ours better / worse, p")
    for m, x in before.items():
        wins, losses, p = paired([mine[q] for q in x], list(x.values()))
        out[m] = (percent(x.values()), percent(mine[q] for q in x), wins, losses, p)
        line((lj.STAGE_H | lj.STAGE_R)[m], [str(len(x)), *out[m][:2], f"{wins} / {losses}, {p:.2g}"], 0)
    return out


def agreement(marks):
    """The judge against the grades by hand of Stages H and R: {question type: [same, only the judge says right, only we do]}."""
    out = defaultdict(lambda: [0, 0, 0])
    for r, x, hand in lj.by_hand():
        judge = lj.yes(marks[lj.key_of(r["qid"], x)])
        for name in ("unanswerable" if r["abs"] else r["type"], "all"):
            out[name][0 if judge == hand else 1 if judge else 2] += 1
    print("\nthe judge against our grades by hand, on the earlier answers")
    line("", ["answers", "same, %", "judge yes", "hand yes"], 11)
    for name in sorted(out, key=lambda k: (k == "all", k)):
        x = out[name]
        line(name, [str(sum(x)), 100 * x[0] / sum(x), str(x[1]), str(x[2])], 11)
    return dict(out)


def growth(rows):
    """Mean seconds of one question, from token ids to the full answer, and the peak GPU memory of any."""
    print("\nseconds per question (index included) and peak GPU memory")
    line("", ["questions", "tokens", "index", "the rest", "all", "median", "peak GB"], 11)
    groups = defaultdict(list)
    for r in rows:
        groups[{"official": "BABILong", "ruler": "RULER", "longmem": "LongMemEval"}.get(r["kind"], r["kind"]),
               SIZES.get(r["where"].split("/")[0], "")].append(r)
    order = list(dict.fromkeys(SIZES.values()))
    out = {}
    for (name, size), x in sorted(groups.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1]) if kv[0][1] else 0)):
        if name in ("BABILong", "RULER", "LongMemEval"):
            total, index = [r["seconds"] for r in x], [r["steps"]["index_s"] for r in x]
            out[name, size] = mean(total)
            line(f"{name} {size}", [str(len(x)), f"{mean(r['n'] for r in x):,.0f}", f"{mean(index):.2f}", f"{mean(total) - mean(index):.2f}",
                                    f"{mean(total):.2f}", f"{median(total):.2f}", f"{max(r['peak_gb'] for r in x):.1f}"], 11)
    return out


def report(run, others, longest, marks):
    rows = run["rows"]
    print(f"{len(rows)} new answers on {run['gpu']}, {sum(run['seconds']):,.0f} GPU seconds, {len(run['missing'])} missing, "
          f"{len(run['errors'])} failed")
    same = repeats(run["repeated"] + rows)
    print(f"the same words as an earlier run: {sum(ok for _, ok in same)} of {len(same)}", *(f"\n  differs: {n}" for n, ok in same if not ok))
    babilong(rows, others)
    ruler(rows, longest)
    if marks:
        longmem(rows, marks)
        agreement(marks)
    growth(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merge", type=Path)
    p.add_argument("--published", type=Path)
    a = p.parse_args()
    if a.published:
        PUBLISHED.write_text(json.dumps(published(a.published), indent=1, sort_keys=True))
    if a.merge:
        with gzip.open(RUNS, "wt") as f:
            json.dump(merge(a.merge), f, ensure_ascii=False)
    if not a.published:
        report(read(RUNS), read(PUBLISHED), [r for f in STAGE_U for r in read(f)["rows"]], read(MARKS) if MARKS.exists() else None)


if __name__ == "__main__":
    main()
