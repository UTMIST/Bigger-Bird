"""Tables of a Stage V run (experiments/search/reason_run.py), without a GPU.

  python -m experiments.search.reason_report --merge <folder of part_*.json> --set pilot --out <file.json.gz>
  python -m experiments.search.reason_report experiments/search/results/reason_pilot.json.gz
  python -m experiments.search.reason_report experiments/search/results/longbench_v2.json.gz

Merging checks that every question of the set is there once and replaces token positions by what the tables need: how
many tokens a read has and which of the deciding sentences it holds.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.atlas.atlas_report import paired
from experiments.search import reason_run as rr
from experiments.search.lbv2_build import letter

GROUPS = {"BABILong 1M": ("babilong", 1048576), "BABILong 128K": ("babilong", 131072), "RULER 1M": ("ruler", "1048576/chunk_100x2"),
          "LongBench v2": ("lbv2", ""), "RULER 128K": ("ruler", "131072"), "HotpotQA 1M": ("ruler", "1048576/chunk_10x40")}


CEILING = ("story", "story_notes")
PILOT = Path(__file__).parent / "results/reason_pilot.json.gz"
SEEN = {*range(30), 30, 32, 33, 34}             # LongBench v2 questions that the pilot or the development round used


def inside(spans, runs):
    """Whether every position of each list in `spans` lies in the sorted [first, end) `runs`."""
    a = np.array(runs, dtype=np.int64).reshape(-1, 2)
    held = lambda p: bool(len(a)) and (i := np.searchsorted(a[:, 0], p, side="right") - 1) >= 0 and p < a[i, 1]
    return [all(held(p) for p in s) for s in spans]


def slim(row):
    """The row with selections summarised. `key`: does the read hold each sentence that decides the answer?"""
    row = json.loads(json.dumps(row))
    story, key = row.pop("story", None), row.pop("key", None)
    for x in [*row["arms"].values(), *(s for v in row["steps"].values() for s in v)]:
        for name in ("pool", "sel", "fixed"):
            if name in x:
                spans = x.pop(name)
                x[name] = dict(tokens=int(sum(b - a for a, b in spans)))
                if story:
                    x[name]["key"] = inside([story[k] for k in key], spans)
                    x[name]["story"] = round(mean(inside(story, spans)), 4)
    return row


def merge(folder, name):
    parts = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("part_*.json"))]
    rows = {r["name"]: slim(r) for p in parts for r in p["rows"]}
    want = [rr.name_of(j) for j in rr.SETS[name]]
    assert sum(len(p["rows"]) for p in parts) == len(rows), "a question was run twice"
    missing = [n for n in want if n not in rows]
    first = parts[0]
    same = ("model", "embed", "gpu", "torch", "notes", "source", "index")
    assert all(p.get(k) == first.get(k) for p in parts for k in same), "the parts ran different code or settings"
    return dict(set=name, **{k: first.get(k) for k in same},
                checks=[p["check"] for p in parts], seconds=[p["seconds"] for p in parts], missing=missing,
                errors=[e for p in parts for e in p.get("errors", []) if e["name"] not in rows],
                rows=[rows[n] for n in want if n in rows])


def group(row):
    return next(g for g, k in GROUPS.items() if k == (row["kind"], row["where"]))


def arms_of(rows):
    """Arms that every row has, in run order, without BABILong's ceilings."""
    return [a for a in rows[0]["arms"] if a not in CEILING and all(a in r["arms"] for r in rows)]


def scores(rows, arm):
    return [r["arms"][arm]["score"] for r in rows]


def by_group(rows):
    out = defaultdict(list)
    for r in rows:
        out[group(r)].append(r)
    return out


def where_lost(rows, arm, step):
    """Questions by what stopped them: [search missed a deciding sentence, the 2K pick dropped one, read wrong, right]."""
    out = [0, 0, 0, 0]
    for r in rows:
        x = r["arms"][arm]
        pool = step(r)["pool"]
        out[3 if x["score"] == 1 else 0 if not all(pool["key"]) else 1 if not all(x["sel"]["key"]) else 2] += 1
    return out


def decide(rows, one="loop1", two="loop2"):
    """Stage V's rule from docs/BUDGET_RD.md, set before the pilot ran: (gain in points, arm, what to do)."""
    s = {a: 100 * mean(scores(rows, a)) for a in ("main", one, two)}
    gain = max(s[one], s[two]) - s["main"]
    arm = two if s[two] - s[one] > 1.5 else one
    return gain, arm, "keep Stage R" if gain < 3 else "small confirmation run" if gain <= 5 else "run Stage 2"


def interval(rows, arm):
    """95% bootstrap interval of `arm` minus `main`, in points."""
    d = np.array(scores(rows, arm)) - np.array(scores(rows, "main"))
    means = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return 100 * np.percentile(means, [2.5, 97.5])


def decide_longbench(rows):
    """The rule of V.4, set before that run: the loop to run on the other final benchmarks, or None."""
    gain = {a: 100 * (mean(scores(rows, a)) - mean(scores(rows, "main"))) for a in ("loop1", "loop2")}
    passed = [a for a in gain if gain[a] >= 5 - 1e-9]
    return gain, ("loop2" if passed == ["loop2"] or len(passed) == 2 and gain["loop2"] - gain["loop1"] > 1.5 else
                  "loop1" if passed else None)


def longbench(run, pilot):
    """The final LongBench v2 run: V.4's rule on the unseen questions, then all 503 with the pilot's 30."""
    old = {r["idx"]: r for r in pilot["rows"] if r["kind"] == "lbv2"}
    arms, names = ("main", "loop1", "loop2"), ("main", "one round", "two rounds")
    again = [r for r in run["rows"] if r["idx"] in old]
    new = [r for r in run["rows"] if r["idx"] not in old]
    same = sum(r["arms"][a]["response"] == old[r["idx"]]["arms"][a]["response"] for r in again for a in arms)
    print(f"{len(new)} new questions on {run['gpu']}, {sum(run['seconds']):.0f} GPU seconds, {len(run['missing'])} missing, "
          f"{len(run['errors'])} failed\nrepeated pilot questions: {same} of {len(again) * len(arms)} answers are the same\n")
    unseen, whole = [r for r in new if r["idx"] not in SEEN], sorted([*old.values(), *new], key=lambda r: r["idx"])
    line = lambda name, cells: print(f"{name:42s}" + "".join(f"{c:>20s}" for c in cells))
    line("percent right", names)
    score = lambda x, a: f"{100 * mean(scores(x, a)):.1f}"
    line(f"unseen ({len(unseen)})", [score(unseen, a) for a in arms])
    line("  gain, 95% interval", [""] + ["{:+.1f} ({:.1f} to {:.1f})".format(100 * (mean(scores(unseen, a)) - mean(scores(unseen, "main"))),
                                                                             *interval(unseen, a)) for a in arms[1:]])
    line("  better / worse, exact paired p", [""] + ["{}/{} {:.3f}".format(*paired(scores(unseen, a), scores(unseen, "main"))) for a in arms[1:]])
    gain, arm = decide_longbench(unseen)
    print("declared rule:", f"run {arm} on the other final benchmarks" if arm else "drop the loop", "\n")
    line(f"all ({len(whole)})", [score(whole, a) for a in arms])
    for field in ("length", "difficulty", "domain"):
        for value in dict.fromkeys(sorted(x[field] for x in run["index"])):
            x = [r for r in whole if run["index"][r["idx"]][field] == value]
            if x:
                line(f"  {value} ({len(x)})", [score(x, a) for a in arms])
    line("seconds per question", [f"{mean(r['arms'][a]['seconds'] for r in whole):.2f}" for a in arms])
    line("no answer in the official form", [str(sum(letter(r["arms"][a]["response"]) is None for r in whole)) for a in arms])


def same_as_before(rows):
    """(answers of `main` that match the stored Stage R pilot word for word, questions both have)."""
    from experiments.search.wide_report import ARCHIVE
    old = {r["name"]: r["arms"]["dense16"]["response"] for r in json.loads(ARCHIVE.read_text())["rows"]}
    pairs = [(r["arms"]["main"]["response"], old[n]) for r in rows
             if (n := f"{r['where']}_babilong_{r['task']}_{r['idx']}") in old]
    return sum(a == b for a, b in pairs), len(pairs)


def report(run):
    rows = run["rows"]
    print(f"{len(rows)} questions on {run['gpu']}, {sum(run['seconds']):.0f} GPU seconds, {len(run['missing'])} missing")
    print("main repeats the stored Stage R answer on {} of {} shared questions\n".format(*same_as_before(rows)))
    groups, arms = by_group(rows), arms_of(rows)
    line = lambda name, cells: print(f"{name:22s}" + "".join(f"{c:>19s}" for c in cells))
    line("score", [f"{g} ({len(x)})" for g, x in groups.items()] + [f"all ({len(rows)})"])
    for a in arms:
        line(a, [f"{100 * mean(scores(x, a)):.1f}" for x in groups.values()] + [f"{100 * mean(scores(rows, a)):.1f}"])
    bl = [r for r in rows if r["kind"] == "babilong"]
    for a in CEILING:
        if bl:
            line(a, [f"{100 * mean(scores(x, a)):.1f}" if x[0]["kind"] == "babilong" else "-" for x in groups.values()] + ["-"])
    print("\nagainst main: better / worse, exact paired p")
    for a in arms[1:]:
        line(a, ["{}/{} {:.2f}".format(*paired(scores(x, a), scores(x, "main"))) for x in [*groups.values(), rows]])
    for one, two in (("loop1", "loop2"), ("loop1_notes", "loop2_notes")):
        if one in arms and two in arms:
            print("declared rule, {} / {}: gain {:+.1f} points, best arm {}: {}".format(one, two, *decide(rows, one, two)))
    print("\nseconds per question (times main)")
    sec = lambda x, a: mean(r["arms"][a]["seconds"] for r in x)
    for a in arms:
        line(a, [f"{sec(x, a):.2f} ({sec(x, a) / sec(x, 'main'):.2f}x)" for x in [*groups.values(), rows]])
    if not bl:
        return
    print("\nBABILong by task, correct")
    tasks = sorted({r["task"] for r in bl})
    line("", [f"{t} ({sum(r['task'] == t for r in bl)})" for t in tasks])
    for a in [*arms, *CEILING]:
        line(a, [str(int(sum(r["arms"][a]["score"] for r in bl if r["task"] == t))) for t in tasks])
    print("\nBABILong: questions where a read holds every deciding sentence, and what stopped the rest")
    print(f"{'':22s}{'16K read':>12s}{'final read':>12s}   search missed / pick dropped / read wrong / right")
    labels = [v for v in run["notes"]]
    for a in arms:
        variant, _, base = a.rpartition(":")
        loops = bl[0]["steps"][variant or labels[0]]
        k = int(base[4]) if base.startswith("loop") else 0
        if k > len(loops):
            continue
        step = (lambda r, k=k, v=variant or labels[0]: r["steps"][v][k - 1]) if k else (lambda r: r["steps"]["main"][0])
        print(f"{a:22s}{sum(all(step(r)['pool']['key']) for r in bl):>12d}{sum(all(r['arms'][a]['sel']['key']) for r in bl):>12d}   "
              + " / ".join(map(str, where_lost(bl, a, step))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?")
    p.add_argument("--merge")
    p.add_argument("--set", choices=rr.SETS)
    p.add_argument("--out")
    a = p.parse_args()
    if a.merge:
        data = merge(a.merge, a.set)
        if a.out:
            with gzip.open(a.out, "wt") as f:
                json.dump(data, f, ensure_ascii=False)
    else:
        with gzip.open(a.file, "rt") as f:
            data = json.load(f)
    if data["set"] == "longbench":
        with gzip.open(PILOT, "rt") as f:
            longbench(data, json.load(f))
    else:
        report(data)
