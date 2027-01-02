"""Stage Y.4 (docs/BUDGET_RD.md): `sparse4` against the stored answers of `main` on LongMemEval S and LongBench v2, without a GPU.

  python -m experiments.search.sparse_other --batch .local/batch.json        the LongMemEval answers for longmem_judge.py --mark
  python -m experiments.search.sparse_other                                  every table, from the files in results/

The batch holds both methods' answers in random order, without saying which is which. An answer that is word for word the one of
`main` keeps the mark from Stage W. `main`'s new marks only show how often the judge repeats itself.
"""
import argparse
import json
from pathlib import Path
import random
from statistics import mean

from experiments.atlas.atlas_report import interval, paired
from experiments.search import final_report as fp, longmem_judge as lj, reason_run as rr, sparse_read as sr

RESULTS = Path(__file__).parent / "results"
ROWS, MARKS = RESULTS / "sparse_other.jsonl", RESULTS / "sparse_other_judged.json"
MARGIN = 10                                                 # fewer right that Y.4 allows, on each benchmark


def stored():
    """{name: `main`'s row of Stage W or V} and the labels of LongBench v2, by position."""
    out = {r["name"]: r for r in fp.read(fp.RUNS)["rows"] if r["kind"] == "longmem"}
    whole = fp.read(RESULTS / "longbench_v2.json.gz")
    for r in fp.read(RESULTS / "reason_pilot.json.gz")["rows"] + whole["rows"]:
        if r["kind"] == "lbv2":
            out[r["name"]] = {**r, **r["arms"]["main"], "more": r["steps"]["main"][0]["more"]}
    return out, whole["index"]


def load(path=ROWS):
    """[(`sparse4`'s row, `main`'s)] of every question, by benchmark."""
    rows, (old, index) = [json.loads(x) for x in path.read_text().splitlines()], stored()
    names = [r["name"] for r in rows]
    assert len(set(names)) == len(names) and set(names) == {rr.name_of(j) for j in sr.OTHER}, "questions are missing or ran twice"
    both = [(r, old[r["name"]]) for r in sorted(rows, key=lambda r: r["idx"])]
    assert all(a["n"] == b["n"] for a, b in both), "another prompt"
    return {k: [x for x in both if x[0]["task"] == k] for k in ("longmem", "lbv2")}, index


def batch(pairs):
    """{key: judge's message} of both methods' answers, in random order."""
    todo = {lj.key_of(m["qid"], a): lj.prompt(m["type"], m["question"], str(m["answer"]), a, m["abs"])
            for r, m in pairs for a in (r["arms"]["sparse4"]["response"], m["response"])}
    keys = sorted(todo)
    random.Random(0).shuffle(keys)
    return {k: todo[k] for k in keys}


def compare(name, new, old):
    """One line of a table: percent right, better / worse and the exact paired p."""
    wins, losses, p = paired(new, old)
    print(f"{name:42s}{len(new):5d}{100 * mean(new):9.1f}{100 * mean(old):9.1f}   {wins:3d} / {losses:<3d} p = {p:.2g}")
    return sum(new), sum(old), wins, losses, p


def verdict(new, old):
    a, b, wins, losses, _ = compare("all", new, old)
    low, high = interval(wins, losses, len(new))
    print(f"right: {a} against {b}, {100 * (a - b) / len(new):+.1f} points (95% {low:+.1f} to {high:+.1f})")
    print("declared rule:", "passes" if a >= b - MARGIN else "fails", f"(at most {MARGIN} fewer)")
    return a, b


def checks(pairs):
    print(f"the same search as `main`: {sum(r['more'] == m['more'] for r, m in pairs)} of {len(pairs)}, the same answer word for word: "
          f"{sum(r['arms']['sparse4']['response'] == m['response'] for r, m in pairs)}")
    arm = [r["arms"]["sparse4"] for r, _ in pairs]
    print(f"token pairs compared in the first read {100 * mean(x['pairs'] for x in arm):.1f}%, seconds {mean(x['seconds'] for x in arm):.2f} "
          f"against {mean(m['seconds'] for _, m in pairs):.2f} (another run)")


def longmem(pairs, marks, before):
    """`marks`: the judge's new batch. `before`: Stage W's marks, which count for every answer of `main`."""
    print(f"\nLongMemEval S, official prompts, judge {'/'.join({m['judge'] for m in marks.values()})}\n{'':42s}    n  sparse4     main   better / worse")
    key = lambda r, m: lj.key_of(m["qid"], r["arms"]["sparse4"]["response"])
    again = [(lj.yes(before[k]), lj.yes(marks[k])) for r, m in pairs if (k := lj.key_of(m["qid"], m["response"])) in marks]
    new = [lj.yes(before.get(key(r, m)) or marks[key(r, m)]) for r, m in pairs]
    old = [lj.yes(before[lj.key_of(m["qid"], m["response"])]) for _, m in pairs]
    groups = {t: [m["type"] == t for _, m in pairs] for t in dict.fromkeys(m["type"] for _, m in pairs)}
    groups["no answer in the chats"] = [m["abs"] for _, m in pairs]
    for name, on in groups.items():
        compare(name, [v for v, k in zip(new, on) if k], [v for v, k in zip(old, on) if k])
    out = verdict(new, old)
    checks(pairs)
    held = [(r["first"], r["arms"]["sparse4"]["final"], m["first"], m["final"]) for r, m in pairs if m["final"] is not None]
    print(f"the same evidence in the first read: {sum(abs(a - c) < 1e-3 for a, _, c, _ in held)} of {len(held)}")
    print("share of the evidence, {} questions: first read {:.1f}%, final read {:.1f}% against {:.1f}%".format(
        len(held), *(100 * mean(x[k] for x in held) for k in (0, 1, 3))))
    print("more evidence in the final read / less: {} / {}, p = {:.2g}".format(*paired(*zip(*((round(b, 3), round(d, 3)) for _, b, _, d in held)))))
    print(f"the judge on `main`'s answers a second time: the same mark on {sum(a == b for a, b in again)} of {len(again)}, "
          f"{sum(a for a, _ in again)} right before and {sum(b for _, b in again)} now")
    return out


def longbench(pairs, index):
    print(f"\nLongBench v2, official prompt without reasoning\n{'':42s}    n  sparse4     main   better / worse")
    new, old = [int(r["arms"]["sparse4"]["score"]) for r, _ in pairs], [int(m["score"]) for _, m in pairs]
    for field in ("length", "difficulty", "domain"):
        for value in sorted({x[field] for x in index}):
            on = [index[r["idx"]][field] == value for r, _ in pairs]
            compare(value, [v for v, k in zip(new, on) if k], [v for v, k in zip(old, on) if k])
    out = verdict(new, old)
    checks(pairs)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=Path)
    p.add_argument("--rows", type=Path, default=ROWS)
    a = p.parse_args()
    pairs, index = load(a.rows)
    if a.batch:
        a.batch.write_text(json.dumps(todo := batch(pairs["longmem"])))
        return print(len(todo), "answers to mark")
    longbench(pairs["lbv2"], index)
    longmem(pairs["longmem"], fp.read(MARKS), fp.read(fp.MARKS))


if __name__ == "__main__":
    main()
