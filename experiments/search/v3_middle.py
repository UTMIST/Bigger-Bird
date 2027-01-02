"""Stage X pilot (docs/BUDGET_RD.md): Bigger Bird v3 between the two reads of Search + Re-read, narrowing in two steps.

  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 modal run --detach bigger_bird/runtime/app.py \
    --module experiments.search.v3_middle --args "--part 0/2 --tag pilot"
  python -m experiments.search.v3_middle --report experiments/search/results/v3_middle.jsonl

Arms, each answering from 2,048 tokens that full attention picks out of 16,384 (Stage R's last two steps):
  main       Stage R: search fills the 16,384
  v3         the same search fills 131,072, v3 reads them and its attention keeps the 16,384
  hint_v3    as v3, but it also sees the 2,048 that `main` kept, next to the question, and those stay in the 16,384
  hint_full  as hint_v3, with full attention in place of v3: does v3 itself matter?
Questions: official BABILong at 1M tokens, qa1 to qa5, stories 56 to 71, which earlier stages already used.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import threading
from time import perf_counter

import numpy as np

from bigger_bird.eval import babilong_official as bo
from experiments.search import keyword as kw, reason_loop as loop

WIDE = 131072
OUT = Path("/vol/results/v3_middle")
STORED = Path(__file__).parent / "results/final_runs.json.gz"
JOBS = [("official", "1M", t, i) for i in range(56, 72) for t in bo.TASKS]
HINT = "\n\nPassages found so far that may help with the question:\n"
ARMS = dict(v3=("v3", False), hint_v3=("v3", True), hint_full=("dense", True))


def middle(x, name, mode, hint):
    """One arm after `x.start()`. Returns what each step held; the answer is in `x.arms[name]`."""
    it, main, log = x.item, x.arms["main"]["sel"], x.log[0]
    spent = log["index_s"] + log["search_s"] + (log["fill_s"] + log["probe_s"] + log["keep_s"] if hint else 0)
    body = main[(main >= it.head) & (main < it.tail)]
    seen = np.concatenate([x.tokens(HINT), it.ids[body]]) if hint else np.empty(0, dtype=np.int64)
    wide, a = loop.timed(lambda: kw.in_turn(len(it.ids), it.head, it.tail, x.lists, WIDE, main if hint else ()))
    ids = np.concatenate([it.ids[wide[wide < it.tail]], seen, x.after])
    pair, b = loop.timed(x._probe, x.reader, ids, mode)
    pool, c = loop.timed(loop.keep, it, wide, pair, loop.POOL, body if hint else ())
    pair, d = loop.timed(x._probe, x.reader, it.ids[pool], "dense")
    sel, e = loop.timed(loop.keep, it, pool, pair, loop.READ)
    x.answer(name, sel, spent=spent + a + b + c + d + e)
    return dict(wide=wide, pool=pool, sel=sel, wide_probe_s=b)


class Kept(loop.Loop):
    """Stage R, which also keeps its ranked lists."""

    def start(self):
        super().start()
        self.lists = self.archive.search(self.item.question)[0]     # the same lists again; not charged twice


def evaluate(reader, table, job):
    from experiments.search import final_run as fr
    from experiments.search.wide_read import probe

    _, it, cap, score, rec = fr.load(reader.tok, table, job)
    x = Kept(reader, it, cap, probe, notes_arms=False)
    x.start()
    steps = dict(main=dict(pool=x.log[0]["pool"], sel=x.arms["main"]["sel"]))
    for name, (mode, hint) in ARMS.items():
        steps[name] = middle(x, name, mode, hint)
    arms = {}
    for name, s in steps.items():
        a = x.arms[name]
        arms[name] = dict(response=a["response"], score=float(score(a["response"])), seconds=a["seconds"], n_read=a["n_read"],
                          probe_s=s.get("wide_probe_s"), **{k: fr.holds(it, job, rec, s[k]) for k in ("wide", "pool", "sel") if k in s})
    return fr.rr.plain(dict(name=fr.rr.name_of(job), task=job[2], idx=job[3], n=len(it.ids), question=rec["question"],
                            answer=rec["answer"], arms=arms))


def report(path):
    import gzip
    from experiments.atlas.atlas_report import paired

    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = [json.loads(r) for f in files for r in f.read_text().splitlines()]
    old = {r["name"]: r["response"] for r in json.load(gzip.open(STORED, "rt"))["rows"]}
    print(f"{len(rows)} of {len(JOBS)} questions; main answers as in Stage W: {sum(old[r['name']] == r['arms']['main']['response'] for r in rows)}")
    right = {a: [int(r["arms"][a]["score"]) for r in rows] for a in ("main", *ARMS)}
    for a in right:
        x = [r["arms"][a] for r in rows]
        every = {k: sum(all(y[k]) for y in x) if k in x[0] else "-" for k in ("wide", "pool", "sel")}
        by = "/".join(str(sum(s for s, r in zip(right[a], rows) if r["task"] == t)) for t in bo.TASKS)
        held = [r["arms"][a]["score"] for r in rows if all(r["arms"][a]["sel"])]
        test = "" if a == "main" else "better {} worse {} p={:.2g}".format(*paired(right[a], right["main"]))
        print(f"{a:10s} right {sum(right[a]):3d} ({by})  all evidence in 128K/16K/2K {every['wide']}/{every['pool']}/{every['sel']}, "
              f"right with it {sum(held):.0f}  "
              f"{mean(y['seconds'] for y in x):.2f} s  {test}")
    print("hint_v3 against hint_full: better {} worse {} p={:.2g}".format(*paired(right["hint_v3"], right["hint_full"])))
    return right


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="0/1")
    p.add_argument("--tag", default="pilot")
    p.add_argument("--hard-seconds", type=int, default=850)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        return report(a.report)
    started = perf_counter()
    timer = threading.Timer(a.hard_seconds, os._exit, args=(3,))
    timer.daemon = True
    timer.start()
    import torch
    from experiments.dual_memory.stage_u_run import setup
    from experiments.search import final_run as fr

    torch.set_grad_enabled(False)
    part, parts = map(int, a.part.split("/"))
    path = OUT / a.tag / f"part_{part}of{parts}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(r)["name"] for r in path.read_text().splitlines()} if path.exists() else set()
    reader, table = setup()
    print("check", fr.rr.preflight(reader, table), flush=True)
    evaluate(reader, table, ("official", "1M", "qa1", 48))          # compile and warm up; not kept
    print("ready", round(perf_counter() - started, 1), flush=True)
    for job in JOBS[part::parts]:
        if fr.rr.name_of(job) in done:
            continue
        row = evaluate(reader, table, job)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{perf_counter() - started:.0f}s {row['name']} " + " ".join(
            f"{k}={v['score']:.0f}/{all(v['sel']):d}/{v['seconds']:.1f}s" for k, v in row["arms"].items()), flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
