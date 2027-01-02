"""Stage Y (docs/BUDGET_RD.md): passage-sparse attention in the first read of Search + Re-read.

  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 modal run --detach bigger_bird/runtime/app.py \
    --module experiments.search.sparse_read --args "--part 0/2 --tag pilot"
  python -m experiments.search.sparse_read --report experiments/search/results/sparse_read.jsonl

The first read takes the 16,384 tokens that search found and keeps 2,048. Only its attention differs between the arms:
  main      Stage R: every token attends to all earlier ones, in the order of the text
  full      the same attention in Stage U's kernel, with the best search hit moved to the front (control for that move)
  sparse1   Stage U's mask: each 512-token passage attends to itself, the header and the passage of the best hit;
            the question, and at least the last 64 tokens, attend to everything
  sparse4   the same, but every passage sees the passages of the four best hits
The pick of the 2,048 and the final read with full attention are `main`'s in every arm.
Questions: official BABILong at 128K and 1M, stories 48 to 71, which earlier stages already used.

With --fresh, only `sparse4` runs, on the other 76 stories of each task (760 questions). `main` answered them in Stage W:
  python -m experiments.search.sparse_read --fresh --report experiments/search/results/sparse_fresh.jsonl
With --other, `sparse4` runs on LongMemEval S (500) and LongBench v2 (503). `sparse_other.py` compares it with `main`.
"""
import argparse
from itertools import zip_longest
import json
import os
from pathlib import Path
import random
from statistics import mean, median
import threading
from time import perf_counter

import numpy as np

from bigger_bird.eval import babilong_official as bo
from experiments.atlas.atlas_blocks import layout
from experiments.search import reason_loop as loop
from experiments.search.v3_middle import STORED, Kept

BLOCK, ROWS = 512, 64                                       # as in Stage U
ARMS = dict(full=("full", 1), sparse1=("sparse", 1), sparse4=("sparse", 4))
OUT = Path("/vol/results/sparse_read")
JOBS = [("official", where, t, i) for i in range(48, 72) for t in bo.TASKS for where in ("128k", "1M")]
FRESH = [("official", where, t, i) for i in (*range(48), *range(72, 100)) for t in bo.TASKS for where in ("128k", "1M")]
OTHER = [("longmem", "s", "longmem", i) for i in range(500)] + [("lbv2", "", "lbv2", i) for i in range(503)]
for jobs in (FRESH, OTHER):
    random.Random(0).shuffle(jobs)                          # so that a part cut short is still a fair sample


def pack(sel, head, suffix, hits, share):
    """Move the passages of the first `share` different `hits` (token positions, best first) to the front.
    Returns (order of `sel`, boundaries for `layout`). With share=1 this is Stage U's `dual_memory.pack`."""
    end = len(sel) - max(ROWS, suffix)
    cuts = [*range(head, end, BLOCK), end]
    blocks = [np.arange(a, b) for a, b in zip(cuts, cuts[1:])]
    at = np.searchsorted(sel, hits)
    top = list(dict.fromkeys((p - head) // BLOCK for p, h in zip(at, hits) if head <= p < end and sel[p] == h))[:share]
    parts = [blocks[k] for k in sorted(top)] + [b for k, b in enumerate(blocks) if k not in top]
    bounds = np.cumsum([head, *map(len, parts)]).tolist()
    return np.concatenate([np.arange(head), *parts, np.arange(end, len(sel))]), bounds[max(1, len(top)):]


def first_read(x, mode, share):
    """Both attention signals of one first read, in the order of the text, and the share of token pairs it compares."""
    it, pool = x.item, x.log[0]["pool"]
    hits = [h[0] for row in zip_longest(*x.lists) for h in row if h][:64]
    order, bounds = pack(pool, it.head, len(it.ids) - it.tail, hits, share)
    got = x.reader.probe(it.ids[pool[order]], bounds, mode)
    pair = np.empty_like(got)
    pair[:, order] = got
    n = len(pool)
    return pair, layout(n, bounds)[1] / (n * (n + 1) / 2) if mode == "sparse" else 1.0


def evaluate(reader, table, job, turn=0):
    from experiments.search import final_run as fr
    from experiments.search.wide_read import probe

    _, it, cap, score, rec = fr.load(reader.tok, table, job)
    x = Kept(reader, it, cap, probe, notes_arms=False)
    x.start()
    log = x.log[0]
    before = log["index_s"] + log["search_s"] + log["fill_s"]
    info = dict(main=dict(probe_s=log["probe_s"], pairs=1.0))
    names = list(ARMS)
    for name in names[turn % 3:] + names[:turn % 3]:        # no arm always goes first
        (pair, pairs), a = loop.timed(first_read, x, *ARMS[name])
        sel, b = loop.timed(loop.keep, it, log["pool"], pair, loop.READ)
        x.answer(name, sel, spent=before + a + b)
        info[name] = dict(probe_s=a, pairs=pairs)
    arms = {k: dict(response=x.arms[k]["response"], score=float(score(x.arms[k]["response"])), seconds=x.arms[k]["seconds"],
                    n_read=x.arms[k]["n_read"], final=fr.holds(it, job, rec, x.arms[k]["sel"]), **v) for k, v in info.items()}
    return fr.rr.plain(dict(name=fr.rr.name_of(job), where=job[1], task=job[2], idx=job[3], n=len(it.ids),
                            first=fr.holds(it, job, rec, log["pool"]), arms=arms))


def evaluate_fresh(reader, table, job, turn=0):
    """`sparse4` alone: the same steps as in `evaluate`, without `main`'s read and answer. Chats go through Stage W's steps."""
    from experiments.search import final_run as fr

    steps, it, cap, score, rec = fr.load(reader.tok, table, job)
    x = steps(reader, it, cap, None, notes_arms=False)
    x.archive, index_s = x.step(steps.archive_of, reader, it)
    (x.lists, asked, more), _ = x.step(x.archive.search, it.question)
    x.pool, _ = x.step(x.archive.fill, x.lists)
    x.log.append(dict(pool=x.pool))
    (x.pair, pairs), probe_s = x.step(first_read, x, *ARMS["sparse4"])
    sel, _ = x.step(x.pick, ())
    x.answer("sparse4", sel)
    arm = x.arms["sparse4"]
    return fr.rr.plain(dict(name=fr.rr.name_of(job), where=job[1], task=job[2], idx=job[3], n=len(it.ids), asked=asked, more=more,
                            first=fr.holds(it, job, rec, x.pool), arms=dict(sparse4=dict(
                                response=arm["response"], score=score and float(score(arm["response"])), seconds=arm["seconds"],
                                n_read=arm["n_read"], final=fr.holds(it, job, rec, sel), probe_s=probe_s, index_s=index_s, pairs=pairs))))


def check(reader, table):
    """The kernel against masked PyTorch attention, on random numbers and on a real short prompt."""
    from experiments.atlas.atlas_blocks import selfcheck
    from experiments.search import final_run as fr

    _, it, *_ = fr.load(reader.tok, table, JOBS[0])
    sel = np.r_[0:it.head + 3000, it.tail:len(it.ids)]
    out = dict(mask_errors=selfcheck())
    for mode, share in ARMS.values():
        order, bounds = pack(sel, it.head, len(it.ids) - it.tail, [it.head + 1100, it.head + 2500, it.head + 600], share)
        a, b = (reader.probe(it.ids[sel[order]], bounds, m) for m in (mode, "oracle" if mode == "sparse" else "dense"))
        out[f"{mode}{share}"] = cosine = [float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(a, b)]
        assert min(cosine) > .98, out
    return out


def report(path):
    import gzip
    from experiments.atlas.atlas_report import paired

    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = [json.loads(r) for f in files for r in f.read_text().splitlines()]
    old = {r["name"]: r["response"] for r in json.load(gzip.open(STORED, "rt"))["rows"]}
    print(f"{len(rows)} of {len(JOBS)} questions; main answers as in Stage W: {sum(old[r['name']] == r['arms']['main']['response'] for r in rows)}")
    out = {}
    for where in ("128k", "1M", "both"):
        x = [r for r in rows if where in (r["where"], "both")]
        if not x:
            continue
        print(f"\n{where}: {len(x)} questions, search found all evidence on {sum(all(r['first']) for r in x)}")
        flags = {a: ([int(r["arms"][a]["score"]) for r in x], [int(all(r["arms"][a]["final"])) for r in x]) for a in ("main", *ARMS)}
        for a, (right, held) in flags.items():
            y = [r["arms"][a] for r in x]
            by = "/".join(str(sum(s for s, r in zip(right, x) if r["task"] == t)) for t in bo.TASKS)
            test = "" if a == "main" else "  right +{} -{} p={:.2g}".format(*paired(right, flags["main"][0])) + "  kept +{} -{} p={:.2g}".format(
                *paired(held, flags["main"][1]))
            if where == "both" and a != "main":             # a story appears at both lengths, so it counts once here
                net = {}
                for r, h, m in zip(x, held, flags["main"][1]):
                    net[r["task"], r["idx"]] = net.get((r["task"], r["idx"]), 0) + h - m
                test += "  kept, by story +{} -{} p={:.2g}".format(*paired([v > 0 for v in net.values()], [v < 0 for v in net.values()]))
            print(f"{a:8s} right {sum(right):3d} ({by})  all evidence kept {sum(held):3d}  pairs {100 * mean(v['pairs'] for v in y):5.1f}%  "
                  f"first read {1000 * median(v['probe_s'] for v in y):.0f} ms  total {mean(v['seconds'] for v in y):.2f} s{test}")
            out[where, a] = sum(right), sum(held)
    return out


def interval(net, n, draws=20000):
    """95% interval of the mean difference in points, drawing whole stories again."""
    x = np.array(list(net.values()), dtype=float)
    means = x[np.random.default_rng(0).integers(0, len(x), (draws, len(x)))].sum(1) / n * 100
    return [round(float(v), 1) for v in np.percentile(means, (2.5, 97.5))]


def report_fresh(path):
    """`sparse4` against `main`'s stored Stage W answers, on the new stories and then on all 100 of each task."""
    import gzip
    from experiments.atlas.atlas_report import paired

    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = [json.loads(r) for f in files for r in f.read_text().splitlines()]
    old = {r["name"]: r for r in json.load(gzip.open(STORED, "rt"))["rows"]}
    want = {f"official_{w}_{t}_{i}" for _, w, t, i in FRESH}
    got = [r["name"] for r in rows]
    assert len(set(got)) == len(got) and set(got) <= want
    print(f"{len(rows)} of {len(FRESH)} new questions; same search as in Stage W on "
          f"{sum(r['first'] == old[r['name']]['first'] and r['more'] == old[r['name']]['more'] for r in rows)}")
    seen = [json.loads(r) for r in (STORED.parent / "sparse_read.jsonl").read_text().splitlines()]
    out = {}
    for name, x in (("new", rows), ("all", rows + seen)):
        for where in ("128k", "1M", "both"):
            y = [r for r in x if where in (r["where"], "both")]
            line = f"{name} {where:4s} n={len(y):4d}"
            for what, new, base in (("right", lambda r: int(r["arms"]["sparse4"]["score"]), lambda r: int(old[r["name"]]["score"])),
                                    ("kept", lambda r: int(all(r["arms"]["sparse4"]["final"])), lambda r: int(all(old[r["name"]]["final"])))):
                a, b, net = [new(r) for r in y], [base(r) for r in y], {}
                for r, u, v in zip(y, a, b):
                    net[r["task"], r["idx"]] = net.get((r["task"], r["idx"]), 0) + u - v
                by_story = paired([v > 0 for v in net.values()], [v < 0 for v in net.values()])
                line += (f" | {what} {sum(a)} against {sum(b)}, +{paired(a, b)[0]} -{paired(a, b)[1]} p={paired(a, b)[2]:.2g}, by story "
                         f"+{by_story[0]} -{by_story[1]} p={by_story[2]:.2g}, {interval(net, len(y))} points")
                out[name, where, what] = sum(a), sum(b)
            print(line)
        by = {t: [(sum(int(f(r)) for r in x if r["task"] == t)) for f in (lambda r: r["arms"]["sparse4"]["score"],
                                                                         lambda r: old[r["name"]]["score"])] for t in bo.TASKS}
        print(f"     by task, sparse4 against main: {by}")
    for where in ("128k", "1M"):
        y = [r for r in rows if r["where"] == where]
        if y:
            print(f"{where}: {mean(r['arms']['sparse4']['seconds'] for r in y):.2f} s against {mean(old[r['name']]['seconds'] for r in y):.2f}, "
                  f"pairs {100 * mean(r['arms']['sparse4']['pairs'] for r in y):.1f}%")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="0/1")
    p.add_argument("--tag", default="pilot")
    p.add_argument("--hard-seconds", type=int, default=850)
    p.add_argument("--report", type=Path)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--other", action="store_true")
    a = p.parse_args()
    if a.report:
        return (report_fresh if a.fresh else report)(a.report)
    jobs, run = (OTHER, evaluate_fresh) if a.other else (FRESH, evaluate_fresh) if a.fresh else (JOBS, evaluate)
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
    todo = [(k, j) for k, j in enumerate(jobs) if k % parts == part and fr.rr.name_of(j) not in done]

    def ahead():                                            # the first read of a file on the volume is slow
        from experiments.search.lbv2_build import CACHE
        for _, (kind, where, t, i) in todo:
            stem = dict(official=fr.CACHE / f"babilong_{where}" / f"{t}_{i}", longmem=fr.CACHE / "longmem" / str(i), lbv2=CACHE / str(i))[kind]
            for end in (".pkl",) if kind == "longmem" else (".npz", ".json"):
                stem.with_suffix(end).read_bytes()

    threading.Thread(target=ahead, daemon=True).start()
    reader, table = setup()
    print("check", fr.rr.preflight(reader, table), check(reader, table), flush=True)
    for turn in range(3):                                   # compile and warm up; not kept
        run(reader, table, ("official", "128k", "qa1", 48), turn)
    if a.other:
        run(reader, table, ("longmem", "s", "longmem", 0))
    print("ready", round(perf_counter() - started, 1), flush=True)
    failed = 0                                              # in a row: one bad document must not stop the rest
    for k, job in todo:
        try:
            row = run(reader, table, job, k)
        except Exception as e:
            failed += 1
            print("FAILED", fr.rr.name_of(job), repr(e)[:300], flush=True)
            if failed == 3:
                raise
            continue
        failed = 0
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{perf_counter() - started:.0f}s {row['name']} n={row['n']} " + " ".join(
            f"{k}={v['score']}/{v['final']}/{1000 * v['probe_s']:.0f}ms" for k, v in row["arms"].items()), flush=True)
    print("complete", round(perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    main()
