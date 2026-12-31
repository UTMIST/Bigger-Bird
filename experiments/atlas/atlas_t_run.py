"""Paired Stage T runs. One synchronized, unbatched call per question and arm."""

import argparse
import gzip
import hashlib
import json
import random
import time
from itertools import islice
from pathlib import Path

import numpy as np

from experiments.atlas.atlas import (
    FINAL_MAX, PROBE_MAX, ROOT, answer_batch, load, metrics, prompt, routes,
)
from experiments.atlas.atlas_blocks import attention_scores, boundaries, selfcheck
from experiments.atlas.atlas_index import CORPUS, DEV, questions
from experiments.atlas.atlas_t import WIDTH, select, shared_first
from experiments.atlas.atlas_t_probe import setup
from bigger_bird.runtime.model_config import NEMOTRON4M_ID, REVISIONS, model_metadata

PILOT = range(128)
FRESH = range(384, 896)
ANCHOR = range(896, 1408)
ORDER_SEED = 20261230
SOURCES = (
    "experiments/atlas/atlas_t.py", "experiments/atlas/atlas_t_run.py", "experiments/atlas/atlas_t_probe.py",
    "experiments/atlas/atlas_blocks.py", "experiments/atlas/atlas.py", "experiments/atlas/atlas_pair.py",
    "experiments/atlas/atlas_index.py", "experiments/atlas/atlas_t_index.py", "experiments/search/keyword.py",
    "bigger_bird/attention/lean_prefill.py", "bigger_bird/kernels/article_flash.py",
)


def arms(split, budget):
    common = ["lexical8", "guided2"]
    if split == "dev":
        return common + [f"{m}{b}" for b in (4, 6) for m in ("text", "full", "sparse")] + ["dense6"]
    last = "anchor" if split == "anchor" else "neutral"
    return common + [f"{m}{budget}" for m in ("text", "full", "sparse", last)]


def fresh_questions(indices=FRESH):
    """Check identity against the pinned split and all earlier IDs before scoring."""
    rows = list(islice(questions(), indices.stop))
    assert len(rows) == indices.stop
    old, new = rows[:indices.start], rows[indices.start:]
    assert len({q["id"] for q in new}) == len(new)
    assert {q["id"] for q in old}.isdisjoint(q["id"] for q in new)
    return rows


def check_index(info, indices=FRESH):
    assert tuple(info["corpus"]) == CORPUS and tuple(info["validation"]) == DEV
    assert info["model"] == NEMOTRON4M_ID
    assert info["args"]["start"] == indices.start
    assert info["args"]["count"] == info["completed"] == len(indices)
    assert (info["docs"], info["tokens"]) == (5_233_329, 371_331_537)


def cached(src, indices):
    qs = fresh_questions(indices)
    for start in indices[::32]:
        with gzip.open(src / f"{start:04d}.jsonl.gz", "rt") as f:
            for i, line in zip(range(start, start + 32), f, strict=True):
                item = json.loads(line)
                assert all(item[k] == v for k, v in qs[i].items())
                for k in ("docs", "links"):
                    item[k] = {int(j): v for j, v in item[k].items()}
                yield i, item


def one(model, tok, arm, question, docs, links, first):
    """Clock begins after CPU retrieval and ends after decoding (except neutral)."""
    from torch.cuda import synchronize

    synchronize()
    start = time.perf_counter()
    ids, result = select(model, tok, question, docs, links, first, arm)
    seq, used, _ = prompt(tok, question, docs, ids, FINAL_MAX)
    synchronize()
    middle = time.perf_counter()
    if not arm.startswith("neutral"):
        result["response"], = answer_batch(model, tok, [seq])
    synchronize()
    end = time.perf_counter()
    result.update(ids=list(used), tokens=len(seq), selection_ms=1000 * (middle - start),
                  ms=1000 * (end - start))
    return result


def grade(i, item, results):
    """Score only what fit in the actual reader prompt, after all routing is done."""
    docs = item["docs"]
    pages = set(item["first"])
    for result in results.values():
        pages.update(result["ids"])
        titles = {docs[j][0] for j in result["ids"]}
        result["both"] = int(set(item["support"]) <= titles)
        if "response" in result:
            result["em"], result["f1"] = metrics(result["response"], item["answer"])
    fields = ("id", "question", "kind", "support", "answer", "first", "bm25_s", "expand_s")
    return dict(i=i, **{k: item[k] for k in fields}, arms=results,
                pages={j: [docs[j][0], *docs[j][2:]] for j in sorted(pages)})


def check_baseline(tok, item, ids):
    """Verify the faster lexical-only implementation outside the latency clock."""
    q, docs = item["question"], item["docs"]
    seq, starts, off = prompt(tok, q, docs, item["first"], PROBE_MAX)
    flat = np.ones(len(seq))
    ref = routes(q, docs, item["links"], starts, off, flat, flat)[0]["lexical"]
    assert list(prompt(tok, q, docs, ref, FINAL_MAX)[1]) == ids


def preflight(model, tok, item, anchor=False):
    """Numerical checks on a seen question, never on the validation slice."""
    errors = selfcheck()
    seq, starts, off = prompt(tok, item["question"], item["docs"], item["first"][:WIDTH], PROBE_MAX)
    b = boundaries(item["docs"], starts, off)
    cosines = {}
    checks = [("full", "full", "dense", b), ("sparse", "sparse", "oracle", b)]
    if anchor:
        checks.append(("anchor", "sparse", "oracle", shared_first(b)))
    for name, mode, oracle, bounds in checks:
        a, r = (attention_scores(model, seq, bounds, m).ravel() for m in (mode, oracle))
        cosines[name] = float(a @ r / (np.linalg.norm(a) * np.linalg.norm(r)))
        assert cosines[name] > 0.98, cosines
    return dict(errors=errors, cosine=cosines)


def provenance():
    import torch

    model = model_metadata()
    assert model["model_id"] == NEMOTRON4M_ID and model["prompt_format"] == "chat"
    assert model["resolved_revision"] == REVISIONS[NEMOTRON4M_ID]
    repo = Path(__file__).resolve().parents[2]
    return dict(model=model, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                source={k: hashlib.sha256((repo / k).read_bytes()).hexdigest() for k in SOURCES})


def save(out, data, start):
    import torch

    data.update(seconds=time.perf_counter() - start, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    tmp = out / "partial.gz"
    with gzip.open(tmp, "wt", compresslevel=1) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    tmp.replace(out / "results.json.gz")
    print("completed", len(data["rows"]), round(data["seconds"], 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--split", choices=("dev", "fresh", "anchor"), required=True)
    p.add_argument("--dev-index", default="wiki_s1")
    p.add_argument("--index")
    p.add_argument("--budget", type=int, choices=(4, 6))
    p.add_argument("--hard-seconds", type=int, required=True)
    args = p.parse_args()
    if (args.split != "dev") != (args.budget is not None):
        p.error("specify a frozen --budget only on validation runs")
    if args.split == "anchor" and args.budget != 6:
        p.error("the shared-first test is fixed at --budget 6")
    args.index = args.index or ("wiki_t2" if args.split == "anchor" else "wiki_t1")
    start = time.perf_counter()
    out = ROOT / args.tag
    out.mkdir(exist_ok=False)
    model, tok = setup(args.hard_seconds)
    dev = ROOT / args.dev_index
    src = dev if args.split == "dev" else ROOT / args.index
    info = json.loads((src / "index.json").read_text())
    if args.split != "dev":
        indices = ANCHOR if args.split == "anchor" else FRESH
        check_index(info, indices)
        samples = cached(src, indices)
    else:
        samples = ((i, load(dev / f"{i:04d}.json.gz")) for i in PILOT)
    names = arms(args.split, args.budget)
    run = dict(**provenance(), args=vars(args), index=info, order_seed=ORDER_SEED, rows=[])
    for j in (51, 42):
        item = load(dev / f"{j:04d}.json.gz")
        if j == 51:
            run["check"] = preflight(model, tok, item, args.split == "anchor")
            print("checks", run["check"], flush=True)
        for name in names:
            one(model, tok, name, item["question"], item["docs"], item["links"], item["first"])

    order = random.Random(ORDER_SEED)
    for i, item in samples:
        results = {
            name: one(model, tok, name, item["question"], item["docs"], item["links"], item["first"])
            for name in order.sample(names, len(names))
        }
        check_baseline(tok, item, results["lexical8"]["ids"])
        run["rows"].append(grade(i, item, results))
        if len(run["rows"]) % 32 == 0:
            save(out, run, start)


if __name__ == "__main__":
    main()
