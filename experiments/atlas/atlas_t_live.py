"""Search the full in-memory archive and answer, in one process. No exported candidates."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from experiments.atlas.atlas_index import ROOT
from experiments.atlas.atlas_t_index import build
from experiments.atlas.atlas_t_probe import setup
from experiments.atlas.atlas_t_run import ANCHOR, FRESH, check_index, fresh_questions, one, provenance, save
from experiments.atlas.atlas_t_search import ImpactArchive

ORDER_SEED = 2718


def protocol(split):
    """Pair the original and optimized search with the same reader on each split."""
    indices = ANCHOR if split == "anchor" else FRESH
    methods = {
        "original": "sparse6", "sparse6": "sparse6", "lexical8": "lexical8",
        "guided2": "guided2", "text6": "text6", "full6": "full6",
    }
    if split == "anchor":
        methods["original"] = methods["anchor6"] = "anchor6"
    return indices, random.Random(42).sample(indices, 64), methods


def ask(archive, model, tok, question, arm="sparse6"):
    """The timed interface takes a question, not an ID, candidate set or label."""
    from torch.cuda import synchronize

    synchronize()
    start = time.perf_counter()
    hits = archive.retrieve(question)
    middle = time.perf_counter()
    result = one(model, tok, arm, question, hits["docs"], hits["links"], hits["first"])
    end = time.perf_counter()  # one() has synchronized and decoded the response
    result.update(first=hits["first"], titles=[hits["docs"][j][0] for j in result["ids"]],
                  search_ms=1000 * hits["bm25_s"], expand_ms=1000 * hits["expand_s"],
                  retrieval_ms=1000 * (middle - start), pipeline_ms=1000 * (end - start))
    return result


def make_index(src, run, indices):
    t = time.perf_counter()
    info = json.loads((src / "index.json").read_text())
    check_index(info, indices)
    path = src / "offsets.npy"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info["offset_hash"]
    offsets = np.load(path, allow_pickle=False)
    assert len(offsets) == info["docs"] + 1 and offsets[0] == 0 and np.all(offsets[1:] >= offsets[:-1])
    base = build(offsets)
    assert len(base.docs) == info["docs"] and base.offset[-1] == info["tokens"]
    ready = time.perf_counter()
    fast = ImpactArchive(base)
    run.update(index=info, build_s=ready - t, impacts_s=time.perf_counter() - ready,
               weighted_terms=len(fast.impacts),
               extra_array_bytes=fast.scores.nbytes + sum(a.nbytes + b.nbytes for a, b in fast.impacts.values()))
    print("index ready", run["build_s"], run["impacts_s"], run["extra_array_bytes"], flush=True)
    return base, fast


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--split", choices=("fresh", "anchor"), default="fresh")
    p.add_argument("--index")
    p.add_argument("--hard-seconds", type=int, default=540)
    p.add_argument("--question", help="Answer one new question instead of running the timing experiment")
    args = p.parse_args()
    indices, sample, methods = protocol(args.split)
    args.index = args.index or ("wiki_t2" if args.split == "anchor" else "wiki_t1")
    start = time.perf_counter()
    out = ROOT / args.tag
    out.mkdir(exist_ok=False)
    model, tok = setup(args.hard_seconds)
    run = dict(**provenance(), args=vars(args), setup_s=time.perf_counter() - start, rows=[])
    for name in ("atlas_t_live.py", "atlas_t_search.py"):
        run["source"][f"experiments/atlas/{name}"] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    base, fast = make_index(ROOT / args.index, run, indices)
    if args.question is not None:
        result = ask(fast, model, tok, args.question, methods["original"])
        run["rows"].append(result)
        save(out, run, start)
        print(json.dumps(result, ensure_ascii=False))
        return

    qs = fresh_questions(indices)
    run["order_seed"] = ORDER_SEED
    rng = random.Random(ORDER_SEED)
    for i in (51, 42, *sample):
        q = qs[i]["question"]
        results = {}
        for mode in rng.sample(list(methods), len(methods)):
            results[mode] = ask(base if mode == "original" else fast, model, tok, q, methods[mode])
        if i in indices:
            run["rows"].append(dict(i=i, id=qs[i]["id"], arms=results))
            if len(run["rows"]) % 16 == 0:
                save(out, run, start)
    # Audit all rankings after the timed sample; compare to the exported IDs locally.
    run["rankings"] = [fast.search(qs[i]["question"]) for i in indices]
    save(out, run, start)


if __name__ == "__main__":
    main()
