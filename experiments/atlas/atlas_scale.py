"""Measure query-time scaling on real prefixes. Rebuild the same index, time the same questions.

No GPU. The questions are used only for search timing. Check the full-size first-stage
ranking against the CPU exports to detect accidental changes to corpus order or scoring.
"""
import argparse
import gzip
import json
import resource
from itertools import islice
from statistics import median
from time import perf_counter

from experiments.atlas.atlas_index import Archive, CORPUS, ROOT, parquet, questions


def main():
    from bigger_bird.runtime.model_config import MODEL_DIR
    from tokenizers import Tokenizer
    from pathlib import Path
    import os
    import threading

    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--index", default="wiki_s1")
    p.add_argument("--count", type=int, default=16)
    a = p.parse_args()
    timer = threading.Timer(900, os._exit, args=(3,))
    timer.daemon = True
    timer.start()
    t0 = perf_counter()
    root = ROOT / a.tag
    root.mkdir(parents=True, exist_ok=False)
    reference = ROOT / a.index
    meta = json.loads((reference / "index.json").read_text())
    os.environ["RAYON_NUM_THREADS"] = "5"
    tok = Tokenizer.from_file(str(Path(MODEL_DIR) / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    ar = Archive()
    qs = [q["question"] for q in islice(questions(), a.count)]
    results = []
    build = 0.
    t = perf_counter()
    for batch in parquet(CORPUS, ["title", "text"], 8192):
        rows = batch.to_pydict()
        pairs = list(zip(rows["title"], rows["text"], strict=True))
        enc = tok.encode_batch([x + "\n" + y for x, y in pairs], add_special_tokens=False)
        for (title, text), tokens in zip(pairs, enc, strict=True):
            ar.add(title, text, len(tokens.ids))
        del enc
        n = len(ar.docs)
        if n not in (16384, 65536, 262144, 1048576, 2097152, meta["docs"]):
            continue
        ar.finish()
        build += perf_counter()-t
        ar.retrieve(qs[0])  # warm allocation
        times, bm, check = [], [], []
        for i, q in enumerate(qs):
            t1 = perf_counter()
            got = ar.retrieve(q)
            times.append(perf_counter()-t1)
            bm.append(got["bm25_s"])
            if n == meta["docs"]:
                with gzip.open(reference / f"{i:04d}.json.gz", "rt") as f:
                    old = json.load(f)
                check.append(q == old["question"] and got["first"] == old["first"])
        point = dict(docs=n, tokens=ar.offset[-1], build_s=build, query_s=times, bm25_s=bm, matches=check,
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        results.append(point)
        print(n, point["tokens"], "build", round(build, 2), "query median", round(median(times), 4),
              "checks", sum(check), flush=True)
        (root / "scale.json").write_text(json.dumps(dict(args=vars(a), corpus=CORPUS, points=results,
                                                         seconds=perf_counter()-t0), indent=2))
        t = perf_counter()
    assert ar.offset[-1] == meta["tokens"] and len(check) == a.count and all(check)


if __name__ == "__main__":
    main()
