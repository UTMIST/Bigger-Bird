"""Stage T. Cache first-hop candidates for a disjoint HotpotQA validation slice.

No support labels or reference paragraphs enter retrieval. Reuse the token counts by
row in subsequent runs. Check original full-archive sizes and first-stage rankings.
"""

import argparse
import gzip
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from experiments.atlas.atlas_index import Archive, CORPUS, ROOT, parquet, questions


def build(offsets=None):
    """Return a live, query-independent archive of the pinned BEIR snapshot."""
    if offsets is None:
        from tokenizers import Tokenizer
        from bigger_bird.runtime.model_config import MODEL_DIR

        os.environ["RAYON_NUM_THREADS"] = "5"
        tok = Tokenizer.from_file(str(Path(MODEL_DIR) / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()

    ar = Archive()

    def count(rows):
        enc = tok.encode_batch(
            [a + "\n" + b for a, b in rows], add_special_tokens=False
        )
        return [len(x.ids) for x in enc]

    def insert(pairs, task):
        if task is None:
            i = len(ar.docs)
            lengths = np.diff(offsets[i : i + len(pairs) + 1]).tolist()
        else:
            lengths = task.result()
        for (title, body), size in zip(pairs, lengths, strict=True):
            ar.add(title, body, size)

    with ThreadPoolExecutor(max_workers=1) as pool:
        last = None
        for i, batch in enumerate(parquet(CORPUS, ["title", "text"], 8192)):
            b = batch.to_pydict()
            rows = list(zip(b["title"], b["text"], strict=True))
            future = None if offsets is not None else pool.submit(count, rows)
            if last:
                insert(*last)
            last = rows, future
            if i % 100 == 0:
                print("indexed", len(ar.docs), flush=True)
        insert(*last)
    ar.finish()
    return ar


def main():
    from bigger_bird.runtime.model_config import MODEL_ID

    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--start", type=int, default=384)
    p.add_argument("--count", type=int, default=512)
    a = p.parse_args()
    timer = threading.Timer(1000, os._exit, args=(3,))
    timer.daemon = True
    timer.start()
    start = time.perf_counter()
    out = ROOT / a.tag
    out.mkdir(parents=True, exist_ok=False)
    ref = ROOT / "wiki_s1"
    meta = json.loads((ref / "index.json").read_text())
    assert tuple(meta["corpus"]) == CORPUS and meta["tokenizer"] == MODEL_ID
    ar = build()
    assert len(ar.docs) == meta["docs"] and ar.offset[-1] == meta["tokens"]
    np.save(out / "offsets.npy", np.asarray(ar.offset, dtype=np.uint32))
    for i in [0, 1, 15, 42, 51, 64, 319]:
        with gzip.open(ref / f"{i:04d}.json.gz", "rt") as f:
            old = json.load(f)
        assert ar.search(old["question"]) == old["first"]
    info = dict(
        args=vars(a),
        corpus=CORPUS,
        validation=meta["validation"],
        model=MODEL_ID,
        docs=len(ar.docs),
        tokens=ar.offset[-1],
        build_s=time.perf_counter() - start,
        offset_hash=hashlib.sha256((out / "offsets.npy").read_bytes()).hexdigest(),
    )
    print("ready", info, flush=True)
    qs = list(islice(questions(), a.start, a.start + a.count))
    assert len(qs) == a.count
    for off in range(0, len(qs), 32):
        with gzip.open(
            out / f"{a.start + off:04d}.jsonl.gz", "wt", compresslevel=1
        ) as f:
            for q in qs[off : off + 32]:
                row = {**q, **ar.retrieve(q["question"])}
                print(json.dumps(row, ensure_ascii=False), file=f)
        info.update(
            completed=min(off + 32, a.count), seconds=time.perf_counter() - start
        )
        (out / "index.json").write_text(json.dumps(info, indent=2))
        print("export", info["completed"], round(info["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
