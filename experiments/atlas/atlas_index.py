"""Stage S. CPU index over BEIR's Wikipedia abstracts. No questions or labels during construction.

The archive stays in CPU memory. Export the first search and the possible title jumps for
each question so that the GPU can be rented only for the reader. No links or supporting
facts from HotpotQA are used in the index. Paragraph IDs below are zero-based file rows.
"""
import argparse
import gzip
import json
import math
import os
import re
import resource
import time
from array import array
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.search.keyword import STOP, words

CORPUS = ("BeIR/hotpotqa", "corpus/corpus-00000-of-00001.parquet", "a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b")
DEV = ("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet", "1908d6afbbead072334abe2965f91bd2709910ab")
ROOT = Path("/vol/results/atlas")
WORD = re.compile(r"[^\W_]+")
MAX_TERMS = 24
SEEDS = 32


def key(text):
    return " ".join(WORD.findall(text.casefold()))


class Archive:
    """BM25 over title + paragraph, 4x term frequency for titles. 24-bit row, 8-bit count."""
    def __init__(self):
        self.docs = []
        self.post = defaultdict(lambda: array('I'))
        self.length = array('I')
        self.titles = {}
        self.offset = array('Q', [0])

    def add(self, title, text, tokens):
        i = len(self.docs)
        if i >= 1 << 24:
            raise ValueError("posting row overflow")
        self.docs.append((title, text))
        self.offset.append(self.offset[-1] + tokens)
        self.titles.setdefault(key(title), i)
        terms = words(title) * 4 + words(text)
        self.length.append(len(terms))
        for w, count in Counter(terms).items():
            self.post[w].append((i << 8) | min(count, 255))

    def finish(self):
        dl = np.asarray(self.length, dtype=np.float32)
        self.norm = 1.2 * (0.25 + .75 * dl / max(1., float(dl.mean(dtype=np.float64))))

    def search(self, question, k=SEEDS):
        n = len(self.docs)
        score = np.zeros(n, dtype=np.float32)
        for w in list(dict.fromkeys(words(question)))[:MAX_TERMS]:
            if w not in self.post:
                continue
            entries = np.frombuffer(self.post[w], dtype=np.uint32)
            rows, tf = entries >> 8, (entries & 255).astype(np.float32)
            idf = math.log((n + 1) / (len(rows) + .5))
            score[rows] += idf * tf * 2.2 / (tf + self.norm[rows])
        # Linear selection even for a long tail of identical scores. Break ties by file row.
        k = min(k, n)
        if not k:
            return []
        cutoff = np.partition(score, n - k)[n - k]
        ids = np.flatnonzero(score > cutoff)
        if cutoff > 0 and len(ids) < k:
            ids = np.concatenate((ids, np.flatnonzero(score == cutoff)[:k - len(ids)]))
        return [int(i) for i in ids[np.argsort(-score[ids], kind="stable")]]

    def links(self, i, limit=128):
        """Match mentions to archive titles, longest first per start. Positions are in body characters."""
        text = self.docs[i][1]
        spans = list(WORD.finditer(text[:4096]))
        tokens = [m[0].casefold() for m in spans]
        out = []
        for j, m in enumerate(spans):
            for end in range(min(j + 7, len(spans)), j, -1):
                if end == j + 1 and (tokens[j] in STOP or not m[0][0].isupper() or len(tokens[j]) < 3):
                    continue
                target = self.titles.get(" ".join(tokens[j:end]))
                if target is not None and target != i:
                    out.append((m.start(), spans[end-1].end(), target))
                    break
            if len(out) == limit:
                break
        return out

    def retrieve(self, question):
        t = time.perf_counter()
        first = self.search(question)
        mid = time.perf_counter()
        links = {i: self.links(i) for i in first}
        reached = sorted(set(first).union(j for ls in links.values() for _, _, j in ls))
        docs = {i: [*self.docs[i], self.offset[i], self.offset[i+1]] for i in reached}
        return dict(first=first, links=links, docs=docs, bm25_s=mid-t, expand_s=time.perf_counter()-mid)


def parquet(spec, columns, size):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    name, path, rev = spec
    f = hf_hub_download(name, path, revision=rev, repo_type="dataset")
    yield from pq.ParquetFile(f).iter_batches(batch_size=size, columns=columns)


def questions():
    # Only these four fields are exported for scoring. Never read the provided distractor documents.
    for batch in parquet(DEV, ["id", "question", "type", "answer", "supporting_facts"], 512):
        for x in batch.to_pylist():
            yield dict(id=x["id"], question=x["question"], kind=x["type"], answer=x["answer"],
                       support=list(dict.fromkeys(x["supporting_facts"]["title"])))


def main():
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice
    from tokenizers import Tokenizer
    from bigger_bird.runtime.model_config import MODEL_DIR, MODEL_ID
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--count", type=int, default=384)
    p.add_argument("--max-docs", type=int)
    args = p.parse_args()
    out = ROOT / args.tag
    out.mkdir(parents=True, exist_ok=False)
    os.environ["RAYON_NUM_THREADS"] = "5"
    tok = Tokenizer.from_file(str(Path(MODEL_DIR) / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    ar = Archive()
    t0 = time.perf_counter()
    print("Loading data", flush=True)
    qs = list(islice(questions(), args.count))
    assert len(qs) == args.count
    print("Validation records ready", len(qs), flush=True)

    def count(batch):
        batch = [a + "\n" + b for a, b in batch]
        return [len(x.ids) for x in tok.encode_batch(batch, add_special_tokens=False)]

    stats = dict(corpus=CORPUS, validation=DEV, tokenizer=MODEL_ID, checkpoints=[])

    def ingest(batch, future):
        for (title, text), n in zip(batch, future.result(), strict=True):
            ar.add(title, text, n)

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        previous = None
        for b, batch in enumerate(parquet(CORPUS, ["title", "text"], 8192)):
            rows = list(zip(*batch.to_pydict().values()))
            if args.max_docs:
                rows = rows[:max(0, args.max_docs-b*8192)]
            if not rows:
                break
            pending = pool.submit(count, rows)
            if previous:
                ingest(*previous)
            previous = (rows, pending)
            if b in (1, 4, 16, 64, 128, 256, 512) or b % 50 == 1:
                point = dict(docs=len(ar.docs), tokens=ar.offset[-1], elapsed=time.perf_counter()-t1,
                             maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                stats["checkpoints"].append(point)
                print(point, ar.docs[0][0], ar.docs[0][1][:45], flush=True)
        if previous:
            ingest(*previous)
    ar.finish()
    stats.update(docs=len(ar.docs), tokens=ar.offset[-1], title_keys=len(ar.titles), terms=len(ar.post),
                 index_s=time.perf_counter()-t1, setup_s=t1-t0)
    print("INDEX", stats, flush=True)
    (out / "index.json").write_text(json.dumps(stats, indent=2))
    for i, q in enumerate(qs):
        got = ar.retrieve(q["question"])
        with gzip.open(out / f"{i:04d}.json.gz", "wt", compresslevel=2) as f:
            json.dump(dict(**q, **got), f, ensure_ascii=False)
        if i % 50 == 0:
            print(i, len(got["docs"]), got["bm25_s"], flush=True)
    stats.update(records=len(qs), elapsed=time.perf_counter()-t0, maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out / "index.json").write_text(json.dumps(stats, indent=2))
    print("Export complete", stats["elapsed"], flush=True)


if __name__ == "__main__":
    main()
