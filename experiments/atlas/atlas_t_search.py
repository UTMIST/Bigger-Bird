"""Exact BM25 for a warm, single-query-at-a-time Stage T worker."""

import math

import numpy as np

from experiments.atlas.atlas_index import MAX_TERMS, SEEDS, Archive
from experiments.search.keyword import words


class ImpactArchive(Archive):
    """Share an immutable archive, precompute frequent posting weights, rank only hits.

    Each worker owns a score scratchpad. All BM25 increments are positive, so a
    zero before an update identifies the first visit to a document. No query,
    candidate list or answer is cached. No posting is dropped.
    """

    def __init__(self, source, min_postings=128):
        self.docs, self.titles, self.offset = source.docs, source.titles, source.offset
        self.post, self.norm = source.post, source.norm
        self.scores = np.zeros(len(self.docs), dtype=np.float32)
        self.impacts = {w: self._weights(p) for w, p in self.post.items() if len(p) >= min_postings}

    def _weights(self, postings):
        # Preserve Archive.search's arithmetic and within-query accumulation order.
        entries = np.frombuffer(postings, dtype=np.uint32)
        rows, tf = entries >> 8, (entries & 255).astype(np.float32)
        idf = math.log((len(self.docs) + 1) / (len(rows) + 0.5))
        return rows, idf * tf * 2.2 / (tf + self.norm[rows])

    def search(self, question, k=SEEDS):
        if k <= 0:
            return []
        seen = []
        try:
            for word in list(dict.fromkeys(words(question)))[:MAX_TERMS]:
                if word not in self.post:
                    continue
                rows, weights = self.impacts[word] if word in self.impacts else self._weights(self.post[word])
                old = self.scores[rows]
                seen.append(rows[old == 0])
                self.scores[rows] = old + weights
            if not seen:
                return []
            ids = np.concatenate(seen)
            if len(ids) > k:
                values = self.scores[ids]
                cutoff = np.partition(values, len(ids) - k)[len(ids) - k]
                above = ids[values > cutoff]
                ties = ids[values == cutoff]
                need = k - len(above)
                ids = np.concatenate((above, np.partition(ties, need - 1)[:need]))
            # Unlike a dense score array, the hit list isn't in archive order.
            order = np.lexsort((ids, -self.scores[ids]))
            return [int(i) for i in ids[order]]
        finally:
            for hits in seen:
                self.scores[hits] = 0
