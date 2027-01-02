"""Keyword search (BM25) over sentences, and a second search with the words of what the first one found (stage R). No torch."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

# a general English list; nothing from any benchmark's wording
STOP = frozenset(
    "a about above after again all am an and any are as at be because been before being below between both but by can could "
    "did do does doing down during each few for from further had has have having he her here hers him his how i if in into "
    "is it its just me more most my no nor not now of off on once only or other our out over own same she should so some "
    "such than that the their them then there these they this those through to too under until up us very was we were what "
    "when where which while who whom why will with would you your".split())


def words(text):
    return [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in STOP]


def sentences(breaks, a, b, most=96):
    """Token spans [(s, e)] covering [a, b): each ends after a token that ends a sentence or a line (`breaks` > 0,
    `ruler_pieces.break_table`), or after `most` tokens."""
    ends = np.append(np.flatnonzero(breaks[a:b] > 0) + a + 1, b)
    out, s = [], a
    for e in ends:
        while e - s > most:
            out.append((s, s + most))
            s += most
        if e > s:
            out.append((s, e))
            s = e
    return np.array(out, dtype=np.int64).reshape(-1, 2)


class Index:
    """BM25 with the usual k1 = 1.2, b = 0.75 over `docs` (texts)."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs, self.k1 = [words(d) for d in docs], k1
        size = np.array([len(d) for d in self.docs], dtype=np.float64)
        self.norm = k1 * (1 - b + b * size / max(size.mean(), 1e-9))
        post = defaultdict(list)
        for i, d in enumerate(self.docs):
            for w in d:
                post[w].append(i)
        self.post = post

    def idf(self, w):
        d = len(set(self.post.get(w, ())))
        return math.log(1 + (len(self.docs) - d + 0.5) / (d + 0.5)) if d else 0.0

    def search(self, weights):
        """(doc numbers with a positive score, best first; their scores) for {word: weight}."""
        s = np.zeros(len(self.docs))
        for w, g in weights.items():
            if w in self.post:
                i, tf = np.unique(np.array(self.post[w]), return_counts=True)
                s[i] += g * self.idf(w) * tf * (self.k1 + 1) / (tf + self.norm[i])
        o = np.argsort(-s, kind="stable")[:int((s > 0).sum())]
        return o, s[o]

    def next_words(self, found, weights, asked, m=5, *, stable=False):
        """{word: weight}: the `m` words that weigh most in the `found` docs (weight of each doc x idf), without `asked`."""
        c = Counter()
        for i, g in zip(found, weights):
            candidates = set(self.docs[i]) - set(asked)
            for w in sorted(candidates) if stable else candidates:
                c[w] += float(g) * self.idf(w)
        return {w: v / self.idf(w) for w, v in c.most_common(m)}


def in_turn(n, head, tail, lists, budget, held=()):
    """Sorted token positions: head, tail and spans taken in turn from several ranked `lists` of (start, end), until the
    next span's new tokens do not fit in `budget`. Positions in `held` are kept first and count toward the budget."""
    keep, used, its, live = np.zeros(n, dtype=bool), 0, [iter(x) for x in lists], [True] * len(lists)
    if len(held):
        keep[held] = True
        used = int(keep[head:tail].sum())
    keep[:head], keep[tail:] = True, True
    while any(live):
        for j, it in enumerate(its):
            if not live[j]:
                continue
            for a, b in it:
                new = int((~keep[a:b]).sum())
                if not new:
                    continue                                # already kept: this list's next one
                if used + new > budget:
                    return np.flatnonzero(keep)
                keep[a:b] = True
                used += new
                break
            else:
                live[j] = False
    return np.flatnonzero(keep)
