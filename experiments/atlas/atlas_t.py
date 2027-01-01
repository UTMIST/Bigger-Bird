"""Stage T: read isolated articles, then follow a short list of mentions.

Selection takes only the question and the public contents of the index. The
reference titles, answer and question type are never inputs to these functions.
"""

import math
import time

import numpy as np

from experiments.atlas.atlas import (
    MIDDLE, NEUTRAL, PROBE_MAX, mentions, probe, prompt,
)
from experiments.atlas.atlas_blocks import attention_scores, boundaries, layout
from experiments.atlas.atlas_index import key
from experiments.atlas.atlas_pair import named, pair_plans
from experiments.search.keyword import words

WIDTH = 8


def direct(first, explicit):
    """Skip the model only when both leading results match disjoint question spans."""
    return len(first) >= 2 and first[0] in explicit and first[1] in explicit


def shared_first(bounds):
    """Move the first article into the shared causal prefix, leaving the suffix global."""
    return bounds[1:] if len(bounds) > 2 else bounds


def shortlist(question, docs, first, explicit, edges, signal, budget):
    """Keep anchors, then add endpoints of ranked links until the reader is full.

    The lexical weight is the S2 prior with a bonus for question terms that the
    destination adds to its source. Setting signal=None removes only attention.
    """
    if direct(first, explicit):
        return first[:2], []
    picked = list(dict.fromkeys(explicit[:2] + first[:1]))
    query = set(words(question))
    overlap = {}

    def covered(doc):
        if doc not in overlap:
            overlap[doc] = query.intersection(words(docs[doc][1]))
        return overlap[doc]

    ranked = []
    for src, dst, rank, a, b, lo, hi in edges:
        name = docs[src][1][a:b]
        if dst in explicit or not set(words(name)) - query:
            continue
        prior = math.sqrt(min(4, len(key(name).split()))) * (1 if name[0].isupper() else 0.5)
        prior *= (3 if src in explicit else 1) / math.sqrt(rank + 1)
        extra = len(covered(dst) - covered(src))
        weight = prior * math.sqrt(1 + len(covered(dst))) * (1 + extra)
        attention = None if signal is None else float(signal[lo:hi].max())
        score = weight if attention is None else weight * attention
        ranked.append(dict(src=src, dst=dst, mention=name, span=[a, b], lo=lo, hi=hi,
                           extra=extra, weight=weight, attention=attention, score=score))

    trace = []
    for edge in sorted(ranked, key=lambda x: -x["score"]):
        added = [d for d in (edge["src"], edge["dst"]) if d not in picked]
        if added:
            picked.extend(added[:budget - len(picked)])
            trace.append(edge)
        if len(picked) == budget:
            break
    return list(dict.fromkeys(picked + first))[:budget], trace


def lexical_eight(question, docs, first, edges):
    """Stage S word baseline, without computing the unused model/control scores."""
    q = set(words(question))
    candidates = []
    for src, dst, rank, a, b, _, _ in edges:
        length = len(key(docs[src][1][a:b]).split())
        prior = min(2.0, math.sqrt(length)) / math.sqrt(1 + rank)
        candidates.append((dst, prior * (1 + len(q.intersection(words(docs[dst][1]))))))
    extra = [dst for dst, _ in sorted(candidates, key=lambda x: -x[1])]
    return list(dict.fromkeys(first[:5] + extra + first))[:8]


def select(model, tok, question, docs, links, first, arm):
    """Select once. No model work is shared between timed arms."""
    from torch.cuda import synchronize

    s2 = arm in ("guided2", "lexical8")
    mode = arm[:-1]
    if not s2 and (mode not in ("sparse", "anchor", "full", "text", "neutral", "dense")
                   or arm[-1] not in "46"):
        raise ValueError(arm)
    info = dict(probe_ms=0.0, probe_tokens=0, edges=0, trace=[], direct=False)
    if not s2:
        explicit = named(question, docs, first)
        info["explicit"] = explicit
        if direct(first, explicit):
            return first[:2], {**info, "direct": True}

    ids, starts, offsets = prompt(tok, question, docs, first if s2 else first[:WIDTH], PROBE_MAX)
    if arm == "lexical8":
        edges = mentions(links, starts, offsets, anchors=5)
        return lexical_eight(question, docs, list(starts), edges), info
    if arm == "guided2":
        explicit = named(question, docs, starts)
        info["explicit"] = explicit
        if len(explicit) >= 2:
            return explicit[:2], {**info, "direct": True}
    if mode == "neutral":
        # Replace the probe question only. Keep search, title matching and
        # the lexical weights conditioned on the actual question.
        ids, check, offsets = prompt(tok, NEUTRAL, docs, list(starts), PROBE_MAX + 128)
        assert check == starts

    signal = None
    if starts and mode != "text":
        bounds = boundaries(docs, starts, offsets)
        if mode == "anchor":
            bounds = shared_first(bounds)
        sparse = mode in ("sparse", "anchor", "neutral")
        n = len(ids)
        info.update(probe_tokens=n, bounds=bounds,
                    edges=layout(n, bounds)[1] if sparse else n * (n + 1) // 2)
        synchronize()
        t = time.perf_counter()
        if arm == "guided2":
            signal, _ = probe(model, ids)
        else:
            scores = attention_scores(model, ids, bounds, "sparse" if sparse else mode)
            signal = scores[slice(*MIDDLE)].sum(0)
        synchronize()
        info["probe_ms"] = 1000 * (time.perf_counter() - t)
        if not np.isfinite(signal).all():
            raise ValueError("non-finite attention signal")

    edges = mentions(links, starts, offsets, anchors=0)
    if arm == "guided2":
        plans, trace, _ = pair_plans(question, docs, starts, edges, signal)
        info["trace"] = trace[arm]
        return plans[arm], info
    selected, info["trace"] = shortlist(question, docs, first, explicit, edges, signal, int(arm[-1]))
    return selected, info
