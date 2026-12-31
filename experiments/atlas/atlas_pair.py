"""Stage S2. Keep just two articles. Follow a mention only if two titles aren't explicit."""
import math
import re
from html import unescape

from experiments.atlas.atlas_index import key
from experiments.search.keyword import words


def named(question, docs, seeds):
    """Find disjoint literal article names in the question, including disambiguated titles."""
    q = " " + key(question) + " "
    found = []
    for rank, i in enumerate(seeds):
        full = unescape(docs[i][0])
        title = key(re.sub(r" \([^()]+\)$", "", full))
        p = q.find(" " + title + " ")
        if p < 0 or len(title) < 3 or not words(title):
            continue
        found.append((-len(title), key(full) != title, rank, i, p, p + len(title)))
    used = []
    for _, _, rank, i, a, b in sorted(found):
        if all(e <= a or b <= s for s, e, _, _ in used):
            used.append((a, b, rank, i))
    return [i for _, _, _, i in sorted(used, key=lambda x: x[2])]


def pair_plans(question, docs, starts, edges, active):
    """Use the same candidate edges and priors for lexical and attention ranking.

    An exact title already in the question is an anchor. Otherwise use BM25. If
    there are two explicit names, no expansion or model probe is needed. Within
    each path, score the words of the mention, not a generated search query.
    """
    first = list(starts)
    explicit = named(question, docs, first)
    q = set(words(question))
    plans = {"bm2": first[:2]}
    trace = {}
    choices = []
    if len(explicit) < 2:
        for src, dst, rank, a, b, lo, hi in edges:
            mention = docs[src][1][a:b]
            content = set(words(mention))
            if not content - q or dst in explicit:
                continue
            # Prefer full names over a nested surname and discount lower-case common phrases.
            length = min(4, len(key(mention).split()))
            prior = math.sqrt(length) * (1 if mention[0].isupper() else .5)
            prior *= (3 if src in explicit else 1) / math.sqrt(rank+1)
            overlap = len(q.intersection(words(docs[dst][1])))
            lexical = prior * math.sqrt(1 + overlap)
            signal = float(active[lo:hi].max())
            choices.append(dict(src=src, dst=dst, span=[a,b], mention=mention, lo=lo, hi=hi,
                                text2=lexical, guided2=lexical*signal, attention=signal))
    for name in ("text2", "guided2"):
        if choices:
            best = max(choices, key=lambda x: x[name])
            plans[name] = [best["src"], best["dst"]]
            trace[name] = [best]
        else:
            plans[name] = list(dict.fromkeys(explicit + first))[:2]
            trace[name] = []
    return plans, trace, explicit
