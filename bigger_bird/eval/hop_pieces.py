"""Stage K helpers (BUDGET_RD.md), no torch: what the attention-guided hop searches with next, and which pieces a read
adds. Positions here are read positions (indices into a read's token list) unless a name says otherwise.
"""
import re

import numpy as np

STOP = frozenset(
    "a an the of to in on at by for from with and or but is was were are be been being it its this that these those he "
    "she they his her their them him i you we me my our your as not no so do does did has have had there here then than "
    "into out up down over about after before what where who whom which when how all any some one also just only s t "
    "mentioned provided text special magic number numbers".split())


def words(text):
    """Lower-case content words of `text` (letters and digits, stop words dropped)."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def blocks(lo, hi, size):
    """[(start, end)] covering read positions [lo, hi) in `size`-token steps."""
    return [(s, min(s + size, hi)) for s in range(lo, hi, size)]


def attended_blocks(att, lo, hi, size, k, text_of, question, skip=None, max_overlap=0.5, agg="max"):
    """The `k` blocks of [lo, hi) with the most question attention (`agg` = max or mean over the block's tokens), best first, as
    (start, end, score). A block is passed over when most of its content words are the question's (search already used
    them) or when `skip(start, end)` is true (a block an earlier hop searched with). `att` [n_read]."""
    q = set(words(question))
    bl = blocks(lo, hi, size)
    f = np.max if agg == "max" else np.mean
    score = np.array([float(f(att[s:e])) for s, e in bl])
    out = []
    for i in np.argsort(-score, kind="stable"):
        s, e = bl[i]
        if skip is not None and skip(s, e):
            continue
        ws = words(text_of(s, e))
        if not ws or sum(w in q for w in ws) / len(ws) > max_overlap:
            continue
        out.append((s, e, float(score[i])))
        if len(out) == k:
            break
    return out


def random_blocks(lo, hi, size, k, rng):
    """`k` blocks of [lo, hi) drawn uniformly without repeats (the control for `attended_blocks`)."""
    bl = blocks(lo, hi, size)
    return [bl[i] + (0.0,) for i in sorted(rng.choice(len(bl), size=min(k, len(bl)), replace=False))]


def top_tokens(att, lo, hi, n, token_text, question):
    """DRAGIN-style query (Su et al., 2024): the `n` read positions in [lo, hi) with the most attention whose token is a
    content word not in the question, in reading order. `token_text(i)` = the text of read position i."""
    q = set(words(question))
    out = []
    for i in np.argsort(-np.asarray(att[lo:hi]), kind="stable") + lo:
        ws = words(token_text(int(i)))
        if ws and not all(w in q for w in ws):
            out.append(int(i))
            if len(out) == n:
                break
    return sorted(out)


def extend(n, head, tail, ps, taken, ranked, budget):
    """A read that keeps the head, the tail and the pieces `taken` (indices into `ps`), plus pieces of `ranked` (best
    first, ones already taken skipped) that fit in `budget` more tokens. Returns (sorted token positions, all taken)."""
    keep = np.zeros(n, dtype=bool)
    keep[:head], keep[tail:] = True, True
    for k in taken:
        keep[ps[k, 0]:ps[k, 1]] = True
    have, added, used = set(int(k) for k in taken), [], 0
    for k in ranked:
        k = int(k)
        a, b = ps[k]
        if k not in have and used + b - a <= budget:
            keep[a:b] = True
            used += b - a
            have.add(k)
            added.append(k)
    return np.flatnonzero(keep), [int(k) for k in taken] + added


def pieces_of(positions, ps):
    """Indices of the pieces (`ps` [P, 2], sorted, contiguous) that hold any of these token positions."""
    pos = np.asarray(sorted(positions), dtype=np.int64)
    if not len(pos):
        return set()
    i = np.searchsorted(ps[:, 0], pos, side="right") - 1
    ok = (i >= 0) & (pos < ps[np.clip(i, 0, len(ps) - 1), 1])
    return set(int(x) for x in i[ok])


def recall(found, gold):
    """Share of `gold` pieces in `found` (None when there is no gold)."""
    gold = set(gold)
    return None if not gold else len(gold & set(int(x) for x in found)) / len(gold)
