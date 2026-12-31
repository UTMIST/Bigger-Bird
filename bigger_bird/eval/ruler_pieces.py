"""Cutting a RULER prompt into pieces, and picking some of them (BUDGET_RD.md stage I). CPU only, no torch.

A prompt is head (instructions, any worked example) + context + tail (question, assistant header, answer prefix). The
head and tail are always read; pieces are consecutive token spans of the context.
"""
import numpy as np

# task family -> (text just before the context, text that starts the tail); the last match in the prompt counts, because
# vt and cwe start with a worked example in the same format
MARKS = {"niah": ("I will quiz you about the", "\nWhat "), "vt": ("hidden in the following text.\n\n", "\nQuestion: "),
         "cwe": ("Memorize the ones that appear most often.\n", "\nQuestion: "),
         "fwe": ("Find the three most frequently appeared coded words. ", "\nQuestion: "),
         "qa": ("The following are given documents.\n\n", "\n\nAnswer the question based on the given documents.")}


def family(task):
    return task.split("_")[0]


def split_text(task, text):
    """(char where the context starts, char where the tail starts, the question) of a RULER prompt."""
    before, after = MARKS[family(task)]
    if family(task) == "niah":                              # the sentence ends with the needle type
        a = text.index("\n", text.index(before)) + 1
    else:
        a = text.rindex(before) + len(before)
    b = text.rindex(after)
    if not a < b:
        raise ValueError(f"{task}: context not found")
    question = text[b:].split("<|eot_id|>")[0].split("Question: ")[-1].strip()
    return a, b, question


def break_table(tokens):
    """[vocab]: 2 = a token with a newline, 1 = one that ends a sentence, 0 = other. `tokens` as byte-level strings."""
    return np.array([2 if "Ċ" in t else int(t.rstrip('"\')]').endswith((".", "!", "?"))) for t in tokens], dtype=np.int8)


def cut(breaks, a, b, size=256, least=None):
    """Spans covering [a, b), each at most `size` tokens, cut after the last newline (else sentence end, else anywhere)
    in the second half. `breaks` [n] = `break_table` of each token."""
    least = size // 2 if least is None else least
    out = []
    while b - a > size:
        w = breaks[a + least - 1:a + size]
        for want in (2, 1):
            hit = np.flatnonzero(w == want)
            if len(hit):
                e = a + least + int(hit[-1])
                break
        else:
            e = a + size
        out.append((a, e))
        a = e
    if b > a:
        out.append((a, b))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def piece_scores(ps, score, top=16):
    """[pieces]: the mean of each piece's `top` highest token scores (`score` [n]), as stage H's skim ranks them."""
    return np.array([np.sort(score[a:b])[-top:].mean() for a, b in ps])


def pick(n, head, tail, ps, ranked, budget):
    """Sorted token positions: head, tail, and the pieces (indices into `ps`, best first) that fit in `budget` tokens."""
    keep, used = np.zeros(n, dtype=bool), 0
    keep[:head], keep[tail:] = True, True
    taken = []
    for k in ranked:
        a, b = ps[k]
        if used + b - a <= budget:
            keep[a:b] = True
            used += b - a
            taken.append(int(k))
    return np.flatnonzero(keep), taken


def pick_halo(n, head, tail, ps, ranked, budget, halo=1):
    """As `pick`, but each piece is kept with `halo` pieces on either side: small pieces are scored, context is kept.
    `ps` must be consecutive (as `cut` makes them). Stops at the first piece whose new tokens do not fit."""
    size, on, used, taken = ps[:, 1] - ps[:, 0], np.zeros(len(ps), dtype=bool), 0, []
    for k in ranked:
        a, b = max(0, k - halo), min(len(ps), k + halo + 1)
        new = int(size[a:b][~on[a:b]].sum())
        if used + new > budget:
            break
        on[a:b] = True
        used += new
        taken.append(int(k))
    keep = np.zeros(n, dtype=bool)
    keep[:head], keep[tail:] = True, True
    for a, b in ps[on]:
        keep[a:b] = True
    return np.flatnonzero(keep), taken


def compact(sel, ps, kept):
    """Spans of pieces `kept` (indices into `ps`, each wholly inside the sorted positions `sel`) in the sequence ids[sel]."""
    at = np.full(int(sel[-1]) + 1, -1, dtype=np.int64)
    at[sel] = np.arange(len(sel))
    a, b = at[ps[kept, 0]], at[ps[kept, 1] - 1] + 1
    if (a < 0).any() or (b - a != ps[kept, 1] - ps[kept, 0]).any():
        raise ValueError("a kept piece is not wholly inside sel")
    return np.stack([a, b], 1)


def merge(a, b):
    """Two rankings taken in turn, without repeats."""
    return list(dict.fromkeys(int(x) for pair in zip(a, b) for x in pair))


def score(task, pred, refs):
    """RULER's official metric for one prompt, 0-1 (scripts/eval/synthetic/constants.py: string_match_all; qa:
    string_match_part), after evaluate.py's clean-up of control characters."""
    import re
    pred = re.sub(r"[\x00-\x1f]", "\n", pred.strip()).strip().lower()
    hit = [1.0 if r.lower() in pred else 0.0 for r in refs]
    return max(hit) if family(task) == "qa" else sum(hit) / len(hit)
