"""Stage U selection and ablations. No task IDs, reference answers or grading code."""

from collections import Counter
from dataclasses import dataclass
import re
from time import perf_counter

import numpy as np

from experiments.search import keyword as kw
from experiments.atlas.atlas_blocks import layout
from experiments.atlas.atlas_t import shared_first

PROBE, READ, BLOCK, ROWS = 16384, 2048, 512, 64
LIMIT, TERMS, HOPS, GAP = 20000, 5, 2, 2.0
ARMS = ("r", "full", "shared", "loop", "r_mem", "shared_mem", "combined")
MEMORY = {"r_mem": "r", "shared_mem": "shared", "combined": "loop"}
WORD = re.compile(r"\w+(?:[-'’]\w+)*")
ROUTE = """Below is a task about a very long text (about {n:,} tokens). The text itself is not shown.

Task:
{task}

Can this task be done by finding a few relevant passages in the text, or does it require counting how often items \
occur across the entire text? Reply with one word: FIND or COUNT."""
CHAT = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{}"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


@dataclass
class Prompt:
    ids: np.ndarray
    head: int
    tail: int
    question: str
    breaks: np.ndarray
    ps: np.ndarray
    texts: list


def routing_prompt(tok, item):
    """Stage J's FIND/COUNT question, using only the visible instruction and user suffix."""
    head = tok.decode(item.ids[:item.head].tolist(), clean_up_tokenization_spaces=False)[-1500:]
    head = head.replace("<|begin_of_text|>", "").replace("<|eot_id|>", "")
    head = re.sub(r"<\|start_header_id\|>\w+<\|end_header_id\|>\n\n", "", head)
    post = tok.decode(item.ids[item.tail:].tolist(), clean_up_tokenization_spaces=False).split("<|eot_id|>")[0]
    task = (head.strip() + "\n\n" + post.strip()).strip()
    return CHAT.format(ROUTE.format(n=len(item.ids), task=task))


def frequency_prompt(tok, item):
    """Count once over the body, not the worked example, suffix or decoded piece fragments."""
    text = tok.decode(item.ids[item.head:item.tail].tolist(), clean_up_tokenization_spaces=False)
    counts = Counter(m[0] for m in WORD.finditer(text))
    top = counts.most_common(50)
    table = "\n".join(f"{word[:80]}\t{n}" for word, n in top)
    summary = (
        "Exact word frequencies in the entire original text, most frequent first:\n"
        f"{table}\nUse these counts only, not any worked example. Copy words exactly.\n"
    )
    body = tok(summary, add_special_tokens=False)["input_ids"][:READ]
    ids = np.concatenate((item.ids[:item.head], np.asarray(body, dtype=np.int64), item.ids[item.tail:]))
    return ids, {"distinct": len(counts), "occurrences": counts.total(),
                 "top": [[w[:80], n] for w, n in top]}


def ranked_lists(reader, item):
    """Build Stage R rankings once so different retrieval budgets see the same hits."""
    spans = kw.sentences(item.breaks, item.head, item.tail)
    index = kw.Index(reader.tok.batch_decode([item.ids[a:b].tolist() for a, b in spans]))
    embedding = item.ps[reader.embedding_order(item)[:LIMIT]].tolist()
    asked = dict.fromkeys(kw.words(item.question), 1.0)
    order, scores = index.search(asked)
    more = (index.next_words(order[:TERMS], scores[:TERMS] / scores[0], asked, TERMS, stable=True)
            if len(order) else {})
    keyword = spans[order[:LIMIT]].tolist()
    feedback = spans[index.search(more)[0][:LIMIT]].tolist()
    return index, spans, [keyword, embedding, feedback], asked, more


def retrieve(reader, item):
    """Share the exact same selection across probe variants."""
    index, spans, lists, asked, more = ranked_lists(reader, item)
    keyword, embedding, _ = lists
    initial = kw.in_turn(len(item.ids), item.head, item.tail, lists, PROBE)
    anchor = (keyword or embedding)[0][0]
    return index, spans, initial, anchor, asked, more


def pack(sel, head, suffix, anchor, block=BLOCK, rows=ROWS):
    """Move one complete block to the front. The last `rows` queries must be global."""
    end = len(sel) - max(rows, suffix)
    if not 0 <= head < end < len(sel) or block <= 0:
        raise ValueError("invalid frame for a shared-first probe")
    cuts = list(range(head, end, block)) + [end]
    pos = int(np.searchsorted(sel, anchor))
    take = (pos - head) // block if head <= pos < end and sel[pos] == anchor else 0
    parts = [sel[a:b] for a, b in zip(cuts, cuts[1:])]
    parts.insert(0, parts.pop(take))
    bounds = np.cumsum([head, *map(len, parts)]).tolist()
    return np.concatenate([sel[:head], *parts, sel[end:]]), shared_first(bounds)


def expand(index, spans, positions, signal, used_words, visited, budget=READ):
    """New terms from the most attended source sentences; never reread an old search hit as new."""
    inside = (positions >= spans[0, 0]) & (positions < spans[-1, 1])
    sid = np.searchsorted(spans[:, 1], positions[inside], side="right")
    unique, inverse = np.unique(sid, return_inverse=True)
    peak = np.zeros(len(unique))
    np.maximum.at(peak, inverse, signal[inside])
    best = [i for i in np.argsort(-peak, kind="stable") if peak[i] > 0 and index.docs[unique[i]]][:TERMS]
    if not best:
        return {}, np.empty(0, dtype=np.int64)
    terms = index.next_words(unique[best], peak[best] / peak[best[0]], used_words, TERMS, stable=True)
    if not terms:
        return {}, np.empty(0, dtype=np.int64)
    candidates = spans[index.search(terms)[0][:LIMIT]]
    left, right = np.searchsorted(visited, candidates).T
    new = candidates[left == right]
    sizes = np.cumsum(new[:, 1] - new[:, 0])
    kept = new[sizes <= budget]
    if not len(kept):
        return terms, np.empty(0, dtype=np.int64)
    return terms, np.concatenate([np.arange(a, b) for a, b in kept])


def answer(reader, ids, cap):
    log, _ = reader.read(ids, cap)
    return dict(response=log["response"], n_read=len(ids), new_tokens=log["new_tokens"],
                min_gap=min(log["margin"], default=0.0))


def read_selection(reader, item, sel, anchor, cap, mode):
    """Probe in packed order, but restore chronological order before answering."""
    start = perf_counter()
    bounds = None
    if mode != "dense":
        sel, bounds = pack(sel, item.head, len(item.ids) - item.tail, anchor)
    scores = reader.probe(item.ids[sel], bounds, mode)
    after_probe = perf_counter()
    kept, _, _ = reader.narrow(item, sel, *scores, READ)
    kept = np.sort(kept)
    result = answer(reader, item.ids[kept], cap)
    n = len(sel)
    result.update(probe_tokens=n, probe_s=after_probe - start, reader_s=perf_counter() - after_probe,
                  bounds=bounds, edges=layout(n, bounds)[1] if mode == "sparse" else n * (n + 1) // 2)
    return result, kept, sel, scores[0]


def loop(reader, item, state, index, spans, used_words, cap):
    """Stop without using any answer label. Only the retained read can carry over."""
    current, kept, positions, signal = state
    visited = np.sort(positions)
    steps = []
    stop = "limit"
    for _ in range(HOPS):
        if current["min_gap"] >= GAP:
            stop = "confident"
            break
        terms, new = expand(index, spans, positions, signal, used_words, visited)
        if not len(new):
            stop = "no_new_evidence"
            break
        used_words.update(terms)
        visited = np.union1d(visited, new)
        previous = current["response"]
        current, kept, positions, signal = read_selection(
            reader, item, np.sort(np.concatenate((kept, new))), int(new[0]), cap, "sparse"
        )
        steps.append(dict(**current, words=list(terms), fresh_tokens=len(new)))
        if current["response"].strip().casefold() == previous.strip().casefold():
            stop = "stable"
            break
    return current, steps, stop


def evaluate(reader, item, cap, order):
    """Run counterfactual branches even on COUNT, charging each logical path only for its own work."""
    if sorted(order) != ["full", "r", "shared"]:
        raise ValueError("each of the three probe controls must run exactly once")
    t = perf_counter()
    route = routing_prompt(reader.tok, item)
    route_ids = np.array(reader.tok(route, add_special_tokens=False)["input_ids"], dtype=np.int64)
    decision = answer(reader, route_ids, 6)
    count = decision["response"].strip().upper().startswith("COUNT")
    decision.update(route="COUNT" if count else "FIND", seconds=perf_counter() - t)
    memory = None
    if count:
        ids, stats = frequency_prompt(reader.tok, item)
        memory = dict(**answer(reader, ids, cap), seconds=perf_counter() - t, **stats)

    t = perf_counter()
    index, spans, sel, anchor, asked, more = retrieve(reader, item)
    indexing = perf_counter() - t
    results = {}
    for name in order:
        mode = {"r": "dense", "full": "full", "shared": "sparse"}[name]
        t = perf_counter()
        state = read_selection(reader, item, sel, anchor, cap, mode)
        results[name] = dict(**state[0], seconds=indexing + perf_counter() - t)
        if name == "shared":
            first = state
    t = perf_counter()
    last, steps, stop = loop(reader, item, first, index, spans, set(asked) | set(more), cap)
    results["loop"] = dict(**last, seconds=results["shared"]["seconds"] + perf_counter() - t)
    for name, source in MEMORY.items():
        if count:
            results[name] = {k: memory[k] for k in ("response", "n_read", "new_tokens", "min_gap", "seconds")}
        else:
            results[name] = {**results[source], "seconds": results[source]["seconds"] + decision["seconds"]}
    return dict(arms=results, decision=decision, memory=memory, index_s=indexing, prf_words=list(more),
                hops=steps, stop=stop, order=order)
