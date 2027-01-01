"""LongMemEval (Wu et al., ICLR 2025) prompts, selections and checks for Bigger Bird (BUDGET_RD.md stage H).

500 open-ended questions about one user's long, dated chat history. `s` is ~115K tokens per question (~40-60 chat
sessions), `m` ~1.5M (~500 sessions), `oracle` only the sessions that hold the evidence. Dataset pinned below.

Prompts follow the official runner exactly (github.com/xiaowu0162/LongMemEval, src/generation/run_generation.py, checked
against it on all 500 oracle entries): `full-history-session`, `json` history format (the authors' recommendation),
never truncated (our checkpoint reads 4M tokens). Reading styles, each with its official prompt and answer length:
  direct  "... Answer:"                 500 new tokens
  con     "... Answer (step by step):"  800 new tokens (the authors' recommendation: extract, then reason)

`order` fixes which questions run first: the 470 non-preference questions (preference answers are graded on taste),
interleaved so that any prefix has every type in proportion. The pilot is its first 10.

  python -m bigger_bird.eval.longmemeval --out <file.json> [--split s] [--styles direct,con]   # CPU: lengths of every prompt
"""
import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

REPO = ("xiaowu0162/longmemeval-cleaned", "98d7416c24c778c2fee6e6f3006e7a073259d48f")
FILES = {"s": "longmemeval_s_cleaned.json", "m": "longmemeval_m_cleaned.json", "oracle": "longmemeval_oracle.json"}
_INTRO = ("I will give you several history chats between you and a user. Please answer the question based on the "
          "relevant chat history.")
_STEPS = (" Answer the question step by step: first extract all the relevant information, and then reason over the "
          "information to get the answer.")
_REST = "\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer"
STYLES = {"direct": (_INTRO + _REST + ":", 500), "con": (_INTRO + _STEPS + _REST + " (step by step):", 800),
          # not official: "direct" with the question at the start too, inside the 64 tokens every Bigger Bird token sees
          "qfirst": ("Question: <question>\n\n" + _INTRO + _REST + ":", 500)}
SKIP_TYPES = ("single-session-preference",)


# ---- data ----

def load(split="s", path=None):
    """The dataset's entries. `path` overrides the pinned Hugging Face download."""
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO[0], FILES[split], repo_type="dataset", revision=REPO[1])
    return json.loads(Path(path).read_text())


def is_abs(entry):
    """Trick question: the answer is not in the history, and the model should say so."""
    return entry["question_id"].endswith("_abs")


def order(entries, seed=2026):
    """Indices of the non-preference questions in run order: shuffled within each type, then the types interleaved in
    proportion, so every prefix is a stratified sample."""
    by_type = {}
    for i, e in enumerate(entries):
        if e["question_type"] not in SKIP_TYPES:
            by_type.setdefault(e["question_type"], []).append(i)
    keyed = []
    for t in sorted(by_type):
        idx = sorted(by_type[t], key=lambda i: entries[i]["question_id"])
        random.Random(f"{seed}:{t}").shuffle(idx)
        keyed += [((j + 0.5) / len(idx), t, i) for j, i in enumerate(idx)]
    return [i for _, _, i in sorted(keyed)]


# ---- prompt ----

def build(entry, style):
    """(user message, character spans). Spans: head_end (end of the instruction), tail_start (start of "Current Date"),
    question, and per session its id, date, header, whole span, evidence flag and turns (role, span, has_answer)."""
    template = STYLES[style][0]
    head, rest = template.split("{}", 1)
    head = head.replace("<question>", entry["question"])
    parts, pos = [head], len(head)

    def add(s):
        nonlocal pos
        parts.append(s)
        a, pos = pos, pos + len(s)
        return [a, pos]

    evidence, sessions = set(entry["answer_session_ids"]), []
    hist = sorted(zip(entry["haystack_dates"], entry["haystack_session_ids"], entry["haystack_sessions"]),
                  key=lambda x: x[0])
    for i, (date, sid, turns) in enumerate(hist):
        header = add(f"\n### Session {i + 1}:\nSession Date: {date}\nSession Content:\n\n")
        add("[")
        out = []
        for j, t in enumerate(turns):
            if j:
                add(", ")
            span = add(json.dumps({k: v for k, v in t.items() if k != "has_answer"}))
            out.append({"role": t["role"], "span": span, "has_answer": bool(t.get("has_answer"))})
        add("]\n")
        sessions.append({"id": sid, "date": date, "header": header, "span": [header[0], pos],
                         "evidence": sid in evidence, "turns": out})
    tail_start = pos
    a, b, c = rest.split("{}")
    add(a + entry["question_date"] + b)
    question = add(entry["question"])
    add(c)
    return "".join(parts), {"head_end": len(head), "tail_start": tail_start, "question": question, "sessions": sessions}


def make_item(tokenizer, entry, style):
    """One prompt ready to run: token ids, token spans, gold answer and bookkeeping."""
    from bigger_bird.runtime.model_config import render_prompt, tokenize_prompt
    text, spans = build(entry, style)
    rendered = render_prompt(tokenizer, text)
    at = rendered.index(text)                         # the chat template adds a header and a footer
    enc = tokenize_prompt(tokenizer, rendered, truncation=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    off = np.asarray(enc["offset_mapping"], dtype=np.int64)

    def tok(span):
        """Tokens overlapping characters [a, b) of the user message."""
        a, b = span[0] + at, span[1] + at
        return [int(np.searchsorted(off[:, 1], a, side="right")), int(np.searchsorted(off[:, 0], b, side="left"))]

    sessions = [{**s, "header": tok(s["header"]), "span": tok(s["span"]),
                 "turns": [{**t, "span": tok(t["span"])} for t in s["turns"]]} for s in spans["sessions"]]
    return {"qid": entry["question_id"], "type": entry["question_type"], "abs": is_abs(entry), "style": style,
            "question": entry["question"], "answer": str(entry["answer"]), "question_date": entry["question_date"],
            "ids": ids, "n": len(ids), "sha256": hashlib.sha256(ids.astype("<u4").tobytes()).hexdigest(),
            "spans": {"head_end": tok([0, spans["head_end"]])[1], "tail_start": tok([spans["tail_start"], len(text)])[0],
                      "question": tok(spans["question"]), "sessions": sessions},
            "rounds": _rounds(entry, sessions)}


def _rounds(entry, sessions):
    """Chat rounds (a user turn and the replies to it): session index, token span, plain text. Search units of `rag`."""
    text = {sid: turns for sid, turns in zip(entry["haystack_session_ids"], entry["haystack_sessions"])}
    out = []
    for i, s in enumerate(sessions):
        for t, raw in zip(s["turns"], text[s["id"]]):
            if t["role"] == "user" or not out or out[-1]["session"] != i:
                out.append({"session": i, "span": list(t["span"]), "text": raw["content"]})
            else:
                out[-1]["span"][1] = t["span"][1]
                out[-1]["text"] += "\n" + raw["content"]
    return out


def describe(item):
    """The JSON-safe facts about a prompt that every result row carries."""
    sp, n = item["spans"], item["n"]
    ev = [s for s in sp["sessions"] if s["evidence"]]
    turns = [t for s in sp["sessions"] for t in s["turns"] if t["has_answer"]]
    return {k: item[k] for k in ("qid", "type", "abs", "style", "question", "answer", "question_date", "n", "sha256")} | {
        "n_sessions": len(sp["sessions"]), "n_rounds": len(item["rounds"]), "head_end": sp["head_end"],
        "tail_start": sp["tail_start"], "question_span": sp["question"], "question_to_end": n - sp["question"][0],
        "evidence_sessions": [{"id": s["id"], "date": s["date"], "span": s["span"], "header": s["header"],
                               "depth": round(s["span"][0] / n, 4)} for s in ev],
        "evidence_turns": [{"role": t["role"], "span": t["span"], "depth": round(t["span"][0] / n, 4)} for t in turns]}


# ---- selections (sorted token positions of the prompt) ----

def _join(n, spans):
    keep = np.zeros(n, dtype=bool)
    for a, b in spans:
        keep[a:b] = True
    return np.flatnonzero(keep)


def frame(item):
    """The instruction and the question, no chat history."""
    return [[0, item["spans"]["head_end"]], [item["spans"]["tail_start"], item["n"]]]


def sel_none(item):
    return _join(item["n"], frame(item))


def sel_oracle(item, whole_sessions):
    """The evidence sessions whole, or just their evidence turns with each session's date line. None if unlabelled."""
    spans = []
    for s in item["spans"]["sessions"]:
        turns = [t["span"] for t in s["turns"] if t["has_answer"]]
        if whole_sessions and s["evidence"]:
            spans.append(s["span"])
        elif not whole_sessions and turns:
            spans += [s["header"]] + turns
    return _join(item["n"], frame(item) + spans) if spans else None


def with_headers(item, sel):
    """`sel` plus the date line of every chat session it keeps any text of."""
    keep = np.zeros(item["n"], dtype=bool)
    keep[sel] = True
    for s in item["spans"]["sessions"]:
        if keep[s["span"][0]:s["span"][1]].any():
            keep[s["header"][0]:s["header"][1]] = True
    return np.flatnonzero(keep)


_STOP = set("a about an and any are at be been both but by can could did do does during each for from give given gave had has "
            "have how i if in into is it its just many me most much my of on or our past recent recently remind so that "
            "the their them then there these they this those to us was we were what when where which who whose will with "
            "would you your".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.replace("\\n", " ").lower()) if w not in _STOP]


def bm25(docs, query, k1=1.2, b=0.75):
    """BM25 score of every document (word lists from `words`) for the query text."""
    terms = set(words(query))
    avg = sum(len(d) for d in docs) / max(1, len(docs)) or 1.0
    tfs = [Counter(w for w in d if w in terms) for d in docs]
    df = Counter(t for c in tfs for t in c)
    idf = {t: math.log(1 + (len(docs) - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return np.array([sum(idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg)) for t, f in c.items())
                     for c, d in zip(tfs, docs)])


def sel_rag(item, budget):
    """Ordinary keyword retrieval: whole chat rounds in BM25 order, with their session's date line, while they fit in
    `budget` tokens (a first round that alone is too long is cut to fit)."""
    scores = bm25([words(r["text"]) for r in item["rounds"]], item["question"])
    used, spans, seen = 0, [], set()
    for j in np.argsort(-scores, kind="stable"):
        r = item["rounds"][j]
        header = item["spans"]["sessions"][r["session"]]["header"]
        cost = r["span"][1] - r["span"][0] + (0 if r["session"] in seen else header[1] - header[0])
        if scores[j] <= 0:
            break
        if used + cost > budget:
            if used == 0:
                spans += [header, [r["span"][0], r["span"][0] + budget - (header[1] - header[0])]]
                break
            continue
        spans += [header, r["span"]]
        seen.add(r["session"])
        used += cost
    return _join(item["n"], frame(item) + spans)


def block_scores(tokenizer, item, block=32, head=256, tail=256):
    """[n] keyword score of the same token blocks `lean_prefill.zoom_select` ranks: every token carries its block's."""
    ids, n = item["ids"], item["n"]
    starts = range(head, n - tail, block)
    docs = [words(tokenizer.decode(ids[s:min(s + block, n - tail)].tolist())) for s in starts]
    out = np.zeros(n, dtype=np.float32)
    for s, v in zip(starts, bm25(docs, item["question"])):
        out[s:min(s + block, n - tail)] = v
    return out


# ---- chat messages as units: skim, check each, answer (stage H.2) ----

MARK = "@@@@"                                             # where a message goes in CHECK
CHECK = ("Here is one message from my past chats with an assistant:\n" + MARK + "\n\nQuestion (asked on {date}): {q}\n"
         "Does the message contain information that helps answer the question? Reply with only Yes or No.")


def messages(item):
    """Every chat message: (session index, a, b, has_answer)."""
    return [(i, *t["span"], t["has_answer"]) for i, s in enumerate(item["spans"]["sessions"]) for t in s["turns"]]


def pieces(item, size=256, least=64):
    """(message, a, b) for every chat message, long ones cut every `size` tokens (a last cut under `least` joins the one
    before)."""
    out = []
    for m, (_, a, b, _) in enumerate(messages(item)):
        cuts = list(range(a, b, size))
        if len(cuts) > 1 and b - cuts[-1] < least:
            cuts.pop()
        out += [(m, x, y) for x, y in zip(cuts, cuts[1:] + [b])]
    return out


def piece_scores(ps, score, top=16):
    """[pieces]: the mean of each piece's `top` highest token scores (`score` [n])."""
    return np.array([np.sort(score[a:b])[-top:].mean() for _, a, b in ps])


def check_prompts(tokenizer, item, ps):
    """One short prompt per piece, as token ids: its chat's date line, the piece, the question, "Yes or No?"."""
    from bigger_bird.runtime.model_config import render_prompt, tokenize_prompt
    text = CHECK.format(q=item["question"].replace(MARK, " "), date=item["question_date"])
    pre, post = render_prompt(tokenizer, text).split(MARK)
    pre, post = tokenize_prompt(tokenizer, pre)["input_ids"], tokenizer(post, add_special_tokens=False)["input_ids"]
    ms, ids, sess = messages(item), item["ids"], item["spans"]["sessions"]
    return [list(pre) + ids[slice(*sess[ms[m][0]]["header"])].tolist() + ids[a:b].tolist() + list(post) for m, a, b in ps]


def sel_pieces(item, ranked, budget, whole=512):
    """The frame plus the pieces (message, a, b) in the given order, each with its chat's date line, while they fit in
    `budget` tokens. A piece of a message of at most `whole` tokens brings the whole message."""
    ms, sess = messages(item), item["spans"]["sessions"]
    keep, used, spans = np.zeros(item["n"], dtype=bool), 0, []
    for m, a, b in ranked:
        i, A, B, _ = ms[m]
        new = [[A, B] if B - A <= whole else [a, b], sess[i]["header"]]
        trial = keep.copy()
        for x, y in new:
            trial[x:y] = True
        cost = int(trial.sum()) - int(keep.sum())
        if used + cost <= budget:
            keep, used, spans = trial, used + cost, spans + new
    return _join(item["n"], frame(item) + spans)


# ---- checks on a selection and on an answer ----

def evidence_ranks(item, score, block=32, head=256, tail=256):
    """For every evidence turn, the rank (0 = best) of its best block among the blocks `lean_prefill.zoom_select` ranks
    by `score` [n]; -1 if the turn lies in the head or tail, which every re-read keeps."""
    lo, hi = head, item["n"] - tail
    nb = -(-(hi - lo) // block)
    pad = np.full(nb * block, -np.inf)
    pad[:hi - lo] = score[lo:hi]
    rank = np.empty(nb, dtype=np.int64)
    rank[np.argsort(-pad.reshape(nb, block).max(1), kind="stable")] = np.arange(nb)
    out = []
    for a, b in (t["span"] for s in item["spans"]["sessions"] for t in s["turns"] if t["has_answer"]):
        i, j = max(a, lo) - lo, min(b, hi) - lo
        out.append(int(rank[i // block:(j - 1) // block + 1].min()) if j > i else -1)
    return out


def coverage(item, sel, text=None):
    """What a read kept: evidence turns (share of their tokens; turns at least half kept), evidence sessions touched,
    their date lines, all sessions touched, and whether the gold answer's words appear in the kept text."""
    keep = np.zeros(item["n"], dtype=bool)
    keep[np.asarray(sel)] = True
    got = lambda a, b: float(keep[a:b].mean()) if b > a else 0.0
    sess = item["spans"]["sessions"]
    body = lambda s: any(keep[t["span"][0]:t["span"][1]].any() for t in s["turns"])
    turns = [got(*t["span"]) for s in sess for t in s["turns"] if t["has_answer"]]
    sizes = [t["span"][1] - t["span"][0] for s in sess for t in s["turns"] if t["has_answer"]]
    ev = [s for s in sess if s["evidence"]]
    out = {"tokens": int(keep.sum()), "sessions": sum(map(body, sess)),
           "date_lines": sum(got(*s["header"]) == 1.0 for s in sess),
           "evidence_sessions": len(ev), "evidence_sessions_touched": sum(map(body, ev)),
           "evidence_date_lines": sum(got(*s["header"]) == 1.0 for s in ev)}
    if turns:
        out.update(evidence_turns=len(turns), evidence_turns_half=sum(x >= 0.5 for x in turns),
                   evidence_turn_recall=[round(x, 3) for x in turns],
                   evidence_recall=round(sum(x * s for x, s in zip(turns, sizes)) / max(1, sum(sizes)), 4))
    if text is not None and not item["abs"]:
        out["gold_in_text"] = contains_gold(item["answer"], text)
    return out


_NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _norm(s):
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s.lower().replace("\\n", " "))
    return " ".join(_NUM.get(w, w) for w in re.findall(r"[a-z0-9.:$%]+", s)).replace(". ", " ").rstrip(".")


def gold_variants(answer):
    """Short forms of a gold answer, any of which counts ("25 minutes and 50 seconds (or 25:50)" -> both)."""
    parts = re.split(r"\bor\b|[()]|\. |;", answer)
    out = {_norm(re.sub(r"\b(is|are) also acceptable\b.*|including the last day|^the |^a ", "", p.strip(), flags=re.I))
           for p in parts + [answer]}
    return {v for v in out if v}


def contains_gold(answer, text):
    t = f" {_norm(text)} "
    return any(f" {v} " in t for v in gold_variants(answer))


_REFUSE = re.compile(r"not (?:enough|mention|provide|specif|state|includ|contain|discuss|find)|no (?:information|mention|record)"
                     r"|n't (?:mention|have|find|provide|specif|see|any)|unable|cannot|can't|insufficient|unknown")


def auto_score(item, response):
    """A rough automatic mark (gold words present; or a refusal, for trick questions). The real mark is blind grading
    by the official rubric (`experiments.search.longmem_report`)."""
    return bool(_REFUSE.search(response.lower())) if item["abs"] else contains_gold(item["answer"], response)


def main():
    from bigger_bird.eval.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="s")
    p.add_argument("--styles", default="direct")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tokenizer, entries = load_tokenizer(), load(a.split)
    rows = []
    for k, i in enumerate(order(entries)):
        for style in a.styles.split(","):
            rows.append({"idx": k, **describe(make_item(tokenizer, entries[i], style))})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"dataset": REPO, "split": a.split, "rows": rows}))
    n = sorted(r["n"] for r in rows)
    print(json.dumps({"prompts": len(rows), "tokens_min": n[0], "tokens_median": n[len(n) // 2], "tokens_max": n[-1],
                      "tokens_mean": sum(n) / len(n), "question_to_end_max": max(r["question_to_end"] for r in rows),
                      "first_10": [(r["qid"], r["type"], r["n"]) for r in rows[:10 * len(a.styles.split(","))]]}, indent=1))


if __name__ == "__main__":
    main()
