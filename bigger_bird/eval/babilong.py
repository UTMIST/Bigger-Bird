"""BABILong-style reasoning prompts at any length, up to 4M tokens (BUDGET_RD.md C.7).

BABILong (Kuratov et al., 2024) hides the facts of a bAbI task in PG19 book text and asks the bAbI question at the
end. The published sets stop at 1M (and a 10M set); this builder follows the same recipe at any token length so 1M,
2M and 4M use one procedure:
  * facts and question: the task's bAbI samples from RMT-team/babilong (`data/qaN/0k.json`, 100 per task), pinned;
  * background: PG19 test books (emozilla/pg19-test, pinned), whitespace-normalised and split into sentences, read
    in a per-prompt random book order from a random start sentence;
  * the fact sentences are inserted in order at uniformly random sentence slots of the background;
  * prompt: task instruction + context + question + "Answer with a single word.", in the model's chat format.
Tasks: qa1 (latest location of a person), qa2 (two supporting facts: where is an item that someone carried),
qa3 (three supporting facts: where was an item before a given place), qa4 (two-argument relations between rooms),
qa5 (three-argument relations: who gave what to whom). Scoring (`score_vocab`): the first word of the task's answer
vocabulary in the reply must be the gold one.
"""
import json
import random
import re

BABILONG = ("RMT-team/babilong", "ee0d588794c7ac098062ee0d247c733d62e94fe2")
PG19 = ("emozilla/pg19-test", "c5e39bf32e33f9111323aa68d7d9000d22722035",
        "data/test-00000-of-00001-29a571947c0b5ccc.parquet")
CHARS_PER_TOKEN = 4.376          # PG19 after whitespace normalisation, Llama-3 tokenizer (measured on 3M characters)

_LOC = ("I will give you context with the facts about positions of different persons hidden in some random text and a "
        "question. You need to answer the question based only on the information from the facts.")
_ITEMS = ("I will give you context with the facts about locations and actions of different persons hidden in some random "
          "text and a question. You need to answer the question based only on the information from the facts. If a "
          "person got an item in the first location and travelled to the second location the item is also in the "
          "second location. If a person dropped an item in the first location and moved to the second location the "
          "item remains in the first location.")
INSTRUCTIONS = {
    "qa1": _LOC + " If a person was in different locations, use the latest location to answer the question.",
    "qa2": _ITEMS,
    "qa3": _ITEMS,
    "qa4": ("I will give you context with the facts about different places and their relations to each other hidden in "
            "some random text and a question. You need to answer the question based only on the information from the "
            "facts."),
    "qa5": ("I will give you context with the facts about locations and actions of different persons hidden in some "
            "random text and a question. You need to answer the question based only on the information from the "
            "facts. Pay attention to who gave which item to whom."),
}

_cache = {}


def _samples(task):
    if task not in _cache:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(BABILONG[0], f"data/{task}/0k.json", repo_type="dataset", revision=BABILONG[1])
        _cache[task] = json.load(open(path))
    return _cache[task]


def _books():
    if "books" not in _cache:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(PG19[0], PG19[2], repo_type="dataset", revision=PG19[1])
        texts = pq.read_table(path).column("text").to_pylist()
        _cache["books"] = [re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", t).strip()) for t in texts]
    return _cache["books"]


def vocab(task):
    """Every gold answer of the task, lower case (bAbI answers come from a small closed set)."""
    return sorted({s["target"].strip().lower() for s in _samples(task)})


def facts_of(task, idx):
    """The fact sentences of bAbI sample `idx`, in story order (as `build` inserts them)."""
    return [f for f in re.split(r"(?<=\.)\s+", _samples(task)[idx]["input"].strip()) if f]


def fact_positions(tokenizer, text, facts):
    """Token positions (in `tokenize_prompt(text)`) of every token that overlaps a fact sentence. The facts are found in
    order after "<context>", as `build` inserted them."""
    from bigger_bird.runtime.model_config import tokenize_prompt
    enc = tokenize_prompt(tokenizer, text, truncation=False, return_offsets_mapping=True)
    spans, at = [], text.index("<context>")
    for f in facts:
        s = text.index(f, at)
        spans.append((s, s + len(f)))
        at = s + len(f)
    out, j = [], 0
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        if j < len(spans) and b > spans[j][0] and a < spans[j][1]:
            out.append(i)
    return out


def build(task, idx, n_chars, seed=42):
    """(context, question, target) for bAbI sample `idx` of `task` with ~n_chars of background."""
    s = _samples(task)[idx]
    facts = facts_of(task, idx)
    rng = random.Random(seed * 1_000_003 + idx * 101 + int(task[2:]))
    books = _books()
    order = rng.sample(range(len(books)), len(books))
    bg, total, first = [], 0, True
    budget = n_chars - sum(len(f) + 1 for f in facts)
    for b in order:
        sents = books[b]
        start = rng.randrange(len(sents)) if first else 0
        first = False
        for sent in sents[start:]:
            if total >= budget:
                break
            bg.append(sent)
            total += len(sent) + 1
        if total >= budget:
            break
    slots = sorted(rng.sample(range(len(bg) + 1), len(facts)))
    out, j = [], 0
    for i in range(len(bg) + 1):
        while j < len(facts) and slots[j] == i:
            out.append(facts[j])
            j += 1
        if i < len(bg):
            out.append(bg[i])
    return " ".join(out), s["question"].strip(), s["target"].strip()


def prepare_babilong(tokenizer, task, n_tokens, count, start=0, seed=42):
    """Rows for scale_1m: `task` is "babilong_qaN"; `n_tokens` is the target prompt length in tokens."""
    from bigger_bird.runtime.model_config import MAX_CONTEXT, render_prompt, tokenize_prompt
    qa = task.split("_", 1)[1]
    rows = []
    for idx in range(start, start + count):
        n_chars = int(n_tokens * CHARS_PER_TOKEN)
        for _ in range(3):                      # correct the length once or twice if the book mix tokenizes differently
            context, question, target = build(qa, idx, n_chars, seed)
            text = (f"{INSTRUCTIONS[qa]}\n\n<context>\n{context}\n</context>\n\nQuestion: {question}\n"
                    f"Answer with a single word.")
            text = render_prompt(tokenizer, text)
            ids = tokenize_prompt(tokenizer, text, truncation=False)["input_ids"]
            if abs(len(ids) - n_tokens) <= 0.03 * n_tokens and len(ids) + 160 <= MAX_CONTEXT:
                break
            n_chars = int(n_chars * n_tokens / len(ids))
        if len(ids) + 160 > MAX_CONTEXT:
            raise ValueError(f"{task} idx {idx}: {len(ids)} tokens exceeds the context")
        rows.append({"idx": idx, "task": task, "text": text, "answers": [target], "answer": target,
                     "vocab": vocab(qa), "tokens": len(ids), "depth": None, "seed": seed, "spans": None,
                     "facts": facts_of(qa, idx)})
    return rows


def question_after(text):
    """The BABILong question in `text`, the prompt from "</context>" on. The filler books can hold "Question: " too, and
    their sentences are joined without newlines, so a search over the whole prompt can return the rest of the context."""
    q = re.search(r"Question: (.*)\n", text).group(1).strip()
    if len(q) > 500:
        raise ValueError(f"question of {len(q)} characters: {q[:80]!r}")
    return q


def score_vocab(gen, gold, words):
    """First answer-vocabulary word in the reply (case-insensitive, whole word) must be the gold answer."""
    pat = r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"
    m = re.search(pat, gen.lower())
    return bool(m) and m.group(1) == gold.lower()
