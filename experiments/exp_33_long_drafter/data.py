"""Exp 33: public long documents + self-written instruction templates for self-distillation (Nemotron answers).

Sources (all public, permissive; downloaded on the Fir login node into $DATA = /scratch/dwjj/data/exp33):
  pg19       emozilla/pg19 (Project Gutenberg books, public domain; Apache-2.0 dataset card)
             train: shards 00000-00001 (2,488 books)     eval: test split (100 books)
  arxiv      ccdv/arxiv-summarization (arXiv full texts; per-paper licenses, research use)
             train: document/train-00000 (13,536)       eval: document/test (6,440)
  govreport  ccdv/govreport-summarization (US government reports, public domain)
             train: document/train-00000 (8,759)        eval: document/test (973)
  wiki       wikimedia/wikipedia 20231101.en shard 00000 (CC-BY-SA 4.0)
             train: row % 20 != 0                        eval: row % 20 == 0
  code       Python sources of permissively licensed packages in the Fir venv (license read from dist-info)
             train: CODE_TRAIN packages                  eval: CODE_EVAL packages (disjoint)
  chat       HuggingFaceH4/ultrachat_200k (MIT): user turns only, the answers are Nemotron's
             train: train_sft shard 00000                eval: test_sft
Excluded: anything under eval/ (RULER, LongBench-v2, NoLiMa, LRA, IMDB), the RULER noise / essay haystack text used
by bigger_bird/eval/niah.py and eval_facts.py, and the exp 21 facts templates. Documents containing any of FORBIDDEN are
dropped (`clean()`), and no seed / template of the exp 21 facts generator is used.
"""
import glob
import os
import random
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

DATA = os.environ.get("EXP33_DATA", "/scratch/dwjj/data/exp33")
CODE_TRAIN = ("torch", "transformers", "datasets", "huggingface_hub", "accelerate", "aiohttp", "jinja2", "numpy")
CODE_EVAL = ("networkx", "sympy")

# RULER haystack fillers (bigger_bird/eval/ruler/ruler_dataset.py), NIAH / facts needles (bigger_bird/eval/niah.py, eval_facts.py).
FORBIDDEN = (
    "The grass is green. The sky is blue.", "Here we go. There and back again.",
    "Pack my box with five dozen liquor jugs", "How vexingly quick daft zebras jump",
    "Sphinx of black quartz, judge my vow", "Glib jocks quiz nymph to vex dwarf",
    "Jackdaws love my big sphinx of quartz", "five watched experts amaze the judge",
    "We promptly judged antique ivory buckles", "quality of the people matters. In most organizations",
    "Cities are machines for serendipity", "The best way to get startup ideas is not to try",
    "Technology is a lever. A small number of people", "Curiosity compounds. The more you know",
    "Writing is thinking. When you force yourself", "special magic", "The access code for the",
    "The serial number of the", "The ticket number for the", "The PIN for the",
)


def clean(text):
    return not any(f in text for f in FORBIDDEN)


KIND = {"pg19": "book", "arxiv": "paper", "govreport": "report", "wiki": "articles", "code": "code"}


# --------------------------------------------------------------------------------------------- document pools
def _parquet(pattern, col):
    import pyarrow.parquet as pq
    out = []
    for f in sorted(glob.glob(pattern)):
        out += pq.read_table(f, columns=[col]).column(col).to_pylist()
    return out


def load_pool(source, split, data=DATA):
    """List of (doc_id, text) for one source / split, filtered by clean()."""
    tr = split == "train"
    if source == "pg19":
        pat = f"{data}/pg19/data/{'train-0000[01]' if tr else 'test'}-*.parquet"
        docs = _parquet(pat, "text")
    elif source == "arxiv":
        docs = _parquet(f"{data}/arxiv/document/{'train-00000' if tr else 'test'}-*.parquet", "article")
    elif source == "govreport":
        docs = _parquet(f"{data}/govreport/document/{'train-00000' if tr else 'test'}-*.parquet", "report")
    elif source == "wiki":
        allw = _parquet(f"{data}/wikipedia/20231101.en/train-00000-*.parquet", "text")
        docs = [t if (i % 20 != 0) == tr else None for i, t in enumerate(allw)]
    elif source == "code":
        docs = code_files(CODE_TRAIN if tr else CODE_EVAL)
        return [(f"code:{p}", t) for p, t in docs if clean(t)]
    else:
        raise ValueError(source)
    return [(f"{source}:{split}:{i}", t) for i, t in enumerate(docs) if t and len(t) > 200 and clean(t)]


def code_files(packages, root=None):
    """(relative path, text) of every .py file of `packages` in site-packages (sorted, deterministic)."""
    import site
    roots = [root] if root else [p for p in site.getsitepackages() + [site.getusersitepackages()] if os.path.isdir(p)]
    out = []
    for r in roots:
        for pkg in packages:
            base = Path(r) / pkg
            if not base.is_dir():
                continue
            for f in sorted(base.rglob("*.py")):
                try:
                    t = f.read_text(errors="ignore")
                except OSError:
                    continue
                if 400 < len(t) < 400_000:
                    out.append((str(f.relative_to(r)), t))
        if out:
            break
    return out


def package_licenses(packages):
    from importlib import metadata
    out = {}
    for p in packages:
        try:
            md = metadata.metadata(p)
            out[p] = md.get("License-Expression") or md.get("License") or "; ".join(
                c for c in md.get_all("Classifier") or [] if c.startswith("License"))
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def chat_pool(split, data=DATA):
    """UltraChat conversations: list of (id, [user turn texts])."""
    import pyarrow.parquet as pq
    f = glob.glob(f"{data}/ultrachat/data/{'train_sft-00000' if split == 'train' else 'test_sft'}-*.parquet")[0]
    t = pq.read_table(f, columns=["prompt_id", "messages"]).to_pylist()
    out = []
    for r in t:
        users = [m["content"] for m in r["messages"] if m["role"] == "user"]
        if users and clean(" ".join(users)) and len(users[0]) < 6000:
            out.append((f"chat:{split}:{r['prompt_id']}", users))
    return out


# --------------------------------------------------------------------------------------------- tasks
GENERIC = [
    ("Summarize the {kind} above in about {n} words.", 600),
    ("Write a detailed summary of the {kind} above, covering its parts in the order they appear.", 800),
    ("List the key points of the {kind} above as a bulleted list, with one or two sentences of explanation each.", 600),
    ("Here is a passage from the {kind} above:\n\n\"{snippet}\"\n\nWhere does this passage appear, what comes right "
     "before and after it, and why does it matter?", 450),
    ("Continue the following passage from the {kind} above for a few paragraphs, staying faithful to the original "
     "text:\n\n\"{snippet}\"", 600),
    ("Quote the sentence that contains the phrase \"{phrase}\" in the {kind} above, then explain what it means in "
     "context.", 350),
    ("What is the {kind} above mainly about? Answer in detail and mention its most surprising details.", 600),
]
SPECIFIC = {
    "book": [("Who are the main characters in the book above? Describe each one and how they change.", 700),
             ("Describe the setting of the story above and how it shapes the plot.", 500),
             ("Write a short essay on the main themes of the book above, with examples from the text.", 700)],
    "paper": [("Explain the main method of the paper above step by step.", 700),
              ("What are the main results and the limitations of the paper above?", 600),
              ("Write an abstract for the paper above.", 350)],
    "report": [("What recommendations does the report above make, and what evidence supports them?", 700),
               ("What problems did the report above identify, and who is affected?", 600)],
    "articles": [("Write a quiz of ten questions with answers based on the articles above.", 700),
                 ("Pick three of the articles above and compare their subjects.", 600)],
    "code": [("Explain what `{name}` in the code above does, step by step.", 600),
             ("Write a docstring and pytest unit tests for `{name}` from the code above.", 800),
             ("Find possible bugs or unhandled edge cases in `{name}` in the code above.", 600),
             ("Summarize the structure of the code above: the modules, the main classes and functions, and how they "
              "interact.", 700)],
}
FOLLOW = [
    ("Can you expand on the second point in more detail?", 450),
    ("Now explain your answer to a ten-year-old.", 400),
    ("Give three quotes from the text that support your answer.", 400),
    ("Rewrite your previous answer as a table.", 450),
    ("What questions does the {kind} leave unanswered?", 400),
    ("Summarize your answer in three sentences.", 200),
]


@dataclass
class Conv:
    turns: list                      # [(question text, max_new)]


@dataclass
class DocTask:
    source: str
    split: str
    target_len: int
    doc_ids: list                    # token ids of the document body
    doc_names: list
    convs: list = field(default_factory=list)
    kind: str = ""


def snippet(tok, ids, rng, lo=0.05, hi=0.9, n=(25, 60)):
    """Decoded text of a short window of the document (whole words, one line)."""
    a = int(len(ids) * rng.uniform(lo, hi))
    txt = tok.decode(ids[a:a + rng.randint(*n)])
    words = txt.replace("\n", " ").split()
    return " ".join(words[1:-1]) if len(words) > 4 else " ".join(words)


def make_question(tok, rng, kind, doc_ids, doc_text_sample, tmpl, follow=False):
    q, mx = tmpl
    if "{name}" in q:
        names = re.findall(r"\bdef ([A-Za-z_]\w{3,})\(", doc_text_sample) or re.findall(r"\bclass ([A-Za-z_]\w+)", doc_text_sample)
        if not names:
            q, mx = GENERIC[0]
        else:
            q = q.replace("{name}", rng.choice(names))
    if "{snippet}" in q:
        q = q.replace("{snippet}", snippet(tok, doc_ids, rng))
    if "{phrase}" in q:
        q = q.replace("{phrase}", " ".join(snippet(tok, doc_ids, rng, n=(8, 14)).split()[:5]))
    return q.replace("{kind}", kind).replace("{n}", str(rng.choice((150, 250, 400)))), mx


def build_doc(tok, pool, rng, target_len, source):
    """Concatenate pool documents (consumed from the front of `pool`, a list) to ~target_len tokens; a single document
    longer than that contributes a contiguous window. Returns (ids, names) or None when the pool is exhausted."""
    ids, names = [], []
    while len(ids) < target_len and pool:
        name, text = pool.pop()
        if source == "code":
            text = f"# ===== File: {name.split(':', 1)[1]} =====\n{text}"
        sep = tok("\n\n", add_special_tokens=False)["input_ids"] if ids else []
        need = target_len - len(ids) - len(sep)
        # tokenize at most ~6 chars / token of what is needed (cheap for 1M-token books)
        piece = tok(text[:max(4000, need * 6)], add_special_tokens=False)["input_ids"]
        if len(piece) > need:
            start = 0 if rng.random() < 0.3 or len(piece) - need < 64 else rng.randrange(0, len(piece) - need)
            piece = piece[start:start + need]
        ids += sep + piece
        names.append(name)
    return (ids, names) if len(ids) >= min(target_len, 512) * 0.9 else None


def doc_convs(tok, rng, kind, doc_ids, n_conv, follow_p=0.4):
    sample = tok.decode(doc_ids[:60000]) if kind == "code" else ""
    pool = GENERIC + SPECIFIC.get(kind, [])
    convs = []
    for _ in range(n_conv):
        t = [make_question(tok, rng, kind, doc_ids, sample, rng.choice(pool))]
        if rng.random() < follow_p:
            t.append(make_question(tok, rng, kind, doc_ids, sample, rng.choice(FOLLOW)))
        convs.append(Conv(t))
    return convs


def chat_template_parts(tok):
    """(prefix, suffix) text around the user content of a one-turn chat, and the follow-up turn builder."""
    s = tok.apply_chat_template([{"role": "user", "content": "<<DOC>>"}], tokenize=False, add_generation_prompt=True)
    pre, suf = s.split("<<DOC>>")
    m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    a = tok.apply_chat_template(m, tokenize=False)
    b = tok.apply_chat_template(m + [{"role": "user", "content": "<<Q>>"}], tokenize=False, add_generation_prompt=True)
    end = a[a.rindex("y") + 1:]
    turn = b[len(a):]
    return pre, suf, end, turn


def train_plan(tok, seed, part, nparts, lengths, sources, n_chat_per_doc=0.5):
    """Infinite generator of DocTask / chat tasks for training (documents partitioned by `part`)."""
    rng = random.Random(seed)
    pools = {}
    for s in sources:
        p = load_pool(s, "train")
        p = [d for i, d in enumerate(p) if i % nparts == part]
        random.Random(seed + zlib.crc32(s.encode())).shuffle(p)
        pools[s] = p
    chats = [c for i, c in enumerate(chat_pool("train")) if i % nparts == part]
    random.Random(seed + 7).shuffle(chats)
    Ls, Lw = zip(*lengths)
    Ss, Sw = zip(*sources.items())
    chat_acc = 0.0
    while True:
        chat_acc += n_chat_per_doc
        while chat_acc >= 1 and chats:
            chat_acc -= 1
            cid, users = chats.pop()
            yield ("chat", cid, users)
        src = rng.choices(Ss, Sw)[0]
        L = rng.choices(Ls, Lw)[0]
        if src == "wiki" and L > 65536:
            L = 65536
        built = build_doc(tok, pools[src], rng, L, src)
        if built is None:
            continue
        ids, names = built
        task = DocTask(src, "train", L, ids, names, kind=KIND[src])
        task.convs = doc_convs(tok, rng, task.kind, ids, 2 if L <= 16384 else 3)
        yield ("doc", task)


EVAL_PLAN = [  # (target tokens, source, count)
    (8192, "pg19", 2), (8192, "arxiv", 1), (8192, "govreport", 1), (8192, "wiki", 1), (8192, "code", 1),
    (32768, "pg19", 2), (32768, "arxiv", 1), (32768, "govreport", 1), (32768, "wiki", 1), (32768, "code", 1),
    (131072, "pg19", 2), (131072, "arxiv", 1), (131072, "govreport", 1),
    (524288, "pg19", 1), (524288, "arxiv", 1),
    (1048576, "pg19", 1), (1048576, "arxiv", 1),
]
EVAL_TASKS = [GENERIC[0], GENERIC[4]]          # summarize; continue-from-snippet (retrieval + copying)


EVAL2_LENGTHS = (8192, 32768, 131072, 524288, 1048576)
EVAL2_SOURCES = ("pg19", "arxiv", "govreport", "wiki", "code", "pg19")
EVAL2_TASKS = [GENERIC[1], GENERIC[2], GENERIC[4], GENERIC[6], GENERIC[3], "specific"]


def eval_plan_v2(tok, seed=3302, max_len=None, max_new=1024):
    """Six held-out documents per length (five sources, pg19 twice), one single-turn task each, rotating over six
    task types per length so every (source, task) pair is covered across lengths; long generations (max_new)."""
    rng = random.Random(seed)
    pools, out = {}, []
    for li, L in enumerate(EVAL2_LENGTHS):
        if max_len and L > max_len:
            continue
        for si, src in enumerate(EVAL2_SOURCES):
            if src not in pools:
                pools[src] = load_pool(src, "eval")
                random.Random(seed + len(src)).shuffle(pools[src])
            built = build_doc(tok, pools[src], rng, L - 600, src)
            if built is None:
                continue
            ids, names = built
            t = DocTask(src, "eval", L, ids, names, kind=KIND[src])
            tm = EVAL2_TASKS[(si + li) % len(EVAL2_TASKS)]
            if tm == "specific":
                tm = rng.choice(SPECIFIC[t.kind])
            q, _ = make_question(tok, rng, t.kind, ids, tok.decode(ids[:60000]) if src == "code" else "", tm)
            t.convs = [Conv([(q, max_new)])]
            out.append(t)
    return out


def eval_plan(tok, seed=3301, max_len=None):
    """Held-out documents (test splits / held-out rows / held-out packages), two single-turn tasks each."""
    rng = random.Random(seed)
    pools = {}
    out = []
    for L, src, cnt in EVAL_PLAN:
        if max_len and L > max_len:
            continue
        if src not in pools:
            pools[src] = load_pool(src, "eval")
            random.Random(seed + len(src)).shuffle(pools[src])
        for _ in range(cnt):
            built = build_doc(tok, pools[src], rng, L - 600, src)
            if built is None:
                continue
            ids, names = built
            t = DocTask(src, "eval", L, ids, names, kind=KIND[src])
            t.convs = [Conv([make_question(tok, rng, t.kind, ids, tok.decode(ids[:60000]) if src == "code" else "",
                                           tm)]) for tm in EVAL_TASKS]
            for c in t.convs:
                c.turns = [(q, 384) for q, _ in c.turns]
            out.append(t)
    return out
