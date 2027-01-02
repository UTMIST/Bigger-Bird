"""Stage V (docs/BUDGET_RD.md): the model says what is missing, and Search + Re-read runs again for it.

`main` is Stage R unchanged: search, read 16,384 tokens, keep 2,048, answer. One round of the loop adds:
  1. note     the model reads the kept text and writes three lines: the facts it has, what is missing, and what to
              search for;
  2. search   Stage R's search with that last line as the query;
  3. re-read  the kept text plus the new hits fill 16,384 tokens, and the attention keeps 2,048 again. Sentences that
              the note restates always stay.
Every arm answers from at most 2,048 tokens:
  main, loop1, loop2     text only, with exactly Stage R's prompt
  ..._notes              the model's facts and missing line come along and use up part of the 2,048
  story, story_notes     BABILong only, a ceiling: every story sentence and no filler, as if search were perfect
`main_notes` is the control that separates writing notes from searching again. Nothing here sees an answer, a fact
position or the name of a benchmark. All reads use full attention.
"""
import copy
import re
from time import perf_counter

import numpy as np

from bigger_bird.eval import ruler_pieces as rp
from experiments.search import keyword as kw

POOL, READ = 16384, 2048                        # Stage R's first read and final read
FOUND, NEW_WORDS, LONGEST = 5, 5, 20000         # Stage R's second keyword search
NOTE_TOKENS, RESTATED = 192, 0.8
ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
NOTE = """

Do not answer yet. You are only seeing passages that a search picked out of a much longer text, so something you need \
may be missing. Write exactly three short lines:
Facts: what the passages say that helps with the question, copied closely.
Missing: what you still need to find out to be sure of the answer.
Search: one sentence you would expect the missing passage to say."""
FIELD = re.compile(r"(?i)(?:(?<=\s)|^)[*_]*(facts|missing|search)[*_]*\s*:[*_]*")
EMPTY = {"none", "nothing", "n", "na"}


def parse(text):
    """The three lines of a note, by name. A line the model left out is empty."""
    out = dict(facts="", missing="", search="")
    parts = FIELD.split(text)
    for name, body in zip(parts[1::2], parts[2::2]):
        out[name.lower()] = out[name.lower()] or " ".join(body.split())
    return out


def query_of(note, question):
    """What to search for: the search line, or the next line of the note that says something."""
    return next((note[k] for k in ("search", "missing", "facts") if set(kw.words(note[k])) - EMPTY), question)


def shown(notes):
    """The notes as the model sees them later: every round's facts and the last round's missing line."""
    lines = ["Facts: " + n["facts"] for n in notes if n["facts"]]
    lines += ["Missing: " + notes[-1]["missing"]] if notes and notes[-1]["missing"] else []
    return "\n\nYour notes from reading earlier passages of this text:\n" + "\n".join(lines) + "\n" if lines else ""


class Archive:
    """One text, indexed once: BM25 over sentences and embeddings of 64-token pieces."""

    def __init__(self, reader, item):
        self.reader, self.item = reader, item
        self.spans = self.units()
        self.index = kw.Index(reader.tok.batch_decode([item.ids[a:b].tolist() for a, b in self.spans]))
        self.vec = reader.emb.vectors(item.texts)

    def units(self):
        """The sentences that keyword search ranks, as token spans."""
        return kw.sentences(self.item.breaks, self.item.head, self.item.tail)

    def search(self, query):
        """Stage R's ranked lists for `query` (keywords, embedding, keywords again with five words of the best hits)."""
        import torch
        from experiments.search.ezoom import QUERY

        asked = dict.fromkeys(kw.words(query), 1.0)
        order, scores = self.index.search(asked)
        more = (self.index.next_words(order[:FOUND], scores[:FOUND] / scores[0], asked, NEW_WORDS, stable=True)
                if len(order) else {})
        near = torch.argsort(self.vec @ self.reader.emb.vectors([QUERY + query])[0], descending=True, stable=True)
        hits = lambda found: self.spans[found[:LONGEST]].tolist()
        return [hits(order), self.item.ps[near[:LONGEST].cpu().numpy()].tolist(),
                hits(self.index.search(more)[0])], list(asked), list(more)

    def fill(self, lists, held=()):
        it = self.item
        return kw.in_turn(len(it.ids), it.head, it.tail, lists, POOL, held)

    def restated(self, sel, facts):
        """Token positions of the sentences of the read `sel` that `facts` repeats, at most half of a final read."""
        said, body = set(kw.words(facts)), sel[(sel >= self.item.head) & (sel < self.item.tail)]
        out, used = [], 0
        for i in np.unique(np.searchsorted(self.spans[:, 1], body, side="right")):
            a, b = self.spans[i]
            lo, hi = np.searchsorted(body, (a, b))
            words = set(self.index.docs[i])
            if (hi - lo == b - a and len(words) > 1 and len(words & said) >= RESTATED * len(words)
                    and used + b - a <= READ // 2):
                out.append(np.arange(a, b))
                used += b - a
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def keep(item, sel, pair, budget, fixed=()):
    """Stage R's pick: `budget` tokens of the read `sel`, in 64-token pieces that the last position (pair[0]) and the
    question rows (pair[1]) choose in turn. Positions in `fixed` stay and count toward the budget."""
    import torch
    from experiments.search.ruler_loop import on_pieces

    end = len(sel) - (len(item.ids) - item.tail)
    ps = rp.cut(item.breaks[sel], item.head, end, 64)
    order = rp.merge(*(torch.argsort(on_pieces(ps, torch.from_numpy(x[:len(sel)]).cuda()), descending=True,
                                     stable=True).cpu().numpy() for x in pair))
    on = np.isin(sel, fixed)
    used = int(on[item.head:end].sum())
    for k in order:
        a, b = ps[k]
        new = int(b - a - on[a:b].sum())
        if used + new <= budget:
            on[a:b] = True
            used += new
    on[:item.head] = on[end:] = True
    return sel[on]


def timed(f, *args):
    """(what `f` returns, seconds), with the GPU idle before and after."""
    import torch
    sync = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    sync()
    t = perf_counter()
    out = f(*args)
    sync()
    return out, perf_counter() - t


class Loop:
    """One question: `start` runs Stage R, then every `round` adds one. `arms` holds the answers and `log` the steps."""
    archive_of = Archive                                    # final_run.py has one for chats

    def __init__(self, reader, item, cap, probe, note=NOTE, guided=False, notes_arms=True):
        """`guided`: the 2K pick also sees the notes. It changed more answers and gained nothing on `dev`, so it is off.
        `notes_arms`: also answer with the notes alongside. No other arm depends on those reads."""
        self.reader, self.item, self.cap, self._probe, self.note, self.guided = reader, item, cap, probe, note, guided
        self.notes_arms = notes_arms
        self.arms, self.notes, self.log, self.spent = {}, [], [], 0.0
        self.after = item.ids[item.tail:]
        eot = np.flatnonzero(self.after == reader.tok.convert_tokens_to_ids("<|eot_id|>"))[0]
        self.ask = self.after[:eot]                         # the user's own words; an answer prefix can follow them

    def fork(self, note, guided):
        """The same question after `start`, to go on with another note prompt."""
        x = copy.copy(self)
        x.note, x.guided, x.arms, x.notes, x.log = note, guided, dict(self.arms), [], list(self.log)
        return x

    def tokens(self, text):
        return np.array(self.reader.tok(text, add_special_tokens=False)["input_ids"], dtype=np.int64)

    def prompt(self, sel, notes, last):
        """The head and text of a selection, the notes, then `last`."""
        return np.concatenate([self.item.ids[sel[sel < self.item.tail]], self.tokens(shown(notes)), last])

    def step(self, f, *args):
        """Run one step that every later arm pays for."""
        out, seconds = timed(f, *args)
        self.spent += seconds
        return out, round(seconds, 4)

    def probe(self, sel, notes):
        """Both attention signals of a first read. The text comes first, so its positions are those of `sel`."""
        return self._probe(self.reader, self.prompt(sel, notes if self.guided else [], self.after), "dense")

    def answer(self, name, sel, notes=(), spent=None):
        """A final read. Its own time belongs to this arm alone."""
        ids = self.prompt(sel, notes, self.after)
        (log, _), seconds = timed(self.reader.read, ids, self.cap)
        self.arms[name] = dict(response=log["response"], n_read=len(ids), new_tokens=log["new_tokens"], sel=sel,
                               margin=log["margin"][0], seconds=(self.spent if spent is None else spent) + seconds)

    def write(self, sel, notes):
        """The model's note after reading `sel` and its earlier notes."""
        ask = np.concatenate([self.ask, self.tokens(self.note + ASSISTANT + "Facts:")])
        log, _ = self.reader.read(self.prompt(sel, notes, ask), NOTE_TOKENS)
        return {**parse("Facts:" + log["response"]), "raw": log["response"], "new_tokens": log["new_tokens"]}

    def pick(self, fixed):
        """The 2,048 tokens of the first read that go into the final one."""
        return keep(self.item, self.pool, self.pair, READ, fixed)

    def evidence(self, query, held, notes, fixed):
        """Search for `query` and read: 16,384 tokens, then the 2,048 the attention keeps."""
        (lists, asked, more), search_s = self.step(self.archive.search, query)
        self.pool, fill_s = self.step(self.archive.fill, lists, held)
        self.pair, probe_s = self.step(self.probe, self.pool, notes)
        self.sel, keep_s = self.step(self.pick, fixed)
        self.log.append(dict(query=query, asked=asked, more=more, pool=self.pool, sel=self.sel, fixed=np.asarray(fixed),
                             search_s=search_s, fill_s=fill_s, probe_s=probe_s, keep_s=keep_s))

    def with_notes(self, name):
        """Answer from the same first read with the notes alongside, both inside the final budget."""
        if not self.notes_arms:
            return
        room = READ - len(self.tokens(shown(self.notes)))
        sel, _ = timed(keep, self.item, self.pool, self.pair, room, self.fixed)
        self.answer(name, sel, self.notes)

    def start(self):
        """`main`: Stage R."""
        self.archive, index_s = self.step(self.archive_of, self.reader, self.item)
        self.evidence(self.item.question, (), [], ())
        self.log[-1]["index_s"] = index_s
        self.answer("main", self.sel)

    def round(self, k):
        note, note_s = self.step(self.write, self.sel, self.notes)
        self.notes = [*self.notes, note]
        self.fixed = self.archive.restated(self.sel, " ".join(n["facts"] for n in self.notes))
        if k == 1:
            self.with_notes("main_notes")
        self.evidence(query_of(note, self.item.question), self.sel, self.notes, self.fixed)
        self.log[-1].update(note=note, note_s=note_s)
        self.answer(f"loop{k}", self.sel)
        self.with_notes(f"loop{k}_notes")

    def ceiling(self, story):
        """Perfect search: the token positions of every story sentence, without and with a note."""
        it = self.item
        sel = np.concatenate([np.arange(it.head), np.asarray(story, dtype=np.int64), np.arange(it.tail, len(it.ids))])
        self.answer("story", sel, spent=0.0)
        note, seconds = timed(self.write, sel, [])
        self.answer("story_notes", sel, [note], spent=seconds)
        self.arms["story_notes"]["note"] = note
