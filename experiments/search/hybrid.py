"""Stage R (BUDGET_RD.md): search twice (keywords + embedding), then the model re-reads.

  bash experiments/search/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-tokens 1048576 --bl-start 48 --bl-count 8" \
    experiments.search.hybrid

Two standard searches index the text once: BM25 over sentences, bge-base over 64-token pieces. Nothing is asked of the model
except the task's own prompt; no check, no written query. Three ranked lists fill a read, one span from each in turn:
  K  keyword search with the question          E  embedding search with the question
  H  keyword search with the 5 words that weigh most in what was found first (word weight x idf):
       from the search's own top 5 sentences (`prf`), or from the 5 sentences the model's last position attends to most
       while it reads the first 4K (`att`, the model's own attention chooses the next search)
Arms (dense reads; the number is the budget):
  ke2k ke4k           K + E, one search
  prf2k prf4k         K + E + H from the search itself
  att2k att4k         K + E + H from the model's attention
  att16k, att16k_u2k  the same at 16K, then the 2K its last position and question rows pick in turn (stage O's pick)
  att4k_u2k           the 4K read narrowed to 2K the same way
  e2k                 E alone, 2K (embedding search, no check)
Round 2 (--round2) keeps ke2k, prf2k, att2k, att16k_u2k and adds
  ke16k_u2k, prf16k_u2k   the 16K read and its 2K pick after one search / after the search's own second one
  loop16k_u2k         a third search, with 5 new words of the 5 sentences the model attends to most in the 16K read
  mix16k_2k           2K from the 16K in turn from the two attention rankings and the keyword lists K and H (att)
Fresh test (--fresh): ke2k, ke16k_u2k, prf16k_u2k, att16k_u2k, and in the same process the references ec2k (embedding
search + check, stage N) and, with --dense, full attention on prompts up to 140K tokens.
Files in /vol/results/hybrid/<tag>/.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.search import keyword as kw
from experiments.search import longmem_run as lr
from bigger_bird.eval import ruler_pieces as rp
from experiments.search.attn_hop import R1, TOP
from experiments.search.ezoom import QUERY
from experiments.search.ruler_loop import on_pieces
from experiments.search.zoom_r1 import MIDL, ZRunner, main

OUT = Path("/vol/results/hybrid")
FOUND, NEW_WORDS, LONGEST = 5, 5, 20000


class HyRunner(ZRunner):
    round = 1

    # how a prompt is cut and put together: books and documents here, chat messages in longmem_hybrid.py
    def units(self, it):
        """The sentences keyword search ranks: token spans [(a, b)]."""
        return kw.sentences(it.breaks, it.head, it.tail)

    def fill(self, it, lists, budget):
        """Sorted token positions of a read: the frame and spans of the ranked `lists` in turn."""
        return kw.in_turn(len(it.ids), it.head, it.tail, lists, budget)

    def narrow(self, it, sel, r1, r64, budget):
        """The `budget` tokens of a read of `sel` that its last position (r1 [m]) and question rows (r64) pick in turn."""
        end = len(sel) - (len(it.ids) - it.tail)
        ps = rp.cut(it.breaks[sel], it.head, end, 64)
        order = [torch.argsort(on_pieces(ps, torch.from_numpy(x).cuda()), descending=True, stable=True).cpu().numpy()
                 for x in (r1, r64)]
        keep, _ = rp.pick(len(sel), it.head, end, ps, rp.merge(*order), budget)
        return sel[keep], ps, order

    def run(self, it, dense=False):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "question": it.question, "n_gold": len(it.gold),
               "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, head, tail, arms, diag = len(it.ids), it.head, it.tail, out["arms"], out["diag"]
        gold_pos = np.asarray(sorted(getattr(it, "gold_pos", ())), dtype=np.int64)

        def kept(sel):
            if len(gold_pos):
                return round(float(np.isin(gold_pos, sel).mean()), 3)
            on = np.zeros(n + 1, dtype=np.int64)
            on[sel + 1] = 1
            on = on.cumsum()
            g = [on[it.ps[k, 1]] - on[it.ps[k, 0]] == it.ps[k, 1] - it.ps[k, 0] for k in it.gold]
            return round(float(np.mean(g)), 3) if g else None

        def read(name, sel, cost, rows=0):
            log, a = self.read(it.ids[sel], it.max_new, rows=rows)
            log.update(score=it.score(log["response"]), seconds=round(cost + log["prefill_s"] + log["gen_s"], 3),
                       fact_tokens=kept(sel))
            arms[name] = log
            lr.say(f"  {name:12s} {log['score']:.2f} facts={log['fact_tokens']} read={log['n_read']} "
                   f"{log['seconds']:.2f}s | {log['response'][:90]!r}")
            return log, a

        fill = lambda lists, budget: self.fill(it, lists, budget)

        # the index (question-free) and the first search
        t0 = time.perf_counter()
        ss = self.units(it)
        ix = kw.Index(self.tok.batch_decode([it.ids[a:b].tolist() for a, b in ss]))
        blank = torch.from_numpy(np.array([len(d) == 0 for d in ix.docs])).cuda()
        t1 = time.perf_counter()
        vec = self.emb.vectors(it.texts)
        out["diag"]["embed_s"] = (t2 := time.perf_counter()) - t1
        order_e = torch.argsort(vec @ self.emb.vectors([QUERY + it.question])[0], descending=True, stable=True)
        order_e = order_e[:LONGEST].cpu().numpy()
        E = it.ps[order_e].tolist()
        del vec
        asked = {w: 1.0 for w in kw.words(it.question)}
        o, s = ix.search(asked)
        spans = lambda order: ss[order[:LONGEST]].tolist()
        K = spans(o)
        cost = time.perf_counter() - t0
        diag.update(sentences=len(ss), keyword_index_s=round(t1 - t0, 2), embed_index_s=round(t2 - t1, 2),
                    question_s=round(time.perf_counter() - t2, 3), asked=list(asked), hits=len(o))

        def attended(sel, a, without, name):
            """The next search: words of the sentences that the last position of a read of `sel` attends to most."""
            score = np.zeros(n, dtype=np.float32)
            score[sel] = a[MIDL[0]:MIDL[1]].sum(0)
            v = on_pieces(ss, torch.from_numpy(score).cuda()).masked_fill(blank, 0)
            top = v.topk(min(FOUND, len(ss)))
            found, weight = top.indices.cpu().numpy(), (top.values / top.values[0].clamp_min(1e-12)).cpu().numpy()
            new = ix.next_words(found, weight, without, NEW_WORDS)
            fact = [np.isin(gold_pos, np.arange(x, y)).any() for x, y in ss[found]] if len(gold_pos) else []
            diag.update({f"{name}_words": list(new), f"{name}_found": self.tok.batch_decode(
                [it.ids[x:y].tolist()[:24] for x, y in ss[found]]),
                f"{name}_found_fact": round(float(np.mean(fact)), 2) if fact else None})
            return new, spans(ix.search(new)[0])

        def pick2k(name, sel, a_cost):
            log, r1 = self.read(it.ids[sel], 1, rows=1)
            _, r64 = self.read(it.ids[sel], 1, rows=64)          # one pass can give both: it is timed once
            kept2k, ps, order = self.narrow(it, sel, *(x[MIDL[0]:MIDL[1]].sum(0) for x in (r1, r64)), 2048)
            read(name, kept2k, a_cost + log["prefill_s"])
            return log["prefill_s"], ps, order, r1

        if self.round == 1:
            read("e2k", fill([E], 2048), cost)
        read("ke2k", fill([K, E], 2048), cost)
        first = fill([K, E], 4096)
        if self.round == 3:                                     # only its attention is used
            log, a = self.read(it.ids[first], 1, rows=1)
        else:
            log, a = read("ke4k", first, cost, rows=1)

        # the second search, from the first one's top sentences or from the ones the model attended to
        more = ix.next_words(o[:FOUND], s[:FOUND] / s[0], asked, NEW_WORDS) if len(o) else {}
        H = spans(ix.search(more)[0])
        diag["prf_words"] = list(more)
        t0 = time.perf_counter()
        seen, A = attended(first, a, asked, "att")
        cost_a = cost + log["prefill_s"] + time.perf_counter() - t0
        if self.round < 3:
            read("prf2k", fill([K, E, H], 2048), cost)
            read("att2k", fill([K, E, A], 2048), cost_a)
        sel = fill([K, E, A], 16384)
        if self.round == 1:
            read("prf4k", fill([K, E, H], 4096), cost)
            sel4 = fill([K, E, A], 4096)
            read("att4k", sel4, cost_a)
            pick2k("att4k_u2k", sel4, cost_a)
            read("att16k", sel, cost_a)
        sec, ps, order, r1 = pick2k("att16k_u2k", sel, cost_a)
        if self.round > 1:
            pick2k("ke16k_u2k", fill([K, E], 16384), cost)
            pick2k("prf16k_u2k", fill([K, E, H], 16384), cost)
        if self.round == 2:
            m, end = len(sel), len(sel) - (n - tail)

            def here(spans):                                # spans of the prompt as spans of the read
                xy = np.searchsorted(sel, np.array(spans, dtype=np.int64).reshape(-1, 2)).tolist()
                return [(x, y) for x, y in xy if y > x and head <= x and y <= end]

            keep = kw.in_turn(m, head, end, [ps[order[0]].tolist(), ps[order[1]].tolist(), here(K), here(A)], 2048)
            read("mix16k_2k", sel[keep], cost_a + sec)
            t0 = time.perf_counter()
            _, A2 = attended(sel, r1, {**asked, **seen}, "loop")
            pick2k("loop16k_u2k", fill([K, E, A, A2], 16384), cost_a + sec + time.perf_counter() - t0)
        if self.round == 3:
            self.references(it, out, read, order_e, cost, dense)
        lr.say("  words", diag["asked"], "| prf", diag["prf_words"], "| att", diag["att_words"], "| loop",
               diag.get("loop_words"), "| attended facts", diag["att_found_fact"], "| index",
               diag["keyword_index_s"], diag["embed_index_s"])
        return out


class Round2(HyRunner):
    round = 2


class Fresh(HyRunner):
    round = 3

    def references(self, it, out, read, order_e, cost, dense):
        """Embedding search + check (`ec2k`, stage N's code path) and full attention, in the same process."""
        t0 = time.perf_counter()
        order, _ = self.check(it, [int(x) for x in order_e[:TOP]], it.question)
        sel, _ = rp.pick(len(it.ids), it.head, it.tail, it.ps, order, R1)
        read("ec2k", sel, out["diag"]["embed_s"] + time.perf_counter() - t0)
        if dense:
            read("dense", np.arange(len(it.ids)), 0.0)


if __name__ == "__main__":
    kind = next((x for x in ("--round2", "--fresh") if x in sys.argv), None)
    if kind:
        sys.argv.remove(kind)
    main({None: HyRunner, "--round2": Round2, "--fresh": Fresh}[kind], OUT, {"found": FOUND, "new_words": NEW_WORDS,
                                                                             "kind": kind})
