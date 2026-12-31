"""Stage O (BUDGET_RD.md): embedding search cuts the text to 128K, the model's own attention picks 2K of that.

  bash experiments/search/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-tokens 1048576 --bl-start 48 --bl-count 8" \
    experiments.search.ezoom

Stage N: reading the 2K tokens that Bigger Bird's own attention picks beats reading everything at 128K (BABILong, fresh,
50.0 vs dense 32.5), but at 1M-4M the pick needs a skim of the whole text (33 s at 1M, 130 s at 4M) and finds few
facts at 1M. Embedding search costs seconds at 4M and its top 96 miss facts, but a cut to 128K (2K of 78K pieces at 4M)
may keep most of them. Here: embedding search keeps the best 64-token pieces up to 128K tokens, in their original order
with the prompt's head and tail; Bigger Bird reads that once; its attention picks 2K as in stage N; the model reads the
2K densely and answers. No check, no extra prompt, nothing tuned (128K is the length N.2 tested the pick at).

Per prompt (same process, paired):
  ec2k        embedding search + check, 2K (reference; must equal stage N's on the same prompts)
  e128        Bigger Bird reads the 128K cut and answers
  e_r2k       the cut's last position picks 2K (as r2k)
  e_q2k       the cut's 64 last rows pick 2K (as q2k)
  e_u2k       the two in turn (as u2k)
Stage N's whole-text arms (r2k, q2k, u2k, fixed) for the same prompts are in /vol/results/zoom_r1. Files in
/vol/results/ezoom/<tag>/.
"""
import time
from pathlib import Path

import numpy as np
import torch

from bigger_bird.eval import hop_pieces as hp
from experiments.search import longmem_run as lr
from bigger_bird.eval import ruler_pieces as rp
from experiments.search.attn_hop import R1, TOP
from experiments.search.qsink import SKIM
from experiments.search.ruler_loop import on_pieces
from experiments.search.zoom_r1 import ZRunner, main

OUT = Path("/vol/results/ezoom")
CUT = 131072
QUERY = "Represent this sentence for searching relevant passages: "     # as Runner.search


class EZRunner(ZRunner):
    def run(self, it, dense=False):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "n_pieces": len(it.ps), "question": it.question,
               "n_gold": len(it.gold), "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, arms = len(it.ids), out["arms"]
        gold_pos = np.asarray(sorted(getattr(it, "gold_pos", ())), dtype=np.int64)

        def tokens_kept(sel):
            return round(float(np.isin(gold_pos, sel).mean()), 3) if len(gold_pos) else None

        def answer(name, log, cost, **extra):
            log.update(score=it.score(log["response"]), seconds=round(cost + log["prefill_s"] + log["gen_s"], 3), **extra)
            arms[name] = log
            lr.say(f"  {name:6s} {log['score']:.2f} top={log.get('top_recall')} recall={log.get('fact_recall')} "
                   f"read={log['n_read']} {log['seconds']:.2f}s | {log['response'][:90]!r}")

        def read_pieces(name, order, cost, **extra):
            sel, taken = rp.pick(n, it.head, it.tail, it.ps, order, R1)
            log, _ = self.read(it.ids[sel], it.max_new)
            answer(name, log, cost, fact_recall=hp.recall(taken, it.gold), fact_tokens=tokens_kept(sel),
                   kept_pieces=len(taken), top_recall=hp.recall(order[:TOP], it.gold), **extra)

        # embedding: every piece scored once
        t0 = time.perf_counter()
        vec = self.emb.vectors(it.texts)
        qv = self.emb.vectors([QUERY + it.question])[0]
        order_e = np.argsort(-(vec @ qv).cpu().numpy(), kind="stable")
        del vec
        emb_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        top = [int(x) for x in order_e[:TOP]]
        order, _ = self.check(it, top, it.question)
        sel, taken = rp.pick(n, it.head, it.tail, it.ps, order, R1)
        log, _ = self.read(it.ids[sel], it.max_new)
        answer("ec2k", log, emb_s + time.perf_counter() - t0 - log["prefill_s"] - log["gen_s"],
               top_recall=hp.recall(top, it.gold), fact_recall=hp.recall(taken, it.gold), fact_tokens=tokens_kept(sel),
               kept_pieces=len(taken))

        # the cut: best pieces up to CUT tokens, original order, head and tail
        t0 = time.perf_counter()
        sel, taken = rp.pick(n, it.head, it.tail, it.ps, order_e, CUT)
        kept = np.sort(np.asarray(taken, dtype=np.int64))
        sub = rp.compact(sel, it.ps, kept)
        cut_s = emb_s + time.perf_counter() - t0
        out["diag"].update(cut_tokens=len(sel), cut_recall=hp.recall(taken, it.gold), cut_fact_tokens=tokens_kept(sel))
        log, att = self.skim(it.ids[sel], SKIM["sink"], it.max_new)
        answer("e128", log, cut_s, fact_recall=out["diag"]["cut_recall"], fact_tokens=out["diag"]["cut_fact_tokens"])
        cost = cut_s + log["prefill_s"]

        def ranked(score):
            v = on_pieces(sub, score)
            return [int(kept[x]) for x in torch.argsort(v, descending=True, stable=True).cpu()]

        t0 = time.perf_counter()
        o1, o64 = ranked(att["_r1"]), ranked(att[""])
        del att
        cost += time.perf_counter() - t0
        read_pieces("e_r2k", o1, cost)
        read_pieces("e_q2k", o64, cost)
        read_pieces("e_u2k", rp.merge(o1, o64), cost)
        return out


if __name__ == "__main__":
    main(EZRunner, OUT, {"cut": CUT})
