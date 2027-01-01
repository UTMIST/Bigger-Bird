"""Stage Q (BUDGET_RD.md): a better cut for cut + pick. Score small pieces but keep their context, and search again with
what the model's attention picked.

  bash experiments/search/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-tokens 1048576 --bl-start 48 --bl-count 8" \
    experiments.search.hopcut

Stage O's cut keeps 58% (1M) / 40% (4M) of BABILong's facts, and a read with no fact in it is never right. No check, no
written query, no prompt beyond the task's own. Per prompt (same process, paired; every read is dense, 2K unless named):
  ec2k                embedding search + check (reference, = stage O's)
  e_u2k / e_z2k       stage O's cut (64-token pieces), its attention picks 2K / 16K then 2K
  p_u2k / p_z2k       the cut made from 16-token pieces, each kept with one neighbour either side
  g_z2k               hop, cheap: the skim's best 8K + the 8K nearest (embedding) to its 8 most-attended pieces, read
                      densely; the last position of that read picks 2K
  h_u2k / h_z2k       hop, full: a second cut, half by the question and half by nearness to those 8 pieces, skimmed again
Files in /vol/results/hopcut/<tag>/.
"""
import time
from pathlib import Path

import numpy as np
import torch

from experiments.search import longmem_run as lr
from bigger_bird.eval import ruler_pieces as rp
from experiments.search.attn_hop import R1, TOP
from experiments.search.ezoom import CUT, QUERY
from bigger_bird.attention.lean_prefill import zoom_select
from experiments.search.qsink import SKIM
from experiments.search.ruler_loop import on_pieces
from experiments.search.zoom_r1 import MIDL, ZRunner, main

OUT = Path("/vol/results/hopcut")
SMALL, EXAMPLES = 16, 8


class HRunner(ZRunner):
    def run(self, it, dense=False):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "n_pieces": len(it.ps), "question": it.question,
               "n_gold": len(it.gold), "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, head, tail, arms, diag = len(it.ids), it.head, it.tail, out["arms"], out["diag"]
        gold_pos = np.asarray(sorted(getattr(it, "gold_pos", ())), dtype=np.int64)
        desc = lambda v: torch.argsort(v, descending=True, stable=True).cpu().numpy()

        def kept(sel):
            """Share of the fact tokens (BABILong) or of the pieces with an answer string (RULER) in a selection."""
            if len(gold_pos):
                return round(float(np.isin(gold_pos, sel).mean()), 3)
            on = np.zeros(n + 1, dtype=np.int64)
            on[sel + 1] = 1
            on = on.cumsum()
            g = [on[it.ps[k, 1]] - on[it.ps[k, 0]] == it.ps[k, 1] - it.ps[k, 0] for k in it.gold]
            return round(float(np.mean(g)), 3) if g else None

        def answer(name, log, cost, sel):
            log.update(score=it.score(log["response"]), seconds=round(cost + log["prefill_s"] + log["gen_s"], 3),
                       fact_tokens=kept(sel))
            arms[name] = log
            lr.say(f"  {name:6s} {log['score']:.2f} facts={log['fact_tokens']} read={log['n_read']} "
                   f"{log['seconds']:.2f}s | {log['response'][:90]!r}")

        def two_reads(prefix, sel, r1, r64, cost):
            """From a skim of ids[sel] (attention r1 / r64 over it): the 2K picked in turn, and 16K -> 2K by r1."""
            ps = rp.cut(it.breaks[sel], head, len(sel) - (n - tail), 64)
            order = rp.merge(desc(on_pieces(ps, r1)), desc(on_pieces(ps, r64)))
            s, _ = rp.pick(len(sel), head, len(sel) - (n - tail), ps, order, R1)
            log, _ = self.read(it.ids[sel[s]], it.max_new)
            answer(prefix + "_u2k", log, cost, sel[s])
            s = zoom_select(r1, 16384, block=32, halo=1, head=head, tail=n - tail).numpy()
            narrow(prefix, sel[s], cost)

        def narrow(prefix, pos, cost):
            log, a = self.read(it.ids[pos], it.max_new, rows=1)
            answer(prefix + "_z16k", log, cost, pos)
            score = torch.from_numpy(a[MIDL[0]:MIDL[1]].sum(0))
            s = zoom_select(score, R1, block=32, halo=1, head=head, tail=n - tail).numpy()
            cost += log["prefill_s"]
            log, _ = self.read(it.ids[pos[s]], it.max_new)
            answer(prefix + "_z2k", log, cost, pos[s])

        # stage O's reference: 64-token pieces
        t0 = time.perf_counter()
        qv = self.emb.vectors([QUERY + it.question])[0]
        vec = self.emb.vectors(it.texts)
        order64 = desc(vec @ qv)
        emb64 = time.perf_counter() - t0
        t0 = time.perf_counter()
        order, _ = self.check(it, [int(x) for x in order64[:TOP]], it.question)
        sel, _ = rp.pick(n, head, tail, it.ps, order, R1)
        log, _ = self.read(it.ids[sel], it.max_new)
        answer("ec2k", log, emb64 + time.perf_counter() - t0 - log["prefill_s"] - log["gen_s"], sel)
        sel, _ = rp.pick(n, head, tail, it.ps, order64, CUT)
        diag["cut64"] = kept(sel)
        log, att = self.skim(it.ids[sel], SKIM["sink"], it.max_new)
        two_reads("e", sel, att["_r1"], att[""], emb64 + log["prefill_s"])
        del att

        # the cut from small pieces, each with its neighbours
        t0 = time.perf_counter()
        ps = rp.cut(it.breaks, head, tail, SMALL)
        texts = self.tok.batch_decode([it.ids[a:b].tolist() for a, b in ps])
        cut_s = time.perf_counter() - t0
        vec = self.emb.vectors(texts)
        del texts
        order16 = desc(vec @ qv)
        sel, _ = rp.pick_halo(n, head, tail, ps, order16, CUT)
        t_p = time.perf_counter() - t0
        diag.update(small_pieces=len(ps), split_s=round(cut_s, 2), cut_s=round(t_p, 2), cut16h=kept(sel),
                    cut16=kept(rp.pick(n, head, tail, ps, order16, CUT)[0]))
        log, att = self.skim(it.ids[sel], SKIM["sink"], it.max_new)
        r1, r64 = att["_r1"], att[""]
        del att
        cost = t_p + log["prefill_s"]
        two_reads("p", sel, r1, r64, cost)

        # the hop: the small pieces the last position attends to most are the next search's examples
        t0 = time.perf_counter()
        full = torch.zeros(n, device=r1.device, dtype=r1.dtype)
        full[torch.from_numpy(sel).to(r1.device)] = r1
        by_att = desc(on_pieces(ps, full))
        near = lambda ex: desc((vec @ vec[torch.as_tensor(np.array(ex[:EXAMPLES]), device=vec.device)].T).amax(1))
        order_h = near(by_att)
        hop_s = time.perf_counter() - t0
        half = lambda order: rp.pick_halo(n, head, tail, ps, rp.merge(order16, order), CUT)[0]
        sel_h = half(order_h)
        diag.update(examples=[[int(a), int(b), self.tok.decode(it.ids[a:b].tolist())] for a, b in ps[by_att[:EXAMPLES]]],
                    examples_with_fact=float(np.mean([bool(np.isin(gold_pos, np.arange(a, b)).any()) for a, b in
                                                      ps[by_att[:EXAMPLES]]])) if len(gold_pos) else None,
                    cut_hop=kept(sel_h), cut_prf=kept(half(near(order16))))       # prf: examples from the search itself
        a, _ = rp.pick_halo(n, head, tail, ps, by_att, 8192)
        b, _ = rp.pick_halo(n, head, tail, ps, order_h, 8192)
        narrow("g", np.union1d(a, b), cost + hop_s)
        del full
        log, att = self.skim(it.ids[sel_h], SKIM["sink"], it.max_new)
        two_reads("h", sel_h, att["_r1"], att[""], cost + hop_s + log["prefill_s"])
        lr.say("  diag", {k: v for k, v in diag.items() if k != "examples"}, "|", [x[2][:50] for x in diag["examples"][:4]])
        return out


if __name__ == "__main__":
    main(HRunner, OUT, {"cut": CUT, "small": SMALL, "examples": EXAMPLES})
