"""Stage N (BUDGET_RD.md): zoom by the last position, without the check.

  bash modal_rd/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-count 8" modal_rd.zoom_r1

Stage L / M: the last prompt position's attention (layers 8-23) finds most of BABILong's facts after Bigger Bird reads
the text (top-96 recall 0.83 on qa2 / qa3, embedding 0.30), but the Yes/No check keeps only about half of them in the 2K
read: it asks each piece alone whether it helps, and a bridge fact ("Mary went to the kitchen" for "Where is the
football?") does not, on its own. Here the model's attention picks the text with no check and no extra prompt at all,
and narrows step by step as stage G did (each step: the model reads the kept text densely and its last position picks
the next, smaller set), with stage G's 64-row signal replaced by the last position.

Per prompt (same process, paired):
  ec2k            embedding search + check, 2K (reference)
  c2k_r1          Bigger Bird's last position ranks pieces, check, 2K (stage L)
  r2k / r2k_16    Bigger Bird's last position ranks 64- / 16-token pieces; the best 2K tokens are read, no check
  q2k             the same with the last 64 rows (the question's tokens) ranking, as c2k does before its check
  u2k             the two rankings taken in turn (r2k's and q2k's, no repeats), 2K, no check
  dense           (--dense, prompts up to 140K tokens) full attention reads everything
  z16k / z2k / z512   Bigger Bird's last position picks 16K (32-token blocks, one block either side); the model reads
                  them and its last position picks 2K (same blocks), then 512 (16-token blocks, no halo); each answers
Files in /vol/results/zoom_r1/<tag>/.
"""
import argparse
import os
import sys
import threading
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from modal_rd import hop_pieces as hp
from modal_rd import longmem_run as lr
from modal_rd import ruler_pieces as rp
from modal_rd import scale_1m as s1
from modal_rd.attn_hop import R1, RULER_TASKS, TOP, Item
from modal_rd.lean_prefill import zoom_select
from modal_rd.qsink import QRunner, SKIM
from modal_rd.ruler_loop import Embedder, on_pieces

OUT = Path("/vol/results/zoom_r1")
MIDL = (8, 24)
STEPS = (("z16k", 16384, 32, 1), ("z2k", 2048, 32, 1), ("z512", 512, 16, 0))


class ZRunner(QRunner):
    def run(self, it, dense=False):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "n_pieces": len(it.ps), "question": it.question,
               "n_gold": len(it.gold), "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, arms = len(it.ids), out["arms"]
        head, tail = it.head, n - it.tail

        gold_pos = np.asarray(sorted(getattr(it, "gold_pos", ())), dtype=np.int64)

        def tokens_kept(sel):
            """Share of the fact tokens (BABILong) that a read keeps."""
            return round(float(np.isin(gold_pos, sel).mean()), 3) if len(gold_pos) else None

        def answer(name, log, cost, **extra):
            log.update(score=it.score(log["response"]), seconds=round(cost + log["prefill_s"] + log["gen_s"], 3), **extra)
            arms[name] = log
            lr.say(f"  {name:8s} {log['score']:.2f} top={log.get('top_recall')} recall={log.get('fact_recall')} "
                   f"read={log['n_read']} {log['seconds']:.2f}s | {log['response'][:90]!r}")

        def read_pieces(name, ps, order, cost, **extra):
            sel, taken = rp.pick(n, it.head, it.tail, ps, order, R1)
            log, _ = self.read(it.ids[sel], it.max_new)
            answer(name, log, cost, fact_recall=hp.recall(hp.pieces_of(sel[head:len(sel) - tail], it.ps), it.gold),
                   fact_tokens=tokens_kept(sel), kept_pieces=len(taken), **extra)

        def checked(name, top, cost):
            t0 = time.perf_counter()
            order, _ = self.check(it, top, it.question)
            sel, taken = rp.pick(n, it.head, it.tail, it.ps, order, R1)
            log, _ = self.read(it.ids[sel], it.max_new)
            answer(name, log, cost + time.perf_counter() - t0 - log["prefill_s"] - log["gen_s"],
                   top_recall=hp.recall(top, it.gold), fact_recall=hp.recall(taken, it.gold), fact_tokens=tokens_kept(sel),
                   kept_pieces=len(taken))

        def ranked(ps, score):
            v = on_pieces(ps, score)
            return [int(x) for x in torch.argsort(v, descending=True, stable=True).cpu()]

        t0 = time.perf_counter()
        vec = self.emb.vectors(it.texts)
        top, _ = self.search(vec, it.question, ())
        del vec
        checked("ec2k", top, time.perf_counter() - t0)

        log, att = self.skim(it.ids, SKIM["sink"], it.max_new)
        skim_s = log["prefill_s"]
        answer("fixed", log, 0.0)
        r1, r64 = att["_r1"], att[""]
        del att
        t0 = time.perf_counter()
        order = ranked(it.ps, r1)
        rank_s = time.perf_counter() - t0
        checked("c2k_r1", order[:TOP], skim_s + rank_s)
        read_pieces("r2k", it.ps, order, skim_s + rank_s, top_recall=hp.recall(order[:TOP], it.gold))
        t0 = time.perf_counter()
        order64 = ranked(it.ps, r64)
        q_s = time.perf_counter() - t0
        read_pieces("q2k", it.ps, order64, skim_s + q_s, top_recall=hp.recall(order64[:TOP], it.gold))
        t0 = time.perf_counter()
        both = rp.merge(order, order64)
        read_pieces("u2k", it.ps, both, skim_s + rank_s + q_s + time.perf_counter() - t0,
                    top_recall=hp.recall(both[:TOP], it.gold))
        del r64
        ps16 = rp.cut(it.breaks, it.head, it.tail, 16)
        t0 = time.perf_counter()
        order16 = ranked(ps16, r1)
        read_pieces("r2k_16", ps16, order16, skim_s + time.perf_counter() - t0)

        # zoom: 16K -> 2K -> 512, each step picked by the previous read's last position
        pos, score, cost = np.arange(n), r1, skim_s
        for name, budget, block, halo in STEPS:
            t0 = time.perf_counter()
            keep = zoom_select(score, budget, block=block, halo=halo, head=head, tail=tail).numpy()
            pos = pos[keep]
            cost += time.perf_counter() - t0
            log, a = self.read(it.ids[pos], it.max_new, rows=1)
            score = torch.from_numpy(a[MIDL[0]:MIDL[1]].sum(0))
            answer(name, log, cost, fact_recall=hp.recall(hp.pieces_of(pos[head:len(pos) - tail], it.ps), it.gold),
                   fact_tokens=tokens_kept(pos))
            cost += log["prefill_s"]                     # the next step starts after this read's prefill
        del r1
        if dense:                                       # full attention reads everything (prompts up to 140K tokens)
            log, _ = self.read(it.ids, it.max_new)
            answer("dense", log, 0.0)
        return out


def stop_after(seconds):
    """Hard stop, even in the middle of a prompt: n2_bl1m and n2_bl4m (2026-12-28) each held a B200 for the 6-hour
    function limit on one stuck prompt. app.run commits the volume when this process ends."""
    time.sleep(seconds)
    lr.say(f"hard stop after {seconds / 60:.0f} minutes")
    sys.stdout.flush()
    os._exit(3)


def main(runner_cls=None, out_root=OUT, meta=None):
    """The job: `runner_cls` (default ZRunner) on every prompt, records in `out_root`/<tag>."""
    from modal_rd.eval_niah import eos_ids
    from modal_rd.model_config import model_metadata
    from modal_rd.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--bl-tasks", default="")
    p.add_argument("--bl-tokens", type=int, default=131072)
    p.add_argument("--bl-start", type=int, default=0)
    p.add_argument("--bl-count", type=int, default=0)
    p.add_argument("--ruler-tokens", type=int, default=4194304)
    p.add_argument("--ruler-tasks", default=",".join(RULER_TASKS))
    p.add_argument("--ruler-start", type=int, default=0)
    p.add_argument("--ruler-count", type=int, default=0, help="prompts per RULER task (cwe: 1)")
    p.add_argument("--dense", action="store_true", help="also full attention (prompts up to 140K tokens)")
    p.add_argument("--max-minutes", type=float, default=100, help="start no new prompt after this long")
    p.add_argument("--hard-minutes", type=float, default=0, help="end the job this long after the start, even inside a "
                   "prompt (default: max-minutes + 20)")
    a = p.parse_args()
    threading.Thread(target=stop_after, args=(60 * (a.hard_minutes or a.max_minutes + 20),), daemon=True).start()
    stamp, out, t_start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), out_root / a.tag, time.time()
    (out / "q").mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    sampler = lr.sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": t_start, "skim": SKIM, "mid": MIDL, "steps": STEPS, "top": TOP, "r1": R1,
           "embed": lr.EMBED, "timeline": [], "errors": [], **(meta or {}), **model_metadata(), **lr.environment(root)}

    def event(name):
        run["timeline"].append([name, time.time()])
        lr.write_json(out / f"run_{stamp}.json", run)
        lr.say(name)

    event("start")
    tok, model = load_tokenizer(), lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    runner = (runner_cls or ZRunner)(model, tok, eos, Embedder())
    run.update(eos=sorted(eos), kernel=s1.KERNEL)
    event("models loaded")

    jobs = [("babilong", qa, i) for i in range(a.bl_start, a.bl_start + a.bl_count) for qa in a.bl_tasks.split(",") if qa]
    jobs += [("ruler", t, i) for i in range(a.ruler_start, a.ruler_start + a.ruler_count) for t in a.ruler_tasks.split(",")
             if t != "cwe" or i == a.ruler_start]

    def make(kind, task, i):
        if kind == "babilong":
            return Item.babilong(tok, table, task, i, a.bl_tokens)
        it = Item.ruler(a.ruler_tokens, f"{task}_{i}")
        it.breaks = table[it.ids]
        return it

    warm = Item.babilong(tok, table, "qa1", 0, 32768)        # untimed: kernels compile; then the decoder gate
    runner.run(warm)
    sel, _ = rp.pick(len(warm.ids), warm.head, warm.tail, warm.ps, list(range(len(warm.ps))), R1)
    run["gate"] = lr.gate(model, torch.from_numpy(warm.ids[sel]).cuda(), eos)
    event(f"warm, gate {run['gate']}")
    if not run["gate"]["ok"]:
        raise RuntimeError("decoder gate failed")
    del warm

    for kind, task, i in jobs:
        t0 = time.time()
        try:
            it = make(kind, task, i)
            path = out / "q" / f"{it.name}.json"
            if path.exists():
                continue
            if time.time() - t_start > 60 * a.max_minutes:
                run["errors"].append([it.name, "not started: out of time"])
                continue
            lr.say(f"{it.name} n={len(it.ids)} pieces={len(it.ps)} gold={len(it.gold)} Q: {it.question[:160]} | "
                   f"A: {getattr(it, 'answer', None) or it.refs}")
            rec = runner.run(it, a.dense and len(it.ids) <= 140000)
            rec.update(started=t0, seconds=time.time() - t0)
            lr.write_json(path, rec)
        except Exception:                                   # noqa: BLE001 (log it, keep the other prompts)
            run["errors"].append([f"{kind} {task} {i}", traceback.format_exc()])
            lr.say("ERROR", kind, task, i, traceback.format_exc())
            s1.free_decoders()
        event(f"done {kind} {task} {i} {time.time() - t0:.1f}s")
    if sampler:
        sampler.terminate()
    event("finished" if not run["errors"] else f"finished with {len(run['errors'])} errors")


if __name__ == "__main__":
    main()
