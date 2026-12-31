"""Stage M (BUDGET_RD.md): the model's own keys as a search index.

  bash modal_rd/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-count 8" modal_rd.kindex

Stage K / L: the 8B's own question attention ranks a text's pieces better than embedding search (BABILong 128K top-96
recall: last position 0.76, last 64 rows 0.57, bge-base 0.49), but it needs a skim of the whole text with the question
at the end, for every question (130 s at 4M). Here the text is skimmed once without any question and the keys of
layers 8-23 are kept (the index). A question is then one short pass: the prompt's first 64 tokens (the sink) and the
part after the text (question, answer cue) at their own positions, whose queries score the kept keys (softmax over
them, max over heads; `lean_prefill.ext_mass`). The keys are the model's own, written in context; the question's
queries have not read the text. That separates two things the in-context score mixes: keys in context, and a query
that has read the text.

Per prompt (same process, paired), each ranking -> the 8B checks the top 96 (Yes/No) -> the best 2K tokens are read:
  ec2k        embedding search (bge-base, stage I's ec2k_s), the reference
  c2k_r1      in-context: Bigger Bird reads text + question, its last position's attention ranks (stage L's c2k_r1)
  c2k         the same with the last 64 rows (stage I's c2k_s)
  k2k_r1      key index from a Bigger Bird skim of the text alone; the question pass's last position ranks
  k2k_rm      the same, mean over the question pass's rows after the text
  kd2k_r1     key index from a dense skim of the text alone (prompts up to 140K tokens): are Bigger Bird's keys as good?
Times: index_s (skim of the text alone) and per-question seconds (question pass, scoring, check, read).
Files in /vol/results/kindex/<tag>/.
"""
import argparse
import sys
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
from modal_rd.lean_prefill import lean_prefill
from modal_rd.qsink import QRunner, SKIM
from modal_rd.ruler_loop import Embedder, on_pieces

OUT = Path("/vol/results/kindex")
MIDL = (8, 24)
SINK = 64


class KRunner(QRunner):
    def index(self, ids, dense):
        """Skim `ids` (the text without the question) once; returns ({layer: keys [Hk, n, d]}, seconds)."""
        s1.set_arm(self.model, s1.ARMS["dense"] if dense else SKIM)
        zoom = {"r": 0, "keep": (MIDL[0], MIDL[1], 0, len(ids))}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache, _, _ = lean_prefill(self.model, torch.from_numpy(ids).cuda()[None], chunk=lr.CHUNK, dense=dense, zoom=zoom)
        del cache
        torch.cuda.synchronize()
        return zoom["keys"], time.perf_counter() - t0

    def ask(self, it, keys):
        """The question pass against a key index: (last-row score [n_text], mean-row score [n_text], seconds)."""
        n, tail = len(it.ids), it.tail
        ids = np.concatenate([it.ids[:SINK], it.ids[tail:]])
        pos = torch.cat([torch.arange(SINK), torch.arange(tail, n)])
        s1.set_arm(self.model, s1.ARMS["dense"])
        zoom = {"r": 0, "ext": keys, "ext_rows": n - tail}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lean_prefill(self.model, torch.from_numpy(ids).cuda()[None], chunk=lr.CHUNK, dense=True, zoom=zoom, positions=pos)
        r1 = sum(zoom["ext_r1"][x] for x in range(*MIDL))
        rm = sum(zoom["ext_rm"][x] for x in range(*MIDL))
        torch.cuda.synchronize()
        return r1, rm, time.perf_counter() - t0

    def run(self, it, dense):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "n_pieces": len(it.ps), "question": it.question,
               "n_gold": len(it.gold), "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, arms, diag = len(it.ids), out["arms"], out["diag"]

        def answer(name, log, cost, **extra):
            log.update(score=it.score(log["response"]), seconds=round(cost + log["prefill_s"] + log["gen_s"], 3), **extra)
            arms[name] = log
            lr.say(f"  {name:9s} {log['score']:.2f} top={log.get('top_recall')} recall={log.get('fact_recall')} "
                   f"{log['seconds']:.2f}s | {log['response'][:90]!r}")

        def checked(name, top, cost):
            t0 = time.perf_counter()
            order, _ = self.check(it, top, it.question)
            sel, taken = rp.pick(n, it.head, it.tail, it.ps, order, R1)
            log, _ = self.read(it.ids[sel], it.max_new)
            answer(name, log, cost + time.perf_counter() - t0 - log["prefill_s"] - log["gen_s"],
                   top_recall=hp.recall(top, it.gold), fact_recall=hp.recall(taken, it.gold), kept_pieces=len(taken))

        def top_of(score):
            v = on_pieces(it.ps, score)
            return [int(x) for x in torch.argsort(v, descending=True, stable=True)[:TOP].cpu()]

        t0 = time.perf_counter()
        vec = self.emb.vectors(it.texts)
        top, _ = self.search(vec, it.question, ())
        del vec
        checked("ec2k", top, time.perf_counter() - t0)

        log, att = self.skim(it.ids, SKIM["sink"], it.max_new)
        answer("fixed", log, 0.0)
        for key, name in (("", "c2k"), ("_r1", "c2k_r1")):
            t0 = time.perf_counter()
            checked(name, top_of(att[key]), log["prefill_s"] + time.perf_counter() - t0)
        del att

        for prefix, use_dense in (("k", False),) + ((("kd", True),) if dense else ()):
            keys, index_s = self.index(it.ids[:it.tail], use_dense)
            r1, rm, q_s = self.ask(it, keys)
            del keys
            diag[f"{prefix}_index_s"], diag[f"{prefix}_ask_s"] = round(index_s, 3), round(q_s, 3)
            for score, name in ((r1, f"{prefix}2k_r1"), (rm, f"{prefix}2k_rm")):
                if prefix == "kd" and name.endswith("rm"):
                    continue
                t0 = time.perf_counter()
                checked(name, top_of(score), q_s + time.perf_counter() - t0)
            torch.cuda.empty_cache()
        return out


def main():
    from modal_rd.eval_niah import eos_ids
    from modal_rd.model_config import model_metadata
    from modal_rd.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--bl-tasks", default="")
    p.add_argument("--bl-tokens", type=int, default=131072)
    p.add_argument("--bl-start", type=int, default=0)
    p.add_argument("--bl-count", type=int, default=0)
    p.add_argument("--ruler-tokens", type=int, default=131072)
    p.add_argument("--ruler-tasks", default=",".join(RULER_TASKS))
    p.add_argument("--ruler-start", type=int, default=0)
    p.add_argument("--ruler-count", type=int, default=0, help="prompts per RULER task (cwe: 1)")
    p.add_argument("--max-minutes", type=float, default=100)
    a = p.parse_args()
    stamp, out, t_start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), OUT / a.tag, time.time()
    (out / "q").mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    sampler = lr.sample_gpu(out / f"gpu_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": t_start, "skim": SKIM, "mid": MIDL, "sink": SINK, "top": TOP, "r1": R1,
           "embed": lr.EMBED, "timeline": [], "errors": [], **model_metadata(), **lr.environment(root)}

    def event(name):
        run["timeline"].append([name, time.time()])
        lr.write_json(out / f"run_{stamp}.json", run)
        lr.say(name)

    event("start")
    tok, model = load_tokenizer(), lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    runner = KRunner(model, tok, eos, Embedder())
    run.update(eos=sorted(eos), kernel=s1.KERNEL)
    event("models loaded")

    jobs = [("babilong", qa, i) for i in range(a.bl_start, a.bl_start + a.bl_count) for qa in a.bl_tasks.split(",") if qa]
    jobs += [("ruler", t, i) for i in range(a.ruler_start, a.ruler_start + a.ruler_count) for t in a.ruler_tasks.split(",")
             if t != "cwe" or i == a.ruler_start]

    def make(kind, task, i):
        if kind == "babilong":
            return Item.babilong(tok, table, task, i, a.bl_tokens)
        return Item.ruler(a.ruler_tokens, f"{task}_{i}")

    warm = Item.babilong(tok, table, "qa1", 0, 32768)        # untimed: kernels compile; then the decoder gate
    runner.run(warm, True)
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
            rec = runner.run(it, len(it.ids) <= 140000)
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
