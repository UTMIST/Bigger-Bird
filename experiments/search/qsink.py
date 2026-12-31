"""Stage L (BUDGET_RD.md): the question in the sink.

  bash modal_rd/launch_longmem.sh <tag> "--bl-tasks qa1,qa2,qa3,qa4,qa5 --bl-tokens 1048576 --bl-count 8" modal_rd.qsink

Bigger Bird's context rows attend to the sink (the first 64 tokens), a 16K window and 512 routed keys. The question sits
at the end, so no context token ever sees it: the text is read blind, and only the 256 question rows have to find the
answer among millions of keys (stage G.3: they find the right place, then read out the wrong key). Here the question is
also put at the start of the prompt ("Question: <q>" right after the user header), inside the sink, so every token reads
the text knowing the question, at no extra cost. Nothing else changes: the same question text, the same prompt after it.

Per prompt (same process, paired):
  fixed / qfixed      Bigger Bird's own answer after one pass, without / with the question in the sink
  c2k / qc2k          its question attention (last 64 rows, layers 8-23, as stage I's c2k_s) ranks the 64-token pieces,
                      the 8B checks the top 96 (Yes/No), the best 2K tokens are read and answered
  c2k_r1, qc2k_r1     the same ranked by the last position only (stage K's better signal)
  c2k_l16, c2k_e8     ranked by layers 8-15 / 0-7 only: a skim that stops at layer 16 / 8 (half / a quarter of the cost)
  ec2k                embedding search + check (stage I's ec2k_s), the reference
  dense / qdense      full attention, without / with the question first (prompts up to 140K tokens)
`--no-standard` skips fixed and its rankings (RULER 4M: stage I stored them). Files in /vol/results/qsink/<tag>/.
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
from modal_rd.attn_hop import R1, RULER_TASKS, TOP, Item, Runner
from modal_rd.ruler_loop import Embedder, on_pieces

OUT = Path("/vol/results/qsink")
SKIM = s1.ARMS["v3_evict"]
RANKS = {"": ("scores", 8, 24), "_r1": ("r1", 8, 24), "_l16": ("scores", 8, 16), "_e8": ("scores", 0, 8)}
HEADER = "<|start_header_id|>user<|end_header_id|>\n\n"


def find(ids, sub):
    """First index of the token sequence `sub` in `ids` (numpy), or -1."""
    sub = np.asarray(sub)
    for i in np.flatnonzero(ids == sub[0]):
        if i + len(sub) <= len(ids) and (ids[i:i + len(sub)] == sub).all():
            return int(i)
    return -1


def with_question(ids, header, qids):
    """`ids` with `qids` inserted right after the first user `header`: (new ids, insert position)."""
    at = find(ids, header)
    if at < 0:
        raise ValueError("no user header in the prompt")
    at += len(header)
    return np.concatenate([ids[:at], np.asarray(qids, dtype=ids.dtype), ids[at:]]), at


def sink_for(end, base=64):
    """Smallest multiple of 64 that is at least `base` and covers positions [0, end)."""
    return max(base, -(-end // 64) * 64)


class QRunner(Runner):
    def skim(self, ids, sink, max_new):
        """Bigger Bird reads everything once and answers; returns (log, {rank name: [n] question attention})."""
        s1.set_arm(self.model, {**SKIM, "sink": sink})
        log, _, zoom = lr.read(self.model, torch.from_numpy(ids).cuda(), False, max_new, self.eos, {"r1": True})
        att = {k: zoom[src][a:b].sum(0) for k, (src, a, b) in RANKS.items()}
        rec = zoom.get("seconds", 0.0)
        del zoom
        text = self.tok.decode(log["ids"], skip_special_tokens=True).strip()
        keep = {k: log[k] for k in ("n_read", "prefill_s", "record_s", "gen_s", "new_tokens", "peak_gb", "logp", "margin",
                                    "entropy", "cache_len")}
        return {**keep, "response": text, "record_s": rec}, att

    def run(self, it, standard, dense):
        out = {"name": it.name, "task": it.task, "n": len(it.ids), "n_pieces": len(it.ps), "question": it.question,
               "n_gold": len(it.gold), "n_facts": it.n_facts, "arms": {}, "diag": {},
               "answer": getattr(it, "answer", None) or getattr(it, "refs", None)}
        n, arms, diag = len(it.ids), out["arms"], out["diag"]

        def answer(name, log, cost, **extra):
            log.update(score=it.score(log["response"]), seconds=round(cost + log["prefill_s"] + log["gen_s"], 3), **extra)
            arms[name] = log
            lr.say(f"  {name:9s} {log['score']:.2f} recall={log.get('fact_recall')} read={log['n_read']} "
                   f"{log['seconds']:.2f}s | {log['response'][:100]!r}")

        def checked(name, top, cost):
            t0 = time.perf_counter()
            order, _ = self.check(it, top, it.question)
            sel, taken = rp.pick(n, it.head, it.tail, it.ps, order, R1)
            log, _ = self.read(it.ids[sel], it.max_new)
            answer(name, log, cost + time.perf_counter() - t0 - log["prefill_s"] - log["gen_s"],
                   top_recall=hp.recall(top, it.gold), fact_recall=hp.recall(taken, it.gold), kept_pieces=len(taken))

        def ranked(prefix, ids, shift, sink):
            log, att = self.skim(ids, sink, it.max_new)
            answer(prefix + "fixed", log, 0.0, sink=sink)
            ps = it.ps + shift
            for key, score in att.items():
                if prefix and key in ("_l16", "_e8"):
                    continue
                t0 = time.perf_counter()
                v = on_pieces(ps, score)
                top = [int(x) for x in torch.argsort(v, descending=True, stable=True)[:TOP].cpu()]
                checked(prefix + "c2k" + key, top, log["prefill_s"] + time.perf_counter() - t0)
            del att

        # embedding search + check: the reference (stage I's ec2k_s)
        t0 = time.perf_counter()
        vec = self.emb.vectors(it.texts)
        top, _ = self.search(vec, it.question, ())
        del vec
        checked("ec2k", top, time.perf_counter() - t0)

        qids = self.tok(f"Question: {it.question}\n\n", add_special_tokens=False)["input_ids"]
        hdr = self.tok(HEADER, add_special_tokens=False)["input_ids"]
        q_ids, at = with_question(it.ids, hdr, qids)
        sink = sink_for(at + len(qids))
        diag.update(insert_at=at, question_tokens=len(qids), q_sink=sink)
        if standard:
            ranked("", it.ids, 0, SKIM["sink"])
        ranked("q", q_ids, len(qids), sink)
        if dense:
            for name, ids in (("dense", it.ids), ("qdense", q_ids)):
                log, _ = self.read(ids, it.max_new)
                answer(name, log, 0.0)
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
    p.add_argument("--ruler-tokens", type=int, default=4194304)
    p.add_argument("--ruler-tasks", default=",".join(RULER_TASKS))
    p.add_argument("--ruler-start", type=int, default=0)
    p.add_argument("--ruler-count", type=int, default=0, help="prompts per RULER task (cwe: 1)")
    p.add_argument("--no-standard", action="store_true", help="skip fixed and its rankings")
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
    run = {"args": vars(a), "started": t_start, "skim": SKIM, "ranks": RANKS, "top": TOP, "r1": R1, "header": HEADER,
           "embed": lr.EMBED, "timeline": [], "errors": [], **model_metadata(), **lr.environment(root)}

    def event(name):
        run["timeline"].append([name, time.time()])
        lr.write_json(out / f"run_{stamp}.json", run)
        lr.say(name)

    event("start")
    tok, model = load_tokenizer(), lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    runner = QRunner(model, tok, eos, Embedder())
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
    runner.run(warm, True, True)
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
            rec = runner.run(it, not a.no_standard, len(it.ids) <= 140000)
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
