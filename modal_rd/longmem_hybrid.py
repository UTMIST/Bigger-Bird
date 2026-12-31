"""Stage R on LongMemEval (BUDGET_RD.md): hybrid.py's method on the stage H questions, chat messages as text units.

  bash modal_rd/launch_longmem.sh <tag> "--limit 90" modal_rd.longmem_hybrid

Same searches, words, budgets and picks as hybrid.py. Only what every stored LongMemEval arm already does differs
(`longmemeval.sel_pieces`): a found sentence brings its message (long messages: its 256-token piece) with the chat's date
line. Questions, prompts and answer length are those of --src, whose stored arms are the paired references. The automatic
mark only checks that the gold words appear; the real marks are blind grades by the official rubric.
Files in /vol/results/lme_hybrid/<tag>/.
"""
import argparse
import json
import sys
import tarfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from modal_rd import keyword as kw
from modal_rd import longmem_run as lr
from modal_rd import longmemeval as lme
from modal_rd import ruler_pieces as rp
from modal_rd.hybrid import HyRunner
from modal_rd.ruler_loop import Embedder, on_pieces

OUT = Path("/vol/results/lme_hybrid")


def chat_item(tok, table, entry, style):
    """A LongMemEval prompt with the fields hybrid.py reads."""
    item = lme.make_item(tok, entry, style)
    ids, sp = item["ids"], item["spans"]
    breaks = table[ids]
    msgs = [(a, b) for _, a, b, _ in lme.messages(item) if b > a]
    ps = np.concatenate([rp.cut(breaks, a, b, 64) for a, b in msgs])
    gold = [t["span"] for s in sp["sessions"] for t in s["turns"] if t["has_answer"]]
    pieces = lme.pieces(item)
    return SimpleNamespace(
        name=f"lme_{item['qid']}", task=item["type"], ids=ids, head=sp["head_end"], tail=sp["tail_start"], breaks=breaks,
        msgs=msgs, ps=ps, texts=[t.replace("\\n", "\n") for t in tok.batch_decode([ids[a:b].tolist() for a, b in ps])],
        question=item["question"], gold=set(), gold_pos=[x for a, b in gold for x in range(a, b)], n_facts=len(gold),
        max_new=lme.STYLES[style][1], answer=item["answer"], score=lambda r: float(lme.auto_score(item, r)), item=item,
        pieces=pieces, starts=np.array([a for _, a, _ in pieces]))


def ranked_pieces(it, lists, most=3000):
    """The message pieces that hold the spans of the ranked `lists`, one from each list in turn, no repeats."""
    first = [np.array(x, dtype=np.int64).reshape(-1, 2)[:, 0] for x in lists]
    its = [iter((np.searchsorted(it.starts, a, side="right") - 1).tolist()) for a in first]
    seen = {}
    while its and len(seen) < most:
        for i in list(its):
            k = next((k for k in i if k not in seen), None)
            if k is None:
                its.remove(i)
            else:
                seen[k] = None
    return [it.pieces[k] for k in seen]


class ChatRunner(HyRunner):
    round = 3

    def references(self, *a):
        """Stored already: --src has full attention, embedding + check and the others on the same questions."""

    def units(self, it):
        return np.concatenate([kw.sentences(it.breaks, a, b) for a, b in it.msgs])

    def fill(self, it, lists, budget):
        return lme.sel_pieces(it.item, ranked_pieces(it, lists), budget)

    def narrow(self, it, sel, r1, r64, budget):
        spans = np.array([(a, b) for _, a, b in it.pieces])
        order = []
        for x in (r1, r64):
            v = np.zeros(len(it.ids), dtype=np.float32)
            v[sel] = x
            v = on_pieces(spans, torch.from_numpy(v).cuda())
            order.append(torch.argsort(v, descending=True, stable=True).cpu().numpy())
        return lme.sel_pieces(it.item, ranked_pieces(it, [spans[o] for o in order], 400), budget), spans, order


def main():
    from modal_rd.eval_niah import eos_ids
    from modal_rd.niah import load_tokenizer
    from modal_rd.zoom_r1 import threading, stop_after
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--src", default="lme_h2_90")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--max-minutes", type=float, default=60)
    a = p.parse_args()
    threading.Thread(target=stop_after, args=(60 * (a.max_minutes + 10),), daemon=True).start()
    stamp, out, t_start = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), OUT / a.tag, time.time()
    (out / "q").mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{stamp}.txt")
    root = Path(__file__).resolve().parents[1]
    with tarfile.open(out / f"source_{stamp}.tar.gz", "w:gz") as tar:
        for f in sorted(x for d in ("modal_rd", "kernels") for x in (root / d).glob("*.py")):
            tar.add(f, str(f.relative_to(root)))
    run = {"args": vars(a), "started": t_start, "errors": [], **lr.environment(root)}
    tok, entries = load_tokenizer(), {e["question_id"]: e for e in lme.load("s")}
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    model = lr.build_model()
    eos = eos_ids(model) | {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")}
    runner = ChatRunner(model, tok, eos, Embedder())
    files = sorted((lr.OUT / a.src / "q").glob("*.json"))[:a.limit]
    lr.say("models loaded", len(files), "questions")
    for k, f in enumerate([files[0], *files]):                 # the first one twice: kernels compile, then the timed one
        old = json.loads(f.read_text())
        if k and time.time() - t_start > 60 * a.max_minutes:
            run["errors"].append([old["qid"], "not started: out of time"])
            continue
        try:
            it = chat_item(tok, table, entries[old["qid"]], old["style"])
            assert lme.describe(it.item)["sha256"] == old["sha256"], "prompt changed"
            rec = runner.run(it)
            if k:
                same = {x: old[x] for x in ("idx", "qid", "type", "abs", "question_date")}
                lr.write_json(out / "q" / f.name, {**same, **rec})
            else:
                sel = runner.fill(it, [it.ps.tolist()], 2048)
                run["gate"] = lr.gate(model, torch.from_numpy(it.ids[sel]).cuda(), eos)
                lr.say("gate", run["gate"])
                if not run["gate"]["ok"]:
                    raise SystemExit("decoder gate failed")
        except Exception:                                      # noqa: BLE001 (log it, keep the other questions)
            run["errors"].append([old["qid"], traceback.format_exc()])
            lr.say("ERROR", old["qid"], traceback.format_exc())
            if not k:
                raise
    lr.write_json(out / f"run_{stamp}.json", {**run, "finished": time.time()})
    lr.say("finished", len(run["errors"]), "errors", round((time.time() - t_start) / 60, 1), "min")


if __name__ == "__main__":
    main()
