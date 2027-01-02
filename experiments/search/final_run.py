"""Stage W (docs/BUDGET_RD.md): the final benchmark runs of the main method, Search + Re-read, one answer per question.

  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 modal run --detach bigger_bird/runtime/app.py \
    --module experiments.search.final_run --args "--part 0/4 --tag final"
  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module experiments.search.final_run \
    --args "--check --part 0/8"                                 loads and checks every prompt without a GPU

Questions: official BABILong at 128K and 1M (qa1-qa5, 100 each), official RULER from 128K to 2M (13 tasks, 8 each; Stage U
has 4M) and the 500 of LongMemEval S. LongBench v2 is done (Stage V.5). REPEATED are questions of earlier runs; they go
first and must give the same answers. A part writes /vol/results/final/<tag>/part_<k>of<n>.jsonl, one line per answer, and
a .json with the settings. The same command continues a stopped part. LongMemEval is marked later (longmem_judge.py).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import threading
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np

from bigger_bird.eval import babilong_official as bo, longmemeval as lme, ruler_pieces as rp
from experiments.search import reason_loop as loop, reason_run as rr
from experiments.search.final_build import CACHE
from experiments.search.longmem_hybrid import ChatRunner

OUT = Path("/vol/results/final")
SOURCES = ("final_run.py", "reason_loop.py", "reason_run.py", "keyword.py", "longmem_hybrid.py", "wide_read.py", "ruler_loop.py",
           "longmem_run.py")
LENGTHS = (131072, 262144, 524288, 1048576, 2097152)
M4 = "4194304/chunk_200x8"
REPEATED = [("babilong", rr.M1, "qa2", 48), ("ruler", M4, "niah_multikey_3", 0), ("ruler", "1048576/chunk_100x2", "vt", 0),
            ("lbv2", "", "lbv2", 14), ("babilong", rr.K128, "qa5", 49), ("ruler", M4, "qa_1", 1), ("lbv2", "", "lbv2", 30),
            ("ruler", "1048576/chunk_100x2", "qa_2", 1)]


def questions():
    new = ([("official", where, qa, i) for where in ("128k", "1M") for qa in bo.TASKS for i in range(100)]
           + [("ruler", f"{n}/chunk_200x8", t, i) for n in LENGTHS for t in rr.RULER for i in range(8)]
           + [("longmem", "s", "longmem", i) for i in range(500)])
    random.Random(0).shuffle(new)                   # so that a part, and even a part cut short, is a fair sample
    return REPEATED + new


class ChatArchive(loop.Archive):
    """Chat messages are the text units, as in every earlier LongMemEval run (longmem_hybrid.py): a found sentence brings its
    message (a long one: its 256-token piece) and the date line of its chat."""

    def units(self):
        return ChatRunner.units(None, self.item)

    def fill(self, lists, held=()):
        return ChatRunner.fill(None, self.item, lists, loop.POOL)


class ChatLoop(loop.Loop):
    archive_of = ChatArchive

    def pick(self, fixed):
        return ChatRunner.narrow(None, self.item, self.pool, *self.pair, loop.READ)[0]


def load(tok, table, job):
    """(the steps to use, prompt, answer cap, score(response) or None, record) of one question."""
    kind, where, task, i = job
    if kind == "official":
        stem = CACHE / f"babilong_{where}" / f"{task}_{i}"
        rest = json.loads(stem.with_suffix(".json").read_text())
        with np.load(stem.with_suffix(".npz")) as z:
            ids, ps = z["ids"].astype(np.int64), z["ps"].astype(np.int64)
        from experiments.dual_memory.dual_memory import Prompt
        it = Prompt(ids, rest["head"], rest["tail"], rest["question"], table[ids], ps, rest["texts"])
        return loop.Loop, it, bo.NEW_TOKENS, lambda text: float(bo.correct(task, rest["answer"], text, rest["question"])), {
            k: rest[k] for k in ("question", "answer", "story", "key")}
    if kind == "longmem":
        it = SimpleNamespace(**pickle.loads((CACHE / "longmem" / f"{i}.pkl").read_bytes()))
        keep = ("qid", "type", "abs", "question", "answer", "question_date", "sha256")
        return ChatLoop, it, it.max_new, None, {k: v for k, v in lme.describe(it.item).items() if k in keep}
    it, cap, score, rec = rr.load(SimpleNamespace(tok=tok), table, job)
    return loop.Loop, it, cap, score, rec


def holds(it, job, rec, sel):
    """What a read has of the evidence: deciding sentences, reference answers or evidence tokens. Diagnosis only."""
    if "story" in rec and job[0] == "official":
        return [bool(np.isin(np.arange(*rec["story"][k]), sel).all()) for k in rec["key"]]
    if job[0] == "longmem":
        return lme.coverage(it.item, sel).get("evidence_recall")
    return None


def evaluate(reader, table, job):
    import torch
    from experiments.search.wide_read import probe

    steps, it, cap, score, rec = load(reader.tok, table, job)
    peak = []

    def watched(*args):
        out = probe(*args)
        peak.append(torch.cuda.max_memory_allocated())      # the index and the first read; `read` starts a new count
        return out

    torch.cuda.reset_peak_memory_stats()
    x = steps(reader, it, cap, watched, notes_arms=False)
    x.start()
    peak.append(torch.cuda.max_memory_allocated())
    arm, log = x.arms["main"], x.log[0]
    row = dict(name=rr.name_of(job), kind=job[0], where=job[1], task=job[2], idx=job[3], n=len(it.ids), head=it.head,
               tail=it.tail, **rec, **arm, asked=log["asked"], more=log["more"], pool=log["pool"],
               steps={k: log[k] for k in ("index_s", "search_s", "fill_s", "probe_s", "keep_s")}, peak_gb=max(peak) / 1e9,
               score=None if score is None else float(score(arm["response"])),
               first=holds(it, job, rec, log["pool"]), final=holds(it, job, rec, arm["sel"]))
    if job[0] == "ruler":                                   # which reference answers a read holds word for word
        for name, sel in (("first", log["pool"]), ("final", arm["sel"])):
            text = reader.tok.decode(it.ids[sel].tolist()).lower()
            row[name] = [r.lower() in text for r in rec["answer"]]
    return rr.plain(row)


def check(part, parts):
    """Load every question on a CPU machine: a missing or broken prompt must not cost GPU time."""
    from bigger_bird.eval.niah import load_tokenizer

    tok = load_tokenizer()
    table, eot = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok))))), tok.convert_tokens_to_ids("<|eot_id|>")
    for job in (todo := questions()[part::parts]):
        _, it, cap, score, rec = load(tok, table, job)
        after, answer = it.ids[it.tail:], rec["answer"]
        body = it.ids[it.head:it.tail]
        controls = int(np.isin(body, list(tok.added_tokens_decoder)).sum())
        # 17 LongMemEval histories quote a stray "<|end_header_id|>"; the official prompt keeps it and so do we
        assert (after == eot).sum() == 1 and not (body == eot).any() and (not controls or job[0] == "longmem"), job
        assert len(it.ps) == len(it.texts) and it.ps[0, 0] >= it.head and it.ps[-1, 1] <= it.tail, job
        if job[0] == "official":
            frame = tok.decode(np.r_[it.ids[:it.head], it.ids[it.tail:]].tolist())
            assert all(x in frame for x in bo.PROMPTS[job[2]].values()) and frame.count(rec["question"]) >= 1, job
            assert it.ps[0, 0] == it.head and it.ps[-1, 1] == it.tail and score(answer) == 1 and score("?") == 0, job
        if job[0] == "ruler":
            assert score(" ".join(answer)) == 1 and score("?") == 0 and len(it.ids) <= int(job[1].split("/")[0]), job
        print(rr.name_of(job), f"n={len(it.ids)} frame={it.head + len(after)} cap={cap} answer={str(answer)[:60]!r}",
              repr(tok.decode(after.tolist())[-110:]), flush=True)
    print("checked", len(todo), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="only load the prompts; no GPU")
    p.add_argument("--part", default="0/1", help="which share of the questions, e.g. 1/4")
    p.add_argument("--tag", default="")
    p.add_argument("--hard-seconds", type=int, default=2400)
    a = p.parse_args()
    part, parts = map(int, a.part.split("/"))
    if a.check:
        return check(part, parts)
    started = perf_counter()
    timer = threading.Timer(a.hard_seconds, os._exit, args=(3,))
    timer.daemon = True
    timer.start()
    import torch
    from bigger_bird.runtime.model_config import NEMOTRON4M_ID, REVISIONS, model_metadata
    from experiments.dual_memory.stage_u_run import setup
    from experiments.search import longmem_run as lr

    torch.set_grad_enabled(False)
    model = model_metadata()
    assert model["model_id"] == NEMOTRON4M_ID and model["resolved_revision"] == REVISIONS[NEMOTRON4M_ID]
    assert model["prompt_format"] == "chat"
    path = OUT / a.tag / f"part_{part}of{parts}.json"
    lines = path.with_suffix(".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    run = json.loads(path.read_text()) if path.exists() else dict(
        args=vars(a), model=model, embed=lr.EMBED, gpu=torch.cuda.get_device_name(), torch=torch.__version__, seconds=0.0,
        errors=[], source={f: hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest() for f in SOURCES})
    before = run["seconds"]
    done = {json.loads(x)["name"] for x in lines.read_text().splitlines()} if lines.exists() else set()
    reader, table = setup()
    run["check"] = rr.preflight(reader, table)
    for job in (rr.SETS["dev"][0], ("longmem", "s", "longmem", 0)):         # compile and warm up; not kept
        evaluate(reader, table, job)
    print("ready", round(perf_counter() - started, 1), run["check"], flush=True)
    failed = 0                                          # in a row: one bad document must not stop the rest
    for job in questions()[part::parts]:
        if rr.name_of(job) in done:
            continue
        try:
            row = evaluate(reader, table, job)
        except Exception as e:
            failed += 1
            run["errors"].append(dict(name=rr.name_of(job), error=traceback.format_exc()))
            print("FAILED", rr.name_of(job), repr(e)[:300], flush=True)
            if failed == 3:
                raise
            continue
        finally:
            run["seconds"] = before + perf_counter() - started
            lr.write_json(path, run)
        failed = 0
        with lines.open("a") as f:
            f.write(json.dumps(row) + "\n")
        done.add(row["name"])
        print(f"{run['seconds']:.0f}s {row['name']} n={row['n']} {row['seconds']:.2f}s score={row['score']} first={row['first']} "
              f"final={row['final']} {row['peak_gb']:.1f}GB | {row['response'][:100]!r} | {str(row['answer'])[:60]!r}", flush=True)
    print("complete", len(done), flush=True)


if __name__ == "__main__":
    main()
