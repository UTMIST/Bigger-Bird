"""Run Stage V (experiments/search/reason_loop.py) on a named question set. Results go to /vol/results/reason_loop/<tag>/.

  BB_SPAWN=1 BB_MODEL=nemotron4m BB_GPU=B200 modal run --detach bigger_bird/runtime/app.py \
    --module experiments.search.reason_run --args "--set pilot --part 0/3 --tag v_pilot"

`dev` chose the note prompt and is not scored again; `pilot` is Stage 1's 136 questions; `confirm` is Stage 2's 120
(never run). `longbench` is the final LongBench v2 run: the 473 questions the pilot left out, after five of the pilot's
that must give the same answers again. BABILong stories 72-99 appear in no set: they stay unread for the final runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
from time import perf_counter
import traceback

import numpy as np

from experiments.search import reason_loop as loop

OUT = Path("/vol/results/reason_loop")
SOURCES = ("reason_loop.py", "reason_run.py", "keyword.py", "wide_read.py", "ruler_loop.py", "longmem_run.py")
K128, M1 = 131072, 1048576
BABI = [f"qa{t}" for t in range(1, 6)]
RULER = [f"niah_{x}" for x in ("single_1", "single_2", "single_3", "multikey_1", "multikey_2", "multikey_3", "multivalue",
                               "multiquery")] + ["vt", "cwe", "fwe", "qa_1", "qa_2"]


REPEATED = (4, 9, 14, 15, 18)                   # LongBench v2 questions of the pilot where a loop changed the answer


def stories(tokens, first, count):
    return [("babilong", tokens, q, i) for i in range(first, first + count) for q in BABI]


SETS = {
    "dev": stories(K128, 0, 4) + stories(M1, 4, 4) + [("ruler", "131072", t, 0) for t in RULER]
           + [("lbv2", "", "lbv2", i) for i in range(30, 36)],
    "pilot": stories(M1, 48, 8) + stories(K128, 48, 8) + [("ruler", "1048576/chunk_100x2", t, i) for i in (0, 1) for t in RULER]
             + [("lbv2", "", "lbv2", i) for i in range(30)],
    "confirm": stories(M1, 56, 16) + [("ruler", "1048576/chunk_10x40", "qa_2", i) for i in range(40)],
    "longbench": [("lbv2", "", "lbv2", i) for i in (*REPEATED, *range(30, 503))],
}
# the wordings compared on `dev`
WORDINGS = {"sentence": loop.NOTE,
            "query": loop.NOTE.rsplit("Search: ", 1)[0] + "Search: a short search query for the missing passage.",
            "copy": loop.NOTE.replace("what the passages say that helps with the question, copied closely.",
                                      "the sentences from the passages that help with the question, copied word for word, in order.")
                    .replace("to be sure of the answer.", 'to be sure of the answer, or "nothing".')}


def name_of(job):
    kind, where, task, idx = job
    return f"{kind}_{where}_{task}_{idx}".replace("/", "_").replace("__", "_")


def load(reader, table, job):
    """(prompt, answer cap, score(response), record) of one question."""
    from bigger_bird.eval import babilong as bl, ruler_pieces as rp
    from bigger_bird.eval.babi_key_facts import key_facts
    from experiments.dual_memory.dual_memory import Prompt
    from experiments.dual_memory.stage_u_run import DATA, load as ruler
    from experiments.search.attn_hop import Item
    from experiments.search.lbv2_build import CACHE, letter
    from experiments.search.ruler_loop import NEW

    kind, where, task, idx = job
    if kind == "babilong":
        it = Item.babilong(reader.tok, table, task, idx, where)
        facts = bl.facts_of(task, idx)
        spots = fact_tokens(reader.tok, it.ids, it.gold_pos, facts)
        return it, it.max_new, it.score, dict(question=it.question, answer=it.answer, story=spots,
                                              key=key_facts(task, facts, it.question)[1])
    if kind == "ruler":
        it, rec = ruler(DATA / where, task, idx, table, False)
        cap = NEW[rp.family(task)]
        return it, cap, lambda text: rp.score(task, text, rec["outputs"]), dict(question=rec["question"], answer=rec["outputs"])
    rest = json.loads((CACHE / f"{idx}.json").read_text())
    with np.load(CACHE / f"{idx}.npz") as z:
        ids, ps = z["ids"].astype(np.int64), z["ps"].astype(np.int64)
    it = Prompt(ids, rest["head"], rest["tail"], rest["question"], table[ids], ps, rest["texts"])
    return it, 128, lambda text: float(letter(text) == rest["gold"]), dict(
        question=rest["question"], answer=rest["gold"], id=rest["id"], domain=rest["domain"])


def fact_tokens(tok, ids, positions, facts):
    """The token positions of every story sentence, from the flat list of all of them."""
    out, text = [[]], ""
    for p in positions:
        text += tok.decode([int(ids[p])])
        out[-1].append(int(p))
        if facts[len(out) - 1] in text:
            out.append([])
            text = ""
    assert len(out) == len(facts) + 1 and not out.pop(), (len(out), len(facts))
    return out


def runs(x):
    """Sorted positions as [first, last + 1] runs, for the JSON."""
    x = np.asarray(x, dtype=np.int64)
    if not len(x):
        return []
    cut = np.flatnonzero(np.diff(x) > 1)
    return np.stack([x[np.r_[0, cut + 1]], x[np.r_[cut, len(x) - 1]] + 1], 1).tolist()


def plain(x):
    """A record the JSON can hold: selections as runs, times to 0.1 ms."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return runs(x) if isinstance(x, np.ndarray) else round(x, 4) if isinstance(x, float) else x


def evaluate(reader, table, job, variants, rounds, notes_arms=True):
    import torch
    from experiments.search.wide_read import probe

    item, cap, score, rec = load(reader, table, job)
    torch.cuda.synchronize()
    started = perf_counter()
    base = loop.Loop(reader, item, cap, probe, notes_arms=notes_arms)
    base.start()
    arms, steps = {}, {"main": base.log}
    for label, (note, guided) in variants.items():
        x = base.fork(note, guided)
        for k in range(1, rounds + 1):
            x.round(k)
        tag = "" if len(variants) == 1 else label + ":"
        arms.update({(a if a == "main" else tag + a): v for a, v in x.arms.items()})
        steps[label] = x.log[1:]
    if "story" in rec:
        base.ceiling(np.concatenate(rec["story"]))
        arms.update(base.arms)
    for a in arms.values():
        a["score"] = float(score(a["response"]))
    if job[0] == "ruler":                                   # which reference answers a read holds word for word
        for x in [*arms.values(), *(s for v in steps.values() for s in v)]:
            text = reader.tok.decode(item.ids[x["pool" if "pool" in x else "sel"]].tolist()).lower()
            x["found"] = [r.lower() in text for r in rec["answer"]]
    return dict(name=name_of(job), kind=job[0], where=job[1], task=job[2], idx=job[3], n=len(item.ids), head=item.head,
                tail=item.tail, **rec, arms=plain(arms), steps={k: [plain(s) for s in v] for k, v in steps.items()},
                wall_s=round(perf_counter() - started, 2))


def preflight(reader, table):
    """The graph decoder against a plain forward pass, and the one-pass attention signals against Stage R's two reads."""
    import torch
    from experiments.search import longmem_run as lr
    from experiments.search.wide_read import probe

    item, *_ = load(reader, table, SETS["dev"][0])
    ids = item.ids[np.r_[0:item.head + 1800, item.tail:len(item.ids)]]
    gate = lr.gate(reader.model, torch.from_numpy(ids).cuda(), reader.eos)
    cosine = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
              for a, b in zip(probe(reader, ids, "dense"), reader.probe(ids, None, "dense"))]
    assert gate["ok"] and min(cosine) > .98, (gate, cosine)
    return dict(gate=gate, cosine=cosine)


def check(name, part, parts):
    """Load every question of a set on a CPU machine, so a missing or broken prompt never costs GPU time."""
    from types import SimpleNamespace
    from bigger_bird.eval import ruler_pieces as rp
    from bigger_bird.eval.niah import load_tokenizer

    tok = load_tokenizer()
    table, eot = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok))))), tok.convert_tokens_to_ids("<|eot_id|>")
    for job in SETS[name][part::parts]:
        it, cap, score, rec = load(SimpleNamespace(tok=tok), table, job)
        after = it.ids[it.tail:]
        assert (after == eot).sum() == 1 and not np.isin(it.ids[it.head:it.tail], list(tok.added_tokens_decoder)).any()
        assert it.ps[0, 0] == it.head and it.ps[-1, 1] == it.tail and len(it.ps) == len(it.texts)
        answer = rec["answer"]
        right = " ".join(answer) if isinstance(answer, list) else answer
        assert score(f"The correct answer is ({right})" if job[0] == "lbv2" else right) == 1 and score("?") == 0
        story = [tok.decode(it.ids[x].tolist()).strip() for x in rec.get("story", [])]
        print(name_of(job), f"n={len(it.ids)} frame={it.head + len(after)} cap={cap} answer={right[:60]!r}",
              [story[k] for k in rec.get("key", [])], repr(tok.decode(after.tolist())[-90:]), flush=True)
    print("checked", len(SETS[name][part::parts]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="only load the prompts; no GPU")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--part", default="0/1", help="which share of the set, e.g. 1/3")
    p.add_argument("--tag", default="")
    p.add_argument("--variants", default="sentence-plain",
                   help="comma-separated <wording>-<guided|plain>; the default was fixed on `dev`")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--no-notes", action="store_true", help="skip the arms that answer with the model's notes alongside")
    p.add_argument("--hard-seconds", type=int, default=900)
    a = p.parse_args()
    part, parts = map(int, a.part.split("/"))
    if a.check:
        return check(a.set, part, parts)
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
    variants = {v: (WORDINGS[v.split("-")[0]], v.endswith("-guided")) for v in a.variants.split(",")}
    path = OUT / a.tag / f"part_{part}of{parts}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    run = json.loads(path.read_text()) if path.exists() else dict(
        args=vars(a), model=model, embed=lr.EMBED, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        notes={k: v[0] for k, v in variants.items()}, rows=[], seconds=0.0,
        source={f: hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest() for f in SOURCES})
    if a.set == "longbench":
        from experiments.search.lbv2_build import CACHE
        run["index"] = json.loads((CACHE / "index.json").read_text())
    before, done = run["seconds"], {r["name"] for r in run["rows"]}
    reader, table = setup()
    run["check"] = preflight(reader, table)
    evaluate(reader, table, SETS["dev"][0], variants, 1)                    # compile and warm up; not kept
    print("ready", round(perf_counter() - started, 1), run["check"], flush=True)
    failed = 0                                          # in a row: one bad document must not stop the rest
    for job in SETS[a.set][part::parts]:
        if name_of(job) in done:
            continue
        try:
            row = evaluate(reader, table, job, variants, a.rounds, not a.no_notes)
        except Exception as e:
            failed += 1
            run.setdefault("errors", []).append(dict(name=name_of(job), error=traceback.format_exc()))
            lr.write_json(path, run)
            print("FAILED", name_of(job), repr(e)[:300], flush=True)
            if failed == 3:
                raise
            continue
        failed = 0
        run["rows"].append(row)
        run["seconds"] = before + perf_counter() - started
        lr.write_json(path, run)
        print(f"{run['seconds']:.0f}s {row['name']} {row['wall_s']}s", {k: v["score"] for k, v in row["arms"].items()},
              "|", [s[0]["note"]["raw"][:300] for k, s in row["steps"].items() if k != "main"][:2], flush=True)
    print("complete", len(run["rows"]), flush=True)


if __name__ == "__main__":
    main()
