"""Prompts for the final benchmark runs (Stage W, docs/BUDGET_RD.md), built on the CPU into /vol/final_cache.

  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module experiments.search.final_build \
    --args "--set 1M --task qa1"                  official BABILong: one task at one length (128k or 1M), 100 questions
  ... --args "--set longmem"                       LongMemEval S: all 500 questions, in the dataset's order

Official RULER has its own builder (bigger_bird/eval/ruler_data.py) and so has LongBench v2 (lbv2_build.py).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import time

import numpy as np

CACHE = Path("/vol/final_cache")
WORKERS = 6
tok = table = None                                  # one tokenizer per worker process


def start():
    global tok, table
    from bigger_bird.eval import ruler_pieces as rp
    from bigger_bird.eval.niah import load_tokenizer
    tok = load_tokenizer()
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))


def babilong(tok, table, task, row):
    """(ids, pieces, the rest as a dict) of one official question. `story` holds the token span of every story sentence and
    `key` the numbers of the ones that decide the answer: for diagnosis only, the method never sees them."""
    from bigger_bird.eval import babilong_official as bo, ruler_pieces as rp
    from bigger_bird.eval.babi_key_facts import key_facts, story
    from bigger_bird.runtime.model_config import render_prompt, tokenize_prompt

    context, question = row["input"].strip(), row["question"].strip()
    text = render_prompt(tok, bo.prompt(task, row["input"], row["question"]))
    a = text.index("<context>\n" + context) + len("<context>\n")
    enc = tokenize_prompt(tok, text, truncation=False)
    ids = np.array(enc["input_ids"], dtype=np.int64)
    head, tail = enc.char_to_token(a), enc.char_to_token(a + len(context))
    ps = rp.cut(table[ids], head, tail, 64)
    chars = story(context)
    answer, key = key_facts(task, [context[x:y] for x, y in chars], question)
    return ids, ps, dict(head=head, tail=tail, n=len(ids), question=question, answer=row["target"].strip(), replay=answer,
                         key=key, story=[[enc.char_to_token(a + x), enc.char_to_token(a + y - 1) + 1] for x, y in chars],
                         texts=tok.batch_decode([ids[x:y].tolist() for x, y in ps]))


def save_babilong(job):
    where, task, i, row = job
    t, stem = time.time(), CACHE / f"babilong_{where}" / f"{task}_{i}"
    ids, ps, rest = babilong(tok, table, task, row)
    np.savez(stem.with_suffix(".npz"), ids=ids.astype(np.int32), ps=ps)
    stem.with_suffix(".json").write_text(json.dumps(rest))                 # last, so a present file means a finished one
    note = "" if rest["replay"] == rest["answer"] else f" REPLAY {rest['replay']} GOLD {rest['answer']}"
    return f"{where} {task} {i} n={len(ids)} story={len(rest['story'])} key={rest['key']} {time.time() - t:.0f}s{note}"


def save_chat(job):
    """`longmem_hybrid.chat_item` without its scorer, which cannot be pickled."""
    from experiments.search.longmem_hybrid import chat_item
    i, entry = job
    it = vars(chat_item(tok, table, entry, "direct"))
    del it["score"]
    (CACHE / "longmem" / f"{i}.pkl").write_bytes(pickle.dumps(it))
    body = it["ids"][it["head"]:it["tail"]]
    controls = int(np.isin(body, list(tok.added_tokens_decoder)).sum())
    return f"longmem {i} {it['name']} {it['task']} n={len(it['ids'])}" + (f" CONTROLS {controls}" if controls else "")


def main():
    from huggingface_hub import hf_hub_download
    from bigger_bird.eval import longmemeval as lme
    from bigger_bird.eval.babilong import BABILONG

    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=("128k", "1M", "longmem"))
    p.add_argument("--task", default="", help="qa1 to qa5, for BABILong")
    p.add_argument("--count", type=int, default=1000)
    a = p.parse_args()
    if a.set == "longmem":
        folder, save = CACHE / "longmem", save_chat
        jobs = list(enumerate(lme.load("s")))
        assert len(jobs) == 500 == len({e["question_id"] for _, e in jobs})
    else:
        folder, save = CACHE / f"babilong_{a.set}", save_babilong
        path = hf_hub_download(BABILONG[0], f"data/{a.task}/{a.set}.json", repo_type="dataset", revision=BABILONG[1],
                               cache_dir="/tmp/babilong")
        jobs = [(a.set, a.task, i, row) for i, row in enumerate(json.loads(Path(path).read_text()))]
        assert len(jobs) == 100
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS, initializer=start) as pool:
        for line in pool.map(save, jobs[:a.count]):
            print(line, flush=True)
    print("built", len(jobs[:a.count]), flush=True)


if __name__ == "__main__":
    main()
