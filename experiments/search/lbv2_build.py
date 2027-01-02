"""LongBench v2 prompts for Search + Re-read, built on the CPU into /vol/lbv2_cache.

  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module experiments.search.lbv2_build --args "--count 36"

The prompt is the benchmark's own one without reasoning (Exp 20's loader) and no text is cut off. Items are numbered in
Exp 20's shuffled order, so the first ones are a random sample of the 503. The search looks for the question and its
four choices. `<number>.npz` holds token ids and 64-token pieces; `<number>.json` the rest; `index.json` the benchmark's
own labels (domain, difficulty, length) of all 503.
"""
import argparse
import json
from pathlib import Path
import random
import re
import time

import numpy as np

CACHE = Path("/vol/lbv2_cache")
ASKS = "What is the correct answer to this question: "


def query(suffix):
    """The question and choices, without the instructions around them."""
    return suffix.split(ASKS, 1)[1].rsplit("\n\nFormat your response", 1)[0].replace("\nChoices:\n", "\n").strip()


def letter(response):
    """LongBench v2's own answer pattern (its `extract_answer`); None when the reply does not follow it."""
    response = response.replace("*", "")
    m = (re.search(r"The correct answer is \(([A-D])\)", response) or re.search(r"The correct answer is ([A-D])", response))
    return m and m[1]


def spell_out(tok, ids, head, tail):
    """(ids, tail, how many) with each control token between `head` and `tail` as ordinary text. A document that quotes
    a chat template would otherwise end the user's turn."""
    at = head + np.flatnonzero(np.isin(ids[head:tail], list(tok.added_tokens_decoder)))
    out, s = [], 0
    for k in at:
        name = tok.convert_ids_to_tokens(int(ids[k]))
        out += [ids[s:k], *(tok(x, add_special_tokens=False)["input_ids"] for x in (name[:1], name[1:]))]
        s = k + 1
    new = np.concatenate([*out, ids[s:]]).astype(ids.dtype)
    return new, tail + len(new) - len(ids), len(at)


def build(tok, table, row):
    """(ids, pieces, the rest as a dict) of one benchmark item."""
    from bigger_bird.eval import ruler_pieces as rp
    from bigger_bird.runtime.model_config import render_prompt, tokenize_prompt

    text = render_prompt(tok, row["prefix"] + row["context"] + row["suffix"])
    enc = tokenize_prompt(tok, text, truncation=False)
    ids = np.array(enc["input_ids"], dtype=np.int64)
    head = enc.char_to_token(text.index(row["prefix"]) + len(row["prefix"]))
    tail = enc.char_to_token(text.rindex("\n</text>\n\n" + ASKS))
    ids, tail, controls = spell_out(tok, ids, head, tail)
    ps = rp.cut(table[ids], head, tail, 64)
    return ids, ps, dict(id=row["id"], domain=row["group"], difficulty=row["difficulty"], length=row["length_bucket"],
                         head=head, tail=tail, n=len(ids), controls=controls, question=query(row["suffix"]), gold=row["gold"],
                         texts=tok.batch_decode([ids[a:b].tolist() for a, b in ps]))


def main():
    from bigger_bird.eval import ruler_pieces as rp
    from bigger_bird.eval.niah import load_tokenizer
    from experiments.exp_20_sota_long_context.tasks import load_task

    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, required=True)
    a = p.parse_args()
    tok = load_tokenizer()
    table = rp.break_table(tok.convert_ids_to_tokens(list(range(len(tok)))))
    rows = load_task("lbv2")
    assert len(rows) == 503 == len({r["id"] for r in rows})
    random.Random(0).shuffle(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "index.json").write_text(json.dumps([dict(id=r["id"], domain=r["group"], difficulty=r["difficulty"],
                                                       length=r["length_bucket"]) for r in rows]))
    for i in range(a.start, a.start + a.count):
        t = time.time()
        ids, ps, rest = build(tok, table, rows[i])
        np.savez(CACHE / f"{i}.npz", ids=ids.astype(np.int32), ps=ps)
        (CACHE / f"{i}.json").write_text(json.dumps({"number": i, **rest}))
        print(i, rest["id"], rest["domain"], f"n={len(ids)} pieces={len(ps)} controls={rest['controls']} query={len(rest['question'])} chars "
              f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
