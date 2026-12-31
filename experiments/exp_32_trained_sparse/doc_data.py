"""Disjoint-corpus tuning set for exp 32's trigger-free dense switch: no Paul Graham essays, no RULER text or templates.

The exp 21 test set (and long_data.py's val set) are RULER niah_multikey_1 haystacks (Paul Graham essays) with
RULER's "special magic number" needle, exp 21's facts, and LONG_ASK ("... give the answer as 'The answer is: <n>'").
This set shares none of that:
  haystack   exp 33's TRAIN pools (pg19 = Project Gutenberg books, arxiv-summarization papers, govreport reports);
             exp 33's clean() drops any document containing RULER / essay / facts strings. (bench_prompts.py uses
             the eval pools, so the speed bench and this tuning set are disjoint too.)
  facts      five new templates below (none of exp 21's, synth_data's or RULER's wording), one is the needle
  questions  needle: "<question> Reply with the number only."; follow-ups the same way;
             long: an overview of the document first, then a line 'Final value: <number>' (scored by the last 5-8
             digit number in the output, not by a phrase)
Rows have facts_multi's shape (facts_ids / long_ids / answer / facts), plus "score": "last_number".

  python -m experiments.exp_32_trained_sparse.doc_data --target 1040000 --n 8 --seed 5150
"""
import argparse
import random
import re
from pathlib import Path

import torch

TEMPLATES = [
    (["Halden", "Orsk", "Tarvo", "Brenna", "Kestl", "Morrow", "Vasko", "Pellam", "Quarrie", "Ostrand"],
     "The calibration constant recorded for the {} turbine was {}.",
     "What calibration constant was recorded for the {} turbine?"),
    (["Aldane", "Brisco", "Corvin", "Delacroix", "Ferrante", "Gallow", "Hensley", "Ibarra", "Joffre", "Kerrigan"],
     "The dispatch number of the convoy led by Captain {} was {}.",
     "What was the dispatch number of the convoy led by Captain {}?"),
    (["Amundsen", "Bellweather", "Castell", "Drummond", "Eckhart", "Fairbairn", "Grosvenor", "Holloway",
      "Inchbald", "Jessop"],
     "Dr. {}'s laboratory notebook lists a sample count of {}.",
     "What sample count is listed in Dr. {}'s laboratory notebook?"),
    (["Gannet", "Heron", "Puffin", "Tern", "Cormorant", "Fulmar", "Guillemot", "Shearwater", "Skua", "Kittiwake"],
     "The harbour permit issued to the trawler {} carries the number {}.",
     "What number does the harbour permit issued to the trawler {} carry?"),
    (["Larkspur", "Foxglove", "Yarrow", "Sorrel", "Tansy", "Vervain", "Mallow", "Betony", "Campion", "Teasel"],
     "Greenhouse {} reported a seedling total of {}.",
     "What seedling total did greenhouse {} report?"),
]
REPLY = " Reply with the number only."
LONG_Q = ("Start with an overview of the document above in roughly 200 words. Then, on a new line, answer this "
          "question: {q} Write that last line as 'Final value: <number>'.")
SOURCES = ("govreport", "arxiv", "pg19")


def last_number(text):
    m = re.findall(r"(?<!\d)(\d{5,8})(?!\d)", text.replace(",", ""))
    return m[-1] if m else None


def plant(text, rng, n_facts=5):
    """Insert one fact per template (random depths in [0.08, 0.92], at sentence ends) into the document text."""
    depths = sorted(rng.uniform(0.08, 0.92) for _ in range(n_facts))
    facts, inserts = [], []
    for depth, (names, fact, question) in zip(depths, rng.sample(TEMPLATES, n_facts)):
        name = rng.choice(names)
        code = str(rng.randrange(100000, 10000000))
        at = text.find(". ", int(len(text) * depth))
        at = (at + 2) if at >= 0 else int(len(text) * depth)
        inserts.append((at, fact.format(name, code) + " "))
        facts.append((round(depth, 3), question.format(name), code))
    for at, s in sorted(inserts, reverse=True):
        text = text[:at] + s + text[at:]
    rng.shuffle(facts)
    return text, facts


def build_rows(tok, *, target, n, seed, split="train"):
    from experiments.exp_33_long_drafter.data import build_doc, chat_template_parts, load_pool
    pre, suf, _, _ = chat_template_parts(tok)
    rng = random.Random(seed)
    pools, rows = {}, []
    for i in range(n):
        src = SOURCES[i % len(SOURCES)]
        if src not in pools:
            pools[src] = load_pool(src, split)
            random.Random(seed + len(src)).shuffle(pools[src])
        built = build_doc(tok, pools[src], rng, target - 1200, src)
        if built is None:
            raise RuntimeError(f"pool {src}/{split} exhausted")
        ids, names = built
        text, facts = plant(tok.decode(ids), rng)
        (_, needle_q, needle), follow = facts[0], facts[1:]
        body = pre + text + "\n\n"
        row = {"idx": i, "seed": seed, "split": split, "source": src, "docs": names[:10], "score": "last_number",
               "answer": needle,
               "facts": [(d, q + REPLY, c) for d, q, c in follow],
               "facts_ids": torch.tensor(tok(body + needle_q + REPLY + suf, add_special_tokens=False)["input_ids"],
                                         dtype=torch.int32),
               "long_ids": torch.tensor(tok(body + LONG_Q.format(q=needle_q) + suf,
                                            add_special_tokens=False)["input_ids"], dtype=torch.int32)}
        rows.append(row)
        print(f"[doc_data {split} seed={seed}] idx={i} {src} docs={len(names)} facts_tokens={len(row['facts_ids'])} "
              f"long_tokens={len(row['long_ids'])}", flush=True)
    return rows


def load_or_build(tok, out_dir, *, target, n, seed, split="train"):
    path = Path(out_dir) / f"prompts_doc_{split}_s{seed}_{target}_{n}.pt"
    if path.exists():
        return torch.load(path), path
    rows = build_rows(tok, target=target, n=n, seed=seed, split=split)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rows, path)
    return rows, path


def main(argv=None):
    from experiments.exp_21_kascade.common import MODEL, load_tok
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1040000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_32")
    a = ap.parse_args(argv)
    rows, path = load_or_build(load_tok(MODEL), a.out_dir, target=a.target, n=a.n, seed=a.seed, split=a.split)
    print(f"Saved {path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
