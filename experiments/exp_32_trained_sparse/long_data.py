"""Disjoint 256K-1M RULER prompt sets for exp 32 gate training and validation (never the exp 21 test set).

The exp 21 test set is RULER niah_multikey_1 with seed 42, rows 5..29 (bytes 4848732), plus four facts planted
from eval_facts.TEMPLATES (locker / printer / ferry / PIN). Here every set uses a different RULER seed, and the
planted facts come from synth_data's TRAIN_TEMPLATES (train) or VAL_TEMPLATES (val), at random depths. Each row
has the same shape as eval_facts.load_prompts rows, so facts_multi can score it unchanged:

  facts_ids  haystack + planted facts + "What is the special magic X? The answer is:"   (needle + 4 follow-ups)
  long_ids   the same haystack with exp 21's LONG_ASK (summarize in ~300 words, then 'The answer is: <n>')

  python -m experiments.exp_32_trained_sparse.long_data --split val --bytes 4848732 --n 10 --seed 2002
"""
import argparse
import hashlib
import random
from pathlib import Path

import torch

TEST_SEED = 42                       # RULER seed of the exp 21 test set: never used here
BYTES_1M = 4848732                   # ~979K Nemotron tokens


def plant(text, rng, templates, n_facts=4):
    """Insert n_facts facts (one per template, random depths in [0.08, 0.92]) into the user turn of a rendered prompt."""
    lo = text.index("<|start_header_id|>user<|end_header_id|>")
    hi = text.rindex("<|eot_id|><|start_header_id|>assistant")
    depths = sorted(rng.uniform(0.08, 0.92) for _ in range(n_facts))
    facts, inserts = [], []
    for depth, (names, fact, question) in zip(depths, rng.sample(templates, n_facts)):
        name = rng.choice(names)
        code = str(rng.randrange(100000, 10000000))
        at = text.index(". ", lo + int((hi - lo) * depth)) + 2
        inserts.append((at, fact.format(name, code) + " "))
        facts.append((round(depth, 3), question.format(name) + " The answer is:", code))
    for at, s in sorted(inserts, reverse=True):
        text = text[:at] + s + text[at:]
    rng.shuffle(facts)
    return text, facts


def build_rows(tok, *, split, nbytes, n, seed, start=0, long_every=1):
    """RULER niah_multikey_1 rows (seed != 42) with planted disjoint facts and LONG_ASK variants."""
    if seed == TEST_SEED:
        raise ValueError("seed 42 is the exp 21 test seed")
    from experiments.exp_21_kascade.eval_decode import LONG_ASK
    from experiments.exp_32_trained_sparse.synth_data import TRAIN_TEMPLATES, VAL_TEMPLATES
    from bigger_bird.eval.niah import prepare_task
    try:
        import experiments.prefill.hard_1m_pilot  # noqa: F401  (fast byte decoder for building ~1M-token prompts)
    except Exception:
        pass
    templates = TRAIN_TEMPLATES if split == "train" else VAL_TEMPLATES
    rows = prepare_task(tok, "niah_multikey_1", nbytes, n, seed=seed, start=start)[0]
    out = []
    for i, row in enumerate(rows):
        rng = random.Random(seed * 100003 + row["idx"])
        text, facts = plant(row["text"], rng, templates)
        item = {"idx": row["idx"], "seed": seed, "split": split, "answer": row["answer"], "facts": facts,
                "facts_ids": torch.tensor(tok(text, add_special_tokens=False)["input_ids"], dtype=torch.int32)}
        if i % long_every == 0:
            long_text = text.replace("? The answer is:", "?" + LONG_ASK, 1)
            assert long_text != text
            item["long_ids"] = torch.tensor(tok(long_text, add_special_tokens=False)["input_ids"], dtype=torch.int32)
        item["sha256"] = hashlib.sha256(item["facts_ids"].numpy().tobytes()).hexdigest()
        out.append(item)
        print(f"[{split} seed={seed}] idx={row['idx']} facts_tokens={len(item['facts_ids'])}"
              + (f" long_tokens={len(item['long_ids'])}" if "long_ids" in item else ""), flush=True)
    return out


def set_path(out_dir, split, nbytes, n, seed):
    return Path(out_dir) / f"prompts_{split}_s{seed}_{nbytes}_{n}.pt"


def load_or_build(tok, out_dir, *, split, nbytes, n, seed):
    path = set_path(out_dir, split, nbytes, n, seed)
    if path.exists():
        return torch.load(path), path
    rows = build_rows(tok, split=split, nbytes=nbytes, n=n, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rows, path)
    return rows, path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--bytes", type=int, nargs="+", default=[BYTES_1M])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_32")
    a = ap.parse_args(argv)
    from experiments.exp_21_kascade.common import MODEL, load_tok
    tok = load_tok(MODEL)
    for nb in a.bytes:
        rows, path = load_or_build(tok, a.out_dir, split=a.split, nbytes=nb, n=a.n, seed=a.seed)
        print(f"saved {len(rows)} rows -> {path}", flush=True)


if __name__ == "__main__":
    main()
