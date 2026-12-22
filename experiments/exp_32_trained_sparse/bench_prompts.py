"""Held-out speed-bench prompts for exp 32: public documents that neither the exp 32 drafter nor its gates saw.

The original bench prompt (synth_data.build_synthetic_prompt, split="val") reused TRAIN_PARAGRAPHS, the 16
paragraphs CompactEagleDrafter was trained on, so its tokens/verify was optimistic. These prompts take documents from
exp 33's held-out pools instead (`experiments.exp_33_long_drafter.data`, eval splits):
  pg19 test books, arxiv-summarization test papers, govreport-summarization test reports
Each prompt is one chat turn: <document> + a summarize or continue-from-snippet request (exp 33's EVAL_TASKS).
No RULER haystack, Paul Graham essay or exp 21 facts text: exp 33's `clean()` drops any document containing them.

  prefix_ids   chat-template prefix + document tokens (prefilled)
  q_ids        "\n\n" + request + assistant header (appended with every head dense, like the facts runs)
"""
import random
from pathlib import Path

import torch

SOURCES = ("pg19", "arxiv", "govreport")


def build(tok, target, n, seed=3207):
    from experiments.exp_33_long_drafter.data import (EVAL_TASKS, KIND, build_doc, chat_template_parts, load_pool,
                                                      make_question)
    pre, suf, _, _ = chat_template_parts(tok)
    pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
    rng = random.Random(seed + target)
    pools, items = {}, []
    for i in range(n):
        src = SOURCES[i % len(SOURCES)]
        if src not in pools:
            pools[src] = load_pool(src, "eval")
            random.Random(seed + len(src)).shuffle(pools[src])
        built = build_doc(tok, pools[src], rng, target - len(pre_ids) - 400, src)
        if built is None:
            raise RuntimeError(f"held-out pool {src} too small for {target} tokens")
        ids, names = built
        q, _ = make_question(tok, rng, KIND[src], ids, "", EVAL_TASKS[i % len(EVAL_TASKS)])
        items.append({"source": src, "task": "summarize" if i % len(EVAL_TASKS) == 0 else "continue",
                      "docs": names[:20], "n_docs": len(names), "question": q,
                      "prefix_ids": pre_ids + ids,
                      "q_ids": tok("\n\n" + q + suf, add_special_tokens=False)["input_ids"]})
    return items


def load_or_build(tok, target, n, out_dir, seed=3207):
    p = Path(out_dir) / f"bench_heldout_{target}_{n}_s{seed}.pt"
    if p.exists():
        return torch.load(p)
    items = build(tok, target, n, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, p)
    return items
