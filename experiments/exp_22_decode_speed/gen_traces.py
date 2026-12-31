"""Greedy R1-Distill-Llama-8B traces with the top-k next tokens at every step (local RTX 3080, NF4 weights).

Model-free speculative drafters are judged offline on these traces (spec_sim.py): the greedy continuation is known,
so the accepted length of any draft is exact. Token Recycling also needs each step's top-k candidates, which the
exp 21 logs do not have. NF4 changes some greedy tokens versus BF16, but acceptance is a property of the text style
(reasoning, code, document QA), which NF4 keeps.

  BB_QUANT=nf4 python -m experiments.exp_22_decode_speed.gen_traces --max-new 768 --out ~/scratch/logs/exp22/traces.json
"""
import argparse
import json
import time

import torch
from transformers import DynamicCache

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok

PROMPTS = [
    ("math", "A bakery sells muffins for $3 each and cookies for $1.50 each. On Monday it sold 47 muffins and twice as "
             "many cookies as muffins. On Tuesday it sold 20% fewer muffins than on Monday and 15 more cookies than on "
             "Monday. What was the bakery's total revenue over the two days?"),
    ("math", "Find all real x such that sqrt(x + 7) + sqrt(x - 1) = 4. Show your reasoning."),
    ("math", "A train leaves city A at 9:00 traveling at 80 km/h toward city B, 360 km away. Another train leaves city "
             "B at 10:30 traveling toward A at 100 km/h. At what time do they meet, and how far from A?"),
    ("math", "How many positive integers less than 1000 are divisible by 3 or 5 but not by 15?"),
    ("code", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals given as a "
             "list of [start, end] pairs and returns them sorted. Include a few test cases."),
    ("code", "Implement an LRU cache class in Python with get(key) and put(key, value) in O(1) time, without using "
             "functools or OrderedDict. Explain the design briefly."),
    ("code", "Here is a buggy function:\n\ndef second_largest(nums):\n    nums.sort()\n    return nums[-2]\n\n"
             "Explain every case where it gives a wrong answer or crashes, then write a corrected version that runs "
             "in O(n) and does not modify the input."),
]


def doc_prompts(tok, n_docs=3, nbytes=24000):
    """Long-document QA / summary prompts built from the NIAH haystack (~6K tokens each)."""
    from bigger_bird.eval.niah import prepare_task
    rows, _ = prepare_task(tok, "niah_single_1", nbytes, n_docs)
    out = []
    for r in rows:
        body = r["text"].split("<｜User｜>")[-1].split("<｜Assistant｜>")[0] if "<｜User｜>" in r["text"] else r["text"]
        q = ("\n\nFirst summarize the essay excerpts above in about 200 words, quoting key phrases, then answer: what is "
             "the special magic number mentioned in the text?")
        out.append(("doc", body + q))
    return out


@torch.inference_mode()
def trace(model, tok, text, max_new, topk):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)["input_ids"].to("cuda")
    cache = DynamicCache(config=model.config)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    gen, tops = [], []
    eos = {tok.eos_token_id, 128001, 128009}
    for _ in range(max_new):
        logits = out.logits[0, -1].float()
        v, i = logits.topk(topk)
        t = int(i[0])
        gen.append(t)
        tops.append(i.tolist())
        if t in eos:
            break
        out = model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=cache, use_cache=True)
    return ids[0].tolist(), gen, tops


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--max-new", type=int, default=768)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--docs", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    tok, model = load_tok(MODEL), load_model()
    prompts = PROMPTS + doc_prompts(tok, a.docs)
    res = []
    for kind, text in prompts:
        t0 = time.time()
        ids, gen, tops = trace(model, tok, text, a.max_new, a.topk)
        res.append({"kind": kind, "prompt_ids": ids, "gen_ids": gen, "topk": tops})
        print(f"{kind}: prompt {len(ids)} tokens, generated {len(gen)} in {time.time() - t0:.0f} s", flush=True)
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
