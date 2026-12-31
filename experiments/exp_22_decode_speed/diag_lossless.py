"""Is a tree-decode vs greedy mismatch a real bug or a numeric near-tie?

Decodes each short prompt token by token (plain greedy, the reference) and with each speculative arm
(tr_pld, eagle, hybrid via `eagle3.hybrid_tree_generate`). At the first divergence it prints the reference's
top-1 minus top-2 logit margin there. A tiny margin (well under ~0.1 in BF16) means a near-tie: verifying a tree
batches different shapes, so the last bits of the logits differ. A large margin means a real verification bug.

    python -m experiments.exp_22_decode_speed.diag_lossless --eagle-model <dir or repo> --out diag.json
"""
import argparse
import json

import torch
from transformers import DynamicCache

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok
from experiments.exp_22_decode_speed.eagle3 import Eagle3Drafter, hybrid_tree_generate
from experiments.exp_22_decode_speed.gen_traces import PROMPTS
from experiments.exp_22_decode_speed.spec_eagle3_eval import DEFAULT_EAGLE_REPO, _encode_prompt


@torch.no_grad()
def plain_greedy(model, ids, max_new, eos):
    cache = DynamicCache()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    toks, margins = [], []
    for _ in range(max_new):
        top = out.logits[0, -1].float().topk(2)
        t = int(top.indices[0])
        toks.append(t)
        margins.append(float(top.values[0] - top.values[1]))
        if t in eos:
            break
        out = model(input_ids=torch.tensor([[t]], device=ids.device), past_key_values=cache, use_cache=True)
    return toks, margins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eagle-model", default=DEFAULT_EAGLE_REPO)
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tok, model = load_tok(MODEL), load_model(MODEL)
    dev = next(model.parameters()).device
    eagle = Eagle3Drafter.from_pretrained(a.eagle_model, embed_tokens=model.model.embed_tokens,
                                          device=dev, dtype=model.lm_head.weight.dtype)
    eos = {tok.eos_token_id, 128001, 128009}
    arms = {"tr_pld": dict(eagle=None, tr_size=15, pld_len=8, max_nodes=24),
            "eagle": dict(eagle=eagle, tr_size=0, pld_len=0, max_nodes=17),
            "hybrid": dict(eagle=eagle, tr_size=15, pld_len=8, max_nodes=40)}
    rows = []
    for pi, (kind, text) in enumerate(PROMPTS[:a.n_prompts]):
        ids = _encode_prompt(tok, text).to(dev)
        ref, margins = plain_greedy(model, ids, a.max_new, eos)
        for arm, kw in arms.items():
            r = hybrid_tree_generate(model, ids, a.max_new, eos=eos, tr_table={}, **kw)
            toks = r["tokens"]
            d = next((j for j, (x, y) in enumerate(zip(ref, toks)) if x != y), None)
            row = {"prompt": pi, "kind": kind, "arm": arm, "tokens_per_step": r["tokens_per_step"],
                   "match": d is None and len(toks) == len(ref), "diverge_at": d,
                   "margin_at_divergence": margins[d] if d is not None else None,
                   "min_margin_before": min(margins[:d]) if d else None}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
