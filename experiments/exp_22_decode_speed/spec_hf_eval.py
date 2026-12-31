"""Measured acceptance of tree speculation with the real model (HF, local NF4), exactly as TreeDecoder runs it.

Each step feeds the root (last emitted token) plus a draft tree in one forward with a 4D tree mask and tree positions,
takes the greedy prediction at every node, accepts the longest matching path, emits it plus the next prediction,
recycles every node's top-k into the Token Recycling table A (accepted or not, as in the paper), and keeps only the
root + accepted nodes in the KV cache. Optional prompt-lookup chain merged into the tree (`--pld`).

Reports emitted tokens per verify step on the gen_traces prompts (math / code / long-document).

  BB_QUANT=nf4 python -m experiments.exp_22_decode_speed.spec_hf_eval --size 15 --max-new 512 --out ...
"""
import argparse
import json
import time

import torch
from transformers import DynamicCache

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok
from experiments.exp_22_decode_speed.gen_traces import PROMPTS, doc_prompts
from experiments.exp_22_decode_speed.spec_sim import Index, draft_pld
from experiments.exp_22_decode_speed.tree_decode import default_template


def build_tree(root, A, tmpl, pld_chain):
    """Nodes (token, parent) with node 0 = root; TR template expansion merged with a PLD chain (trie, no dups)."""
    toks, parents = [root], [-1]
    child = {}                                  # (parent node, token) -> node

    def add(par, t):
        key = (par, t)
        if key not in child:
            child[key] = len(toks)
            toks.append(t)
            parents.append(par)
        return child[key]

    where = []
    for p, r in tmpl:
        pn = 0 if p == -1 else where[p]
        if pn is None:
            where.append(None)
            continue
        cand = A.get(toks[pn])
        where.append(add(pn, cand[r]) if cand is not None and r < len(cand) else None)
    node = 0
    for t in pld_chain:
        node = add(node, t)
    return toks, parents


@torch.inference_mode()
def run_prompt(model, tok, text, A, tmpl, max_new, use_pld, eos):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)["input_ids"].to("cuda")
    cache = DynamicCache(config=model.config)
    out = model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True, logits_to_keep=1)
    del out
    L = ids.shape[1] - 1
    root = int(ids[0, -1])
    ix = Index(8)
    for t in ids[0].tolist():
        ix.append(t)
    emitted, steps = [], 0
    while len(emitted) < max_new:
        chain = draft_pld(ix, 8) if use_pld else []
        toks, parents = build_tree(root, A, tmpl, chain)
        T = len(toks)
        depth = [0] * T
        anc = torch.zeros(T, T, dtype=torch.bool)
        for i in range(T):
            if parents[i] >= 0:
                depth[i] = depth[parents[i]] + 1
                anc[i] = anc[parents[i]]
            anc[i, i] = True
        mask = torch.cat([torch.ones(T, L, dtype=torch.bool), anc], 1)[None, None].cuda()
        pos = torch.tensor([[L + d for d in depth]], device="cuda")
        out = model(input_ids=torch.tensor([toks], device="cuda"), position_ids=pos, attention_mask=mask,
                    past_key_values=cache, use_cache=True)
        logits = out.logits[0].float()
        top = logits.topk(8, -1).indices.tolist()
        pred = [t[0] for t in top]
        for i in range(T):                      # recycle every verified node
            A[toks[i]] = top[i]
        node, path = 0, [0]
        while True:
            nxt = next((c for c in range(T) if parents[c] == node and toks[c] == pred[node]), None)
            if nxt is None:
                break
            path.append(nxt)
            node = nxt
        new = [toks[c] for c in path[1:]] + [pred[node]]
        keep = torch.tensor(list(range(L)) + [L + c for c in path], device="cuda")
        for layer in cache.layers:
            layer.keys = layer.keys.index_select(2, keep)
            layer.values = layer.values.index_select(2, keep)
        L += len(path)
        steps += 1
        for t in new:
            ix.append(t)
        emitted += new
        root = new[-1]
        if eos.intersection(new):
            emitted = emitted[:next(i for i, t in enumerate(emitted) if t in eos) + 1]
            break
    return emitted, steps


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=15)
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--pld", action="store_true")
    p.add_argument("--docs", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    tok, model = load_tok(MODEL), load_model()
    tmpl = default_template(a.size)
    eos = {tok.eos_token_id, 128001, 128009}
    A = {}
    res = []
    for kind, text in PROMPTS + doc_prompts(tok, a.docs):
        t0 = time.time()
        gen, steps = run_prompt(model, tok, text, A, tmpl, a.max_new, a.pld, eos)
        res.append({"kind": kind, "tokens": len(gen), "steps": steps, "gen_ids": gen})
        print(f"{kind}: {len(gen)} tokens in {steps} steps = {len(gen) / steps:.2f}/step ({time.time() - t0:.0f} s)",
              flush=True)
        json.dump({"size": a.size, "pld": a.pld, "runs": res}, open(a.out, "w"))
    for kind in sorted({r["kind"] for r in res}) + ["all"]:
        rs = [r for r in res if kind in ("all", r["kind"])]
        print(f"{kind:5s}: {sum(r['tokens'] for r in rs) / sum(r['steps'] for r in rs):.2f} tokens/step")


if __name__ == "__main__":
    main()
