"""FR-Spec (Zhao et al. 2025, arXiv 2502.14856) on our drafters: restrict drafts to the top-K most frequent tokens.

FR-Spec shrinks a drafter's lm_head to a frequency-ranked subset of the vocabulary (the paper: top 25% of
Llama-3's 128K tokens, counted on SlimPajama), cutting the draft LM-head cost ~4x; verification stays exact, so the
only cost is lost acceptance when the target's greedy token is outside the subset. Measured here offline, CPU only:

  coverage  share of the target's greedy tokens (exp 22 traces: math / code / doc) inside the top-K set
  tr / pld  Token Recycling and prompt-lookup trees (spec_tree_sim) with every draft node outside the set pruned
            (with its subtree). Neither drafter has an LM head, so this only measures the acceptance FR-Spec would
            cost them; it is the lower bound for any drafter restricted to the set.
  eagle     EAGLE-3 depth-1 drafts (capture.py `hidden --eagle`, teacher-forced): top-1 and top-8 hit rate with the
            drafter's own 32K vocabulary (d2t) vs restricted to its intersection with the top-K set.

Frequencies: tokens of local corpora (GSM8K train questions + answers, the NoLiMa haystack books) and the model's
own greedy generations on GSM8K train questions (capture.py `gen`). None of these overlap the trace generations
(the doc traces use NIAH essay haystacks, not NoLiMa books).

  python -m experiments.exp_27_lm_head.frspec --traces ~/scratch/logs/exp22/traces.json \
      --hidden ~/scratch/bb-a5/out/hidden.pt --gen ~/scratch/bb-a5/out/gen_gsm8k.json --out frspec.json
"""
import argparse
import glob
import json
import os
from collections import Counter

import torch

from experiments.exp_22_decode_speed.spec_sim import Index, draft_pld
from experiments.exp_22_decode_speed.spec_tree_sim import count, rank_probs, template, tr_tree

V = 128256


def corpus_counts(tok, gen_path=None, nolima=os.path.expanduser("~/scratch/nolima_data/haystack")):
    import pandas as pd
    cnt = {"corpus": Counter(), "gen": Counter()}
    f = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet"))
    texts = []
    if f:
        df = pd.read_parquet(f[0])
        texts += (df["question"] + "\n" + df["answer"]).tolist()
    for p in glob.glob(os.path.join(nolima, "**", "*.txt"), recursive=True):
        texts.append(open(p, errors="ignore").read())
    for t in texts:
        cnt["corpus"].update(tok(t, add_special_tokens=False)["input_ids"])
    if gen_path and os.path.exists(os.path.expanduser(gen_path)):
        for ids in json.load(open(os.path.expanduser(gen_path))):
            cnt["gen"].update(ids)
    cnt["both"] = cnt["corpus"] + cnt["gen"]
    return cnt


def top_set(counter, k):
    """Top-k token ids by frequency (ties and unseen tokens by id), as a set."""
    ranked = [t for t, _ in counter.most_common(k)]
    if len(ranked) < k:
        seen = set(ranked)
        ranked += [t for t in range(V) if t not in seen][:k - len(ranked)]
    return set(ranked)


def prune(trie, allowed):
    return {t: prune(s, allowed) for t, s in trie.items() if t in allowed}


def simulate(traces, drafter, size, allowed=None, gamma=8, k=8):
    """spec_tree_sim.simulate with draft nodes outside `allowed` pruned (None: no restriction)."""
    tmpl = template(rank_probs(traces, k), size)
    A = {}
    steps = emitted = nodes = 0
    for tr in traces:
        prompt, gen, tops = tr["prompt_ids"], tr["gen_ids"], tr["topk"]
        ix = Index(8)
        for t in prompt:
            ix.append(t)
        A[prompt[-1]] = tops[0]
        ix.append(gen[0])
        i = 1
        while i < len(gen):
            trie = tr_tree(A, gen[i - 1], tmpl) if drafter in ("tr", "both") else {}
            if drafter in ("pld", "both"):
                node = trie
                for t in draft_pld(ix, gamma):
                    node = node.setdefault(t, {})
            if allowed is not None:
                trie = prune(trie, allowed)
            nodes += count(trie)
            a, node = 0, trie
            while i + a < len(gen) and gen[i + a] in node:
                node = node[gen[i + a]]
                a += 1
            emit = min(a + 1, len(gen) - i)
            for j in range(i, i + emit):
                A[gen[j - 1]] = tops[j]
                ix.append(gen[j])
            i += emit
            steps += 1
            emitted += emit
    return {"tokens_per_step": emitted / steps, "avg_tree_nodes": nodes / steps}


def eagle_rates(d, allowed_mask, lengths):
    """Depth-1 EAGLE-3 hit rates; row 0 of each trace (the prefill token) is not drafted and is skipped."""
    ranked, tok = d["eagle_ranked"].long(), d["tok"].long()
    skip = torch.zeros(len(tok), dtype=torch.bool)
    o = 0
    for n in lengths:
        skip[o] = True
        o += n
    ranked, tok = ranked[~skip], tok[~skip]
    out = {"positions": len(tok)}
    for name, m in allowed_mask.items():
        ok = m[ranked]                                     # [T, 256] in the allowed set
        # restricted ranking: the allowed entries of the full ranking, in order (renormalizing keeps the order)
        pos = torch.where(ok, ok.long().cumsum(-1) - 1, 10 ** 6)
        top1 = ((pos == 0) & (ranked == tok[:, None])).any(-1)
        top8 = ((pos < 8) & (ranked == tok[:, None])).any(-1)
        out[name] = {"top1": top1.float().mean().item(), "top8": top8.float().mean().item(),
                     "target_in_set": m[tok].float().mean().item()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--hidden", default="")
    ap.add_argument("--gen", default="")
    ap.add_argument("--sizes", default="15,31")
    ap.add_argument("--ks", default="8192,16384,32064,65536")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from experiments.exp_21_kascade.common import MODEL, load_tok
    tok = load_tok(MODEL)
    traces = json.load(open(os.path.expanduser(a.traces)))
    cnts = corpus_counts(tok, a.gen)
    res = {"corpus_tokens": {k: sum(c.values()) for k, c in cnts.items()},
           "distinct": {k: len(c) for k, c in cnts.items()}}
    print(res, flush=True)
    ks = [int(x) for x in a.ks.split(",")]
    sets = {f"{src}_top{k}": top_set(cnts[src], k) for src in ("corpus", "gen", "both") for k in ks
            if sum(cnts[src].values())}
    kinds = sorted({t["kind"] for t in traces})

    cov = {}
    for name, s in sets.items():
        cov[name] = {kd: sum(t in s for tr in traces if tr["kind"] == kd for t in tr["gen_ids"])
                     / sum(len(tr["gen_ids"]) for tr in traces if tr["kind"] == kd) for kd in kinds}
        cov[name]["all"] = sum(t in s for tr in traces for t in tr["gen_ids"]) / sum(len(tr["gen_ids"]) for tr in traces)
    res["coverage"] = cov
    print("coverage", json.dumps(cov, indent=0), flush=True)

    sim = {}
    for kd in kinds + ["all"]:
        sub = [t for t in traces if kd in ("all", t["kind"])]
        for drafter in ("pld", "tr", "both"):
            for size in map(int, a.sizes.split(",")):
                if drafter == "pld" and size != int(a.sizes.split(",")[0]):
                    continue
                key = f"{kd}/{drafter}/{size}"
                sim[key] = {"full": simulate(sub, drafter, size, gamma=size if drafter == "pld" else 8)}
                for name in [n for n in sets if n.startswith("both_")]:
                    sim[key][name] = simulate(sub, drafter, size, sets[name], gamma=size if drafter == "pld" else 8)
                print(key, {n: round(r["tokens_per_step"], 3) for n, r in sim[key].items()}, flush=True)
    res["tree_sim"] = sim

    if a.hidden:
        d = torch.load(os.path.expanduser(a.hidden))
        if "eagle_ranked" in d:
            masks = {"eagle_vocab_32k": torch.zeros(V, dtype=torch.bool)}
            masks["eagle_vocab_32k"][d["eagle_vocab"]] = True
            for name in [n for n in sets if n.startswith("both_")]:
                m = torch.zeros(V, dtype=torch.bool)
                m[list(sets[name])] = True
                masks[name] = m
                masks[f"eagle_and_{name}"] = m & masks["eagle_vocab_32k"]
            res["eagle_depth1"] = eagle_rates(d, masks, d["lengths"])
            print("eagle", json.dumps(res["eagle_depth1"], indent=0), flush=True)
    json.dump(res, open(os.path.expanduser(a.out), "w"), indent=1)


if __name__ == "__main__":
    main()
