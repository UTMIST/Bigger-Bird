"""Offline tree speculation on greedy traces (gen_traces.py output): Token Recycling, prompt lookup, and both.

A step verifies a draft tree rooted at the last emitted token: every node is a token, a node is accepted when its
token equals the model's greedy prediction at its parent; the step emits the accepted path plus the prediction after
the deepest accepted node (so >= 1 token per step). With the greedy trace known, emitted tokens per step are exact
for any drafter that uses only the prompt, the emitted tokens and the model's top-k at emitted positions.

Drafters
  tr     Token Recycling (Luo et al. 2024): A[v] = top-k tokens the model predicted after the latest occurrence of v.
         The tree expands A along a static template. Here A is updated only from emitted positions (real TR also
         recycles the rejected nodes' predictions), so these numbers are a lower bound. `carry` keeps A across
         prompts, as TR does.
  pld    prompt lookup chain (spec_sim.draft_pld) from the root.
  both   union (trie) of the two.

Template: best-first by estimated path probability, p(rank r) measured on the traces themselves (how often the
greedy token sits at rank r of the recycled list), the usual static-tree construction (Sequoia / EAGLE-2 style).

  python -m experiments.exp_22_decode_speed.spec_tree_sim ~/scratch/logs/exp22/traces.json
"""
import argparse
import heapq
import json
from collections import defaultdict

from experiments.exp_22_decode_speed.spec_sim import Index, draft_pld


def rank_probs(traces, k):
    """P(greedy token is at rank r of A[prev token]) with A built from emitted positions, carried across prompts."""
    A, hits, tot = {}, [0] * k, 0
    for tr in traces:
        seq = tr["prompt_ids"][-1:] + tr["gen_ids"]
        for j, top in enumerate(tr["topk"]):
            prev, nxt = seq[j], seq[j + 1]
            cand = A.get(prev)
            if cand is not None:
                tot += 1
                if nxt in cand[:k]:
                    hits[cand.index(nxt)] += 1
            A[prev] = top
    return [h / max(1, tot) for h in hits]


def template(p, size, max_depth=12):
    """Static tree of `size` nodes (excluding the root) as a list of (parent index or -1, rank), best-first."""
    nodes = []
    heap = [(-p[r], -1, r, 1) for r in range(len(p)) if p[r] > 0]
    heapq.heapify(heap)
    while heap and len(nodes) < size:
        negp, parent, r, depth = heapq.heappop(heap)
        nodes.append((parent, r))
        me = len(nodes) - 1
        if depth < max_depth:
            for r2 in range(len(p)):
                if p[r2] > 0:
                    heapq.heappush(heap, (negp * p[r2], me, r2, depth + 1))
    return nodes


def tr_tree(A, root, tmpl):
    """Trie {token: subtrie} expanding A along the template."""
    trie = {}
    where = []
    for parent, r in tmpl:
        if parent == -1:
            node_tok, holder = root, trie
        else:
            node_tok, holder = where[parent]
            if holder is None:
                where.append((None, None))
                continue
        cand = A.get(node_tok)
        if not cand or r >= len(cand):
            where.append((None, None))
            continue
        t = cand[r]
        sub = holder.setdefault(t, {})
        where.append((t, sub))
    return trie


def add_chain(trie, chain):
    for t in chain:
        trie = trie.setdefault(t, {})


def count(trie):
    return sum(1 + count(s) for s in trie.values())


def simulate(traces, drafter, size, gamma=8, carry=True, k=8):
    p = rank_probs(traces, k)
    tmpl = template(p, size)
    A = {}
    steps = emitted = nodes = 0
    for tr in traces:
        if not carry:
            A = {}
        prompt, gen, tops = tr["prompt_ids"], tr["gen_ids"], tr["topk"]
        ix = Index(8)
        for t in prompt:
            ix.append(t)
        A[prompt[-1]] = tops[0]
        ix.append(gen[0])
        i = 1                                       # gen[0] came from prefill
        while i < len(gen):
            trie = {}
            if drafter in ("tr", "both"):
                trie = tr_tree(A, gen[i - 1], tmpl)
            if drafter in ("pld", "both"):
                add_chain(trie, draft_pld(ix, gamma))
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
    return {"tokens_per_step": emitted / steps, "avg_tree_nodes": nodes / steps, "steps": steps, "tokens": emitted,
            "rank_probs": p}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--sizes", default="7,15,31,63")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    traces = json.load(open(a.traces))
    kinds = sorted({t["kind"] for t in traces})
    res = []
    print("rank probs:", [round(x, 3) for x in rank_probs(traces, 8)])
    for kind in kinds + ["all"]:
        sub = [t for t in traces if kind in ("all", t["kind"])]
        for drafter in ("pld", "tr", "both"):
            for size in map(int, a.sizes.split(",")):
                if drafter == "pld" and size != int(a.sizes.split(",")[0]):
                    continue
                r = simulate(sub, drafter, size, gamma=size if drafter == "pld" else 8)
                r.update(kind=kind, drafter=drafter, size=size)
                res.append(r)
                print(f"{kind:5s} {drafter:5s} tree {size:3d}: {r['tokens_per_step']:.2f} tokens/step "
                      f"(avg {r['avg_tree_nodes']:.1f} draft nodes, {r['tokens']} tokens)", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
