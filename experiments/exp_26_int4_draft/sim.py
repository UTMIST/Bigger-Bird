"""Exact greedy speculative acceptance from per-position drafter ranks (accept.py), chain or static tree.

r[j] = drafter's rank of the target's token at position j given the target's prefix. A decode step starting at i
accepts drafts while they equal the target's tokens, then emits the target's next token:
  chain(gamma):   accepted = longest run r[i], r[i+1], ... of zeros, capped at gamma
  tree(template): accepted = longest prefix (r[i], ..., r[i+d-1]) that is a root path of the template, where the
                  template is exp 22's static form [(parent index or -1, rank)]: a node of rank k under its parent
                  is the parent's k-th most likely drafter token (the drafter expands each frontier node's top-k).
Tokens per step = n / steps. Draft cost needs the template's per-depth widths (drafter forward rows per depth).
"""
import heapq


def paths(template):
    """Set of rank tuples of every template node's root path."""
    out, seq = set(), []
    for parent, r in template:
        path = (r,) if parent == -1 else seq[parent] + (r,)
        seq.append(path)
        out.add(path)
    return out


def widths(template):
    """Nodes per depth [w_1, w_2, ...] (draft step d processes the w_d nodes of depth d to expand depth d + 1)."""
    depth, w = [], []
    for parent, _ in template:
        d = 1 if parent == -1 else depth[parent] + 1
        depth.append(d)
        if len(w) < d:
            w.append(0)
        w[d - 1] += 1
    return w


def chain_template(gamma):
    return [(-1 if i == 0 else i - 1, 0) for i in range(gamma)]


def best_first_template(p, size, max_depth=12):
    """exp 22's template(): best-first by product of rank probabilities p[r] (assumes independence across depth)."""
    nodes, heap = [], [(-p[r], -1, r, 1) for r in range(len(p)) if p[r] > 0]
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


def simulate(ranks, template):
    """ranks: list of per-sequence rank lists. Returns (tokens per step, steps, tokens, mean accepted per step)."""
    ps = paths(template)
    depth_max = max((len(x) for x in ps), default=0)
    steps = tokens = acc = 0
    for r in ranks:
        n, i = len(r), 0
        while i < n:
            a = 0
            while a < depth_max and i + a < n and tuple(r[i:i + a + 1]) in ps:
                a += 1
            emitted = min(a + 1, n - i)
            i += emitted
            tokens += emitted
            acc += a
            steps += 1
    return tokens / max(steps, 1), steps, tokens, acc / max(steps, 1)


def rank_probs(ranks, k=8):
    """Marginal P(rank == r) for r < k (for best_first_template)."""
    flat = [x for r in ranks for x in r]
    return [sum(x == j for x in flat) / len(flat) for j in range(k)]
