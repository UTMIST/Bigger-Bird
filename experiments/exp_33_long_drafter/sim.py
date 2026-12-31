"""Exp 33: offline lossless-acceptance simulation on recorded target trajectories.

Greedy verification is lossless, so the emitted text is the target's greedy trajectory whatever the drafter does, and
tokens per verify only depends on how far each round's draft tree matches that trajectory. Given the recorded rows
(fed, pred, taps) of a conversation, every arm is scored by:
  A[p] = accepted draft length for a round rooted at row p (root token fed[p], truth at depth d = pred[p + d - 1]);
  rounds: p = i0; while p <= i_last: p += min(A[p], i_last - p) + 1      (tokens/verify = generated / rounds)
The drafter's own inputs are exactly what an online decoder would hold: target taps of verified rows (identical
between plain and verify rows, since exp 31's kernels are row-invariant) and its own teacher-forced KV.

`Lookup` mirrors exp 31's GPU prompt-lookup / Token Recycling tables (fast_spec.py: trigram -> bigram -> unigram
next-token hash tables, built from the prompt, updated from verified tokens) as a standalone draft chain. Updates use
the accepted path only (exp 31 also recycles rejected nodes' predictions, which the offline trace does not have), so
the lookup arms here are a slight under-estimate. Tables start from the prompt for every arm (no cross-arm leakage).
"""
import numpy as np
import torch

HASH_SZ = 1 << 18
MASK = HASH_SZ - 1


def h2(a, b):
    return ((a * 1000003) ^ (b * 1009)) & MASK


def h3(a, b, c):
    return ((a * 1000003) ^ (b * 9176) ^ (c * 1009)) & MASK


class Lookup:
    def __init__(self, vocab=1 << 17):
        self.tr = np.full(vocab, -1, dtype=np.int64)
        self.bi = np.full(HASH_SZ, -1, dtype=np.int64)
        self.tri = np.full(HASH_SZ, -1, dtype=np.int64)

    def index(self, ids):
        """FastSpecDecoder.index_prompt (last write wins for duplicate keys)."""
        x = np.asarray(ids, dtype=np.int64)
        if x.size >= 2:
            self.tr[x[:-1]] = x[1:]
        if x.size >= 3:
            self.bi[h2(x[:-2], x[1:-1])] = x[2:]
        if x.size >= 4:
            self.tri[h3(x[:-3], x[1:-2], x[2:-1])] = x[3:]

    def add(self, a, b, c, nxt):
        self.tr[c] = nxt
        self.bi[h2(b, c)] = nxt
        self.tri[h3(a, b, c)] = nxt

    def chain(self, a, b, c, n):
        out = []
        for _ in range(n):
            x = self.tri[h3(a, b, c)]
            if x < 0:
                x = self.bi[h2(b, c)]
            if x < 0:
                x = self.tr[c]
            if x < 0:
                x = 0
            out.append(int(x))
            a, b, c = b, c, int(x)
        return out


def truth_matrix(pred, roots, i_last, depth):
    """[R, depth]: pred[p + d - 1] for d = 1..depth, -1 past i_last."""
    p = roots[:, None] + torch.arange(depth)[None]
    ok = p <= i_last
    return torch.where(ok, pred[p.clamp(max=len(pred) - 1)].long(), torch.full_like(p, -1))


def matched(chain, truth):
    n = 0
    for x, y in zip(chain, truth):
        if y < 0 or x != y:
            break
        n += 1
    return n


def lookup_accept(prompt_ids, fed, pred, seg, n):
    """A[p] of a standalone lookup chain of n tokens for roots p in seg = (i0, i_last)."""
    i0, i_last = seg
    lk = Lookup()
    lk.index(prompt_ids)
    fed = fed.tolist()
    pred = pred.tolist()
    out = []
    for p in range(i0, i_last + 1):
        j = p - 1
        if j >= i0:                         # the previous row is verified: recycle its transition
            lk.add(fed[j - 2] if j >= 2 else 0, fed[j - 1] if j >= 1 else 0, fed[j], pred[j])
        ch = lk.chain(fed[p - 2] if p >= 2 else 0, fed[p - 1], fed[p], n)
        out.append(matched(ch, [pred[p + d] if p + d <= i_last else -1 for d in range(n)]))
    return out


def rounds_tpv(A, i0, i_last):
    """A: accepted length per root row i0..i_last (list / tensor). Returns (generated tokens, rounds)."""
    A = [int(x) for x in A]
    p, r = i0, 0
    while p <= i_last:
        p += min(A[p - i0], i_last - p) + 1
        r += 1
    return i_last - i0 + 1, r


@torch.no_grad()
def drafter_accept(m, traj, seg, *, window, top_k, depth, total, chunk=48, stable=None, stop=None):
    """A[p] of drafter `m` (LongDrafter) for roots in seg. `stable` = cached (h0, K0, V0) for this window.
    stop=(tau, d_min): adaptive depth (LongDrafter.tree_accept); A is then a list of (accepted, stop depth)."""
    fed, pred, taps = traj["fed"], traj["pred"], traj["taps"][:, :3]          # EAGLE-3 taps first (extra after)
    dev = m.fc.weight.device
    if stable is None:
        ids_next = torch.cat([fed[1:], pred[-1:]]).long().to(dev)
        stable = m.stable(taps.to(dev), ids_next, window)
    i0, i_last = seg
    roots = torch.arange(max(i0, 1), i_last + 1)
    truth = truth_matrix(pred, roots, i_last, depth)
    A = m.tree_accept(*stable, roots.to(dev), truth.to(dev), window=window, top_k=top_k, depth=depth, total=total,
                      chunk=chunk, stop=stop)
    if stop is not None:
        A, Dp = A[0].cpu(), A[1].cpu()
        if i0 < 1:
            A, Dp = torch.cat([torch.zeros(1, dtype=torch.long), A]), torch.cat([torch.ones(1, dtype=torch.long), Dp])
        return list(zip(A.tolist(), Dp.tolist())), stable
    A = A.cpu()
    if i0 < 1:
        A = torch.cat([torch.zeros(1, dtype=torch.long), A])
    return A.tolist(), stable
