"""Exp 31: the fused external-round bookkeeping kernels (ext_round.py) equal the torch reference, output for output and
side effect for side effect, on random trees (with and without the lookup branch). Any CUDA GPU (no wgmma)."""
import random
from types import SimpleNamespace

import pytest
import torch

from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
VOCAB = 1000


class _Dec:
    """The decoder state ext_prep / ext_accept read and write (FastSpecDecoder's own helpers)."""
    HASH_SZ = FastSpecDecoder.HASH_SZ
    _h2 = staticmethod(FastSpecDecoder._h2)
    _h3 = staticmethod(FastSpecDecoder._h3)
    accept_tree = staticmethod(FastSpecDecoder.accept_tree)
    _learn = FastSpecDecoder._learn
    _last_only = staticmethod(FastSpecDecoder._last_only)

    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        dev = torch.device("cuda")
        self.dev, self.vocab = dev, VOCAB
        self.ar = torch.arange(64, device=dev)
        self.ar3 = torch.tensor([1, 2, 3], dtype=torch.long, device=dev)   # == FastSpecDecoder.__init__ (not arange)
        self.recent = torch.randint(0, VOCAB, (3,), generator=g).to(dev)
        self.token = self.recent[2:3].view(1, 1).clone()
        self.out = torch.randint(0, VOCAB, (300,), generator=g).to(dev)
        self.length = torch.tensor([1000 + seed], device=dev)
        self.position = torch.tensor([2000 + seed], device=dev)
        self.step_i = torch.tensor([17 + seed], device=dev)
        self.rounds = torch.tensor([seed % 5], device=dev)
        self.acc_log = torch.zeros(64, dtype=torch.long, device=dev)
        # sparse tables (-1 = empty) so the lookup chain exercises every fallback level
        mk = lambda n, p: torch.where(torch.rand(n, generator=g) < p, torch.randint(0, VOCAB, (n,), generator=g),
                                      torch.full((n,), -1)).to(dev)
        self.tr_next = mk(VOCAB + 1, 0.5)
        self.bi_next = mk(self.HASH_SZ + 1, 0.3)
        self.tri_next = mk(self.HASH_SZ + 1, 0.3)
        # plant the true chain for the root's context so the lookup branch is non-trivial
        a, b, c = (int(x) for x in self.recent)
        self.tri_next[self._h3(a, b, c)] = int(torch.randint(0, VOCAB, (1,), generator=g))

    def clone_state(self):
        return {k: v.clone() for k, v in vars(self).items() if torch.is_tensor(v)}


def _case(seed, td, nl):
    rng = random.Random(seed)
    par = [rng.randrange(i) for i in range(1, td + 1)]                  # node i (1-based) -> parent < i
    toks = rng.sample(range(VOCAB), td)                                  # distinct: no duplicate table keys
    return torch.tensor(toks, device="cuda"), torch.tensor(par, device="cuda")


def _pred_for(toks, parents, seed):
    """Target predictions that make a random root chain correct up to a random depth (plus random noise)."""
    rng = random.Random(seed + 99)
    t = toks.shape[0]
    pred = torch.tensor([rng.randrange(VOCAB) for _ in range(t)], device="cuda")
    node = rng.randrange(t)
    chain = []
    while node > 0:
        chain.append(node)
        node = int(parents[node])
    for nd in chain:                                                     # pred[parent] = token of the child
        pred[int(parents[nd])] = toks[nd]
    return pred


@cuda
@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("td,nl", [(15, 0), (12, 3), (8, 2), (1, 0), (11, 4)])
def test_fused_ext_bookkeeping_matches_torch(seed, td, nl):
    from experiments.exp_31_fast_spec.ext_round import ExtBuffers, accept_torch, ext_accept, ext_prep, prep_torch
    from experiments.exp_31_fast_spec.wg_read import PATHS_LEN
    with torch.inference_mode():
        dtok, dpar = _case(seed, td, nl)
        ref, fus = _Dec(seed), _Dec(seed)
        recent0, s0 = fus.recent.tolist(), int(fus.step_i)
        toks, parents, pi, depth, anc = prep_torch(ref, dtok, dpar, nl)
        buf = ExtBuffers(1 + td + nl, PATHS_LEN, fus.dev)
        ext_prep(fus, buf, dtok, dpar, nl)
        assert torch.equal(buf.toks, toks) and torch.equal(buf.par, parents)
        assert torch.equal(buf.depth, depth) and torch.equal(buf.paths, pi)
        pred = _pred_for(toks, parents, seed)
        path, emit, nacc, src, dst = accept_torch(ref, toks, parents, pred, depth, anc)
        ext_accept(fus, buf, pred)
        assert torch.equal(buf.path, path) and torch.equal(buf.emit, emit) and torch.equal(buf.nacc, nacc)
        if td + nl > 0:
            assert torch.equal(buf.src, src) and torch.equal(buf.dst, dst)
        # independent oracle (not the torch reference): the committed tokens and the new (prev2, prev1, pending)
        n = int(buf.nacc)
        em = buf.emit[:n].tolist()
        assert fus.out[s0:s0 + n].tolist() == em and int(fus.step_i) == s0 + n
        assert fus.recent.tolist() == (recent0 + em)[-3:] and int(fus.token) == em[-1]
        assert ref.recent.tolist() == (recent0 + em)[-3:] and int(ref.token) == em[-1]
        a, b = ref.clone_state(), fus.clone_state()
        for k in a:
            if k in ("tr_next", "bi_next", "tri_next"):                 # torch also writes unused rows to the
                a[k], b[k] = a[k][:-1], b[k][:-1]                       # never-read dump slot; the kernel masks
            assert torch.equal(a[k], b[k]), k


@cuda
def test_lookup_branch_follows_the_tables():
    """The lookup nodes are the trigram -> bigram -> Token Recycling chain under the root (exp 33 sim.Lookup)."""
    from experiments.exp_31_fast_spec.ext_round import ExtBuffers, ext_prep
    from experiments.exp_31_fast_spec.wg_read import PATHS_LEN
    with torch.inference_mode():
        d = _Dec(0)
        a, b, c = (int(x) for x in d.recent)
        d.tri_next.fill_(-1)
        d.bi_next.fill_(-1)
        d.tr_next.fill_(-1)
        d.tri_next[d._h3(a, b, c)] = 11                                  # trigram hit
        d.bi_next[d._h2(c, 11)] = 22                                     # bigram fallback
        d.tr_next[22] = 33                                               # unigram fallback; then empty -> 0
        dtok, dpar = _case(0, 4, 4)
        buf = ExtBuffers(9, PATHS_LEN, d.dev)
        ext_prep(d, buf, dtok, dpar, 4)
        assert buf.toks[5:].tolist() == [11, 22, 33, 0]
        assert buf.par[5:].tolist() == [0, 5, 6, 7]


@cuda
@pytest.mark.parametrize("k,dd,total,nl", [(4, 8, 12, 3), (8, 6, 15, 0)])
def test_fused_drafter_trees_feed_ext_round(k, dd, total, nl):
    """drafter_glue's default runtime (exp 33 FusedDraftRuntime) through the fused bookkeeping: its trees give valid
    parents (< own index) and the PATHS of wg_read.paths_from_parents, fused == torch, and a save / restore of the
    runtime's state (FastSpecDecoder._rt_state, what capture() does) replays the same tree."""
    from experiments.exp_31_fast_spec.ext_round import ExtBuffers, ext_prep, prep_torch
    from experiments.exp_31_fast_spec.wg_read import PATHS_LEN, paths_from_parents
    from tests.test_exp33_fused import _feed, _pair
    _, _, fu = _pair(True, W=128)
    g = torch.Generator(device="cuda").manual_seed(9)
    taps = torch.randn(64, 3, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    ids = torch.randint(0, 512, (65,), device="cuda", generator=g)
    with torch.inference_mode():
        _feed((fu,), taps, ids, [16, 16, 16, 16])
        rt_state = lambda: FastSpecDecoder._rt_state(SimpleNamespace(_rt=fu))   # what capture() saves / restores
        st = [x.clone() for x in rt_state()]
        tok, par, _ = fu.tree(k, dd, total)
        tok, par = tok.clone(), par.clone()
        assert all(0 <= int(p) <= i for i, p in enumerate(par.tolist()))     # node i + 1's parent < i + 1
        d = _Dec(0)
        toks, parents, pi, depth, anc = prep_torch(d, tok, par, nl)
        buf = ExtBuffers(1 + total + nl, PATHS_LEN, d.dev)
        ext_prep(_Dec(0), buf, tok.view(-1).long(), par.view(-1).long(), nl)
        assert torch.equal(buf.toks, toks) and torch.equal(buf.par, parents) and torch.equal(buf.paths, pi)
        assert torch.equal(pi.cpu()[:PATHS_LEN], paths_from_parents(parents.tolist())[:PATHS_LEN])
        fu.advance(taps[:5], ids[1:6], torch.tensor([5], device="cuda"))             # a round's advance, then undo
        for x, y in zip(rt_state(), st):
            x.copy_(y)
        tok2, par2, _ = fu.tree(k, dd, total)
        assert torch.equal(tok2, tok) and torch.equal(par2, par)


@cuda
@pytest.mark.parametrize("seed,td,acc", [(0, 8, 5), (1, 12, 12), (2, 4, 2), (3, 15, 9)])
def test_duplicate_table_keys_keep_the_last_write(seed, td, acc):
    """A round whose accepted rows repeat a token / n-gram writes each table key once, from its LAST row, in the
    fused kernel and in the torch reference alike (a vector store or index_copy_ with duplicate addresses leaves the
    winner unspecified on CUDA, which made lookup tables, and so acceptance, differ between processes)."""
    from experiments.exp_31_fast_spec.ext_round import ExtBuffers, accept_torch, ext_accept, ext_prep, prep_torch
    from experiments.exp_31_fast_spec.wg_read import PATHS_LEN
    with torch.inference_mode():
        dtok = torch.full((td,), 7, device="cuda")                      # a chain of the same token
        dpar = torch.arange(td, device="cuda")                          # node i -> parent i - 1 (0 = root)
        ref, fus = _Dec(seed), _Dec(seed)
        recent0 = fus.recent.tolist()
        toks, parents, pi, depth, anc = prep_torch(ref, dtok, dpar, 0)
        buf = ExtBuffers(1 + td, PATHS_LEN, fus.dev)
        ext_prep(fus, buf, dtok, dpar, 0)
        pred = torch.full((1 + td,), 500, device="cuda")
        pred[:acc] = 7                                                  # rows 0 .. acc-1 predict 7: accept acc
        pred[acc] = 99 + seed                                           # the bonus token after the last accepted
        path, emit, nacc, src, dst = accept_torch(ref, toks, parents, pred, depth, anc)
        ext_accept(fus, buf, pred)
        assert int(nacc) == acc + 1 and torch.equal(buf.emit, emit)
        rows = recent0[:2] + toks[:acc + 1].tolist()      # (v0, v1, v2) of accepted row r: rows[r .. r+2] (toks[0] = root)
        want = {}
        for r in range(acc + 1):                                         # last write wins, row order
            want[("tr", rows[r + 2])] = int(emit[r])
            want[("bi", int(fus._h2(rows[r + 1], rows[r + 2])))] = int(emit[r])
            want[("tri", int(fus._h3(rows[r], rows[r + 1], rows[r + 2])))] = int(emit[r])
        for d in (ref, fus):
            for (tab, k), v in want.items():
                assert int(getattr(d, tab + "_next")[k]) == v, (tab, k)
        assert int(fus.tr_next[7]) == 99 + seed
        a, b = ref.clone_state(), fus.clone_state()
        for k in a:
            if k in ("tr_next", "bi_next", "tri_next"):
                a[k], b[k] = a[k][:-1], b[k][:-1]
            assert torch.equal(a[k], b[k]), k
