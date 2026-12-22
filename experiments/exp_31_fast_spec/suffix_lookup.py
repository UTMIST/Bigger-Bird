"""Exp 31: online suffix-match lookup and the hit-gated drafter round (HANDOFF 0000J / 0000L, `lsfx`).

Per round, find the context's longest earlier-seen suffix (orders ORDERS, highest first) ending at the pending root,
and its most recent earlier occurrence e. A match of order >= g_long gives the round an n_long-token copy branch
(the tokens after e) and the drafter tree 15 - n_long nodes; a match of order >= g_short gives n_short copy tokens
and 15 - n_short tree nodes; no match gives the tree all 15. Always 16 verify rows (flat verify cost).

Draft side only: the copy is a proposal that the tree verify checks against the target, so output == plain greedy
whatever the index holds. It never reads the future: the copy reads context positions e + 1 .. P (P = the root's
slot) and repeats them with period P - e past the root (exactly suffix_lookup_sim / lookup_gate_sim.periodic_copy).

Index (all integer, deterministic):
  ctx   int32 [cap]: token at each committed cache slot (prompt, extend() turns, committed round rows).
  tabs  int32 [len(ORDERS), 2^bits]: per order k, hash of the k tokens ending at e -> the largest such e (the most
        recent occurrence; prompt build = scatter amax, online inserts in increasing e). Hash: sum_j (tok[e - j] + 7)
        * M^j mod (2^31 - 1), j < k, then the low `bits` bits; no int64 overflow anywhere (products < 2^50).
  A query checks the candidate's k tokens against the context, so a hash collision is a miss, never a wrong copy.
The Triton kernels (query+assemble, commit) have torch / Python references below; tests compare them.
"""
import torch

try:                                             # the references and the index build run without Triton (CPU tests)
    import triton
    import triton.language as tl
except ImportError:
    triton = None

ORDERS = (32, 16, 12, 8, 6, 5, 4, 3, 2)
NO = len(ORDERS)
OMAX = 32
HM = 1000003
HP = (1 << 31) - 1
_PW = [1]
for _ in range(OMAX):
    _PW.append(_PW[-1] * HM % HP)


# ------------------------------------------------------------------------------------------------- torch / python
def hash_ends(ctx, k, lo, hi, bits):
    """Bucket of the k-token window ending at every e in [max(lo, k - 1), hi) of ctx (1-D long). Returns (ends, h)."""
    lo = max(lo, k - 1)
    if hi <= lo:
        e = torch.zeros(0, dtype=torch.long, device=ctx.device)
        return e, e
    acc = torch.zeros(hi - lo, dtype=torch.long, device=ctx.device)
    for j in range(k):
        acc += (ctx[lo - j:hi - j].long() + 7) * _PW[j]
    return torch.arange(lo, hi, device=ctx.device), (acc % HP) & ((1 << bits) - 1)


def hash_suffix(seq, k, bits):
    """Python: bucket of the last k tokens of seq."""
    acc = sum((int(seq[-1 - j]) + 7) * _PW[j] for j in range(k))
    return (acc % HP) & ((1 << bits) - 1)


class SuffixIndex:
    """GPU (or CPU) suffix-match index over a decoder's cache slots."""

    def __init__(self, cap, dev, bits=22):
        self.bits = bits
        self.ctx = torch.zeros(cap, dtype=torch.int32, device=dev)
        self.tabs = torch.full((NO, 1 << bits), -1, dtype=torch.int32, device=dev)
        self.orders = torch.tensor(ORDERS, dtype=torch.int32, device=dev)
        self.n0 = 0                                       # rewind_to(reset_lookup=True) rebuilds from ctx[:n0]

    def state(self):
        return (self.ctx, self.tabs)

    def append(self, ids, at):
        """Write ids (1-D) at slots at .. at + len - 1 and insert every window ending there (scatter amax: the most
        recent end wins, whatever the launch order). Sets the reset point to at + len."""
        n = ids.numel()
        self.ctx[at:at + n] = ids.to(self.ctx.dtype)
        ctx = self.ctx[:at + n].long()
        for o, k in enumerate(ORDERS):
            e, h = hash_ends(ctx, k, at, at + n, self.bits)
            if e.numel():
                self.tabs[o].scatter_reduce_(0, h, e.to(torch.int32), "amax")
        self.n0 = at + n

    def truncate(self, n):
        """Back to the index of ctx[:n]: drop every window ending at slot n or later (rows a generate() emitted past
        its EOS / max_tokens cut). Same tables as inserting ctx[:n] one slot at a time (amax = most recent end). A
        stale entry could only miss (the query checks the window against ctx below P), but it shadows an older valid
        occurrence in its bucket. The reset point stays, unless it lies past n."""
        n0 = self.n0
        self.tabs.fill_(-1)
        if n:
            self.append(self.ctx[:n].clone(), 0)
        self.n0 = min(n0, n)

    def reset(self):
        """Back to the index of ctx[:n0] (the state after the last append: prompt / extend)."""
        self.tabs.fill_(-1)
        n0 = self.n0
        if n0:
            self.append(self.ctx[:n0].clone(), 0)


def query_ref(ctx, P, root, tabs, bits):
    """Reference query. ctx: python list (slots 0 .. P - 1 valid), root = token at slot P, tabs: [NO, 2^bits] tensor
    or nested lists. Returns (order, e) of the highest order whose table entry is a verified earlier occurrence
    (e < P), else (0, -1)."""
    seq = list(ctx[:P]) + [int(root)]
    for o, k in enumerate(ORDERS):
        if k > P + 1:
            continue
        e = int(tabs[o][hash_suffix(seq, k, bits)])
        if k - 1 <= e < P and seq[e - k + 1:e + 1] == seq[P - k + 1:P + 1]:
            return k, e
    return 0, -1


def brute_longest(seq):
    """Oracle: (highest order in ORDERS with an earlier occurrence of seq's k-suffix, its most recent end)."""
    P = len(seq) - 1
    for k in ORDERS:
        if k > P + 1:
            continue
        suf = seq[P - k + 1:]
        for e in range(P - 1, k - 2, -1):
            if seq[e - k + 1:e + 1] == suf:
                return k, e
    return 0, -1


def copy_ref(seq, e, n):
    """n tokens after e, repeated with period len(seq) - 1 - e past the end (never the future)."""
    P = len(seq) - 1
    per = P - e
    return [int(seq[e + 1 + (i % per)]) for i in range(n)]


def gate_ref(order, g_long, n_long, g_short, n_short):
    """Copy length: n_long on order >= g_long, n_short on order >= g_short, else 0."""
    return n_long if order >= g_long else (n_short if order >= g_short else 0)


def assemble_ref(root, d_by_n, copy, nc):
    """Round tree: [root] + the drafter's top-(15 - nc) subtree + the nc-token copy chain under the root.
    d_by_n[nc] = (tokens, parents) of that subtree (parents 1-based, 0 = root)."""
    tok, par = d_by_n[nc]
    td = len(tok)
    assert td == 15 - nc
    toks = [int(root)] + [int(x) for x in tok] + [int(x) for x in copy[:nc]]
    pars = [-1] + [int(x) for x in par] + [0 if i == 0 else td + i for i in range(nc)]
    return toks, pars


# ------------------------------------------------------------------------------------------------------ Triton
if triton is not None:
    _OMAX = tl.constexpr(OMAX)
    _HM = tl.constexpr(HM)
    _HP = tl.constexpr(HP)

    @triton.jit
    def _sfx_hashes(ctx_ptr, e, root, use_root, orders, ok_o, BITS: tl.constexpr):
        """Bucket of the window of each order ending at slot e (vector over orders). use_root: slot e is the pending
        root (not in ctx yet): its token is `root`."""
        acc = tl.zeros_like(orders).to(tl.int64)
        pw = tl.full((), 1, tl.int64)
        for j in tl.static_range(_OMAX):
            need = ok_o & (j < orders)
            if j == 0:
                c = tl.load(ctx_ptr + e + 0 * orders, mask=need & (use_root == 0), other=0).to(tl.int64)
                c = tl.where(use_root != 0, root, c)
            else:
                c = tl.load(ctx_ptr + e - j + 0 * orders, mask=need, other=0).to(tl.int64)
            acc += tl.where(need, (c + 7) * pw, 0)
            pw = pw * _HM % _HP
        return (acc % _HP) & ((1 << BITS) - 1)


    @triton.jit
    def _lsfx_prep_kernel(ctx_ptr, tabs_ptr, len_ptr, token_ptr, ord_ptr,
                          dl_tok, dl_par, ds_tok, ds_par, df_tok, df_par,
                          toks_ptr, par_ptr, nc_ptr,
                          G_LONG: tl.constexpr, N_LONG: tl.constexpr, G_SHORT: tl.constexpr, N_SHORT: tl.constexpr,
                          BITS: tl.constexpr, NOP: tl.constexpr, NOR: tl.constexpr):
        """Query the index at the root (slot P = length), pick the copy length, write the 16-row tree (toks, par) and
        nc_ptr[0] = copy length, nc_ptr[1] = matched order, nc_ptr[2] = e."""
        P = tl.load(len_ptr).to(tl.int64)
        root = tl.load(token_ptr).to(tl.int64)
        o = tl.arange(0, NOP)
        vo = o < NOR
        orders = tl.load(ord_ptr + o, mask=vo, other=1 << 20).to(tl.int64)
        ok = vo & (orders <= P + 1)
        h = _sfx_hashes(ctx_ptr, P, root, 1, orders, ok, BITS)
        e = tl.load(tabs_ptr + o.to(tl.int64) * (1 << BITS) + h, mask=ok, other=-1).to(tl.int64)
        ok = ok & (e >= orders - 1) & (e < P)
        for j in tl.static_range(_OMAX):                                    # verify: no collision copies
            need = ok & (j < orders)
            if j == 0:
                want = root + 0 * orders
            else:
                want = tl.load(ctx_ptr + P - j + 0 * orders, mask=need, other=0).to(tl.int64)
            got = tl.load(ctx_ptr + e - j, mask=need, other=0).to(tl.int64)
            ok = ok & ((j >= orders) | (got == want))
        best = tl.max(tl.where(ok, orders, 0), 0)
        eb = tl.sum(tl.where(ok & (orders == best), e, 0), 0)
        nc = tl.where(best >= G_LONG, N_LONG, tl.where(best >= G_SHORT, N_SHORT, 0))
        tl.store(nc_ptr, nc)
        tl.store(nc_ptr + 1, best)
        tl.store(nc_ptr + 2, tl.where(best > 0, eb, -1))
        td = 15 - nc
        i = tl.arange(0, 16)
        isd = (i >= 1) & (i <= td)
        di = tl.where(isd, i - 1, 0)
        lng = nc == N_LONG
        sht = (nc == N_SHORT) & (nc != N_LONG)
        t_l = tl.load(dl_tok + di, mask=isd & lng, other=0).to(tl.int64)
        t_s = tl.load(ds_tok + di, mask=isd & sht, other=0).to(tl.int64)
        t_f = tl.load(df_tok + di, mask=isd & (nc == 0), other=0).to(tl.int64)
        p_l = tl.load(dl_par + di, mask=isd & lng, other=0).to(tl.int64)
        p_s = tl.load(ds_par + di, mask=isd & sht, other=0).to(tl.int64)
        p_f = tl.load(df_par + di, mask=isd & (nc == 0), other=0).to(tl.int64)
        dtok = tl.where(lng, t_l, tl.where(sht, t_s, t_f))
        dpar = tl.where(lng, p_l, tl.where(sht, p_s, p_f))
        m = i - td - 1                                                      # copy index of rows td + 1 .. 15
        isc = (i > td) & (nc > 0)
        per = tl.maximum(P - eb, 1)
        src = eb + 1 + (tl.where(isc, m, 0) % per)
        ctok = tl.load(ctx_ptr + src, mask=isc & (src < P), other=0).to(tl.int64)
        ctok = tl.where(src == P, root, ctok)
        toks = tl.where(i == 0, root, tl.where(isd, dtok, ctok))
        par = tl.where(i == 0, -1, tl.where(isd, dpar, tl.where(m == 0, 0, i - 1)))
        tl.store(toks_ptr + i, toks)
        tl.store(par_ptr + i, par)


    @triton.jit
    def _sfx_commit_kernel(ctx_ptr, tabs_ptr, len_ptr, nacc_ptr, toks_ptr, path_ptr, ord_ptr,
                           BITS: tl.constexpr, NOP: tl.constexpr, NOR: tl.constexpr, T: tl.constexpr):
        """After ext_accept (length already advanced by n_acc): write the committed rows' tokens (root + accepted path)
        at slots L0 .. L0 + n_acc - 1 and insert the windows ending there, in increasing slot (the latest wins)."""
        n_acc = tl.load(nacc_ptr).to(tl.int64)
        L0 = tl.load(len_ptr).to(tl.int64) - n_acc
        d = tl.arange(0, 16)
        vd = (d < T) & (d < n_acc)
        pth = tl.load(path_ptr + d, mask=vd, other=0)
        tk = tl.load(toks_ptr + pth, mask=vd, other=0)
        tl.store(ctx_ptr + L0 + d, tk.to(tl.int32), mask=vd)
        tl.debug_barrier()
        o = tl.arange(0, NOP)
        vo = o < NOR
        orders = tl.load(ord_ptr + o, mask=vo, other=1 << 20).to(tl.int64)
        for r in tl.static_range(T):
            e = L0 + r
            ok = vo & (r < n_acc) & (e >= orders - 1)
            h = _sfx_hashes(ctx_ptr, e, 0, 0, orders, ok, BITS)
            tl.store(tabs_ptr + o.to(tl.int64) * (1 << BITS) + h, e.to(tl.int32) + 0 * h.to(tl.int32), mask=ok)
            tl.debug_barrier()


def lsfx_prep(sfx, dec, atok, apar, info, d_long, d_short, d_full, gate):
    """Query + gate + the 16-row tree into atok / apar (long [16]); info[0..2] = copy length, matched order, e.
    gate = (g_long, n_long, g_short, n_short); d_*: (tokens, parents) of the drafter's top-(15 - n) subtrees."""
    g_long, n_long, g_short, n_short = gate
    _lsfx_prep_kernel[(1,)](sfx.ctx, sfx.tabs, dec.length, dec.token, sfx.orders,
                            d_long[0], d_long[1], d_short[0], d_short[1], d_full[0], d_full[1],
                            atok, apar, info, G_LONG=g_long, N_LONG=n_long, G_SHORT=g_short,
                            N_SHORT=n_short, BITS=sfx.bits, NOP=16, NOR=NO, num_warps=1)


def sfx_commit(sfx, dec, buf):
    _sfx_commit_kernel[(1,)](sfx.ctx, sfx.tabs, dec.length, buf.nacc, buf.toks, buf.path, sfx.orders,
                             BITS=sfx.bits, NOP=16, NOR=NO, T=buf.t, num_warps=1)


def commit_ref(sfx, L0, rows):
    """Reference for sfx_commit: rows = committed tokens at slots L0 ..; inserts in increasing slot."""
    sfx.ctx[L0:L0 + len(rows)] = torch.tensor(rows, dtype=torch.int32, device=sfx.ctx.device)
    ctx = sfx.ctx.tolist()
    for r in range(len(rows)):
        e = L0 + r
        for o, k in enumerate(ORDERS):
            if e >= k - 1:
                sfx.tabs[o, hash_suffix(ctx[:e + 1], k, sfx.bits)] = e
