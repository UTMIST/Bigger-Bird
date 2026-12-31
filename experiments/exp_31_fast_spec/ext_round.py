"""Exp 31: per-round bookkeeping of the external-drafter tree round (FastSpecDecoder._round_external), fused.

The torch version (fast_spec.tree_paths + accept_tree + the commit / lookup-table code) is ~200 tiny launches per
round: 15-16-step gather loops for the depth, ancestor matrix and acceptance, plus the lookup chain. exp 33 measured
it at ~1 ms per round. Here it is two single-program Triton kernels (T <= 16 nodes, one CTA):

  ext_prep:   drafter nodes (tokens, parents) + an optional lookup branch (`nl` tokens from exp 31's trigram ->
              bigram -> Token Recycling tables, chained under the root, as exp 33's "+lookup_n" arms) -> the round's
              node tokens, parents, depths and the wg PATHS buffer (== wg_read.paths_from_parents).
  ext_accept: target predictions -> the deepest correct node's root chain (ties: lowest index), and the commit:
              out / recent / token / length / position / step_i / acc_log / rounds, lookup-table learning on the
              accepted rows, and the K / V move list (src, dst) for verify_kernel.kv_move_seq.

Both are exact integer re-statements of the torch reference functions below (`prep_torch`, `accept_torch`); the
tests compare every output and side effect. Output stays the plain greedy step's: these kernels only decide which
verified rows are committed, by the same rule as the torch code.
"""
import torch
import triton
import triton.language as tl

TMAX = tl.constexpr(16)


@triton.jit
def _h2(b, c, MASK: tl.constexpr):
    return ((b * 1000003) ^ (c * 1009)) & MASK


@triton.jit
def _h3(a, b, c, MASK: tl.constexpr):
    return ((a * 1000003) ^ (b * 9176) ^ (c * 1009)) & MASK


@triton.jit
def _ancestry(par_ptr, i, valid):
    """anc[i, j] = j is i or an ancestor of i (pointer jumping over parents in memory; -1 = root)."""
    jj = i[None, :]
    anc = i[:, None] == jj
    cur = i.to(tl.int64)
    alive = valid
    for _ in tl.static_range(TMAX - 1):
        nxt = tl.load(par_ptr + cur, mask=alive, other=-1)
        alive = alive & (nxt >= 0)
        cur = tl.where(alive, nxt, cur)
        anc = anc | ((jj == cur[:, None]) & alive[:, None])
    return anc & valid[:, None] & valid[None, :]


@triton.jit
def _ext_prep_kernel(dtok_ptr, dpar_ptr, token_ptr, recent_ptr, tr_ptr, bi_ptr, tri_ptr,
                     toks_ptr, par_ptr, depth_ptr, paths_ptr,
                     TD: tl.constexpr, NL: tl.constexpr, PATHS_LEN: tl.constexpr, PBLK: tl.constexpr,
                     MASK: tl.constexpr):
    T: tl.constexpr = 1 + TD + NL
    i = tl.arange(0, TMAX)
    valid = i < T
    isd = (i >= 1) & (i <= TD)
    root = tl.load(token_ptr).to(tl.int64)
    toks = tl.where(i == 0, root, tl.load(dtok_ptr + (i - 1), mask=isd, other=0).to(tl.int64))
    par = tl.where(i == 0, -1, tl.load(dpar_ptr + (i - 1), mask=isd, other=0).to(tl.int64))
    a = tl.load(recent_ptr).to(tl.int64)
    b = tl.load(recent_ptr + 1).to(tl.int64)
    c = root
    for m in tl.static_range(NL):                                       # lookup chain under the root
        x3 = tl.load(tri_ptr + _h3(a, b, c, MASK))
        x2 = tl.load(bi_ptr + _h2(b, c, MASK))
        x1 = tl.load(tr_ptr + c)
        x = tl.where(x3 >= 0, x3, tl.where(x2 >= 0, x2, tl.where(x1 >= 0, x1, 0)))
        toks = tl.where(i == 1 + TD + m, x, toks)
        if m == 0:
            par = tl.where(i == 1 + TD, 0, par)                         # first lookup node hangs off the root
        else:
            par = tl.where(i == 1 + TD + m, TD + m, par)
        a = b
        b = c
        c = x
    tl.store(toks_ptr + i, toks, mask=valid)
    tl.store(par_ptr + i, par, mask=valid)
    tl.debug_barrier()
    anc = _ancestry(par_ptr, i, valid)
    jj = i[None, :]
    depth = tl.sum(anc.to(tl.int32), 1) - 1
    nchild = tl.sum(((par[:, None] == jj) & valid[:, None]).to(tl.int32), 0)
    leaf = valid & (nchild == 0)
    rank = tl.cumsum(leaf.to(tl.int32), 0) - 1
    m2 = anc & leaf[:, None]
    own = tl.min(tl.where(m2, rank[:, None], 1 << 20), 0)
    o = tl.arange(0, PBLK)
    tl.store(paths_ptr + o, tl.zeros([PBLK], tl.int32), mask=o < PATHS_LEN)
    tl.debug_barrier()
    tl.store(paths_ptr, tl.sum(leaf.to(tl.int32), 0))
    tl.store(paths_ptr + 1 + i, own, mask=valid)
    tl.store(paths_ptr + 17 + i, depth, mask=valid)
    tl.store(paths_ptr + 33 + rank, depth + 1, mask=leaf)
    tl.store(paths_ptr + 49 + 16 * rank[:, None] + depth[None, :], (jj + 0 * i[:, None]).to(tl.int32), mask=m2)
    tl.store(depth_ptr + i, depth.to(tl.int64), mask=valid)


@triton.jit
def _ext_accept_kernel(toks_ptr, par_ptr, depth_ptr, pred_ptr,
                       token_ptr, recent_ptr, out_ptr, length_ptr, position_ptr, step_ptr, rounds_ptr, acclog_ptr,
                       tr_ptr, bi_ptr, tri_ptr,
                       path_ptr, emit_ptr, nacc_ptr, src_ptr, dst_ptr,
                       T: tl.constexpr, MASK: tl.constexpr):
    i = tl.arange(0, TMAX)
    valid = i < T
    toks = tl.load(toks_ptr + i, mask=valid, other=0)
    par = tl.load(par_ptr + i, mask=valid, other=-1)
    depth = tl.load(depth_ptr + i, mask=valid, other=0)
    ppred = tl.load(pred_ptr + tl.maximum(par, 0), mask=valid, other=-2)
    okl = valid & ((par < 0) | (toks == ppred))
    anc = _ancestry(par_ptr, i, valid)
    ii = i[:, None]
    jj = i[None, :]
    nbad = tl.sum((anc & (okl[None, :] == 0)).to(tl.int32), 1)
    ok = valid & (nbad == 0)
    best = tl.argmax(tl.where(ok, depth * 64 + 63 - i, -1), 0)
    a = tl.sum(tl.where(i == best, depth, 0), 0)
    on = tl.sum(tl.where(ii == best, anc.to(tl.int32), 0), 0) > 0
    path = tl.sum(tl.where(on[None, :] & (depth[None, :] == ii), jj, 0), 1)
    path = tl.where(valid, path, 0).to(tl.int64)
    emit = tl.load(pred_ptr + path, mask=valid, other=0)
    ptoks = tl.load(toks_ptr + path, mask=valid, other=0)
    pm1 = tl.sum(tl.where(jj == ii - 1, ptoks[None, :], 0), 1)
    pm2 = tl.sum(tl.where(jj == ii - 2, ptoks[None, :], 0), 1)
    L = tl.load(length_ptr)
    P = tl.load(position_ptr)
    S = tl.load(step_ptr)
    R = tl.load(rounds_ptr)
    r0 = tl.load(recent_ptr)
    r1 = tl.load(recent_ptr + 1)
    r2 = tl.load(recent_ptr + 2)
    nacc = a + 1
    k0, k1, k2 = a + 1, a + 2, a + 3                    # recent <- the last 3 of (recent0 ++ emit[:nacc]), = [nacc ..]
    e0 = tl.sum(tl.where(i == k0 - 3, emit, 0), 0)
    e1 = tl.sum(tl.where(i == k1 - 3, emit, 0), 0)
    e2 = tl.sum(tl.where(i == k2 - 3, emit, 0), 0)
    n0 = tl.where(k0 == 0, r0, tl.where(k0 == 1, r1, tl.where(k0 == 2, r2, e0)))
    n1 = tl.where(k1 == 1, r1, tl.where(k1 == 2, r2, e1))
    n2 = tl.where(k2 == 2, r2, e2)
    v2 = ptoks                                                          # (v0, v1, v2) -> emit: the accepted rows
    v1 = tl.where(i == 0, r1, pm1)
    v0 = tl.where(i == 0, r0, tl.where(i == 1, r1, pm2))
    rows = valid & (i <= a)
    src = tl.where((i >= 1) & (i <= a), L + path, L + i)
    tl.debug_barrier()                                                  # every read above precedes every write
    tl.store(out_ptr + S + i, emit, mask=rows)
    tl.store(recent_ptr, n0)
    tl.store(recent_ptr + 1, n1)
    tl.store(recent_ptr + 2, n2)
    tl.store(token_ptr, n2)
    tl.store(length_ptr, L + nacc)
    tl.store(position_ptr, P + nacc)
    tl.store(step_ptr, S + nacc)
    tl.store(acclog_ptr + R, a)
    tl.store(rounds_ptr, R + 1)
    # last-write-wins per key: a vector store with duplicate addresses leaves the winning lane unspecified, so each
    # key is stored only by its last accepted row (FastSpecDecoder._last_only, the torch reference's rule)
    k2 = _h2(v1, v2, MASK)
    k3 = _h3(v0, v1, v2, MASK)
    later = (jj > ii) & rows[None, :]
    dup1 = tl.max(((v2[None, :] == v2[:, None]) & later).to(tl.int32), 1) > 0
    dup2 = tl.max(((k2[None, :] == k2[:, None]) & later).to(tl.int32), 1) > 0
    dup3 = tl.max(((k3[None, :] == k3[:, None]) & later).to(tl.int32), 1) > 0
    tl.store(tr_ptr + v2, emit, mask=rows & (dup1 == 0))
    tl.store(bi_ptr + k2, emit, mask=rows & (dup2 == 0))
    tl.store(tri_ptr + k3, emit, mask=rows & (dup3 == 0))
    tl.store(path_ptr + i, path, mask=valid)
    tl.store(emit_ptr + i, emit, mask=valid)
    tl.store(nacc_ptr, nacc)
    tl.store(src_ptr + i - 1, src, mask=valid & (i >= 1))
    tl.store(dst_ptr + i - 1, L + i, mask=valid & (i >= 1))


class ExtBuffers:
    """Static per-round buffers (allocated once per tree size, outside graph capture)."""

    def __init__(self, t, paths_len, dev):
        self.t = t
        self.toks = torch.zeros(t, dtype=torch.long, device=dev)
        self.par = torch.zeros(t, dtype=torch.long, device=dev)
        self.depth = torch.zeros(t, dtype=torch.long, device=dev)
        self.paths = torch.zeros(paths_len, dtype=torch.int32, device=dev)
        self.path = torch.zeros(t, dtype=torch.long, device=dev)
        self.emit = torch.zeros(t, dtype=torch.long, device=dev)
        self.nacc = torch.zeros(1, dtype=torch.long, device=dev)
        self.src = torch.zeros(max(t - 1, 1), dtype=torch.long, device=dev)
        self.dst = torch.zeros(max(t - 1, 1), dtype=torch.long, device=dev)


def ext_prep(dec, buf, dtok, dpar, nl):
    """Fused: (dtok [TD], dpar [TD]) + nl lookup tokens -> buf.toks / par / depth / paths."""
    td = dtok.shape[0]
    assert buf.t == 1 + td + nl <= TMAX.value
    pl = buf.paths.shape[0]
    _ext_prep_kernel[(1,)](dtok.contiguous(), dpar.contiguous(), dec.token, dec.recent, dec.tr_next, dec.bi_next,
                           dec.tri_next, buf.toks, buf.par, buf.depth, buf.paths, TD=td, NL=nl, PATHS_LEN=pl,
                           PBLK=triton.next_power_of_2(pl), MASK=dec.HASH_SZ - 1, num_warps=4)


def ext_accept(dec, buf, pred):
    """Fused: accept + commit (see module doc). Fills buf.path / emit / nacc / src / dst."""
    _ext_accept_kernel[(1,)](buf.toks, buf.par, buf.depth, pred.contiguous(), dec.token, dec.recent, dec.out,
                             dec.length, dec.position, dec.step_i, dec.rounds, dec.acc_log,
                             dec.tr_next, dec.bi_next, dec.tri_next,
                             buf.path, buf.emit, buf.nacc, buf.src, buf.dst, T=buf.t, MASK=dec.HASH_SZ - 1,
                             num_warps=4)


# ------------------------------------------------------------------------------------- torch reference (tests)
def lookup_chain_torch(dec, n):
    """exp 31's trigram -> bigram -> Token Recycling chain of n tokens after the pending root (exp 33 sim.Lookup)."""
    a, b, c = dec.recent[0:1], dec.recent[1:2], dec.token.view(1)
    z = torch.zeros_like(a)
    out = []
    for _ in range(n):
        n3 = dec.tri_next.index_select(0, dec._h3(a, b, c))
        n2 = dec.bi_next.index_select(0, dec._h2(b, c))
        n1 = dec.tr_next.index_select(0, c)
        x = torch.where(n3 >= 0, n3, torch.where(n2 >= 0, n2, torch.where(n1 >= 0, n1, z)))
        out.append(x)
        a, b, c = b, c, x
    return out


def prep_torch(dec, dtok, dpar, nl):
    """Reference for ext_prep: returns (toks, parents, PATHS, depth, anc)."""
    from experiments.exp_31_fast_spec.fast_spec import tree_paths
    td = dtok.shape[0]
    toks = [dec.token.view(1), dtok.view(-1).long()]
    pars = [torch.full((1,), -1, dtype=torch.long, device=dec.dev), dpar.view(-1).long()]
    if nl:
        toks += lookup_chain_torch(dec, nl)
        m = torch.arange(nl, dtype=torch.long, device=dec.dev)         # no host copy: graph-capturable
        pars.append(torch.where(m == 0, 0, td + m))
    toks, parents = torch.cat(toks), torch.cat(pars)
    pi, depth, anc = tree_paths(parents)
    return toks, parents, pi, depth, anc


def accept_torch(dec, toks, parents, pred, depth, anc):
    """Reference for ext_accept: accept + commit; returns (path, emit, n_acc, src, dst)."""
    t = toks.shape[0]
    L0 = dec.length.clone()
    S0 = dec.step_i.clone()
    P0 = dec.position.clone()
    recent0 = dec.recent.clone()
    a, path = dec.accept_tree(toks, parents, pred, depth, anc)
    n_acc = a + 1
    rows = dec.ar[:t] <= a
    emit = pred.index_select(0, path)
    slot = S0 + dec.ar[:t]
    dec.out.index_copy_(0, slot, torch.where(rows, emit, dec.out.index_select(0, slot)))
    seq = torch.cat([recent0, emit], dim=0)
    dec.recent.copy_(seq.index_select(0, n_acc + dec.ar3 - 1))
    dec.token.copy_(dec.recent[2:3].view(1, 1))
    d = dec.ar[1:t]
    dst = L0 + d
    src = torch.where(d <= a, L0 + path[1:t], dst)
    ptoks = toks.index_select(0, path)
    vseq = torch.cat([recent0[:2], ptoks], dim=0)
    dec._learn(rows, ptoks, dec._h2(vseq[1:1 + t], vseq[2:2 + t]),
               dec._h3(vseq[0:t], vseq[1:1 + t], vseq[2:2 + t]), emit)
    dec.length.copy_(L0 + n_acc)
    dec.position.copy_(P0 + n_acc)
    dec.step_i.copy_(S0 + n_acc)
    dec.acc_log.index_copy_(0, dec.rounds, a)
    dec.rounds.add_(1)
    return path, emit, n_acc, src, dst
